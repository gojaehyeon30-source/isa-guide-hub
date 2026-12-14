from __future__ import annotations

import html
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

KST = timezone(timedelta(hours=9))
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DRAFTS_DIR = BASE_DIR / "drafts"
DOCS_DIR = BASE_DIR / "docs"

SITE_CONFIG_PATH = DATA_DIR / "site_config.json"
QUEUE_PATH = DATA_DIR / "article_queue.json"
PUBLISHED_PATH = DATA_DIR / "published_posts.json"
STATE_PATH = DATA_DIR / "state.json"
PENDING_DRAFT_PATH = DRAFTS_DIR / "pending_draft.json"

PREFERRED_START_MODELS = [
    "gemini-3.8-flash",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def now_kst() -> datetime:
    return datetime.now(KST)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_site_url(config: dict[str, Any]) -> str:
    configured = (config.get("site_url") or "").strip().rstrip("/")
    if configured:
        return configured
    gh_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if "/" in gh_repo:
        owner, repo = gh_repo.split("/", 1)
        return f"https://{owner}.github.io/{repo}"
    return ""


def telegram_request(method: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("GitHub Secrets에 TELEGRAM_BOT_TOKEN이 설정되지 않았습니다.")

    url = f"https://api.telegram.org/bot{token}/{method}"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    else:
        req = urllib.request.Request(url, method="GET")

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if not body.get("ok"):
                raise RuntimeError(f"Telegram API 오류: {body}")
            return body
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Telegram HTTP {e.code}: {err_body}") from e


def send_telegram(message: str) -> None:
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not chat_id:
        raise RuntimeError("GitHub Secrets에 TELEGRAM_CHAT_ID가 설정되지 않았습니다.")

    for i in range(0, len(message), 3800):
        telegram_request(
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": message[i : i + 3800],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
        )
    log("[OK] 텔레그램 메시지 전송 성공")


def fetch_updates(offset: int) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode({"offset": offset, "timeout": 1}) if offset > 0 else ""
    method = f"getUpdates?{query}" if query else "getUpdates"
    body = telegram_request(method)
    return body.get("result", [])


def write_github_output(key: str, value: str) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


def sanitize_slug(raw_slug: str, existing_slugs: set[str]) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", (raw_slug or "").lower()).strip("-")
    if len(cleaned) < 4:
        cleaned = f"moving-guide-{now_kst().strftime('%Y%m%d-%H%M%S')}"
    base = cleaned
    idx = 2
    while cleaned in existing_slugs:
        cleaned = f"{base}-{idx}"
        idx += 1
    return cleaned


def extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    parsed = json.loads(cleaned)
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        return parsed[0]
    if isinstance(parsed, dict):
        return parsed
    raise ValueError("AI 응답이 JSON 객체 형식이 아닙니다.")


def parse_gemini_version(model_id: str) -> tuple[int, int]:
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", model_id.lower())
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2) or 0))


def discover_gemini_models(api_key: str) -> list[str]:
    candidates: list[str] = list(PREFERRED_START_MODELS)
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={urllib.parse.quote(api_key)}"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        discovered: list[str] = []
        skip_keywords = (
            "embedding",
            "aqa",
            "imagen",
            "veo",
            "tts",
            "audio",
            "robotics",
            "computer-use",
            "image",
            "learnlm",
        )
        for m in data.get("models", []):
            name = str(m.get("name", ""))
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            model_id = name.replace("models/", "").strip()
            low = model_id.lower()
            if not low.startswith("gemini-"):
                continue
            if any(skip in low for skip in skip_keywords):
                continue
            discovered.append(model_id)

        def sort_key(mid: str) -> tuple[int, int, int, int, int, str]:
            low = mid.lower()
            major, minor = parse_gemini_version(mid)
            is_flash = 0 if "flash" in low else 1
            is_preview = 1 if ("preview" in low or "exp" in low) else 0
            is_lite = 1 if "lite" in low else 0
            return (is_flash, is_preview, -major, -minor, is_lite, mid)

        discovered.sort(key=sort_key)
        log(f"[INFO] API에서 조회된 활성 텍스트 모델: {discovered[:8]}")
        for mid in discovered:
            if mid not in candidates:
                candidates.append(mid)
    except Exception as e:
        log(f"[WARN] 모델 목록 자동 조회 실패 (기본 후보 사용): {e}")

    for fallback in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates[:6]


def run_compliance_check(article: dict[str, Any], config: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    disclosure = (config.get("disclosure_text") or "").strip()
    if not disclosure or "수수료" not in disclosure:
        errors.append("최상단 경제적 이해관계(제휴 고지) 문구가 누락되었거나 불완전합니다.")

    full_text_parts = [
        str(article.get("title", "")),
        str(article.get("meta_description", "")),
        str(article.get("intro", "")),
        str(article.get("closing", "")),
    ]
    for sec in article.get("sections", []):
        full_text_parts.append(str(sec.get("heading", "")))
        full_text_parts.extend(str(p) for p in sec.get("paragraphs", []))
        full_text_parts.extend(str(b) for b in sec.get("bullets", []))

    full_text = " ".join(full_text_parts)

    if len(full_text.strip()) < 300:
        errors.append("본문 분량이 300자 미만으로 저품질 기준에 걸립니다.")

    for term in config.get("forbidden_terms", []):
        if term and term in full_text:
            errors.append(f"금지어 감지: '{term}' (광고주 약관 위반 위험)")

    if "60일" not in full_text and "90일" not in full_text:
        errors.append("거절 DB 방지를 위한 일정 컷오프(60일 또는 90일) 안내가 누락되었습니다.")

    if not article.get("target_campaigns"):
        errors.append("연결된 대상 캠페인이 없습니다.")

    return (len(errors) == 0, errors)


def generate_gemini_draft(
    config: dict[str, Any], published: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str | None]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        log("[WARN] GEMINI_API_KEY 환경 변수가 비어 있습니다.")
        return None, "NO_KEY"

    published_slugs = {p.get("slug", "") for p in published}
    published_titles = [p.get("title", "") for p in published]
    next_num = len(published) + 1
    next_id = f"KR-MOVE-{next_num:03d}"

    prompt = (
        "당신은 한국 이사·입주청소 실전 정보 에디터입니다. "
        "이미 발행된 글과 주제가 겹치지 않는, 실제 견적 신청 직전 검색 의도가 높은 한국어 롱테일 키워드 글 1편을 작성하세요.\n"
        f"- 기존 발행 제목: {published_titles}\n"
        f"- 기존 발행 슬러그: {sorted(published_slugs)}\n"
        f"- 이번 문서 ID는 반드시 '{next_id}'로 지정하세요.\n"
        "- 추천 주제 예시: 신축 아파트 입주청소 평당 비용 기준과 검수 체크리스트, 보관이사 비용 산정 기준과 곰팡이 예방 팁, "
        "반포장이사 vs 포장이사 체감 비용 차이, 손 없는 날 이사 비용 아끼는 일정 전략, 사무실 이사 견적 준비 리스트 등\n"
        "- 필수 준수 규칙:\n"
        "  1) 허위 후기, 가짜 체험담, 특정 업체 비방 금지\n"
        "  2) '심형탁', '무조건 무료', '반값 특가', '50% 할인', '파격 할인', '100% 보장', '무조건 승인' 표현 절대 금지\n"
        "  3) 본문에 반드시 60일(모두이사·모두클린) 또는 90일(용달이사참잘하는집) 일정 컷오프 기준 안내 포함\n"
        "  4) 본문 전체 길이는 최소 700자 이상, 실용적인 체크리스트와 비교표 포함\n"
        "  5) slug는 반드시 영문 소문자와 하이픈(-)으로만 작성 (예: new-apartment-move-in-cleaning-guide)\n"
        "- 출력 형식: 마크다운 코드블록 없이 순수 JSON 객체 1개만 출력하세요.\n"
        "- 필수 JSON 키: content_id, slug, category, title, meta_description, "
        "target_campaigns (['modoo24', 'yongdal24', 'modooclean'] 중 관련 있는 1~3개 배열, 가장 주력 캠페인을 맨 앞에 배치), "
        "include_router (true), intro, "
        "comparison_table ({title, headers, rows}), "
        "sections ([{heading, paragraphs, bullets}] 3개 섹션), closing."
    )

    models_to_try = discover_gemini_models(api_key)
    error_records: list[str] = []

    for model in models_to_try:
        log(f"[INFO] Gemini 모델 호출 시도: {model}")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={urllib.parse.quote(api_key)}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.7,
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            candidates = data.get("candidates") or []
            if not candidates:
                err_msg = f"{model}: 응답 후보 비어 있음"
                error_records.append(err_msg)
                log(f"[WARN] {err_msg}")
                continue

            parts = candidates[0].get("content", {}).get("parts", [])
            raw_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
            article = extract_json_object(raw_text)

            article["content_id"] = str(article.get("content_id") or next_id).strip()
            article["slug"] = sanitize_slug(str(article.get("slug") or ""), published_slugs)
            article["category"] = str(article.get("category") or "이사 준비·비용 가이드").strip()
            article["include_router"] = True

            valid_keys = set((config.get("campaigns") or {}).keys())
            raw_targets = article.get("target_campaigns") or []
            cleaned_targets = [k for k in raw_targets if k in valid_keys]
            if not cleaned_targets:
                cleaned_targets = ["modoo24", "modooclean"]
            article["target_campaigns"] = cleaned_targets

            if not article.get("title") or not article.get("intro") or not article.get("sections"):
                err_msg = f"{model}: 필수 본문 항목(title/intro/sections) 누락"
                error_records.append(err_msg)
                log(f"[WARN] {err_msg}")
                continue

            log(f"[OK] Gemini 초안 생성 성공 (모델: {model}, ID: {article['content_id']})")
            return article, None

        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            short_body = err_body.replace("\n", " ")[:220]
            err_msg = f"{model} HTTP {e.code}: {short_body}"
            error_records.append(err_msg)
            log(f"[WARN] Gemini API 실패 -> {err_msg}")
            if e.code in (400, 401, 403) and ("API_KEY_INVALID" in err_body or "API key not valid" in err_body):
                return None, f"API 키가 유효하지 않습니다 ({err_msg})"
        except Exception as e:
            err_msg = f"{model} 예외: {e}"
            error_records.append(err_msg)
            log(f"[WARN] Gemini API 실패 -> {err_msg}")

    return None, "\n".join(error_records[:4]) if error_records else "알 수 없는 오류"


def cmd_draft() -> None:
    log("[START] draft 모드 실행 시작")
    DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    config = load_json(SITE_CONFIG_PATH, {})
    state = load_json(STATE_PATH, {"last_update_id": 0})
    published = load_json(PUBLISHED_PATH, [])
    published_slugs = {p["slug"] for p in published}
    log(f"[INFO] 누적 발행 글 수: {len(published)}편")

    if PENDING_DRAFT_PATH.exists():
        pending = load_json(PENDING_DRAFT_PATH, {})
        log(f"[INFO] 이미 승인 대기 중인 초안 발견: {pending.get('content_id', '')}")
        send_telegram(
            "📌 <b>[승인 대기 중인 초안이 이미 있습니다]</b>\n\n"
            f"• 제목: {html.escape(pending.get('title', ''))}\n"
            f"• ID: {html.escape(pending.get('content_id', ''))}\n\n"
            "👉 발행하려면 이 채팅방에 <b>승인</b>, 취소하려면 <b>반려</b>라고 답장해 주세요."
        )
        return

    queue = load_json(QUEUE_PATH, [])
    next_article = None
    for item in queue:
        if item["slug"] not in published_slugs:
            next_article = item
            log(f"[INFO] 대기열에서 다음 글 선택: {item['content_id']}")
            break

    ai_error = None
    if next_article is None:
        log("[INFO] 대기열 소진 -> Gemini AI 자동 초안 생성 진입")
        next_article, ai_error = generate_gemini_draft(config, published)

    if next_article is None:
        if ai_error == "NO_KEY":
            send_telegram(
                "ℹ️ <b>[GEMINI_API_KEY 미감지 안내]</b>\n\n"
                "대기열 글이 모두 발행되었고, 현재 저장소(<code>isa-guide-hub</code>)의 "
                "<b>Repository secrets</b>에서 <code>GEMINI_API_KEY</code>를 찾지 못했습니다.\n\n"
                "👉 <code>isa-guide-hub</code> → Settings → Secrets and variables → Actions → "
                "<b>Repository secrets</b>에 <code>GEMINI_API_KEY</code>가 정확히 등록되어 있는지 확인해 주세요."
            )
            return

        send_telegram(
            "⚠️ <b>[Gemini AI 초안 생성 오류]</b>\n\n"
            "<code>GEMINI_API_KEY</code>는 감지되었으나 AI 응답 생성에 실패했습니다.\n\n"
            f"• <b>오류 상세:</b>\n<code>{html.escape(str(ai_error))}</code>"
        )
        sys.exit(1)

    passed, errors = run_compliance_check(next_article, config)
    if not passed:
        log(f"[BLOCK] 약관 검수 차단: {errors}")
        err_lines = "\n".join([f"• {html.escape(err)}" for err in errors])
        send_telegram(
            "🚫 <b>[약관 검수 에이전트: 발행 차단]</b>\n\n"
            f"• 제목: {html.escape(next_article.get('title', ''))}\n"
            f"• 차단 사유:\n{err_lines}"
        )
        sys.exit(1)

    updates = fetch_updates(state.get("last_update_id", 0) + 1)
    if updates:
        state["last_update_id"] = max(u["update_id"] for u in updates)
        save_json(STATE_PATH, state)

    next_article["drafted_at"] = now_kst().strftime("%Y-%m-%d %H:%M:%S")
    save_json(PENDING_DRAFT_PATH, next_article)

    camp_names = [
        config.get("campaigns", {}).get(k, {}).get("name", k)
        for k in next_article.get("target_campaigns", [])
    ]
    msg = (
        "📝 <b>[새 글 초안 검수 통과 — 1초 발행 승인 요청]</b>\n\n"
        f"• <b>콘텐츠 ID:</b> {html.escape(next_article['content_id'])}\n"
        f"• <b>카테고리:</b> {html.escape(next_article['category'])}\n"
        f"• <b>제목:</b> {html.escape(next_article['title'])}\n"
        f"• <b>연결 캠페인:</b> {html.escape(', '.join(camp_names))}\n\n"
        "<b>[약관·품질 자동 검수 결과]</b>\n"
        "✅ 최상단 제휴/공정위 고지 문구 삽입 확인\n"
        "✅ 광고주 금지어(심형탁·오인 할인 문구 등) 0건\n"
        "✅ 60일·90일 일정 컷오프 및 자격 라우터 포함\n\n"
        "<b>[도입부 미리보기]</b>\n"
        f"{html.escape(next_article['intro'][:180])}...\n\n"
        "👉 <b>웹 매거진에 자동 디자인·발행하려면 지금 이 채팅방에 <code>승인</code> 이라고 답장하세요.</b>\n"
        "(발행 취소는 <code>반려</code> 입력)"
    )
    send_telegram(msg)
    log("[DONE] 초안 저장 및 텔레그램 승인 요청 완료.")


BASE_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --text: #0f172a;
  --muted: #475569;
  --navy: #0f172a;
  --blue: #2563eb;
  --blue-soft: #eff6ff;
  --border: #e2e8f0;
  --warn-bg: #fffbeb;
  --warn-border: #fde68a;
  --warn-text: #92400e;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Pretendard", "Noto Sans KR", sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.75;
  word-break: keep-all;
}
a { color: var(--blue); text-decoration: none; }
a:hover { text-decoration: underline; }
header {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  z-index: 20;
}
.nav-wrap {
  max-width: 860px;
  margin: 0 auto;
  padding: 14px 20px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.brand { font-size: 18px; font-weight: 800; color: var(--navy); }
.nav-links { display: flex; gap: 16px; font-size: 14px; color: var(--muted); }
.nav-links a { color: var(--muted); font-weight: 500; }
.container { max-width: 780px; margin: 0 auto; padding: 28px 20px 64px; }
.disclosure-box {
  background: var(--warn-bg);
  border: 1px solid var(--warn-border);
  color: var(--warn-text);
  border-radius: 10px;
  padding: 12px 16px;
  font-size: 13px;
  margin-bottom: 24px;
}
.badge {
  display: inline-block;
  font-size: 12px;
  font-weight: 700;
  color: var(--blue);
  background: var(--blue-soft);
  padding: 4px 10px;
  border-radius: 999px;
  margin-bottom: 10px;
}
h1 { font-size: 28px; line-height: 1.35; margin-bottom: 12px; color: var(--navy); }
.meta { font-size: 13px; color: var(--muted); margin-bottom: 24px; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 24px;
  margin-bottom: 20px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
}
h2 { font-size: 20px; margin-bottom: 12px; color: var(--navy); }
p { margin-bottom: 14px; color: #1e293b; }
ul { padding-left: 20px; margin-bottom: 12px; }
li { margin-bottom: 8px; }
.table-wrap { overflow-x: auto; margin-top: 12px; }
table { width: 100%; border-collapse: collapse; font-size: 14px; min-width: 520px; }
th, td { border: 1px solid var(--border); padding: 11px 12px; text-align: left; }
th { background: var(--navy); color: #ffffff; font-weight: 600; }
tr:nth-child(even) td { background: #f8fafc; }
.router-box {
  background: linear-gradient(180deg, #eff6ff 0%, #ffffff 100%);
  border: 2px solid #bfdbfe;
  border-radius: 16px;
  padding: 24px;
  margin: 28px 0;
}
.router-grid { display: grid; gap: 14px; margin: 16px 0; }
.router-label { font-size: 14px; font-weight: 700; display: block; margin-bottom: 6px; }
.router-select {
  width: 100%;
  padding: 11px 12px;
  border-radius: 10px;
  border: 1px solid #cbd5e1;
  font-size: 15px;
  background: #ffffff;
}
.router-result {
  margin-top: 16px;
  padding: 18px;
  border-radius: 12px;
  background: #ffffff;
  border: 1px solid var(--border);
}
.cta-btn {
  display: inline-block;
  margin-top: 12px;
  background: var(--blue);
  color: #ffffff !important;
  font-weight: 700;
  padding: 12px 20px;
  border-radius: 10px;
  text-decoration: none !important;
}
.cta-btn:hover { opacity: 0.92; }
.post-list { display: grid; gap: 16px; }
.post-item {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 22px;
  display: block;
  color: inherit;
}
.post-item:hover { border-color: var(--blue); text-decoration: none; }
footer {
  border-top: 1px solid var(--border);
  background: var(--surface);
  padding: 28px 20px;
  text-align: center;
  font-size: 13px;
  color: var(--muted);
}
@media (max-width: 600px) {
  h1 { font-size: 23px; }
  .card, .router-box { padding: 18px; }
}
"""


def render_layout(title: str, description: str, body_html: str, config: dict[str, Any], root_prefix: str = "") -> str:
    site_title = html.escape(config.get("site_title", "이사·입주 실전가이드"))
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)} | {site_title}</title>
  <meta name="description" content="{html.escape(description)}" />
  <meta property="og:title" content="{html.escape(title)}" />
  <meta property="og:description" content="{html.escape(description)}" />
  <style>{BASE_CSS}</style>
  <!-- Google tag (gtag.js) -->
  <script async src="https://www.googletagmanager.com/gtag/js?id=G-67N2BXK19B"></script>
  <script>
    window.dataLayer = window.dataLayer || [];
    function gtag(){{dataLayer.push(arguments);}}
    gtag('js', new Date());
    gtag('config', 'G-67N2BXK19B');
  </script>
</head>
<body>
  <header>
    <div class="nav-wrap">
      <a class="brand" href="{root_prefix}index.html">{site_title}</a>
      <nav class="nav-links">
        <a href="{root_prefix}index.html">가이드 목록</a>
        <a href="{root_prefix}about.html">사이트 소개</a>
        <a href="{root_prefix}disclosure.html">제휴 고지</a>
        <a href="{root_prefix}privacy.html">개인정보처리방침</a>
      </nav>
    </div>
  </header>
  <main class="container">
    {body_html}
  </main>
  <footer>
    <p>&copy; {now_kst().year} {site_title}. All rights reserved.</p>
    <p style="margin-top:6px;">
      <a href="{root_prefix}about.html">소개</a> ·
      <a href="{root_prefix}disclosure.html">경제적 이해관계 고지</a> ·
      <a href="{root_prefix}privacy.html">개인정보처리방침</a>
    </p>
  </footer>
</body>
</html>
"""


def resolve_default_router_type(target_campaigns: list[str]) -> str:
    if not target_campaigns:
        return "full"
    first = target_campaigns[0]
    if first == "yongdal24":
        return "small"
    if first == "modooclean":
        return "clean"
    return "full"


def render_router_widget(config: dict[str, Any], content_id: str, default_type: str = "full") -> str:
    camps = config.get("campaigns", {})
    camp_json = json.dumps(camps, ensure_ascii=False)
    sel_full = " selected" if default_type == "full" else ""
    sel_small = " selected" if default_type == "small" else ""
    sel_clean = " selected" if default_type == "clean" else ""

    return f"""
    <section class="router-box" data-content-id="{html.escape(content_id)}">
      <span class="badge">승인 거절 방지 · 10초 자격 확인</span>
      <h2>내 조건에 맞는 무료 견적 경로 찾기</h2>
      <p style="font-size:14px;color:#475569;">조건에 맞지 않는 곳에 신청하는 번거로움을 줄이기 위해, 3가지 항목만 선택하면 가능한 경로를 바로 안내해 드립니다.</p>
      <div class="router-grid">
        <div>
          <label class="router-label" for="r-type">1. 필요한 서비스 유형</label>
          <select id="r-type" class="router-select">
            <option value="full"{sel_full}>포장이사 · 반포장이사 · 보관이사 · 사무실이사</option>
            <option value="small"{sel_small}>원룸 · 투룸 소형이사 (전체 살림 이동)</option>
            <option value="simple">가구 1~2개 단순 짐 운반(화물)</option>
            <option value="clean"{sel_clean}>입주청소 · 이사청소 · 인테리어 청소</option>
          </select>
        </div>
        <div>
          <label class="router-label" for="r-days">2. 예정일까지 남은 기간</label>
          <select id="r-days" class="router-select">
            <option value="60">60일 이내 확정</option>
            <option value="90">61일 ~ 90일 이내 확정</option>
            <option value="over">90일 초과 또는 날짜 미정</option>
          </select>
        </div>
        <div>
          <label class="router-label" for="r-region">3. 지역 구분</label>
          <select id="r-region" class="router-select">
            <option value="mainland">서울 · 경기 · 지방 (제주 제외)</option>
            <option value="jeju">제주도 지역</option>
          </select>
        </div>
      </div>
      <div id="router-result" class="router-result"></div>
    </section>
    <script>
      (function() {{
        const CAMPS = {camp_json};
        const tEl = document.getElementById('r-type');
        const dEl = document.getElementById('r-days');
        const rEl = document.getElementById('r-region');
        const out = document.getElementById('router-result');

        function update() {{
          const t = tEl.value, d = dEl.value, r = rEl.value;
          if (t === 'simple') {{
            out.innerHTML = '<strong>안내:</strong> 가구 1~2개 단순 짐 운반은 제휴 견적 대상에서 제외됩니다. 일반 화물 콜센터나 당근·용달 앱을 이용하시는 편이 빠릅니다.';
            return;
          }}
          if (d === 'over') {{
            out.innerHTML = '<strong>안내:</strong> 예정일이 미정이거나 90일을 초과한 경우 정확한 견적 산출이 어렵습니다. 날짜 확정 후(60~90일 이내) 신청해 주세요.';
            return;
          }}
          if (t === 'full') {{
            if (r === 'jeju') {{
              out.innerHTML = '<strong>안내:</strong> 모두이사 비교견적은 현재 제주도 지역이 제외됩니다. 제주 지역 전문 이사업체를 직접 문의해 주세요.';
              return;
            }}
            if (d === '90') {{
              out.innerHTML = '<strong>안내:</strong> 포장이사 비교견적(모두이사)은 <strong>이사일 60일 이내</strong>부터 정상 접수됩니다. 60일 이내로 가까워졌을 때 신청하시거나, 투룸 이하 소형이라면 소형이사(90일 이내)를 확인해 보세요.';
              return;
            }}
            const c = CAMPS.modoo24;
            const cl = CAMPS.modooclean;
            out.innerHTML =
              '<strong>추천 경로: ' + c.name + '</strong><p style="margin:6px 0 0;font-size:14px;color:#475569;">' + c.short_desc + '</p>' +
              '<a class="cta-btn" href="' + c.url + '" target="_blank" rel="noopener noreferrer nofollow">' + c.cta_text + '</a>' +
              '<div style="margin-top:16px;padding-top:14px;border-top:1px solid #e2e8f0;font-size:13px;color:#475569;">이사 전 청소가 함께 필요하다면 👉 <a href="' + cl.url + '" target="_blank" rel="noopener noreferrer nofollow"><strong>' + cl.cta_text + '</strong></a></div>';
            return;
          }}
          if (t === 'small') {{
            const c = CAMPS.yongdal24;
            out.innerHTML =
              '<strong>추천 경로: ' + c.name + '</strong><p style="margin:6px 0 0;font-size:14px;color:#475569;">' + c.short_desc + '</p>' +
              '<a class="cta-btn" href="' + c.url + '" target="_blank" rel="noopener noreferrer nofollow">' + c.cta_text + '</a>';
            return;
          }}
          if (t === 'clean') {{
            if (d === '90') {{
              out.innerHTML = '<strong>안내:</strong> 입주·이사청소(모두클린)는 <strong>청소일 60일 이내</strong> 일정만 정상 접수됩니다. 청소 예정일 60일 전부터 신청해 주세요.';
              return;
            }}
            const c = CAMPS.modooclean;
            out.innerHTML =
              '<strong>추천 경로: ' + c.name + '</strong><p style="margin:6px 0 0;font-size:14px;color:#475569;">' + c.short_desc + '</p>' +
              '<a class="cta-btn" href="' + c.url + '" target="_blank" rel="noopener noreferrer nofollow">' + c.cta_text + '</a>';
          }}
        }}
        [tEl, dEl, rEl].forEach(el => el.addEventListener('change', update));
        update();
      }})();
    </script>
    """


def build_site(config: dict[str, Any], published: list[dict[str, Any]]) -> None:
    posts_dir = DOCS_DIR / "posts"
    posts_dir.mkdir(parents=True, exist_ok=True)
    site_url = get_site_url(config)
    disclosure_text = html.escape(config.get("disclosure_text", ""))

    for post in published:
        table_html = ""
        ct = post.get("comparison_table")
        if ct:
            ths = "".join([f"<th>{html.escape(str(h))}</th>" for h in ct.get("headers", [])])
            trs = ""
            for row in ct.get("rows", []):
                tds = "".join([f"<td>{html.escape(str(cell))}</td>" for cell in row])
                trs += f"<tr>{tds}</tr>"
            table_html = (
                f'<section class="card"><h2>{html.escape(str(ct.get("title", "")))}</h2>'
                f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table></div></section>'
            )

        sec_html = ""
        for sec in post.get("sections", []):
            ps = "".join([f"<p>{html.escape(str(p))}</p>" for p in sec.get("paragraphs", [])])
            bullets = sec.get("bullets", [])
            ul = "<ul>" + "".join([f"<li>{html.escape(str(b))}</li>" for b in bullets]) + "</ul>" if bullets else ""
            sec_html += f'<section class="card"><h2>{html.escape(str(sec.get("heading", "")))}</h2>{ps}{ul}</section>'

        default_type = resolve_default_router_type(post.get("target_campaigns", []))
        router_html = (
            render_router_widget(config, post["content_id"], default_type=default_type)
            if post.get("include_router", True)
            else ""
        )

        body_html = f"""
        <div class="disclosure-box">📢 <strong>경제적 이해관계 안내:</strong> {disclosure_text}</div>
        <article data-content-id="{html.escape(post['content_id'])}">
          <span class="badge">{html.escape(post['category'])}</span>
          <h1>{html.escape(post['title'])}</h1>
          <div class="meta">발행일: {html.escape(post.get('published_at', ''))} · 문서 ID: {html.escape(post['content_id'])}</div>
          <section class="card"><p>{html.escape(post['intro'])}</p></section>
          {table_html}
          {sec_html}
          <section class="card"><p>{html.escape(post.get('closing', ''))}</p></section>
          {router_html}
        </article>
        """
        full_html = render_layout(post["title"], post["meta_description"], body_html, config, root_prefix="../")
        (posts_dir / f"{post['slug']}.html").write_text(full_html, encoding="utf-8")

    items_html = ""
    for post in reversed(published):
        items_html += f"""
        <a class="post-item" href="posts/{html.escape(post['slug'])}.html">
          <span class="badge">{html.escape(post['category'])}</span>
          <h2 style="margin-bottom:8px;">{html.escape(post['title'])}</h2>
          <p style="font-size:14px;color:#475569;margin-bottom:8px;">{html.escape(post['meta_description'])}</p>
          <div style="font-size:12px;color:#64748b;">발행일 {html.escape(post.get('published_at', ''))} · ID {html.escape(post['content_id'])}</div>
        </a>
        """
    if not items_html:
        items_html = '<div class="card"><p>아직 발행된 가이드가 없습니다. 첫 승인 후 자동 게시됩니다.</p></div>'

    index_body = f"""
    <section class="card" style="background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 100%);color:#ffffff;border:none;">
      <span class="badge" style="background:rgba(255,255,255,0.16);color:#ffffff;">실전 비교·체크리스트 허브</span>
      <h1 style="color:#ffffff;">{html.escape(config.get('site_title', ''))}</h1>
      <p style="color:#cbd5e1;margin-bottom:0;">{html.escape(config.get('site_subtitle', ''))}</p>
    </section>
    <section class="post-list">{items_html}</section>
    """
    (DOCS_DIR / "index.html").write_text(
        render_layout("홈", config.get("site_subtitle", ""), index_body, config, root_prefix=""),
        encoding="utf-8",
    )

    about_body = f"""
    <section class="card">
      <h1>사이트 소개</h1>
      <p>{html.escape(config.get('site_title', ''))}는 포장이사, 소형이사, 입주청소 등 생활 서비스 선택 시 소비자가 놓치기 쉬운 계약 조건, 일정 기준, 추가 비용 예방 체크리스트를 정리하는 정보 미디어입니다.</p>
      <p>허위 후기나 과장된 할인 문구를 배제하고, 공식 안내 기준에 따라 실제 조건에 맞는 선택을 돕는 것을 원칙으로 합니다.</p>
      <p>문의: {html.escape(config.get('contact_email', ''))}</p>
    </section>
    """
    (DOCS_DIR / "about.html").write_text(render_layout("사이트 소개", "사이트 운영 원칙 및 소개", about_body, config), encoding="utf-8")

    disclosure_body = f"""
    <section class="card">
      <h1>경제적 이해관계 및 제휴 고지</h1>
      <p>{disclosure_text}</p>
      <p>본 사이트의 모든 제휴 링크 포함 문서에는 본문 최상단에 명확한 경제적 이해관계 문구를 표기하며, 독자에게 추가 비용이 발생하지 않습니다.</p>
    </section>
    """
    (DOCS_DIR / "disclosure.html").write_text(render_layout("제휴 고지", "경제적 이해관계 고지", disclosure_body, config), encoding="utf-8")

    privacy_body = f"""
    <section class="card">
      <h1>개인정보처리방침</h1>
      <p>본 웹사이트는 정적 정보 제공 사이트로, 자체 서버에 방문자의 이름·전화번호·이메일 등 개인정보를 직접 수집하거나 저장하지 않습니다.</p>
      <p>외부 제휴 링크를 클릭해 이동한 광고주 또는 제휴 플랫폼 페이지에서 입력하는 상담 정보는 해당 서비스의 개인정보처리방침에 따라 관리됩니다.</p>
      <p>문의: {html.escape(config.get('contact_email', ''))}</p>
    </section>
    """
    (DOCS_DIR / "privacy.html").write_text(render_layout("개인정보처리방침", "개인정보처리방침 안내", privacy_body, config), encoding="utf-8")

    robots_lines = ["User-agent: *", "Allow: /"]
    if site_url:
        robots_lines.append(f"Sitemap: {site_url}/sitemap.xml")
    (DOCS_DIR / "robots.txt").write_text("\n".join(robots_lines) + "\n", encoding="utf-8")

    if site_url:
        urls = [f"{site_url}/", f"{site_url}/about.html", f"{site_url}/disclosure.html", f"{site_url}/privacy.html"]
        urls.extend([f"{site_url}/posts/{p['slug']}.html" for p in published])
        url_tags = "\n".join([f"  <url><loc>{html.escape(u)}</loc></url>" for u in urls])
        sitemap = f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{url_tags}\n</urlset>\n'
        (DOCS_DIR / "sitemap.xml").write_text(sitemap, encoding="utf-8")


def cmd_publish() -> None:
    log("[START] publish 모드 실행 시작")
    DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    config = load_json(SITE_CONFIG_PATH, {})
    state = load_json(STATE_PATH, {"last_update_id": 0})
    published = load_json(PUBLISHED_PATH, [])

    if not PENDING_DRAFT_PATH.exists():
        log("[INFO] 승인 대기 중인 초안이 없습니다.")
        write_github_output("published", "false")
        return

    my_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    updates = fetch_updates(state.get("last_update_id", 0) + 1)

    decision = None
    max_uid = state.get("last_update_id", 0)
    for upd in updates:
        uid = upd.get("update_id", 0)
        if uid > max_uid:
            max_uid = uid
        msg = upd.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        text = (msg.get("text") or "").strip()
        if chat_id != my_chat_id:
            continue
        if text in ("승인", "/approve", "발행"):
            decision = "APPROVE"
        elif text in ("반려", "/reject", "취소"):
            decision = "REJECT"

    if max_uid > state.get("last_update_id", 0):
        state["last_update_id"] = max_uid
        save_json(STATE_PATH, state)

    if decision == "REJECT":
        pending = load_json(PENDING_DRAFT_PATH, {})
        PENDING_DRAFT_PATH.unlink(missing_ok=True)
        send_telegram(f"🗑️ <b>[초안 반려 완료]</b>\n• 제목: {html.escape(pending.get('title', ''))}\n발행하지 않고 대기열에서 보류했습니다.")
        write_github_output("published", "false")
        return

    if decision != "APPROVE":
        log("[INFO] 아직 텔레그램 '승인' 답장이 도착하지 않았습니다.")
        write_github_output("published", "false")
        return

    draft = load_json(PENDING_DRAFT_PATH, {})
    passed, errors = run_compliance_check(draft, config)
    if not passed:
        send_telegram("🚫 발행 직전 재검수 실패: " + "; ".join(errors))
        write_github_output("published", "false")
        sys.exit(1)

    draft["published_at"] = now_kst().strftime("%Y-%m-%d")
    published = [p for p in published if p["slug"] != draft["slug"]]
    published.append(draft)
    save_json(PUBLISHED_PATH, published)
    PENDING_DRAFT_PATH.unlink(missing_ok=True)

    build_site(config, published)
    site_url = get_site_url(config)
    article_url = f"{site_url}/posts/{draft['slug']}.html" if site_url else "(GitHub Pages 주소 확인)"

    send_telegram(
        "🚀 <b>[웹 매거진 자동 디자인·발행 완료!]</b>\n\n"
        f"• <b>문서 ID:</b> {html.escape(draft['content_id'])}\n"
        f"• <b>제목:</b> {html.escape(draft['title'])}\n"
        f"• <b>라이브 주소:</b> {html.escape(article_url)}\n"
        f"• <b>누적 발행 글:</b> {len(published)}편\n\n"
        "⏱️ GitHub Pages 배포 완료까지 약 30초 소요됩니다."
    )
    write_github_output("published", "true")
    log("[DONE] 승인 확인 및 웹사이트 빌드 완료.")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("draft", "publish"):
        print("사용법: python src/magazine_engine.py [draft|publish]", file=sys.stderr)
        sys.exit(1)
    if sys.argv[1] == "draft":
        cmd_draft()
    else:
        cmd_publish()


if __name__ == "__main__":
    main()
