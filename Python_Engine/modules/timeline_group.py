"""
timeline_group.py - 평평한 타임라인을 사람이 쓰는 2단 구조로 묶습니다.

정답 데이터(113건)에서 관찰한 구조는 두 층입니다.

  【 친구들에게 디코/전화 】          ← 섹션: 방송이 한 활동에 몰두한 긴 구간
  1:49:52 해블린, 연리 / ㅠㅠㅠㅠ
  - 1:55:30 망내, 테리 너무 날먹해!   ← 서브: 그 손님과 노는 동안의 잔사건
  2:01:40 유세라

서브 항목 규칙 (실측)
  · 부모 10개가 전부 '손님 등장' 항목이었습니다. 예외 없음.
  · 부모당 자식 최대 4개, 시간차 최대 11분(중앙값 6분).
  · 니니아(2:27:55) 뒤 13분 지점 항목은 사람이 서브로 안 묶었습니다.
    → 12분을 경계로 두면 실제 판단과 거의 일치합니다.

섹션은 '이 구간에 방송이 뭘 하고 있었나'라는 의미 판단이라 LLM 한 번을 더 씁니다.
실패하면 섹션 없이 평평하게 나갑니다. (틀린 섹션 제목보다 없는 편이 낫습니다)
"""
from __future__ import annotations

import json
import re

import config
from modules.title_style import polish
from modules.utils import hms_to_sec, sec_to_hms

# 실측 기반 상수
SUB_MAX_GAP_SEC = 12 * 60      # 부모-자식 최대 시간차
SUB_MAX_CHILDREN = 4           # 부모당 자식 최대 개수
# 정답 4편의 섹션 22개를 실측한 값입니다.
#   방송당 3~4개 · 길이 중앙값 153분(최소 60분) · 섹션당 항목 중앙값 19개(최소 7개)
# 경계값은 관측 최소보다 여유를 두고 잡았습니다.
SECTION_MIN_ITEMS = 4          # 이보다 적은 묶음은 섹션으로 안 침
SECTION_ATTEMPTS = 3           # 추론 모델이 JSON 없이 끝나는 날이 있어서 몇 번 더 물어봅니다

# 2026-09-01 정답 6편(섹션 23개) 재측정. 4편만 볼 때는 최소 60분이었는데
# 표본을 늘리니 25분·36분·10분짜리 진짜 섹션이 나왔습니다. 40분으로 자르면
# 사람이 실제로 나눈 구간을 지웁니다. 20분 미만은 6편 통틀어 한 개뿐입니다.
#     섹션 길이  최소 10분 · 중앙값 136분 · 최대 464분
#     40분 미만  3개 / 23      20분 미만  1개 / 23
SECTION_MIN_SPAN_SEC = 20 * 60

# 섹션 LLM 에게 넘길 근거의 양. 구간당 이만큼, 전체로 이만큼까지만 씁니다.
SECTION_QUOTE_CHARS = 140
SECTION_EVIDENCE_SPOTS = 40


# ==================================================================== 서브 항목
def attach_subitems(timeline: list[dict]) -> list[dict]:
    """
    손님 등장(join) 항목 뒤에 붙는 잔사건들을 그 항목의 자식으로 표시합니다.

    항목을 지우거나 순서를 바꾸지 않습니다. level / parent_sec 만 붙입니다.
      level 0 = 본 항목, level 1 = 서브 항목
    """
    ordered = sorted(timeline, key=lambda x: x.get("time_sec", 0))
    parent: dict | None = None
    children = 0

    for item in ordered:
        item["level"] = 0
        item.pop("parent_sec", None)

        if item.get("type") == "join":
            parent, children = item, 0        # 손님이 오면 새 묶음이 열립니다
            continue

        if parent is None or children >= SUB_MAX_CHILDREN:
            continue

        gap = item.get("time_sec", 0) - parent.get("time_sec", 0)
        if 0 < gap <= SUB_MAX_GAP_SEC:
            item["level"] = 1
            item["parent_sec"] = parent.get("time_sec", 0)
            children += 1
        else:
            parent = None                     # 너무 멀어지면 묶음을 닫습니다

    return ordered


# ==================================================================== 섹션
SECTION_PROMPT = """너는 방송 타임라인을 정리하는 시청자야.
아래는 방송 하나를 훑은 기록이야. 크게 몇 덩어리로 나뉘는지 보고 구간 제목을 붙여.

각 줄은 이렇게 생겼어.
  1:49:52  해블린, 연리 / ㅠㅠㅠㅠ
      말: 야 디코 들어와봐 어 연리 왔네 자 그럼 이제 시작할까
'말:' 은 그 시각에 방송인이 실제로 한 말이야. **구간 제목은 이걸 근거로 지어.**
소제목만 보고 게임 이름을 지어내지 마.

[무슨 구간인지 판단하는 법]
· 게임을 하고 있으면 → 그 게임 이름 (예: 래프트 · 데드 바이 데이라이트)
· 게임 없이 채팅이랑만 떠들면 → 저챗
· 방송 끝물에 늘어지게 떠들면 → 후열 저챗
· 친구들이랑 디스코드/전화면 → 친구들에게 디코/전화
· 같이 영상 보는 중이면 → 같이 보기 (뭘 보는지 알면 그걸 써)
· 그 외에는 뭘 하고 있었는지 그대로 써 (예: 다양한 동작 프리셋 알아보기 · 낚시 방법)

[이 채널의 실제 구조 — 정답 5편에서 관찰]
거의 항상 이 순서야.
    【 저챗 】 → 【 그날 한 게임/활동 】 → 【 후열 저챗 】
게임을 두 번 하거나 중간에 다른 걸 끼우면 그만큼 늘어나. 저챗이 여러 번 나와도 돼.
실제 예:
    저챗 / 호그와트 기숙사 배정하기 / SCP – Containment Breach / 후열 저챗
    저챗 / 콜 오브 듀티: 모던 워페어 4 / 바디캠 / 콜 오브 듀티: 모던 워페어 4 / 저챗
    다양한 동작 프리셋 알아보기 / 친구들에게 디코/전화 / 래프트

[규칙]
· 방송 하나에 보통 3~4개야. 활동이 많은 날은 7개까지 가. (정답 6편: 3·4·4·4·5·7)
  2개보다 적으면 잘못 나눈 거야.
· 한 구간은 최소 20분은 돼. 짧게 토막내지 마.
· 같은 활동으로 돌아왔으면 제목을 또 써도 돼. (저챗 → 게임 → 저챗)
· 제목은 짧게. 【 】 안에 들어갈 말이야. 게임이면 게임 이름을 그대로 써.
· 방송 제목에 활동이 나열돼 있으면 그게 제일 확실한 근거야.
· 필요하면 note 에 짧은 덧말. (예: "※후방주의", "w. 유봄냥, 해블린")
· 첫 구간은 방송 맨 처음부터 시작해. 앞을 비워두지 마.
· start 는 반드시 아래 목록에 실제로 있는 시각이어야 해.
· '하이라이트 모음', '재밌는 구간' 같은 뭉뚱그린 제목은 쓰지 마.
  뭘 하고 있었는지가 안 보이면 차라리 묶지 마.

[중요]
항목을 하나하나 훑으면서 생각을 길게 쓰지 마. 시각과 소재가 확 바뀌는 지점만
찾아서 바로 JSON 을 내. 목록이 길어도 경계는 몇 개뿐이야.

[출력 형식]
JSON 하나만. 코드펜스도 설명도 붙이지 마.
{"sections":[{"start":"0:00:00","title":"저챗","note":"w. 테리눈나"},
{"start":"1:49:52","title":"친구들에게 디코/전화","note":""},
{"start":"4:39:10","title":"래프트","note":"w. 유봄냥, 해블린, 연리"}]}"""


def _speech_map(stt_results: dict | None) -> dict[int, str]:
    """
    {피크초: 그 구간에서 방송인이 한 말} 로 줄입니다.

    ⚠️ 이게 이 파일에서 제일 중요한 부분입니다.
       예전에는 섹션 LLM 에게 소제목 목록만 줬습니다. 소제목은 'ㅋㅋㅋ 대참사'
       같은 10자짜리라 무슨 게임인지가 애초에 안 적혀 있습니다. 근거 없이
       구간 제목을 지으라고 시킨 셈이라 못 만들거나 지어냈습니다.
       방송인이 한 말은 이미 STT 로 뽑아놓고 제목만 만들고 버리던 것입니다.
    """
    speech: dict[int, str] = {}
    for peak_sec, entry in (stt_results or {}).items():
        if not isinstance(entry, dict):
            continue
        said = " ".join(
            (line.get("text") or "").strip()
            for line in (entry.get("dialogue") or [])
            if isinstance(line, dict)
        )
        said = re.sub(r"\s+", " ", said).strip()
        if said:
            try:
                speech[int(peak_sec)] = said[:SECTION_QUOTE_CHARS]
            except (TypeError, ValueError):
                continue
    return speech


def _build_listing(items: list[dict], speech: dict[int, str]) -> str:
    """항목 목록에 '방송인이 한 말'을 끼워 넣습니다. 길이가 터지지 않게 솎습니다."""
    # 근거를 붙일 자리를 고르게 흩뿌립니다. 앞부분에만 몰리면 뒷구간을 못 봅니다.
    step = max(1, len(items) // SECTION_EVIDENCE_SPOTS) if items else 1
    lines: list[str] = []
    for idx, item in enumerate(items):
        sec = item.get("time_sec", 0)
        lines.append(f"{item.get('time') or sec_to_hms(sec)} {item.get('title','')}")
        if idx % step:
            continue
        said = speech.get(sec)
        if said is None and speech:
            near = min(speech, key=lambda s: abs(s - sec))
            if abs(near - sec) <= config.CHUNK_DURATION_SEC:
                said = speech[near]
        if said:
            lines.append(f"    말: {said}")
    return "\n".join(lines)


def build_sections(timeline: list[dict], api_key, provider: str = "nvidia",
                   model: str | None = None, stt_results: dict | None = None,
                   vod_title: str = "") -> list[dict]:
    """
    완성된 타임라인을 한 번 훑어 섹션 경계를 뽑습니다. LLM 호출 1회.
    실패하면 빈 목록을 돌려주고, 호출부는 섹션 없이 진행합니다.

    stt_results 를 주면 방송인이 실제로 한 말을 근거로 넘깁니다. 없으면
    소제목만 보고 판단하게 되는데, 그건 게임 이름을 알 길이 없는 상태입니다.
    """
    from modules import llm_prompt          # 순환 import 방지

    items = [i for i in timeline if i.get("level", 0) == 0]
    if len(items) < SECTION_MIN_ITEMS * 2:
        return []

    listing = _build_listing(items, _speech_map(stt_results))
    if vod_title:
        # 방송 제목에 활동이 적혀 있는 경우가 많습니다("낚시 방법 알려드림").
        listing = f"방송 제목: {_strip_markup(vod_title)[:80]}\n\n{listing}"

    provider_cfg = config.provider_config(provider)
    pool = (api_key if isinstance(api_key, llm_prompt.KeyPool)
            else llm_prompt.KeyPool(llm_prompt._as_key_list(api_key)))

    payload = {
        "model": model or provider_cfg["model"],
        "messages": [
            {"role": "system", "content": SECTION_PROMPT},
            {"role": "user", "content": listing},
        ],
        "temperature": 0.3,
        "max_tokens": config.LLM_SECTION_MAX_TOKENS,
        "stream": False,
    }

    # 추론 모델은 같은 입력에도 어떤 날은 사고 과정만 쓰다가 끝납니다.
    # 영상 하나에 한 번뿐인 호출이라 몇 번 더 물어보는 편이 쌉니다.
    # (2026-09-01 실측: 같은 목록으로 1회차 0개 / 2회차 7개)
    for attempt in range(SECTION_ATTEMPTS):
        try:
            data = llm_prompt._post_with_retry(provider_cfg["url"], pool, payload)
            text, finish = llm_prompt._read_choice(data)
            sections = _sanitize_sections(_extract(text), items)
            if sections:
                return sections
            print(f"[section] {attempt + 1}회차 빈 결과 (finish={finish})")
        except Exception as exc:
            print(f"[section] {attempt + 1}회차 실패: {exc}")
    print("[section] 섹션 없이 진행합니다.")
    return []


# 섹션 제목은 LLM이 자유롭게 쓴 글자가 그대로 사용자 클립보드로 갑니다.
# 여기에 '】' 나 개행이 들어가면 렌더 결과가 이렇게 됩니다.
#   LLM 출력: "래프트 】\n【 후원 링크 http://악성"
#   렌더 결과: 【 래프트 】 【 후원 링크 http://악성 】
# 가짜 섹션과 링크가 유튜브 설명란까지 그대로 붙습니다. 실측으로 확인했습니다.
_MARKUP = re.compile(r"[【】\[\]\r\n\t]+")
_URLISH = re.compile(r"(?:https?://|www\.)\S*", re.IGNORECASE)


def _strip_markup(text) -> str:
    """섹션 표기를 위조할 수 있는 문자와 링크를 제거합니다."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = _URLISH.sub("", text)
    text = _MARKUP.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract(text: str) -> list:
    from modules.utils import extract_json_object
    parsed = extract_json_object(text or "")
    if isinstance(parsed, dict):
        return parsed.get("sections") or []
    return parsed if isinstance(parsed, list) else []


def _sanitize_sections(raw: list, items: list[dict]) -> list[dict]:
    """LLM이 준 섹션을 검증합니다. 실제 존재하는 시각으로 스냅하고 겹침을 제거합니다."""
    if not isinstance(raw, list):
        return []

    valid_secs = [i["time_sec"] for i in items]
    if not valid_secs:
        return []

    out: list[dict] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        title = polish(_strip_markup(entry.get("title")))
        if not title or len(title) > 30:
            continue

        start = hms_to_sec(entry.get("start"))
        # 목록에 없는 시각이면 가장 가까운 실제 항목으로 붙입니다 (환각 방어)
        start = min(valid_secs, key=lambda s: abs(s - start))

        note = _strip_markup(entry.get("note"))[:40]
        out.append({"start_sec": start, "start": sec_to_hms(start),
                    "title": title, "note": note})

    out.sort(key=lambda s: s["start_sec"])

    # 겹치거나 너무 짧은 섹션 제거
    cleaned: list[dict] = []
    for idx, section in enumerate(out):
        if cleaned and section["start_sec"] - cleaned[-1]["start_sec"] < SECTION_MIN_SPAN_SEC:
            continue
        # ⚠️ 예전에는 '시작 시각 이후의 모든 항목'을 셌습니다. 그러면 앞쪽 섹션은
        #    거의 전 구간을 세니 무조건 통과하고, 마지막 섹션만 탈락했습니다.
        #    세야 하는 건 '이 섹션이 실제로 덮는 범위'입니다.
        nxt = next((s["start_sec"] for s in out[idx + 1:]
                    if s["start_sec"] - section["start_sec"] >= SECTION_MIN_SPAN_SEC), None)
        covered = sum(1 for i in items
                      if i["time_sec"] >= section["start_sec"]
                      and (nxt is None or i["time_sec"] < nxt))
        if covered < SECTION_MIN_ITEMS:
            continue
        cleaned.append(section)

    # 첫 섹션이 방송 중간에서 시작하면 그 앞 항목들은 머리말 없이 떠 있습니다.
    # 정답 4편은 전부 첫 섹션이 첫 항목에서 시작했으므로 프롬프트로 요구합니다.
    # 여기서 강제로 당기지는 않습니다. 앞 구간이 정말 다른 활동이었다면
    # 없는 머리말보다 틀린 머리말이 더 나쁩니다.
    return cleaned


# ==================================================================== 렌더링
def render_timeline(timeline: list[dict], sections: list[dict] | None = None,
                    with_icons: bool = False) -> str:
    """
    유튜브 댓글에 그대로 붙여넣을 수 있는 형태로 만듭니다.
    정답 데이터의 표기 관습(【 】 섹션, '- ' 서브)을 그대로 따릅니다.
    """
    from modules.utils import TYPE_META

    sections = sorted([s for s in (sections or []) if isinstance(s, dict)],
                      key=lambda s: s.get("start_sec") or 0)
    ordered = sorted([i for i in (timeline or []) if isinstance(i, dict)],
                     key=lambda x: x.get("time_sec") or 0)
    lines: list[str] = []
    next_section = 0

    for item in ordered:
        sec = item.get("time_sec") or 0
        while (next_section < len(sections)
               and (sections[next_section].get("start_sec") or 0) <= sec):
            lines.extend(_section_lines(sections[next_section]))
            next_section += 1

        stamp = item.get("time") or sec_to_hms(sec)
        title = item.get("title") or ""
        if with_icons:
            title = f"{TYPE_META.get(item.get('type', ''), {}).get('icon', '')} {title}".strip()
        prefix = "- " if item.get("level") == 1 else ""
        lines.append(f"{prefix}{stamp} {title}")

    # 마지막 항목보다 뒤에서 시작하는 섹션이 조용히 사라지지 않게 끝에 붙입니다.
    for section in sections[next_section:]:
        lines.extend(_section_lines(section))

    return "\n".join(lines).strip()


def _section_lines(section: dict) -> list[str]:
    """섹션 헤더 두 줄(빈 줄 + 【 제목 】)을 만듭니다. 제목이 비면 아무것도 안 냅니다."""
    title = str(section.get("title") or "").strip()
    if not title:
        return []
    header = f"【 {title} 】"
    note = str(section.get("note") or "").strip()
    if note:
        header += f" {note}"
    return ["", header]
