"""
trigger_learner.py - 스스로 사전을 넓혀가는 트리거 학습기 (AI 아님, 통계)

두 종류의 트리거를 다룹니다.

1) 이름 학습 (채팅 기반)
   시청자는 정식 이름 대신 별명·줄임말을 씁니다. 사전에 없는 이름은 영원히 못 잡죠.
   그래서 채팅 자체에서 "사람 이름처럼 불리는 토큰"을 통계로 찾아냅니다.
   판별 기준은 '많이 나오는가'가 아니라 **'특정 순간에 몰려서 나오는가(burstiness)'** 입니다.
   방송 내내 고르게 나오는 말은 유행어고, 한 구간에 확 몰리면 그 순간 등장한 사람입니다.
   찾아낸 이름은 learned_streamers.json 에 쌓여 다음 분석부터 바로 트리거로 쓰입니다.

2) 말버릇 트리거 (STT 기반)
   스트리머가 장면을 전환할 때 습관적으로 하는 말이 있습니다.
     "디코 들어가볼게" / "자 오늘 해볼 게임은" / "이제 시작할게"
   채팅이 안 튀어도 이런 말이 나오면 그 지점이 챕터 시작점입니다.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import config

LEARNED_PATH = Path(config.BASE_DIR) / "learned_streamers.json"

# ==================================================================== 1) 이름 학습
_HANGUL_TOKEN = re.compile(r"[가-힣]{2,5}")

# 사람 이름 뒤에 자주 붙는 조사/호칭. 떼어내야 같은 이름으로 묶입니다.
_SUFFIXES = ("님아", "님이", "님은", "님", "야", "아", "이가", "이는", "이랑", "이도",
             "가", "는", "은", "도", "랑", "이", "형", "누나", "언니", "쨩")

# 채팅에 흔한 일반어 — 이름으로 오인하면 안 됩니다.
_STOPWORDS = {
    "안녕", "하이", "감사", "고생", "수고", "축하", "화이팅", "파이팅", "굿밤", "잘자",
    "진짜", "레전드", "미쳤", "대박", "실화", "지금", "아까", "오늘", "내일", "어제",
    "방송", "채팅", "시청", "구독", "후원", "도네", "형들", "누나", "언니", "여러분",
    "이거", "저거", "그거", "이건", "저건", "그건", "머임", "뭐임", "뭐야", "왜요",
    "누구", "언제", "어디", "어떻", "그냥", "아니", "맞아", "그래", "근데", "그리고",
    "우리", "너무", "완전", "약간", "살짝", "진심", "인정", "ㅇㅈ", "ㄹㅈㄷ", "ㅋㅋㅋ",
    "게임", "노래", "이야", "여기", "저기", "거기", "다시", "한번", "처음", "마지막",
    "사람", "생각", "이제", "아직", "벌써", "빨리", "천천", "조금", "많이", "정말",
    "웃겨", "웃김", "귀여", "잘한", "못한", "화면", "소리", "목소", "얼굴", "표정",
    # 등장 반응에 붙어 나오는 서술어 (이름으로 오인하기 쉬움)
    "왔다", "왔네", "왔어", "온다", "왔음", "오셨", "들어", "나감", "나갔", "간다",
    "했다", "하네", "한다", "했음", "된다", "됐다", "같다", "보다", "본다", "있다",
    "없다", "이다", "인듯", "하는", "하고", "해서", "그때", "지금", "다들", "모두",
}


def _strip_suffix(token: str) -> str:
    """'뚜띠야' -> '뚜띠' 처럼 조사/호칭을 떼어냅니다."""
    for suffix in _SUFFIXES:
        if len(token) - len(suffix) >= 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def discover_names(chat_log: list[dict],
                   exclude: set[str] | None = None,
                   min_total: int = 12,
                   min_minutes: int = 2,
                   min_burst: float = 4.0,
                   top_n: int = 12) -> list[dict]:
    """
    채팅에서 '사람 이름처럼 불린' 토큰을 찾아냅니다.

    min_burst: (분당 최대 등장수) / (평균 등장수). 값이 클수록 한 순간에 몰렸다는 뜻.
    """
    if not chat_log:
        return []

    exclude = {e for e in (exclude or set()) if e}
    known = {kw for words in config.load_streamer_aliases().values() for kw in words}

    per_minute: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    totals: dict[str, int] = defaultdict(int)

    for chat in chat_log:
        minute = chat["minute"]
        seen_here: set[str] = set()
        for raw in _HANGUL_TOKEN.findall(chat["content"]):
            token = _strip_suffix(raw)
            if len(token) < 2 or len(token) > 4:
                continue
            if token in _STOPWORDS or token in known:
                continue
            if any(token in name or name in token for name in exclude):
                continue          # 방송 주인장 본인 이름은 제외
            if token in seen_here:
                continue          # 한 메시지 안 중복은 1회만
            seen_here.add(token)
            per_minute[token][minute] += 1
            totals[token] += 1

    span = max(c["minute"] for c in chat_log) + 1
    results: list[dict] = []

    for token, total in totals.items():
        if total < min_total:
            continue
        buckets = per_minute[token]
        # 여러 분에 걸쳐 불리면 확실하지만, 등장 순간에는 딱 한 분에 몰립니다.
        # 그 경우엔 '충분히 많이' 불렸을 때만 인정합니다.
        if len(buckets) < min_minutes and total < min_total * 2:
            continue

        peak_minute, peak_count = max(buckets.items(), key=lambda kv: kv[1])
        mean = total / span
        burst = peak_count / mean if mean > 0 else 0.0
        if burst < min_burst:
            continue              # 방송 내내 고르게 나오는 유행어 -> 이름 아님

        # 등장 시점이 몇 군데에 몰려 있을수록 사람 이름일 가능성이 큽니다.
        concentration = peak_count / total
        results.append({
            "name": token,
            "total": total,
            "peak_minute": peak_minute,
            "peak_count": peak_count,
            "burst": round(burst, 2),
            "score": round(burst * (0.5 + concentration), 2),
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_n]


def load_learned() -> dict[str, int]:
    """지금까지 학습해 둔 이름과 누적 등장 횟수."""
    if not LEARNED_PATH.exists():
        return {}
    try:
        data = json.loads(LEARNED_PATH.read_text(encoding="utf-8"))
        return {str(k): int(v) for k, v in data.get("names", {}).items()}
    except (ValueError, TypeError, OSError):
        return {}


def save_learned(discovered: list[dict], promote_at: int = 2) -> list[str]:
    """
    발견한 이름을 누적 저장하고, 여러 방송에서 반복 등장한 것만 '승격'시킵니다.
    한 방송에서 우연히 튄 단어가 영구 사전에 박히는 걸 막기 위한 장치입니다.

    반환: 이번에 트리거로 승격된(=충분히 반복된) 이름 목록
    """
    counts = load_learned()
    for item in discovered:
        counts[item["name"]] = counts.get(item["name"], 0) + 1

    promoted = sorted([name for name, hits in counts.items() if hits >= promote_at])
    try:
        LEARNED_PATH.write_text(
            json.dumps({"names": counts, "promoted": promoted},
                       ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    except OSError as exc:
        print(f"[learner] 학습 결과 저장 실패(무시): {exc}")
    return promoted


def active_aliases(extra_names: list[str] | None = None) -> dict[str, list[str]]:
    """설정 사전 + 학습으로 승격된 이름을 합쳐서 돌려줍니다."""
    table = dict(config.load_streamer_aliases())
    for name in (extra_names or []) + list(load_learned_promoted()):
        if name and name not in table:
            table[name] = [name]
    return table


def load_learned_promoted() -> list[str]:
    if not LEARNED_PATH.exists():
        return []
    try:
        return list(json.loads(LEARNED_PATH.read_text(encoding="utf-8")).get("promoted", []))
    except (ValueError, OSError):
        return []


# ==================================================================== 2) 말버릇 트리거
# 스트리머가 장면을 바꿀 때 습관적으로 내뱉는 말들.
# 채팅이 안 튀어도 여기서 챕터가 시작되는 경우가 많습니다.
VERBAL_TRIGGERS: list[tuple[str, str, str]] = [
    # (정규식, 타입, 설명)
    (r"디코|디스코드|보이스\s*채널|통화\s*연결|초대\s*했", "join", "디스코드 합류"),
    (r"(들어|드러)\s*(가볼|가자|갈게|간다|올게)", "join", "합류/입장"),
    (r"누구\s*(왔|들어|있)|왔[네어]\?|어서\s*와", "join", "손님 등장"),

    (r"오늘\s*(할|해볼|하는)\s*(게임|건|거)", "topic_change", "오늘의 게임 소개"),
    (r"자\s*그럼|자\s*이제|그럼\s*이제|이제\s*(시작|해볼|가볼|넘어)", "topic_change", "전환 신호"),
    (r"(시작|켜|틀|깔)(할게|해볼게|볼게|어보자|자)", "topic_change", "시작 선언"),
    (r"(끄|접|그만|종료)(고|자|을게|겠|할게)", "topic_change", "종료/전환"),
    (r"다음\s*(껀|건|거|판|게임)|바꿔\s*볼", "topic_change", "다음 콘텐츠"),

    (r"후원|도네|감사합니다\s*(님|형)|읽어\s*드릴", "donation", "후원 반응"),
    (r"공지|이벤트|추첨|경품", "donation", "이벤트 안내"),

    (r"레전드|미쳤다|이게\s*되네|말도\s*안|소름", "highlight", "텐션 폭발"),
]

_COMPILED = [(re.compile(pattern), kind, label) for pattern, kind, label in VERBAL_TRIGGERS]


def find_verbal_triggers(dialogue: list[dict], limit: int = 6) -> list[dict]:
    """
    STT 대사에서 말버릇 트리거를 찾습니다.
    반환 항목은 LLM 프롬프트에 힌트로 들어가고, 챕터 시작 시각 보정에도 쓰입니다.
    """
    hits: list[dict] = []
    for line in dialogue:
        text = line.get("text", "")
        if not text:
            continue
        for pattern, kind, label in _COMPILED:
            if pattern.search(text):
                hits.append({
                    "time_sec": line.get("time_sec", 0),
                    "time": line.get("time", ""),
                    "type": kind,
                    "label": label,
                    "quote": text[:60],
                })
                break          # 한 대사당 한 번만
    return hits[:limit]


def summarize_speakers(dialogue: list[dict]) -> dict:
    """
    화자 수는 합방 감지에 가장 확실한 신호입니다.
    (채팅이 아무 말 안 해도, 목소리가 둘이면 누가 온 겁니다)
    """
    speakers = [d.get("speaker") for d in dialogue if d.get("speaker")]
    unique = sorted({s for s in speakers if s and not s.startswith("SPEAKER_?")})
    first_seen: dict[str, float] = {}
    for line in dialogue:
        speaker = line.get("speaker")
        if speaker and speaker not in first_seen:
            first_seen[speaker] = line.get("time_sec", 0)
    return {
        "count": len(unique),
        "speakers": unique,
        "first_seen": first_seen,
    }

# ==================================================================== 3) 채팅발 제목 후보
#
# 시청자가 만든 표현이 제일 정확할 때가 많습니다.
# 특히 채팅이 한 문장으로 수렴할 때(여러 사람이 같은 말을 도배할 때)
# 그게 사실상 그 장면의 공식 명칭입니다. "복붙 밈"을 찾아냅니다.

# 제목이 될 수 없는 순수 리액션들
_GENERIC_RE = re.compile(
    r"^(?:[ㅋㅎㅠㅜㄷㅗㅇㅁㄱㄴㄹ~!?.,\s]|"
    r"ㅇㅈ|ㄹㅈㄷ|ㄱㄱ|ㅅㄱ|ㅂㅂ|ㅎㅇ|ㄷㄷ|"
    r"오|어|와|헐|굿|짱|응|음|네|아|음슴|ㅁㅊ|미친|대박|레전드|인정|맞말|"
    r"ㅋ+|ㅎ+|ㅠ+|ㅜ+|\?+|!+)*$"
)
# 채팅에 흔한 꼬리 반복(ㅋㅋㅋㅋㅋ, !!!!, ~~~)을 줄여 같은 말로 묶기 위한 정리
_TAIL_REPEAT = re.compile(r"([ㅋㅎㅠㅜ!?~.])\1{1,}")
_EMOJI_TAG = re.compile(r"\{:[^}]+:\}")          # 치지직 구독 이모티콘 표기


# 문장 끝의 감정 장식(ㅋㅋㅋ, !!!, ~~, ...)은 통째로 떼어냅니다.
# 이게 남아 있으면 "왔네ㅋ" 와 "왔네!" 가 서로 다른 말로 갈라져 묶이지 않습니다.
_TAIL_DECOR = re.compile(r"[ㅋㅎㅠㅜㄷ!?~.\s]+$")


def _normalize_message(text: str) -> str:
    text = _EMOJI_TAG.sub(" ", text or "")
    text = _TAIL_REPEAT.sub(r"\1", text)
    text = _TAIL_DECOR.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_title_candidates(chat_window: list[dict],
                             min_authors: int = 3,
                             top_n: int = 4) -> list[dict]:
    """
    구간 채팅에서 '제목으로 쓸 만한 시청자 표현'을 골라냅니다.

    핵심 신호는 **서로 다른 사람이 같은 말을 반복했는가** 입니다.
    한 명이 도배한 건 의미 없지만, 열 명이 같은 말을 쳤다면
    그건 시청자들이 그 장면에 붙인 이름입니다.

    반환: [{"text", "authors", "count", "score", "kind"}]
    """
    if not chat_window:
        return []

    groups: dict[str, dict] = {}
    for chat in chat_window:
        raw = (chat.get("content") or "").strip()
        norm = _normalize_message(raw)
        if not (4 <= len(norm) <= 40):
            continue
        if _GENERIC_RE.match(norm):
            continue                       # 순수 리액션은 제목이 될 수 없음
        key = norm.lower()
        bucket = groups.setdefault(key, {"text": norm, "authors": set(), "count": 0})
        bucket["authors"].add(chat.get("author", "?"))
        bucket["count"] += 1

    candidates: list[dict] = []
    for bucket in groups.values():
        authors = len(bucket["authors"])
        if authors < min_authors:
            continue
        length = len(bucket["text"])
        # 8~24자가 챕터 제목으로 가장 읽기 좋습니다.
        length_bonus = 1.0 if 8 <= length <= 24 else 0.6
        candidates.append({
            "text": bucket["text"],
            "authors": authors,
            "count": bucket["count"],
            "score": round(authors * length_bonus, 2),
            "kind": "복붙밈",            # 여러 사람이 같은 말을 침
        })

    candidates.sort(key=lambda c: c["score"], reverse=True)

    # 도배 밈이 없으면, 그 구간에서 가장 '내용 있는' 한 줄을 낮은 점수로 제안합니다.
    if not candidates:
        best = None
        for chat in chat_window:
            norm = _normalize_message(chat.get("content") or "")
            if not (8 <= len(norm) <= 32) or _GENERIC_RE.match(norm):
                continue
            # 조사·서술어가 있는 '문장다운' 것을 선호
            score = len(norm) * (1.3 if re.search(r"(했|한다|하네|인데|같|왜|어떻)", norm) else 1.0)
            if best is None or score > best[0]:
                best = (score, norm)
        if best:
            candidates.append({
                "text": best[1], "authors": 1, "count": 1,
                "score": 1.0, "kind": "단발",
            })

    return candidates[:top_n]
