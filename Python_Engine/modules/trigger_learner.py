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
    # 뒤에 '야/아'가 붙어 호격처럼 보이는 용언 어간 ("있어야" -> "있어")
    "있어", "없어", "해야", "가야", "와야", "봐야", "돼야", "되야", "하자", "가자",
    "보자", "먹자", "자자", "말자", "알아", "몰라", "싫어", "좋아", "미안", "고마",
    "그러", "이러", "저러", "아프", "빠르", "느리", "쉬워", "어려", "잘해", "못해",
}


# 사람만 이렇게 불립니다. "연리야", "봄냥아", "라라님" — 발전기·카레는 이렇게 안 부릅니다.
_VOCATIVE = ("님아", "님", "야", "아", "쨩", "형", "누나", "언니")


def _is_vocative(raw: str, stem: str) -> bool:
    """'연리야' 처럼 부르는 형태였는지."""
    if raw == stem:
        return False
    tail = raw[len(stem):]
    return tail in _VOCATIVE


def _strip_suffix(token: str) -> str:
    """'뚜띠야' -> '뚜띠' 처럼 조사/호칭을 떼어냅니다."""
    for suffix in _SUFFIXES:
        if len(token) - len(suffix) >= 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


# VOD 제목에 게스트를 적어두는 관습이 있습니다. 공짜로 얻는 정답입니다.
#   "260803 새벽세시 데바데 (w. 모라라, 해블린, 연리, 유봄냥)"
#   "260822 4주년 기념 뒷풀이 / 래프트 (w. 유봄냥, 해블린, 연리)"
# ⚠️ 교대(|)는 긴 것부터 써야 합니다. w\.? 를 앞에 두면 "with 뚜띠"에서 w만 먹고
#    "ith 뚜띠"가 이름으로 잡힙니다. (테스트로 확인)
_GUEST_BLOCK = re.compile(
    r"[\(\[]\s*(?:with|위드|feat\.?|ft\.?|w\.|w\s)\s*[:.]?\s*([^)\]]+)[\)\]]",
    re.IGNORECASE,
)
_GUEST_SPLIT = re.compile(r"\s*[,/·&]\s*|\s{2,}|\s+및\s+|\s+와\s+|\s+과\s+")


def extract_guests_from_title(title: str) -> list[str]:
    """
    VOD 제목의 '(w. A, B, C)' 표기에서 게스트 이름을 뽑습니다.

    채팅 통계로 이름을 찾는 건 합방처럼 '내내 같이 있는' 경우에 잘 안 됩니다.
    (실측: 15.8시간 합방에서 게스트 4명 중 0명 검출. 언급이 고르게 퍼져서
     버스트니스 신호가 안 잡힙니다.) 제목은 그 한계를 그냥 건너뜁니다.
    """
    if not title:
        return []

    names: list[str] = []
    for block in _GUEST_BLOCK.findall(str(title)):
        for piece in _GUEST_SPLIT.split(block):
            name = piece.strip().strip("'\"`·")
            # 뒤에 붙는 군더더기 제거: "유봄냥님", "해블린 님"
            name = re.sub(r"\s*(님|씨|누나|형|언니|오빠)$", "", name).strip()
            if 2 <= len(name) <= 8 and re.search(r"[가-힣A-Za-z]", name):
                if name not in names:
                    names.append(name)
    return names


ROLE_STREAMER = "streamer"
ROLE_MANAGER = "streaming_chat_manager"

# 닉네임에 붙는 군더더기. "만디 2" -> "만디", "연 리" -> "연리"
_NICK_TAIL_NUM = re.compile(r"\s*\d+\s*$")
_NICK_SPACE = re.compile(r"\s+")


def _clean_nickname(nick: str) -> str:
    nick = _NICK_TAIL_NUM.sub("", str(nick or "")).strip()
    # 두 글자 이름을 띄어 쓴 경우가 흔합니다 ("연 리")
    if len(_NICK_SPACE.sub("", nick)) <= 5:
        nick = _NICK_SPACE.sub("", nick)
    return nick.strip()


def collect_chat_roles(chat_log: list[dict]) -> dict:
    """
    채팅 역할에서 이름을 뽑습니다. **지금까지 중 가장 정확한 이름 소스입니다.**

    치지직은 profile.userRoleCode 로 역할을 내려줍니다.
    매니저는 대개 그 방송인의 동료 스트리머라, 방송에 놀러오면 곧 타임라인 항목이 됩니다.
    실측: 매니저 6명(니니아·만디·소니쇼·연리·용봉탕·유세라) 중 5명이
          사람이 쓴 정답 타임라인의 제목 그 자체였습니다.

    반환: {"streamer": 이름|None, "managers": [이름...], "streamer_says": [채팅...]}
    """
    streamer: str | None = None
    managers: list[str] = []
    said: list[dict] = []

    for chat in chat_log:
        role = chat.get("role")
        if role == ROLE_STREAMER:
            streamer = streamer or _clean_nickname(chat.get("author"))
            said.append(chat)
        elif role == ROLE_MANAGER:
            name = _clean_nickname(chat.get("author"))
            if name and name not in managers:
                managers.append(name)

    return {"streamer": streamer, "managers": managers, "streamer_says": said}


def discover_names(chat_log: list[dict],
                   exclude: set[str] | None = None,
                   min_total: int = 12,
                   min_minutes: int = 2,
                   min_burst: float = 6.0,   # '가장 몰린 1분의 호명 수' 기준
                   top_n: int = 12,
                   title: str | None = None) -> list[dict]:
    """
    채팅에서 '사람 이름처럼 불린' 토큰을 찾아냅니다.

    min_burst: (분당 최대 등장수) / (평균 등장수). 값이 클수록 한 순간에 몰렸다는 뜻.
    """
    # 형태가 깨진 항목은 건너뜁니다. (캐시 JSON 등 외부 목록도 들어올 수 있음)
    chat_log = [c for c in (chat_log or [])
                if isinstance(c, dict) and isinstance(c.get("minute"), int)
                and c["minute"] >= 0 and isinstance(c.get("content"), str)]
    if not chat_log:
        return []

    exclude = {e for e in (exclude or set()) if e}
    known = {kw for words in config.load_streamer_aliases().values() for kw in words}

    per_minute: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    totals: dict[str, int] = defaultdict(int)
    vocatives: dict[str, int] = defaultdict(int)          # "연리야" 처럼 부른 횟수
    speakers: dict[str, set] = defaultdict(set)           # 서로 다른 작성자 수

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
            if _is_vocative(raw, token):
                vocatives[token] += 1
            if token in seen_here:
                continue          # 한 메시지 안 중복은 1회만
            seen_here.add(token)
            per_minute[token][minute] += 1
            totals[token] += 1
            speakers[token].add(chat.get("author", ""))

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
        # ⚠️ 예전에는 burst = peak / (total/전체분) 이었는데, 15.8시간짜리에서는
        #    평균이 0.02까지 깔려서 '드문 단어'가 전부 폭발로 보였습니다.
        #    (실측: 파이썬·탄두리·크리퍼가 점수 1300으로 1위를 먹음)
        #    영상 길이에 안 휘둘리도록 '가장 몰린 1분에 몇 번 불렸나'로 바꿉니다.
        concentration = peak_count / total
        burst = peak_count * concentration
        voc = vocatives.get(token, 0)
        crowd = len(speakers[token])

        # 두 가지 경로로 이름을 인정합니다.
        #  (가) 버스트 — 갑자기 몰려서 불림. 난입·전화 손님이 여기 걸립니다.
        #  (나) 호격  — "연리야", "봄냥아" 처럼 여러 사람이 '부릅니다'.
        #       합방 게스트는 방송 내내 고르게 언급돼서 (가)로는 절대 안 잡힙니다.
        #       (실측: 15.8시간 합방에서 게스트 4명 중 0명 검출)
        #       발전기·카레 같은 명사는 이렇게 부르지 않으므로 구분이 됩니다.
        called = voc >= 3 and crowd >= 3
        if burst < min_burst and not called:
            continue

        score = burst * (0.5 + concentration)
        if called:
            score = max(score, 3.0 + voc * 0.4 + min(crowd, 30) * 0.1)

        results.append({
            "name": token,
            "total": total,
            "peak_minute": peak_minute,
            "peak_count": peak_count,
            "burst": round(burst, 2),
            "vocative": voc,
            "authors": crowd,
            "source": "호격" if called and burst < min_burst else "버스트",
            "score": round(score, 2),
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    results = results[:top_n]

    # 채팅 역할에서 얻은 이름은 통계보다 확실합니다. 가장 먼저 올립니다.
    roles = collect_chat_roles(chat_log)
    for manager in roles["managers"]:
        if any(manager in r["name"] or r["name"] in manager for r in results):
            continue
        if any(manager in e or e in manager for e in exclude):
            continue
        results.insert(0, {
            "name": manager, "total": totals.get(manager, 0), "peak_minute": 0,
            "peak_count": 0, "burst": 0.0, "vocative": vocatives.get(manager, 0),
            "authors": len(speakers.get(manager, ())), "source": "매니저",
            "score": 100.0,
        })

    # 제목에 적힌 게스트는 통계와 무관하게 최우선으로 올립니다.
    for guest in extract_guests_from_title(title or ""):
        if any(guest in r["name"] or r["name"] in guest for r in results):
            continue
        # 이미 사전에 있는 이름은 토큰 집계에서 건너뛰므로 통계가 0으로 나옵니다.
        already = guest in known
        results.insert(0, {
            "name": guest, "total": totals.get(guest, 0), "peak_minute": 0,
            "peak_count": 0, "burst": 0.0, "vocative": vocatives.get(guest, 0),
            "authors": len(speakers.get(guest, ())),
            "source": "제목(사전등록됨)" if already else "제목",
            "score": 99.0,
        })

    return results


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


_PRESENCE_BUCKET_SEC = 600
_PRESENCE_ALWAYS_RATIO = 0.45      # 방송의 이만큼에 이름이 뜨면 '내내 있는 사람'
_PRESENCE_GAP_SEC = 1800           # 이만큼 조용했다가 다시 나오면 '진짜 재등장'


# 웃음만 있고 내용이 없는 말들. "개웃기네" 는 무슨 일인지 안 알려줍니다.
_REACTION_ONLY = re.compile(
    r"^(개?웃|웃기|미쳤|실화|레전드|찐|ㄹㅇ|인정|맞말|아니|뭐야|뭐임|모야|왜저래|"
    r"바보|병맛|킹받|잼|재밌|개꿀|화이팅|굿|좋다|대박)")
# 문장 끝에 붙어 판단만 남기는 꼬리. 앞의 서술은 살리고 이것만 떼어냅니다.
_EVAL_TAIL = re.compile(
    r"\s*(게|건|거)?\s*(개?웃기\w*|웃긴\w*|레전드\w*|미쳤\w*|실화\w*|대박\w*)[ㅋㅎ!?~.\s]*$")
# 서술로 끝나는 꼴. "떨어지는", "죽음", "터졌다" 처럼 무슨 일인지 담고 있습니다.
_PREDICATE = re.compile(r"(는|은|던|한|função)?\s*\S*(다|네|음|함|짐|김|림|는데|더라|았어|었어|해|간다|온다)[ㅋㅎ!?~.\s]*$")


def describe_laugh(chat_window: list[dict], limit: int = 4) -> list[str]:
    """
    웃음이 터진 구간에서 '무슨 일이었는지 설명하는' 채팅만 골라냅니다.

    ㅋㅋ 폭발 자체는 반응이라 내용이 없습니다. 그런데 그 옆에는 시청자가
    본 것을 그대로 적어 둔 말이 섞여 있습니다. (실측 2:55 구간)
        ㅈㄴ매가리 없이 떨어지는 게 개웃기네 ㅋㅋㅋㅋ   ← 여기서 앞부분
        개웃기게 죽음 · 꾸역꾸역 · 표독하이
    "개웃기네" 같은 평가만 남은 말은 버리고, 서술이 있는 말만 남깁니다.
    끝에 붙은 평가 꼬리("~게 개웃기네")는 떼어냅니다.
    """
    # ⚠️ 2027-01-01: 점수가 len(text)/10 이라 길이가 곧 점수였습니다. 그래서
    #    40자짜리 감상문만 올라오고 "음식얼빡"(5자) 같은 별명은 밀렸습니다.
    #    실측(tools/ab_prompt.py): 이 힌트 하나가 제목 문장형 비율을 40% -> 72%
    #    로 끌어올리고 있었습니다(정답은 10%). 주인장 말로는
    #    "고기 푸짐한거 진짜 맛있어보인다" 가 아니라 "밥 사진" 이면 됩니다.
    #
    #    고친 것: 길이 점수를 12자에서 포화시키고, 여러 명이 똑같이 친 말에
    #    가점을 줍니다. 그게 그 장면의 이름인 경우가 많습니다.
    seen: dict[str, int] = {}
    for chat in chat_window:
        t = _normalize_message(chat.get("content") or chat.get("message") or "")
        t = _EVAL_TAIL.sub("", t).strip()
        if t:
            seen[t] = seen.get(t, 0) + 1

    scored: list[tuple[float, str]] = []
    for chat in chat_window:
        text = _normalize_message(chat.get("content") or chat.get("message") or "")
        text = _EVAL_TAIL.sub("", text).strip()
        if not (4 <= len(text) <= 40):
            continue
        if _REACTION_ONLY.match(text):
            continue
        if not _HANGUL_TOKEN.search(text):
            continue
        score = min(len(text), 12) / 10.0    # 12자 넘으면 더 안 오릅니다
        if _PREDICATE.search(text):
            score += 1.0                 # 무슨 일인지 서술하고 있음
        if text.endswith("?"):
            score += 0.5                 # 질문은 화제 그 자체인 경우가 많음
        repeats = seen.get(text, 1)
        if repeats >= 2:
            # 둘 이상이 똑같이 쳤으면 그게 그 장면의 이름입니다.
            score += min(repeats, 5) * 0.6
        scored.append((score, text))

    scored.sort(key=lambda x: -x[0])
    out: list[str] = []
    for _, text in scored:
        if any(text in kept or kept in text for kept in out):
            continue
        out.append(text)
        if len(out) >= limit:
            break
    return out


def presence_profile(chat_log: list[dict], names: list[str]) -> dict:
    """
    이름별로 '방송 내내 있었는지' vs '어느 순간 나타났는지'를 잽니다.

    시청자는 사람이 들어올 때만 이름을 부르지 않습니다. 말 걸 때도 부릅니다.
    그래서 이름이 몰린 것만 보고 '등장'이라고 쓰면 13시간 합방에서 같은 사람이
    열 번 넘게 등장합니다. (실측: 232개 중 70개(30%)가 "누구 등장"이었고
    그중 방송인 본인 "추네 등장"이 11개였습니다)

    구분 기준은 '누구냐'가 아니라 '직전에도 있었냐'입니다. 방송인 본인만
    막아도 안 됩니다 - 13시간 내내 있는 합방 게스트가 같은 문제를 냅니다.
    (실측 분포율: 추네 82.7% · 만디 58.0% · 니아 50.6% · 독케익 23.5%)
    """
    if not chat_log:
        return {}
    duration = max(c.get("sec", 0) for c in chat_log) or 1
    total_buckets = duration // _PRESENCE_BUCKET_SEC + 1
    profile: dict[str, dict] = {}
    for name in names:
        seen = sorted({c["sec"] for c in chat_log
                       if name in (c.get("content") or c.get("message") or "")})
        if not seen:
            continue
        buckets = {t // _PRESENCE_BUCKET_SEC for t in seen}
        profile[name] = {
            "times": seen,
            "ratio": len(buckets) / total_buckets,
            "always": len(buckets) / total_buckets >= _PRESENCE_ALWAYS_RATIO,
        }
    return profile


def describe_presence(profile: dict, name: str, window_start_sec: int) -> str:
    """이 구간에서 그 이름을 '등장'으로 써도 되는지 한 줄로 설명합니다."""
    info = profile.get(name)
    if not info:
        return f"{name}: 이 방송에서 처음 보는 이름"
    if info["always"]:
        return (f"{name}: 방송의 {info['ratio']*100:.0f}% 에 계속 나옴 "
                f"— 내내 있는 사람이야. '등장'으로 쓰지 마")
    before = [t for t in info["times"] if t < window_start_sec]
    if not before:
        return f"{name}: 여기가 이 방송 첫 언급 — 진짜 등장일 수 있음"
    gap = window_start_sec - before[-1]
    if gap >= _PRESENCE_GAP_SEC:
        return f"{name}: {gap//60}분 만에 다시 나옴 — 재등장일 수 있음"
    return f"{name}: {gap//60}분 전에도 있었음 — '등장'이 아니라 그냥 부른 거야"


def summarize_mood(chat_window: list[dict], top: int = 8) -> str:
    """
    넓은 창(앞뒤 10분)의 채팅에서 자주 나온 낱말을 뽑아 '지금 뭐 하는 중인지'를
    한 줄로 요약합니다.

    4분 창 하나만 본 LLM 은 "진짜 김재중 외모는 말이안된다" 같은 채팅 한 줄을
    무슨 상황인지도 모른 채 제목으로 올립니다. (실측 사례) 노래방 중이라는 걸
    알려주면 "(노래방) ..." 처럼 맥락을 붙일 수 있습니다.

    이름 추출(discover_names)과 달리 여기서는 걸러내지 않고 빈도만 봅니다.
    맥락은 이름이 아니라 소재에서 나오기 때문입니다.
    """
    counts: dict[str, int] = {}
    for chat in chat_window:
        text = _normalize_message(chat.get("content") or chat.get("message") or "")
        for token in set(_HANGUL_TOKEN.findall(text)):
            if token in _STOPWORDS or len(token) < 2:
                continue
            counts[token] = counts.get(token, 0) + 1
    # 한두 명만 친 말은 분위기가 아닙니다.
    ranked = [(w, n) for w, n in counts.items() if n >= 3]
    ranked.sort(key=lambda x: -x[1])
    return ", ".join(w for w, _ in ranked[:top])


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
