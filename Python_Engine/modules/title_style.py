"""
title_style.py - 타임라인 제목 말투 규범

시청자가 직접 손으로 쓴 정답 타임라인 3편(합계 267건)을 계량 분석해서
뽑아낸 규칙입니다. 감이 아니라 실측값입니다.

  · 제목 길이 중앙값 10자 (평균 12.0자, 최대 62자)
  · 손님이 오면 제목이 그냥 그 사람 이름 하나인 경우가 많음
  · '/' 로 한 줄에 사건 두세 개를 묶음
  · 마침표로 끝나는 건 1.1%뿐
  · 설명체(장면·모습·순간·하이라이트·폭소…) 출현 267건 중 0건

2·3편은 홀드아웃 검증용이었습니다. 1편만으로 만든 규칙이 2편에서 11% 오탐을
냈고, 거기서 '등장'·'이야기'가 금지어가 아님을 알았습니다. 고친 뒤 3편은
처음 보는 데이터인데도 1.2%로 통과했습니다. 현재 3편 합산 오탐 1.1%.

마지막 항목이 핵심입니다. LLM이 기본적으로 뱉는 "OO가 등장하는 장면",
"폭소가 터진 순간" 같은 표현은 사람 타임라인에 단 한 번도 안 나옵니다.
사람은 설명하지 않고, 그 장면을 '가리키는 말'을 던집니다.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------- 실측 상수
TITLE_LEN_MEDIAN = 10        # 267건 기준 (방송별 10 / 8 / 12자)
TITLE_LEN_SOFT_MAX = 30      # 이걸 넘는 사람 제목은 3.0%뿐
TITLE_LEN_HARD_MAX = 60      # 사람 최대가 62자였습니다. 여기서 자르면 손상됩니다.
PEAKS_PER_HOUR = 7.5         # 방송마다 편차가 큽니다 (실측 4.7 ~ 12.5)

# 정답 267건(방송 3편)에서 출현 0회인 '설명체' 어휘. 24개 전부 여전히 0회입니다.
# ('반응', '훈훈'은 대사 인용으로만 등장해서 제외했습니다)
# ⚠️ '등장'과 '이야기'는 처음에 금지어로 넣었다가 뺐습니다.
#    1번 데이터에만 없었을 뿐, 2번 데이터에서는 정상적으로 씁니다.
#    ("봄냥이 등장", "연리의 이야기", "원피스 이야기" — 주제 라벨로서 자연스러움)
#    한 방송만 보고 규칙을 만들면 이렇게 과적합됩니다.
#
# ⚠️ 2026-12-25: '대화'와 '상황'도 같은 이유로 뺐습니다.
#    정답 9편 732건을 다시 세니 사람이 실제로 씁니다.
#      "소비자 입장에서의 에이아이 대화"  (16806576, 독케익 — 다른 작성자)
#      "진짜 개가튼 상황"                (15076095)
#    둘 다 3편 267건 시절엔 0회였습니다. 정답이 늘자 반증된 겁니다.
#    남은 22개는 732건에서도 여전히 0회라 그대로 둡니다.
#    교훈은 위와 같습니다 — 표본이 작을 때 만든 금지어는 표본이 늘면 다시 세야 합니다.
EXPLAINER_WORDS = (
    "장면", "모습", "순간", "하이라이트", "레전드", "폭소", "벌어", "펼쳐",
    "모먼트", "대참사", "소름", "감동", "꿀잼", "실화",
    "포인트", "터지는", "선사", "선보이", "자아내", "눈길", "화제", "훈훈한",
)
_EXPLAINER_RE = re.compile("|".join(map(re.escape, EXPLAINER_WORDS)))

# 뒤에 붙은 군더더기 명사. 앞말이 관형형(~하는/~된)이면 떼면 말이 깨지므로 남깁니다.
_TRAILING_NOISE = re.compile(r"\s*(장면|모습|순간|영상|구간|부분|타임)\s*$")
_ADNOMINAL_TAIL = re.compile(r"(는|은|던|한|된|인|난|들|줄|길)$")

# '말을 그대로 옮긴 제목'은 길어도 정상입니다. (정답의 긴 항목은 거의 전부 대사 인용)
# 따옴표가 없어도 구어체 종결이면 인용으로 봅니다.
_QUOTE_LIKE = re.compile(
    r"[\"“”]"                                   # 따옴표
    r"|[?!~…]|\.\.\."                           # 말끝 여운
    r"|(?:아|야|어|지|네|냐|니|나|다|요|죠|잖아|거든|는데|ㄴ데|을까|ㄹ까|자)\s*$"
    r"|[ㅋㅎㅠㅜ]"                                # 자모 감정 표현
)

_LEAD_JUNK = re.compile(r"^\s*(?:[-*·•]|\d+[.)])\s*")
_LABEL_PREFIX = re.compile(r"^\s*(?:제목|title|소제목|챕터)\s*[:：]\s*", re.IGNORECASE)
# 채팅을 "[시각] 작성자: 내용" 으로 넘기다 보니 LLM 이 작성자까지 통째로
# 베끼는 일이 있습니다. 실측(14865344): 322개 중 11개에서 닉이 섞였고,
# "다음팟tv: 애기랑 애기엄마 타있는 좌석..." 처럼 앞에 붙는 꼴이 대부분입니다.
#
# 닉네임 목록을 받아 대조하는 쪽이 정확하지만, 제목 앞머리에 붙은
# "무언가: " 는 거의 다 이 경우입니다. 다만 정상 제목에도 콜론이 올 수
# 있어서(예: "오늘의 결론: 안 됨") 앞부분이 짧고 공백이 없을 때만 뗍니다.
# ⚠️ 여는 괄호를 빼먹으면 "(맥락) 믿힌 살인성게다" 의 "(맥락) " 까지 떼어갑니다.
#    정답에는 "(소리주의) ..." 처럼 괄호 접두사가 정상으로 쓰입니다.
_CHAT_AUTHOR_PREFIX = re.compile(
    r"^\s*(?P<who>[^\s:：()\[\]]{2,14})\s*(?:[:：]|\)\s)\s*(?=\S)")
_WS = re.compile(r"\s+")
# 마침표만 떼고 ... ? ! ~ 는 살립니다 (정답에서 자주 쓰는 여운 표현)
_TRAILING_PERIOD = re.compile(r"(?<!\.)\.\s*$|。\s*$")


# ---------------------------------------------------------------- 프롬프트 조각
STYLE_GUIDE = """[제목 말투 — 실제 시청자가 쓴 타임라인 267건에서 뽑은 규칙]
너는 지금 '유튜브 챕터'가 아니라 '치지직 다시보기 댓글 타임라인'을 쓰는 거야.
방송을 처음부터 끝까지 본 시청자가 남기는 그 말투. 설명이 아니라 손가락질에 가까워.

1. **길이를 억지로 맞추지 마.** 중앙값은 10자지만 꼬리가 길어.
   실제 정답과 우리 결과를 세어본 값이야.

                     정답    우리
       어절 수        3.0     2.0
       12자 넘음     33.3%    9.3%
       20자 넘음     12.4%    1.2%

   사람은 셋 중 하나꼴로 12자를 넘겨. 우리는 죄다 2어절로 압축해서
   기계가 붙인 라벨처럼 읽혀. **말을 그대로 가져왔으면 자르지 마.**
       "에리스 아리사 카린 말고 친구가 있었다고"   ← 이대로 좋아
       "치지직 최고 껄리는 가슴 누가 소개해줬죠?"  ← 이대로 좋아
   띄어쓰기도 살려. "아리사카린디스코" 처럼 붙여 쓰면 그것만으로 기계 같아.

   다만 **너무 짧아서 아무 정보가 없으면 실패야.** 5자 이하는 정답의 21%뿐인데,
   그마저도 "선장 모자", "디코 on" 처럼 그 자체로 무슨 일인지 보이는 것들이야.

2. 손님이 오면 **이름을 앞에 놓고, 그 사람이 뭘 했는지 붙여**.
   → "테리랑 디코 시작"   "독케익 너도 슬리데린이야"
   → "해블린 보바통"      "계춘회 의상의 진실"
   → "테리 인터넷 여포 같아"
   "게스트가 찾아옴" 처럼 뭉뚱그리는 건 안 돼. 이름이 먼저, 그 뒤에 사건이야.

   ⚠️ **이름 하나만 덜렁 쓰지 마.** 예전 규칙은 이게 표준형이라고 했지만,
   실제 정답 366건을 세어보니 이름만 쓴 건 단 2건(0.5%)이었어.
   "샤메이", "추네" 처럼 이름만 있는 줄은 본 사람에게 아무것도 알려주지 못해.
   정말 무슨 일인지 모르겠으면 이름 대신 그 순간의 반응을 써.

3. 기억에 남는 말이 있으면 요약하지 말고 **그대로 옮겨**.
   → "그게 뭔데"
   → "얘들아 그거 알아? 대머리독수리는 대머리대머리수리야"
   → "죽고 살려주고 하면 자원 아끼는 거 아님?"

4. 누가 말했는지가 포인트면 `이름 "대사"` 로 써.
   → 모라라 "얘들아 너네 뭐해?"
   → 유봄냥 "어, 오냐~"

5. 한 구간에 사건이 둘 이상이면 `/` 로 이어 붙여.
   → 메롱 / 계덩이 디테일
   → 얼빡추네 / 악질도배 테리

6. 반전이나 결말은 괄호로 뒤에 붙여. 이게 웃음 포인트가 돼.
   → 토트넘 4대0이라는데...? (3대0으로 종료)
   → 너네 나 버리면 후회한다 (내가)

7. 감정은 자모 그대로 살려. 정제하지 마.
   → ㅠㅠㅠㅠ   엉엉 흑흑   깜짝아!   고래다!

8. 명사 하나로 끊어도 돼. 오히려 그게 더 사람 같아.
   → 난파선   선장 모자   거북이   과학승리   1타 4피

9. 마침표로 끝내지 마. ! ? ~ ... 는 써도 좋아.

10. 어떤 주제를 한참 다룬 구간이면 "○○ 이야기" 라고 붙여도 좋아.
    → 원피스 이야기   연리의 이야기

11. **금지어** — 사람 타임라인 267건에 단 한 번도 안 나온 말들이야.
    장면 · 모습 · 순간 · 하이라이트 · 레전드 · 폭소 ·
    대화 · 상황 · 모먼트 · 감동 · 소름 · 꿀잼 · 대참사 · ~포인트
    "웃음이 터지는 순간", "고래를 발견하는 장면" 같은 말투가 나오면 그건 실패야.

12. 시청자가 똑같이 친 말이 단서로 주어졌으면 그게 곧 정답이야.
    시청자가 붙인 별명이 그 장면의 이름이야. 그대로 쓰거나 살짝만 다듬어.
    (욕설·비방·특정인 조롱은 순화하고, 뜻이 안 통하면 쓰지 마)"""


FEW_SHOT_BLOCK = """[좋은 예 / 나쁜 예]
  상황: 게스트가 통화로 들어옴
    ✅ 니니아                    ❌ 니니아님이 통화로 참여한 장면
  상황: 스트리머가 갑자기 잡학 지식을 늘어놓음
    ✅ 얘들아 그거 알아? 수부타이의 망구다이 전술 알아?
    ❌ 뜬금없는 역사 지식 자랑으로 웃음을 자아내는 순간
  상황: 바다에서 고래를 발견하고 다 같이 소리침
    ✅ 고래다!                   ❌ 고래를 발견하고 놀라는 하이라이트
  상황: 울다가 진정하는 흐름
    ✅ 울먹울먹 울지마 입막아      ❌ 감동적인 눈물의 순간
  상황: 잠깐 자리를 비우겠다고 하고 승낙받음
    ✅ 나 5분만 / 응~            ❌ 잠시 자리를 비우는 상황
  상황: 새벽이라 다들 텐션이 이상해짐
    ✅ 새벽텐션 ㅋㅋㅋㅋ           ❌ 새벽 시간대의 높아진 텐션 포인트"""


# ---------------------------------------------------------------- 후처리
def strip_chat_author(title: str, authors: set[str] | None = None) -> str:
    """
    제목 앞에 붙은 채팅 작성자 이름을 뗍니다.

      "다음팟tv: 애기랑 애기엄마 타있는 좌석 다른곳 보냈는데" -> "애기랑 애기엄마 ..."
      "계춘회) 난 이딴 ㅈ같은 옷도 소화가능한" -> "난 이딴 ㅈ같은 옷도 ..."

    authors 를 주면 그 목록에 있는 이름일 때만 뗍니다(정확). 없으면 앞머리
    모양으로 판단하는데, 떼고 남는 게 너무 짧아지면 원본을 그대로 둡니다.
    실제 제목에도 콜론이 올 수 있기 때문입니다("오늘의 결론: 안 됨").
    """
    if not title:
        return ""
    text = str(title)
    m = _CHAT_AUTHOR_PREFIX.match(text)
    if m:
        who = m.group("who")
        if authors is not None and who not in authors:
            return text
        rest = text[m.end():].strip()
        # 떼고 나서 제목이라 할 만큼 남아야 합니다.
        return rest if len(rest) >= 4 else text

    # 콜론도 괄호도 없이 그냥 붙는 경우가 있습니다.
    #   "LOWSCREAM 더빙 개잘하시네"  (실제 작성자가 LOWSCREAM, 02:48:05)
    # 이건 이름 목록이 있어야만 가립니다. 짐작으로 떼면 "쌍룡냥이 등장" 처럼
    # 이름이 곧 사건인 제목까지 망칩니다.
    if not authors:
        return text
    head = text.split(maxsplit=1)
    if len(head) == 2 and head[0] in authors:
        rest = head[1].strip()
        if len(rest) >= 4:
            return rest
    return text


def polish(title: str) -> str:
    """
    LLM이 준 제목을 정답 데이터의 표기 관습에 맞춥니다.
    내용을 바꾸지는 않고 표기만 다듬습니다. (뜻이 깨질 수 있는 치환은 안 함)
    """
    if not title:
        return ""

    text = _WS.sub(" ", str(title)).strip()
    text = _LEAD_JUNK.sub("", text)
    text = _LABEL_PREFIX.sub("", text)
    text = strip_chat_author(text)
    text = text.strip("\"'`“”‘’ ")

    # "고래 발견 장면" → "고래 발견"  /  "고래를 발견하는 장면" 은 그대로 둠
    stripped = _TRAILING_NOISE.sub("", text).strip()
    if stripped and stripped != text and not _ADNOMINAL_TAIL.search(stripped):
        text = stripped

    text = _TRAILING_PERIOD.sub("", text).strip()

    if len(text) > TITLE_LEN_HARD_MAX:
        text = text[: TITLE_LEN_HARD_MAX - 1].rstrip() + "…"
    return text


def _is_bare_name(title: str) -> bool:
    """
    '샤메이', '추네' 처럼 이름 하나로 끝나는 제목인지.

    사람이 쓴 정답 366건 중 이런 제목은 2건(0.5%)뿐인데, LLM 은 6% 넘게
    뱉었습니다. 이름만 있는 줄은 '누가 나왔다'는 것 외엔 아무것도 못 알려줍니다.

    사전에 있는 이름과 정확히 일치할 때만 잡습니다. 조사·서술이 조금이라도
    붙으면("연리 계속하자") 통과시켜야 사람 제목을 오탐하지 않습니다.
    """
    stripped = title.strip()
    if not stripped or " " in stripped:
        return False
    try:
        import config
        aliases = config.load_streamer_aliases()
    except Exception:
        return False
    for canonical, keywords in aliases.items():
        if stripped == canonical or stripped in keywords:
            return True
    return False


def style_flags(title) -> list[str]:
    """정답 말투에서 벗어난 지점을 사람이 읽을 문구로 돌려줍니다. (없으면 빈 목록)"""
    flags: list[str] = []
    if not title:
        return ["빈 제목"]
    if not isinstance(title, str):
        title = str(title)

    found = sorted({m.group(0) for m in _EXPLAINER_RE.finditer(title)})
    if found:
        flags.append("설명체(" + ", ".join(found) + ")")
    if len(title) > TITLE_LEN_SOFT_MAX and not _QUOTE_LIKE.search(title):
        flags.append(f"너무 김({len(title)}자, 대사 인용도 아닌데 김)")
    if _is_bare_name(title):
        flags.append("이름만 있음(무슨 일인지 없음)")
    # 마침표로 끝나는 제목은 두 데이터 모두에 있습니다(1.1%, "스윽." 처럼 의도된 것).
    # 경고하지 않습니다. 다만 polish() 에서는 LLM 기본 말투를 규범 쪽으로 당기기 위해
    # 떼어냅니다. 사람 글을 트집 잡지는 않되, 기계 출력은 다수 쪽에 맞춥니다.
    return flags


def looks_human(title: str) -> bool:
    """정답 말투에 부합하면 True. 채점·경고용 간이 판정입니다."""
    return not style_flags(title)


def style_score(title) -> float:
    """0.0~1.0. 설명체가 가장 큰 감점 요인입니다."""
    if not title:
        return 0.0
    if not isinstance(title, str):
        title = str(title)
    score = 1.0
    for flag in style_flags(title):
        score -= 0.45 if flag.startswith("설명체") else 0.15
    if len(title) <= TITLE_LEN_MEDIAN:
        score += 0.05
    return round(max(0.0, min(1.0, score)), 2)


def expected_peak_count(duration_sec: float, cap: int | None = None) -> int:
    """
    영상 길이에 맞는 '사람이라면 몇 개나 찍었을까' 추정치.
    정답 데이터 밀도(시간당 7.5개) 기준입니다. 방송 성격에 따라 편차가 큽니다.
    """
    try:
        seconds = float(duration_sec or 0)
    except (TypeError, ValueError):
        seconds = 0.0
    # NaN·무한대 방어. 영상 길이는 외부(치지직 API)에서 오는 값입니다.
    if seconds != seconds or seconds in (float("inf"), float("-inf")):
        seconds = 0.0
    hours = max(0.0, min(seconds, 24 * 3600 * 7)) / 3600.0
    estimate = max(1, int(round(hours * PEAKS_PER_HOUR)))
    return min(estimate, cap) if cap else estimate
