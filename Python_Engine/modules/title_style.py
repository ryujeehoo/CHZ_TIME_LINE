"""
title_style.py - 타임라인 제목 말투 규범

시청자가 직접 손으로 쓴 정답 타임라인(9시간 VOD, 113건)을 계량 분석해서
뽑아낸 규칙입니다. 감이 아니라 실측값입니다.

  · 제목 길이 중앙값 10자, 52%가 10자 이하 (평균 12.1자, 최대 37자)
  · 15%는 '이름만' — 손님이 오면 제목이 그냥 그 사람 이름 하나
  · 17.7%가 '/' 로 한 줄에 사건 두세 개를 묶음
  · 18.6%가 ! 또는 ? 로 끝나고, 마침표로 끝나는 건 0.9%뿐
  · 설명체(장면·모습·순간·등장·하이라이트·폭소…) 출현 0건

마지막 항목이 핵심입니다. LLM이 기본적으로 뱉는 "OO가 등장하는 장면",
"폭소가 터진 순간" 같은 표현은 사람 타임라인에 단 한 번도 안 나옵니다.
사람은 설명하지 않고, 그 장면을 '가리키는 말'을 던집니다.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------- 실측 상수
TITLE_LEN_MEDIAN = 10
TITLE_LEN_SOFT_MAX = 25      # 이걸 넘으면 대사 통인용일 때만 정당함
TITLE_LEN_HARD_MAX = 40      # 정답 최대가 37자
PEAKS_PER_HOUR = 12.5        # 9.1시간에 113개

# 정답 113건에서 출현 0회인 '설명체' 어휘.
# ('반응', '훈훈'은 대사 인용으로만 등장해서 제외했습니다)
EXPLAINER_WORDS = (
    "장면", "모습", "순간", "하이라이트", "레전드", "폭소", "등장", "벌어", "펼쳐",
    "이야기", "대화", "상황", "모먼트", "대참사", "소름", "감동", "꿀잼", "실화",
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
_WS = re.compile(r"\s+")
# 마침표만 떼고 ... ? ! ~ 는 살립니다 (정답에서 자주 쓰는 여운 표현)
_TRAILING_PERIOD = re.compile(r"(?<!\.)\.\s*$|。\s*$")


# ---------------------------------------------------------------- 프롬프트 조각
STYLE_GUIDE = """[제목 말투 — 실제 시청자가 쓴 타임라인 113건에서 뽑은 규칙]
너는 지금 '유튜브 챕터'가 아니라 '치지직 다시보기 댓글 타임라인'을 쓰는 거야.
방송을 처음부터 끝까지 본 시청자가 남기는 그 말투. 설명이 아니라 손가락질에 가까워.

1. 짧게. 중앙값이 10자야. 5자짜리도 훌륭한 제목이야.
   25자를 넘겨도 되는 건 대사를 통째로 옮길 때뿐이야.

2. 손님이 오면 **이름만** 써. 이게 등장 항목의 표준형이야.
   → "유세라"  "독케익"  "니니아"  "임재천"  "카린"
   "유세라 등장", "게스트가 찾아옴" 이런 건 안 써. 이름 하나면 끝이야.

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

10. **금지어** — 사람 타임라인 113건에 단 한 번도 안 나온 말들이야.
    장면 · 모습 · 순간 · 등장 · 하이라이트 · 레전드 · 폭소 · 이야기 ·
    대화 · 상황 · 모먼트 · 감동 · 소름 · 꿀잼 · 대참사 · ~포인트
    "웃음이 터지는 순간", "게스트가 등장하는 장면" 같은 말투가 나오면 그건 실패야.

11. 시청자가 똑같이 친 말이 단서로 주어졌으면 그게 곧 정답이야.
    시청자가 붙인 별명이 그 장면의 이름이야. 그대로 쓰거나 살짝만 다듬어.
    (욕설·비방·특정인 조롱은 순화하고, 뜻이 안 통하면 쓰지 마)"""


FEW_SHOT_BLOCK = """[좋은 예 / 나쁜 예]
  상황: 게스트가 통화로 들어옴
    ✅ 니니아                    ❌ 니니아님이 통화로 등장하는 장면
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
    text = text.strip("\"'`“”‘’ ")

    # "고래 발견 장면" → "고래 발견"  /  "고래를 발견하는 장면" 은 그대로 둠
    stripped = _TRAILING_NOISE.sub("", text).strip()
    if stripped and stripped != text and not _ADNOMINAL_TAIL.search(stripped):
        text = stripped

    text = _TRAILING_PERIOD.sub("", text).strip()

    if len(text) > TITLE_LEN_HARD_MAX:
        text = text[: TITLE_LEN_HARD_MAX - 1].rstrip() + "…"
    return text


def style_flags(title: str) -> list[str]:
    """정답 말투에서 벗어난 지점을 사람이 읽을 문구로 돌려줍니다. (없으면 빈 목록)"""
    flags: list[str] = []
    if not title:
        return ["빈 제목"]

    found = sorted({m.group(0) for m in _EXPLAINER_RE.finditer(title)})
    if found:
        flags.append("설명체(" + ", ".join(found) + ")")
    if len(title) > TITLE_LEN_SOFT_MAX and not _QUOTE_LIKE.search(title):
        flags.append(f"너무 김({len(title)}자, 대사 인용도 아닌데 김)")
    if _TRAILING_PERIOD.search(title):
        flags.append("마침표로 끝남")
    return flags


def looks_human(title: str) -> bool:
    """정답 말투에 부합하면 True. 채점·경고용 간이 판정입니다."""
    return not style_flags(title)


def style_score(title: str) -> float:
    """0.0~1.0. 설명체가 가장 큰 감점 요인입니다."""
    if not title:
        return 0.0
    score = 1.0
    for flag in style_flags(title):
        score -= 0.45 if flag.startswith("설명체") else 0.15
    if len(title) <= TITLE_LEN_MEDIAN:
        score += 0.05
    return round(max(0.0, min(1.0, score)), 2)


def expected_peak_count(duration_sec: float, cap: int | None = None) -> int:
    """
    영상 길이에 맞는 '사람이라면 몇 개나 찍었을까' 추정치.
    정답 데이터 밀도(시간당 12.5개) 기준입니다.
    """
    hours = max(0.0, float(duration_sec or 0)) / 3600.0
    estimate = int(round(hours * PEAKS_PER_HOUR))
    estimate = max(1, estimate)
    return min(estimate, cap) if cap else estimate
