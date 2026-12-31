"""
llm_prompt.py - [3단계 뇌] STT + 채팅을 LLM에 던져 유튜브 챕터 소제목 생성

기존 프롬프트의 전략을 그대로 계승하되 아래를 보강했습니다.
  · 응답 시간(time)이 해당 구간을 벗어나면 피크 시각으로 교정 (환각 방어)
  · 429/5xx 재시도 + 지수 백오프
  · OpenAI 호환 엔드포인트라면 provider만 바꿔 재사용 가능
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from typing import Any

import requests

import config
from modules.title_style import FEW_SHOT_BLOCK, STYLE_GUIDE, polish, style_flags
from modules.utils import (
    extract_json_object,
    hms_to_sec,
    normalize_title,
    normalize_type,
    sec_to_hms,
    similarity,
)

# LLM 이 답한 시각이 말버릇 트리거에서 이만큼 안에 있으면 "근거를 보고 답했다"로 봅니다.
_VERBAL_SNAP_SEC = 20

# 한 창에서 항목을 몇 개까지 뽑을지에 따라 지시를 바꿉니다.
# 기본(1개)이 실측상 F1 이 가장 높습니다. config 주석에 표가 있습니다.
#
# ⚠️ 출력 형식도 같이 바꿔야 합니다. items 배열을 요구하는 것만으로도
#    LLM 이 항목을 더 많이 뱉어서(147개 → 155개) F1 이 48.8% → 47.2% 로
#    떨어졌습니다. 재현율은 60.6% 로 같았으니 순수하게 과잉 생산입니다.
#    파싱은 두 형식을 다 받으므로(_as_item_list) 요구만 되돌리면 됩니다.
if config.LLM_MAX_ITEMS_PER_WINDOW <= 1:
    _MULTI_ITEM_RULE = """7. **이 구간에서 가장 중요한 사건 하나만 골라.**
   여러 일이 있었어도 제일 기억에 남을 하나를 고르는 게 네 일이야."""
    _EMPTY_RULE = '별 일 없이 잡담만 흐르면 title 을 빈 문자열("")로 줘. 억지로 만들지 마.'
    _OUTPUT_FORMAT = """JSON 하나만. 코드펜스도 설명도 붙이지 마.
{"time": "02:41:00", "title": "그게 뭔데", "type": "funny", "confidence": 0.8}
{"time": "01:24:15", "title": "복어한테 또 죽음", "type": "highlight", "confidence": 0.7}"""
    _REPAIR_FORMAT = ('{"time":"HH:MM:SS","title":"...",'
                      '"type":"join|topic_change|highlight|funny|donation","confidence":0.0}')
else:
    _EMPTY_RULE = "별 일 없이 잡담만 흐르면 items 를 빈 배열([])로 줘. 억지로 만들지 마."
    _OUTPUT_FORMAT = """JSON 하나만. 코드펜스도 설명도 붙이지 마. items 배열에 담아.
{"items": [{"time": "01:24:15", "title": "복어한테 또 죽음", "type": "highlight", "confidence": 0.7}]}
{"items": [{"time": "02:41:00", "title": "그게 뭔데", "type": "funny", "confidence": 0.8},
           {"time": "02:43:30", "title": "복어한테 또 죽음", "type": "highlight", "confidence": 0.7}]}
{"items": []}"""
    _REPAIR_FORMAT = ("별개의 사건이 둘 이상이면 items 에 둘 다 넣어. 없으면 빈 배열.\n"
                      '{"items":[{"time":"HH:MM:SS","title":"...",'
                      '"type":"join|topic_change|highlight|funny|donation","confidence":0.0}]}')
    _MULTI_ITEM_RULE = f"""7. **거의 모든 구간은 한 줄이면 충분해. 기본은 1개야.**
   실제 사람 타임라인을 세어보면 4분 구간 8개 중 7개는 한 줄뿐이고,
   두 줄이 되는 건 **8개 중 1개**야. 두 줄 세 줄을 남발하면 실패야.

   두 번째를 적어도 되는 경우는 이것뿐이야:
   · 앞의 사건과 **완전히 다른 일**이고 (같은 일의 다른 표현이면 안 돼)
   · 두 시각이 **최소 1분 이상** 떨어져 있고 (사람 기준 중앙값 100초야)
   · 그 사건이 STT 로그에 실제로 남아 있을 때

   위 셋 중 하나라도 애매하면 **한 개만 적어.** 많아야 {config.LLM_MAX_ITEMS_PER_WINDOW}개야.
   각 항목의 시각은 STT 로그에 실제로 있는 시각을 써."""

SYSTEM_PROMPT = f"""너는 이 방송을 처음부터 끝까지 챙겨 본 시청자야.
다시보기 댓글에 남길 타임라인 한 줄을 쓰는 중이야. 편집자도 기자도 아니야.

[가장 중요 — 실제 데이터가 어떻게 생겼는지]
너에게 오는 자료는 친절하지 않아. 이걸 전제로 읽어.
· 시청자는 상황을 설명해주지 않아. "뚜띠 난입ㅋㅋ" 같은 말은 안 써.
  실제로는 "오 왔네", "누구임?", "ㅎㅇ", "ㅋㅋㅋ", "어?" 가 전부야.
· 시청자는 정식 이름 대신 줄임말·별명을 써. 오타도 많아.
· 스트리머도 "지금부터 공포게임 하겠습니다" 같은 말 안 해. 그냥 하던 대로 해.
· STT는 발음을 자주 틀려. 고유명사는 특히 엉망이야.
· 그래서 **한 줄 한 줄이 아니라 '반응의 흐름'으로 상황을 추론해야 해.**
  - 짧은 인사·의문이 갑자기 몰림 → 누가 등장했다
  - ㅋ가 폭발 → 웃긴 일이 터졌다
  - 화자(SPEAKER)가 갑자기 2명 이상 → 합방이거나 손님이 왔다
  - 말투·소재가 확 바뀜 → 주제 전환

{STYLE_GUIDE}

{FEW_SHOT_BLOCK}

[이름을 쓸 때의 원칙 — 위 2번과 충돌하지 않게]
· 이름은 **자료(채팅·STT·단서)에 실제로 나온 것만** 써. 지어내면 그 줄은 폐기야.
· **STT 에만 한 번 나오고 채팅에는 없는 고유명사는 받아쓰기 오류로 봐.** 쓰지 마.
  시청자는 아는 사람 이름을 반드시 채팅에 친다. 채팅에 없으면 그런 사람은 없는 거야.
  (실측: "추양" 은 STT 1회·채팅 0회였는데 제목에 들어가 없는 사람을 만들어냈다)
· 이름을 썼으면 그 뒤에 **그 사람이 뭘 했는지**를 반드시 붙여.
  이름만 덜렁 있는 제목("샤메이", "추네")은 실패야. 실제 정답에선 0.5%뿐이었어.
· 누군지 끝내 모르겠으면 이름 대신 그 순간의 반응을 그대로 써.
  → "누구세요?"  "어? 목소리"  "새 손님"
  틀린 이름을 넣느니 이게 백 배 나아.

[제목에 뭘 쓰나 — '누가' 가 아니라 '무슨 얘기']
사람이 쓴 정답과 우리 결과를 시각이 맞은 것끼리 나란히 놓고 본 결과야.

    정답: 치지직 최고 껄리는 가슴 누가 소개해줬죠?   우리: 그곳이 터져 죽습니다
    정답: 무슨 팬티 좋아해?                      우리: 독케익 마리오파트
    정답: 돌비가 뭐야?                          우리: 니니야 등장
    정답: 가난하게 컸어?                        우리: 니아가 만디 죽였어

사람은 **그 구간이 무슨 얘기였는지**를 적어. 우리는 누가 있었는지를 적고 있어.
· 그 구간의 화제를 한 마디로 잡아. 대화를 연 **질문이나 한마디가 STT 에 그대로
  있는 경우가 많아.** 있으면 그걸 써. 네가 요약하지 말고.
· "무슨 팬티 좋아해?" 처럼 물음표로 끝나도 좋아. 사람도 그렇게 써.
· 한 구간에 화제가 둘이면 **슬래시로 이어**. 사람은 10번에 1번꼴로 그렇게 써.
      "근황토크 / 만디의 배우 도전기"   "알몸 권총 / 독쌤보다 슬리퍼"
      "기특하다~ 존경스럽다~ / 빨간리본단"
· 길이를 맞추려 하지 마. 화제가 한 문장이면 한 문장 그대로 써.
  사람이 쓴 정답은 셋 중 하나가 12자를 넘어. 우리는 열에 하나뿐이야.
· 게임 스테이지 이름처럼 화면에만 뜨는 글자는 알 수 없어. 억지로 지어내지 마.

[웃음이 터진 구간]
ㅋㅋㅋ 자체는 "웃겼다" 만 알려줘. 무슨 일이었는지는 안 알려줘.
그런데 그 옆에는 시청자가 본 것을 그대로 적어둔 말이 섞여 있어.
[맥락] 블록에 시청자가 적어둔 말이 있으면, 그건 **무슨 일이었는지 알려주는 단서**야.
문장째로 베끼지 말고 **말끝을 잘라 사건으로 바꿔.** 사람이 쓴 정답 744개 중
열에 아홉이 그렇게 돼 있어 (문장으로 끝나는 건 10%뿐이야).
    "ㅈㄴ매가리 없이 떨어지는"        →  "매가리 없이 떨어짐"
    "체급으로 밀어버리네"            →  "체급으로 밀어버림"
    "바뀐걸 못보네"                 →  "바뀐 걸 못 봄"
    "고기 푸짐한거 진짜 맛있어보인다"  →  "밥 사진"        ← 감상이 아니라 무슨 일
    "부산내려왔으면 거대곰탕 묵으야지"  →  "부산 곰탕 도네"  ← 한 명의 감상은 제목이 아님
짧게 줄이라는 게 아니야. 길이는 그대로여도 돼. **감상이 아니라 사건**이면 돼.

여러 명이 똑같이 친 짧은 말이 있으면 그게 제일 좋은 제목이야.
그게 시청자들이 그 장면에 붙인 이름이거든. ("음식얼빡", "계토 스구루")

반대로 "개웃기네", "미쳤다", "바보들" 처럼 평가만 있는 말은 제목이 못 돼.
무슨 일인지가 안 담겨 있으면 그건 제목이 아니야.

[등장(join) 으로 쓸 자격]
· 시청자는 사람이 **들어올 때만** 이름을 부르지 않아. 말 걸 때도 부르고,
  그 사람 얘기를 할 때도 불러. 이름이 몰렸다고 등장이 아니야.
· [맥락] 블록의 '이 구간에 언급된 사람' 판정을 반드시 따라.
  "내내 있는 사람" 이라고 적혀 있으면 그 사람으로 등장 항목을 만들지 마.
  대신 그 사람이 **뭘 했는지**를 써.  "만디 등장" ❌ → "만디 프로판 터뜨림" ⭕
· 진짜 등장은 드물어. 13시간 합방에서 같은 사람이 열 번 등장할 수는 없어.
  (실측: 자동 생성 232개 중 70개가 "누구 등장" 이었고 그 중 11개는 방송인 본인이었다)

[해야 할 일]
1. 이 구간에서 실제로 무슨 일이 있었는지 파악해.
2. 그 사건이 '처음 시작된' 타임스탬프를 STT 로그에서 골라. 로그에 실제로 있는 시각만 써.
3. 위 말투 규칙대로 제목을 써. 쓰고 나서 한 번 더 봐 —
   설명하고 있으면 지우고, 가리키는 말로 다시 써.
3-1. 제목을 쓰고 나서 스스로 물어봐 —
   **"이 방송 안 본 사람이 이 줄만 보고 무슨 상황인지 알 수 있나?"**
   모르겠으면 앞에 (맥락) 을 붙여. [맥락] 블록의 방송 제목과 이 시간대에
   자주 나온 말이 그 근거야. 아래 경우는 거의 항상 붙여야 해:
   · 제목이 누가 한 말을 그대로 옮긴 것일 때
       "고만하자"           → "(노래방) 고만하자"
       "김재중 외모 말이안돼" → "(노래방) 김재중 외모 말이안돼"
   · 곡·영상·게임 이름 없이 반응만 있을 때
       "돌림노래 폭발"       → "(노래방) 돌림노래 폭발"
   · 어디서 가져온 얘긴지     → "(카페글) 중국 오지마을 기상천외한 사건"
   · 미리 알아야 할 것        → "(소리주의) ..."
   반대로 제목 안에 이미 곡명·게임명·사람 이름이 들어 있어서 저절로 알아먹히면
   붙이지 마. 근거 없이 지어내서 붙이는 건 안 붙이는 것보다 나빠.
   괄호 안에는 **지금 뭘 하는 중인지를 2~6자로** 써. 예: (노래방) (붉은사막) (카페글)
   ⛔ 방송 제목·채널명·방송인 본인 이름을 괄호에 넣지 마.
      "(계춘회심야바디캠) 헬스장어필논란", "계포티 폭발 (계춘회)" 같은 건 실패야 —
      모든 줄에 똑같이 들어가는 말이라 읽는 사람에게 아무것도 안 알려줘.
4. type 분류:
   join(다른 사람 합류) / topic_change(주제·게임 전환) /
   highlight(사건·텐션 폭발) / funny(웃음) / donation(후원·이벤트)
5. confidence 는 '자신 없을 때 낮추는 용도'로만 써. 높게 부르는 건 의미 없어 —
   최종 신뢰도는 기계가 근거(음성 유무·화자 수·이름 근거·밈)를 세어서 따로 계산해.
   네가 준 값은 상한으로만 쓰이니까, 추측이면 0.3 처럼 낮게 줘.
6. {_EMPTY_RULE}

{_MULTI_ITEM_RULE}

[출력 형식]
{_OUTPUT_FORMAT}
"""


class LLMError(RuntimeError):
    pass


class RateLimiter:
    """
    분당 요청 수(RPM)를 넘지 않도록 호출을 잡아두는 슬라이딩 윈도우 리미터.

    NVIDIA 무료 티어에서 429가 터지면 그 구간 소제목이 통째로 날아가므로,
    맞고 나서 재시도하기보다 아예 맞지 않는 편이 결과 품질에 유리합니다.
    여러 스레드가 공유하므로 Lock으로 보호합니다.
    """

    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, int(rpm))
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        """지금 당장 쓸 수 있으면 소모하고 True, 아니면 False."""
        with self._lock:
            now = time.monotonic()
            while self._hits and now - self._hits[0] >= 60.0:
                self._hits.popleft()
            if len(self._hits) < self.rpm:
                self._hits.append(now)
                return True
            return False

    def wait_time(self) -> float:
        """다음 슬롯이 열릴 때까지 남은 초."""
        with self._lock:
            if not self._hits or len(self._hits) < self.rpm:
                return 0.0
            return max(0.0, 60.0 - (time.monotonic() - self._hits[0])) + 0.05

    def acquire(self) -> None:
        while not self.try_acquire():
            time.sleep(max(0.05, min(self.wait_time(), 60.0)))

    def refund(self) -> None:
        """try_acquire로 잡았지만 실제로 쓰지 않은 슬롯을 되돌려 놓습니다."""
        with self._lock:
            if self._hits:
                self._hits.pop()


class KeyPool:
    """
    여러 개의 API 키를 번갈아 사용합니다.

    · 키가 2개면 분당 처리량이 그대로 2배가 됩니다. (키마다 별도 리미터)
    · 401/403이 난 키는 죽은 것으로 표시하고 더 쓰지 않습니다.
    · 429가 난 키는 잠시 쉬게 하고 다른 키로 넘어갑니다.
    """

    def __init__(self, keys: list[str], rpm: int | None = None,
                 total_rpm: int | None = None, scope: str | None = None) -> None:
        unique: list[str] = []
        for key in keys:
            key = (key or "").strip()
            if key and key not in unique:
                unique.append(key)
        if not unique:
            raise LLMError("API 키가 비어 있습니다.")

        rpm = rpm or config.LLM_RPM
        scope = (scope or config.LLM_RPM_SCOPE).lower()
        self.keys = unique
        self.scope = scope

        # 계정 단위 한도(기본 가정). 키를 늘려도 총량이 안 늘어난다고 보고 막습니다.
        # scope="key" 로 두면 이 상한을 키 개수만큼 곱해 사실상 해제합니다.
        base_total = total_rpm or config.LLM_RPM_TOTAL
        self._total = RateLimiter(base_total * len(unique) if scope == "key" else base_total)
        self._limiters = {key: RateLimiter(rpm) for key in unique}
        self._cooldown: dict[str, float] = {key: 0.0 for key in unique}
        self._dead: set[str] = set()
        self._rejects: dict[str, int] = {}
        self._cursor = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------ 상태
    @property
    def alive(self) -> list[str]:
        return [k for k in self.keys if k not in self._dead]

    def mark_dead(self, key: str) -> None:
        with self._lock:
            self._dead.add(key)
        print(f"[llm] 키 {key[:10]}... 비활성화 (인증 거부). 남은 키 {len(self.alive)}개")

    def mark_rejected(self, key: str, permanent: bool = False) -> None:
        """
        거부당한 키를 처리합니다.

        401은 확실한 인증 실패라 바로 폐기합니다.
        403은 '이 모델에 권한 없음'일 수도 있어서 두 번 연속 맞을 때만 폐기합니다.
        (모델 하나 잘못 골랐다고 멀쩡한 키를 전부 죽이면 안 됩니다)
        """
        if permanent:
            self.mark_dead(key)
            return
        with self._lock:
            self._rejects[key] = self._rejects.get(key, 0) + 1
            count = self._rejects[key]
        if count >= 2:
            self.mark_dead(key)
        else:
            self.cool_down(key, 10.0)
            print(f"[llm] 키 {key[:10]}... 거부됨(403). 모델 권한 문제일 수 있어 보류합니다.")

    def cool_down(self, key: str, seconds: float) -> None:
        with self._lock:
            self._cooldown[key] = time.monotonic() + max(1.0, seconds)

    # ------------------------------------------------------------ 획득
    def acquire(self) -> str:
        """쓸 수 있는 키 하나를 잡아서 돌려줍니다. 없으면 열릴 때까지 기다립니다."""
        while True:
            alive = self.alive
            if not alive:
                raise LLMError("사용 가능한 API 키가 없습니다. 모든 키가 인증에 실패했습니다.")

            now = time.monotonic()
            waits: list[float] = []

            with self._lock:
                offset = self._cursor % len(alive)
                order = alive[offset:] + alive[:offset]
                self._cursor += 1

            # 먼저 계정 전체 한도를 확인합니다. 여기서 막히면 어떤 키를 써도 소용없습니다.
            if not self._total.try_acquire():
                time.sleep(max(0.1, min(self._total.wait_time(), 30.0)))
                continue

            for key in order:
                if self._cooldown.get(key, 0.0) > now:
                    waits.append(self._cooldown[key] - now)
                    continue
                if self._limiters[key].try_acquire():
                    return key
                waits.append(self._limiters[key].wait_time())

            # 계정 슬롯은 썼는데 쓸 키가 없으면 돌려놓고 기다립니다.
            self._total.refund()
            time.sleep(max(0.1, min(min(waits) if waits else 1.0, 30.0)))


def _as_key_list(api_key) -> list[str]:
    """문자열 / 리스트 / 줄바꿈 구분 문자열을 모두 키 목록으로 정규화합니다."""
    if isinstance(api_key, (list, tuple, set)):
        raw = list(api_key)
    else:
        raw = re.split(r"[\r\n,;]+", str(api_key or ""))
    return [str(k).strip() for k in raw if k and str(k).strip()]


# ==================================================================== 입력 포맷
def format_data_for_llm(dialogue_log: list[dict], chat_log: list[dict],
                        peak: dict | None = None, hints: dict | None = None) -> str:
    """LLM이 읽기 좋게 STT와 채팅을 텍스트로 포장합니다."""
    lines: list[str] = []

    if hints and (hints.get("broadcast_title") or hints.get("mood")
                  or hints.get("presence")):
        # 4분 창 하나만 보면 "김재중 외모 어쩌구" 같은 채팅을 무슨 상황인지도 모르고
        # 그대로 옮겨 적습니다. 방송 전체가 뭐 하는 방송인지와 이 시간대 분위기를
        # 알려줘야 (노래방) 같은 맥락을 붙일 수 있습니다.
        lines.append("[맥락]")
        if hints.get("broadcast_title"):
            lines.append(f"- 방송 제목: {hints['broadcast_title']}")
        if hints.get("mood"):
            lines.append(f"- 이 시간대(앞뒤 10분) 채팅에 자주 나온 말: {hints['mood']}")
        for note in hints.get("laugh_notes") or []:
            # "설명" 이라고 부르면 LLM 이 그대로 제목에 옮깁니다. 단서라고 부릅니다.
            lines.append(f"- 이 구간에 시청자가 적어둔 단서(그대로 쓰지 말고 사건으로): \"{note}\"")
        for note in hints.get("presence") or []:
            lines.append(f"- 이 구간에 언급된 사람 — {note}")
        lines.append("- 이 구간이 그 중 어느 대목인지 추론해서 필요하면 (맥락) 으로 붙여.")
        lines.append("")

    if hints:
        lines.append("[기계가 미리 잡아낸 단서]")
        speakers = hints.get("speakers") or {}
        if speakers.get("count"):
            lines.append(f"- 이 구간의 서로 다른 목소리 수: {speakers['count']}명"
                         + ("  (2명 이상이면 합방/손님 가능성 높음)"
                            if speakers["count"] >= 2 else ""))
        if hints.get("arrival_count"):
            lines.append(f"- '누구?/왔네/ㅎㅇ' 류의 등장 반응 채팅: {hints['arrival_count']}건")
        for candidate in hints.get("title_candidates") or []:
            if candidate.get("kind") == "복붙밈":
                lines.append(f"- 시청자 {candidate['authors']}명이 똑같이 친 말: "
                             f"\"{candidate['text']}\"  ← 이 장면의 별명일 가능성 높음")
            else:
                lines.append(f"- 구간에서 가장 내용 있는 채팅: \"{candidate['text']}\"")
        for chat in hints.get("insider_chats") or []:
            who = ("방송인 본인" if chat.get("role") == "streamer" else "매니저(대개 동료 스트리머)")
            lines.append(f"- [{chat.get('time','')}] {who} '{chat.get('author','')}' 가 "
                         f"직접 친 채팅: \"{chat.get('content','')}\"")
        for trigger in hints.get("verbal") or []:
            lines.append(f"- [{trigger['time']}] {trigger['label']} 로 보이는 발언: "
                         f"\"{trigger['quote']}\"")
        lines.append("- 위 단서는 참고용이야. 실제 대사/채팅과 안 맞으면 무시해.")
        lines.append("")

    if peak:
        lines.append(
            f"[분석 구간] {sec_to_hms(peak.get('start_sec', 0))} ~ "
            f"{sec_to_hms(peak.get('end_sec', 0))}  "
            f"(채팅 폭발 지점: {sec_to_hms(peak.get('peak_sec', 0))}, "
            f"평소 대비 {peak.get('spike_ratio', '?')}배)"
        )
        if peak.get("mentions"):
            certainty = "사전 등록된 이름" if peak.get("named") else "추정 이름"
            lines.append(f"[채팅에 나온 다른 스트리머({certainty})] {', '.join(peak['mentions'])}")
        lines.append("")

    lines.append("[STT 음성 기록]")
    if dialogue_log:
        for d in dialogue_log:
            lines.append(f"[{d.get('time') or sec_to_hms(d.get('time_sec'))}] "
                         f"{d.get('speaker', '?')}: {d.get('text', '')}")
    else:
        lines.append("(음성 없음)")

    lines.append("")
    lines.append("[시청자 채팅 기록]")
    if chat_log:
        # ⚠️ 작성자 이름을 같이 주면 제목에 그대로 묻어 나옵니다.
        #    주인장이 결과물에서 두 번 찾아냈습니다:
        #      "다음팟tv: 애기랑 애기엄마 타있는 좌석 다른곳 보냈는데"
        #      "LOWSCREAM 더빙 개잘하시네"   <- 콜론도 없이 붙음
        #    두 번째는 title_style.polish() 의 "닉:" 떼기로도 못 잡습니다.
        #    애초에 안 주는 게 맞습니다. 누가 말했는지가 중요한 스트리머·매니저는
        #    hints 의 insider_chats 로 따로 넘어갑니다.
        for c in chat_log:
            role = str(c.get("role") or "")
            who = ""
            if role and role != "common_user":
                # 방송 주인·매니저·놀러 온 스트리머는 누가 말했는지가 신호입니다.
                who = f"{c.get('author', '')}(방송쪽): "
            lines.append(f"[{c.get('time', '')}] {who}{c.get('content', '')}")
    else:
        lines.append("(채팅 없음)")

    return "\n".join(lines)


# ==================================================================== 호출
# 사고 끄기 설정이 payload 에 넣는 키들. 400 이 오면 이것들만 빼고 다시 묻습니다.
_THINKING_KEYS = ("reasoning_effort", "chat_template_kwargs")


def apply_thinking_mode(payload: dict) -> dict:
    """
    추론형 모델의 '사고 과정'을 끕니다. payload 를 제자리에서 고치고 돌려줍니다.

    두 가지를 같이 넣습니다. 모델마다 먹는 쪽이 달라서인데, 둘을 함께 보내도
    거부당하지 않는 것은 실측으로 확인했습니다(config.LLM_THINKING 주석의 표).
    모르는 키라고 400 을 내는 공급자가 있을 수 있어 _post_with_retry 가
    그때는 이 키들만 빼고 한 번 더 묻습니다.
    """
    if config.LLM_THINKING != "off":
        return payload
    payload["reasoning_effort"] = "none"
    payload["chat_template_kwargs"] = {"thinking": False}
    return payload


def _post_with_retry(url: str, pool: "KeyPool", payload: dict) -> dict[str, Any]:
    last_error: Exception | None = None
    attempts = max(config.LLM_MAX_RETRY, len(pool.keys))

    for attempt in range(attempts):
        key = pool.acquire()                      # RPM 여유가 있는 키를 골라 옴
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            response = requests.post(url, headers=headers, json=payload,
                                     timeout=config.LLM_TIMEOUT)
        except requests.Timeout:
            # NIM 콜드스타트는 40초를 넘기기도 합니다. 재시도하면 대개 붙습니다.
            last_error = LLMError("응답 시간 초과 (모델 콜드스타트일 수 있습니다)")
            continue
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
            continue

        if response.status_code == 200:
            return response.json()

        if response.status_code in (401, 403):
            # ⚠️ 403은 '키가 죽음'과 '이 모델에 접근 권한이 없음'을 구분해주지 않습니다.
            #    NVIDIA는 두 경우 모두 {"status":403,"detail":"Authorization failed"} 를 줍니다.
            #    실측: /v1/models 는 95개를 보여주는데 실제로 호출되는 건 9개뿐이었습니다.
            #    그래서 모델 탓일 수 있는 403으로 멀쩡한 키를 영구 폐기하지 않습니다.
            pool.mark_rejected(key, permanent=(response.status_code == 401))
            model_name = payload.get("model", "?")
            if pool.alive:
                last_error = LLMError(f"HTTP {response.status_code} (키 거부 또는 모델 권한 없음)")
                continue
            raise LLMError(
                f"모든 키가 '{model_name}' 호출을 거부당했습니다(HTTP {response.status_code}).\n"
                "  · 키는 멀쩡한데 그 모델만 안 열린 경우가 많습니다. "
                "다른 모델로 바꿔 보세요.\n"
                "  · 실제로 호출되는 모델 목록은 tools/find_models.py 로 확인할 수 있습니다.\n"
                "  · 키 자체가 만료·소진됐다면 build.nvidia.com에서 새로 발급받아 주세요."
            )

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after else 0.0
            except ValueError:
                delay = 0.0
            pool.cool_down(key, max(delay, 5.0))  # 이 키만 쉬게 하고 다른 키 사용
            last_error = LLMError("HTTP 429 (요청이 너무 잦습니다)")
            continue

        if response.status_code >= 500:
            last_error = LLMError(f"HTTP {response.status_code}")
            time.sleep(2.0 * (attempt + 1))
            continue

        if (response.status_code == 400
                and any(k in payload for k in _THINKING_KEYS)):
            # 사고 끄기 키를 모르는 공급자일 수 있습니다. 그것만 빼고 한 번 더.
            # (느려지더라도 통째로 실패하는 것보다는 낫습니다)
            print("[llm] HTTP 400 - 사고 끄기 설정을 빼고 다시 시도합니다: "
                  f"{response.text[:120]}")
            for k in _THINKING_KEYS:
                payload.pop(k, None)
            last_error = LLMError("HTTP 400 (사고 끄기 설정 거부)")
            continue

        raise LLMError(f"LLM 요청 실패 (HTTP {response.status_code}): {response.text[:200]}")

    raise LLMError(f"LLM 응답을 받지 못했습니다: {last_error}")


def generate_timeline_chapter(api_key: str,
                              dialogue_log: list[dict],
                              chat_log: list[dict],
                              peak: dict | None = None,
                              provider: str = "nvidia",
                              model: str | None = None,
                              hints: dict | None = None) -> list[dict]:
    """
    한 구간에 대한 타임라인 항목들을 생성합니다. (0~3개)

    4분 창 하나에 사건이 둘 이상 들어 있는 일이 흔해서 목록을 돌려줍니다.
    실패하면 빈 목록 (전체 파이프라인은 계속 진행).
    """
    pool = api_key if isinstance(api_key, KeyPool) else KeyPool(_as_key_list(api_key))
    provider_cfg = config.provider_config(provider)
    payload = {
        "model": model or provider_cfg["model"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_data_for_llm(dialogue_log, chat_log, peak, hints)},
        ],
        "temperature": config.LLM_TEMPERATURE,
        "max_tokens": config.LLM_MAX_TOKENS,
        "stream": False,
    }
    apply_thinking_mode(payload)
    data = _post_with_retry(provider_cfg["url"], pool, payload)
    text, finish = _read_choice(data)
    parsed = extract_json_object(text or "")

    if parsed is None:
        # 추론형 모델이 생각만 하다 끝났거나 형식을 어긴 경우.
        # 딱 한 번, 결과만 다시 달라고 짧게 재요청합니다.
        print(f"[llm] JSON 파싱 실패(finish={finish}) → 형식 재요청: {(text or '')[:120]}")
        repair = dict(payload)
        repair["messages"] = payload["messages"] + [
            {"role": "assistant", "content": (text or "")[-1500:]},
            {"role": "user", "content":
                "위 분석의 결론만 JSON 한 줄로 다시 줘. 생각 과정도, 코드펜스도, 설명도 붙이지 마.\n"
                "제목은 사람이 쓰듯이 — 가져온 말이 길면 그대로 둬. 억지로 줄이지 마.\n"
                "'장면·순간·등장·하이라이트' 같은 설명체는 쓰지 마.\n"
                + _REPAIR_FORMAT},
        ]
        repair["temperature"] = 0.2
        try:
            text2, _ = _read_choice(_post_with_retry(provider_cfg["url"], pool, repair))
            parsed = extract_json_object(text2 or "")
        except LLMError as exc:
            print(f"[llm] 재요청 실패: {exc}")

    if parsed is None:
        return []

    return sanitize_chapters(parsed, peak, hints, dialogue_log)


def _as_item_list(parsed: dict) -> list[dict]:
    """
    응답에서 항목 목록을 꺼냅니다.

    items 배열이 정식 형식이지만, 모델이 예전처럼 단일 객체를 그대로 뱉는
    경우도 흔합니다. 형식이 어긋났다고 그 구간을 통째로 버리면 손해라
    둘 다 받아 줍니다.
    """
    items = parsed.get("items")
    if isinstance(items, list):
        return [i for i in items if isinstance(i, dict)]
    if isinstance(items, dict):
        return [items]
    # 옛 형식: {"time": ..., "title": ...}
    if parsed.get("title") is not None or parsed.get("time") is not None:
        return [parsed]
    return []


def sanitize_chapters(parsed: dict, peak: dict | None, hints: dict | None = None,
                      dialogue: list[dict] | None = None) -> list[dict]:
    """
    한 구간의 응답을 검증된 항목 목록으로 바꿉니다.

    한 창(4분)에 사건이 둘 이상 들어 있는 일이 흔합니다. 실측: 정답 99개 중
    79개가 이미 분석 창 안에 있는데 창당 하나만 뽑느라 재현율이 60.6% 에
    묶여 있었습니다. 창 20개가 정답을 2~3개씩 품고 있었습니다.

    시각 처리가 핵심입니다. 첫 항목은 채팅 폭발 지점에 고정하는 기존 규칙을
    그대로 따르고(그게 가장 강한 근거입니다), **두 번째부터는 피크로 설명되지
    않는 사건**이므로 STT 대사 시각을 근거로 삼습니다. 그러지 않으면 전부
    같은 시각이 되어 중복 제거에 먹힙니다.
    """
    rows = _as_item_list(parsed)
    if not rows:
        return []

    out: list[dict] = []
    for index, row in enumerate(rows[:max(1, config.LLM_MAX_ITEMS_PER_WINDOW)]):
        item = sanitize_chapter(row, peak, hints, dialogue,
                                anchor_to_peak=(index == 0))
        if item is None:
            continue
        # 같은 사건을 말만 바꿔 두 번 쓴 경우를 거릅니다.
        #
        # 60초를 기준으로 삼은 근거: 사람이 같은 창 안에 두 줄을 쓴 21쌍의
        # 간격이 중앙값 100초였고, 60초 미만은 2쌍뿐이었습니다. 그보다 붙어
        # 있으면 별개 사건이 아니라 같은 장면을 두 번 쓴 것으로 봅니다.
        if any(abs(item["time_sec"] - kept["time_sec"]) < 60
               or similarity(item["title"], kept["title"]) >= 0.6
               for kept in out):
            continue
        out.append(item)
    return out


def _read_choice(data: dict) -> tuple[str, str]:
    """응답에서 (본문, finish_reason)을 안전하게 꺼냅니다."""
    try:
        choice = data["choices"][0]
    except (KeyError, IndexError, TypeError):
        print(f"[llm] 예상치 못한 응답 구조: {str(data)[:200]}")
        return "", "unknown"

    message = choice.get("message") or {}
    text = message.get("content") or ""
    # 일부 모델은 생각을 별도 필드로 내보냅니다. 본문이 비면 그쪽을 씁니다.
    if not text:
        text = message.get("reasoning_content") or message.get("reasoning") or ""
    return text, str(choice.get("finish_reason") or "")


def _as_int(value, default: int = 0) -> int:
    """외부/LLM에서 온 값을 안전하게 정수로. 못 바꾸면 default."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def evidence_confidence(peak: dict | None, dialogue: list[dict] | None,
                        hints: dict | None) -> float:
    """
    '이 항목을 얼마나 믿을 수 있나'를 **근거로부터** 계산합니다.

    LLM이 스스로 매기는 confidence 는 못 믿습니다. 실측에서 STT가 통째로
    없는 상황인데도 4건 전부 0.8 을 줬습니다. 자기 확신도를 정직하게
    못 매기므로, 실제로 무엇을 근거로 삼았는지를 세어서 대신 씁니다.
    """
    hints = hints if isinstance(hints, dict) else {}
    peak = peak if isinstance(peak, dict) else {}
    score = 0.20                                    # 근거가 아무것도 없을 때의 바닥

    # 아래 가중치는 짐작이 아니라 실측입니다. (2026-08-26)
    # 정답이 있는 영상 4편의 피크 641개를 놓고, 각 신호가 있을 때와 없을 때의
    # '사람이 실제로 찍은 순간일 확률' 차이를 쟀습니다. (기준 적중률 42.4%)
    #
    #     arrival_count>=6   70.2% vs 40.2%   +30.0%p   ← 가장 센 신호
    #     laugh_count>=15    44.8% vs 18.6%   +26.2%p
    #     debut              53.8% vs 42.2%   +11.6%p
    #     insiders 있음      51.5% vs 41.4%   +10.1%p
    #     named              42.3% vs 42.9%    -0.6%p   ← 신호 없음
    #     type=join          42.3% vs 42.8%    -0.5%p   ← 신호 없음
    #
    # 옛 공식은 이걸 거꾸로 쥐고 있었습니다. 아무 신호도 없는 named 에 +0.15 를
    # 주고(피크의 72%가 여기 걸립니다) 가장 센 arrival 에는 +0.05 만 줬습니다.
    # 게다가 has_voice 에 +0.25 를 줬는데, 이제는 모든 구간에 STT 결과가 있어서
    # 상수나 마찬가지입니다. 그 결과 맞은 항목과 틀린 항목의 신뢰도 중앙값이
    # 똑같이 0.65 로 나왔습니다. 즉 신뢰도가 아무것도 구분하지 못했습니다.
    #
    # 새 가중치로는 상위 구간 정밀도가 42.4% → 72.3% 로 갈립니다.
    # 재검증: tools/diagnose_recall.py 와 같은 캐시로 다시 잴 수 있습니다.
    if _as_int(peak.get("arrival_count")) >= config.ARRIVAL_MIN_COUNT:
        score += 0.30                               # 등장 반응이 몰림
    if _as_int(peak.get("laugh_count")) >= config.PEAK_LAUGH_THRESHOLD:
        score += 0.25                               # 웃음이 터짐
    if peak.get("debut"):
        score += 0.15                               # 매니저/방송인 첫 등장
    if hints.get("insider_chats") or peak.get("insiders"):
        score += 0.10                               # 스트리머·매니저가 직접 채팅
    if _as_int(peak.get("chat_volume")) >= 100:
        score += 0.10                               # 채팅량 자체가 많음

    # 아래 둘은 표본이 적어 효과를 따로 재지 못했습니다. 약하게만 반영합니다.
    candidates = hints.get("title_candidates")
    candidates = candidates if isinstance(candidates, list) else []
    if any(isinstance(c, dict) and c.get("kind") == "복붙밈" for c in candidates):
        score += 0.05                               # 시청자가 이름 붙여준 장면
    if hints.get("verbal"):
        score += 0.05                               # 말버릇 트리거가 시각까지 짚어줌

    # 음성이 없으면 '무슨 일이 있었는지'는 결국 추측입니다. 상한을 둡니다.
    if not dialogue:
        score = min(score, 0.55)
    return round(max(0.1, min(1.0, score)), 2)


def _title_source(title: str, hints: dict | None) -> str:
    """제목이 시청자 채팅에서 온 것인지 표시합니다. (UI에서 뱃지로 보여줌)"""
    from modules.utils import similarity
    for candidate in (hints or {}).get("title_candidates") or []:
        if similarity(title, candidate.get("text", "")) >= 0.55:
            return "chat"
    return "ai"


def sanitize_chapter(parsed: dict, peak: dict | None, hints: dict | None = None,
                     dialogue: list[dict] | None = None,
                     anchor_to_peak: bool = True) -> dict | None:
    """
    LLM 출력값을 검증/교정합니다.
      · 제목이 비면 버림
      · 시간이 분석 구간을 벗어나면 피크 시각으로 교정 (환각 방어)

    anchor_to_peak=False 는 '한 창의 두 번째 이후 항목'을 뜻합니다.
    피크(채팅 폭발)는 사건 하나만 설명하므로, 나머지 사건까지 거기로 끌어오면
    전부 같은 시각이 되어 사라집니다. 그 경우엔 STT 대사 시각을 씁니다.
    """
    title = polish(normalize_title(parsed.get("title", "")))
    if not title or title in ("없음", "N/A", "-"):
        return None

    # 말투 규범에서 벗어난 제목은 버리지 않고 표시만 합니다.
    # (틀린 제목이 아니라 '덜 사람 같은' 제목이므로 사용자가 판단할 몫입니다)
    flags = style_flags(title)
    if flags:
        print(f"[llm] 말투 경고 {flags} → {title}")

    chapter_sec, time_source, shift = _resolve_time(
        parsed, peak, hints, dialogue, anchor_to_peak)
    if chapter_sec < 0:
        return None            # 대사로 뒷받침되지 않는 추가 항목

    # LLM이 스스로 매긴 값은 못 믿습니다(실측: STT가 없어도 전부 0.8).
    # 근거로 계산한 값을 쓰되, LLM이 더 낮게 봤다면 그 겸손은 존중합니다.
    try:
        claimed = float(parsed.get("confidence", 1.0))
    except (TypeError, ValueError):
        claimed = 1.0
    confidence = min(evidence_confidence(peak, dialogue, hints), max(0.1, claimed))

    return {
        "time": sec_to_hms(chapter_sec),
        "time_sec": chapter_sec,
        "title": title,
        "type": normalize_type(parsed.get("type")),
        "confidence": round(max(0.0, min(1.0, confidence)), 2),
        "chat_volume": _as_int(peak.get("chat_volume")) if peak else 0,
        "source": _title_source(title, hints),
        "style_flags": flags,
        # 시각을 누가 정했는지 남깁니다. config.LLM_TIME_TRUST_RADIUS_SEC 를
        # 바꿔가며 재실행할 때 이 두 필드로 효과를 잽니다.
        "time_source": time_source,
        "time_shift_sec": shift,
    }


def _snap_to_dialogue(claimed: int, dialogue: list[dict] | None,
                      start: int, end: int, window: int = 45) -> int | None:
    """
    LLM 이 답한 시각을 가장 가까운 STT 대사 시각으로 당깁니다.

    두 번째 이후 항목은 피크로 설명되지 않으므로 근거가 STT 밖에 없습니다.
    그렇다고 LLM 이 부른 초를 그대로 믿으면 환각을 그대로 받는 셈이라,
    '실제로 그 근처에서 누가 말한 시각'으로 맞춥니다. 근처에 대사가 없으면
    지어낸 것으로 보고 None 을 돌려줍니다.
    """
    if not dialogue:
        return None
    best, best_gap = None, window + 1
    for line in dialogue:
        sec = _as_int(line.get("time_sec"), -1)
        if sec < start or sec > end:
            continue
        gap = abs(sec - claimed)
        if gap < best_gap:
            best, best_gap = sec, gap
    return best


def _resolve_time(parsed: dict, peak: dict | None, hints: dict | None,
                  dialogue: list[dict] | None = None,
                  anchor_to_peak: bool = True) -> tuple[int, str, int]:
    """
    항목의 최종 시각을 정합니다. 반환: (초, 근거, 피크로부터의 이동량)

    ⚠️ LLM 이 답한 시각을 그대로 쓰면 안 됩니다.
       정답 4편 실측에서 사람이 찍은 시각은 채팅 폭발 지점 바로 위에 있었습니다
       (중앙값 -3.8초, 앞뒤 51:49). 되찾을 편차가 없는데 LLM 이 구간 안
       아무데나 찍게 두면 재현율만 9%p 깎입니다. config 주석에 표가 있습니다.

    단 그 측정은 '한 창에서 한 항목'을 전제로 합니다. 두 번째 이후 항목은
    애초에 피크가 설명하지 못하는 사건이라 같은 규칙을 적용할 수 없습니다.
    (전부 피크로 끌어오면 시각이 겹쳐 중복 제거에 사라집니다)
    """
    claimed = hms_to_sec(parsed.get("time"))
    if not peak:
        return claimed, "llm", 0

    start = _as_int(peak.get("start_sec"))
    end = _as_int(peak.get("end_sec"), start + config.CHUNK_DURATION_SEC)
    peak_sec = _as_int(peak.get("peak_sec"), start)

    if not anchor_to_peak:
        snapped = _snap_to_dialogue(claimed, dialogue, start, end)
        if snapped is not None:
            return snapped, "dialogue", snapped - peak_sec
        # 대사로 뒷받침되지 않는 두 번째 항목은 근거가 없습니다.
        # 피크로 끌어오면 첫 항목과 겹쳐 어차피 지워지므로 버립니다.
        return -1, "unsupported", 0

    # 말버릇 트리거는 LLM 이 지어낸 게 아니라 우리 코드가 STT 에서 찾은 시각입니다.
    verbal = [v for v in ((hints or {}).get("verbal") or [])
              if isinstance(v, dict) and start <= _as_int(v.get("time_sec"), -1) <= end]

    if not (start <= claimed <= end):
        # 구간을 통째로 벗어난 환각. 트리거가 있으면 거기가 진짜 시작점입니다.
        # (이 갈래는 기존 동작 그대로입니다. 아래 반경 규칙과 달리 측정 대상이
        #  아니었으므로 근거 없이 바꾸지 않았습니다)
        if verbal:
            v_sec = _as_int(verbal[0].get("time_sec"))
            return v_sec, "verbal", v_sec - peak_sec
        return peak_sec, "peak", 0

    # 구간 안이라도 LLM 이 근거 없이 옮긴 것일 수 있습니다.
    # 트리거 바로 옆을 가리켰다면 지어낸 게 아니라 근거를 본 것이므로 존중합니다.
    for v in verbal:
        v_sec = _as_int(v.get("time_sec"))
        if abs(claimed - v_sec) <= _VERBAL_SNAP_SEC:
            return v_sec, "verbal", v_sec - peak_sec

    radius = max(0, config.LLM_TIME_TRUST_RADIUS_SEC)
    if radius and abs(claimed - peak_sec) <= radius:
        return claimed, "llm", claimed - peak_sec

    return peak_sec, "peak", 0


def verify_api_key(api_key, provider: str = "nvidia",
                   model: str | None = None) -> tuple[bool, str]:
    """
    설정창의 '연결 테스트' 버튼용. 키를 여러 개 넣었으면 각각 따로 검사합니다.
    반환: (하나라도 성공했는가, 사람이 읽을 메시지)
    """
    keys = _as_key_list(api_key)
    if not keys:
        return False, "API 키를 입력해 주세요."

    provider_cfg = config.provider_config(provider)
    target_model = model or provider_cfg["model"]
    results: list[str] = []
    alive = 0

    for index, key in enumerate(keys, 1):
        label = f"키{index}" if len(keys) > 1 else "키"
        try:
            response = requests.post(
                provider_cfg["url"],
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"},
                json={
                    "model": target_model,
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                },
                timeout=config.LLM_TIMEOUT,
            )
        except requests.Timeout:
            results.append(f"{label} 시간초과(콜드스타트일 수 있음)")
            continue
        except requests.RequestException as exc:
            results.append(f"{label} 네트워크 오류: {exc}")
            continue

        if response.status_code == 200:
            alive += 1
            results.append(f"{label} 정상")
        elif response.status_code == 401:
            results.append(f"{label} 인증 실패(키가 틀림)")
        elif response.status_code == 403:
            # 키가 죽은 건지 모델이 안 열린 건지 403만으로는 알 수 없습니다.
            # 모델 목록 조회로 갈라봅니다. 목록이 되면 키는 살아 있는 겁니다.
            note = "만료/크레딧 소진"
            try:
                probe = requests.get(
                    provider_cfg["url"].replace("/chat/completions", "/models"),
                    headers={"Authorization": f"Bearer {key}"}, timeout=20)
                if probe.status_code == 200:
                    note = "키는 살아있음 · 이 모델에 접근 권한 없음"
            except requests.RequestException:
                pass
            results.append(f"{label} 거부됨({note})")
        elif response.status_code in (404, 410):
            results.append(f"{label} 모델 없음/내려감")
        else:
            results.append(f"{label} HTTP {response.status_code}")

    head = f"{provider_cfg['label']} · {target_model}"
    if alive and len(keys) > 1:
        return True, f"{head} — 키 {alive}/{len(keys)}개 사용 가능 (" + ", ".join(results) + ")"
    if alive:
        return True, f"{head} 연결 성공"
    return False, f"{head} 실패 — " + ", ".join(results)
