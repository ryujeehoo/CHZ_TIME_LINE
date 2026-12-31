"""
config.py - 치지직 타임라인 엔진 전역 설정

모든 값은 환경변수로 덮어쓸 수 있습니다. (.env 파일 지원)
예) CHZZK_MOCK=1  python main.py   -> GPU 없이 UI 테스트용 가짜 파이프라인 실행
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------- .env 로딩
def _load_dotenv() -> None:
    """python-dotenv가 없어도 동작하도록 자체 구현한 최소 .env 파서."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_bool(key: str, default: bool = False) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


# ---------------------------------------------------------------- 경로
# PyInstaller로 묶였을 때(sys.frozen)는 exe가 놓인 폴더를 기준으로 잡아야
# 임시 오디오/로그가 사용자가 찾을 수 있는 위치에 생성됩니다.
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent

_load_dotenv()

TEMP_DIR = Path(_env_str("CHZZK_TEMP_DIR", str(BASE_DIR / "temp_audio")))
CHUNK_DIR = TEMP_DIR / "chunks"
CACHE_DIR = Path(_env_str("CHZZK_CACHE_DIR", str(BASE_DIR / "cache")))
LOG_DIR = BASE_DIR / "logs"

for _d in (TEMP_DIR, CHUNK_DIR, CACHE_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 서버
APP_VERSION = "2.0.0"
HOST = _env_str("CHZZK_HOST", "127.0.0.1")
PORT = _env_int("CHZZK_PORT", 8000)

# 개발/데모용 가짜 파이프라인. GPU·ffmpeg·API 키 없이 확장 프로그램 UI를 전부 테스트할 수 있습니다.
MOCK_MODE = _env_bool("CHZZK_MOCK", False)

# ---------------------------------------------------------------- 치지직 API
CHZZK_API_BASE = "https://api.chzzk.naver.com"
CHZZK_WEB_BASE = "https://chzzk.naver.com"
USER_AGENT = _env_str(
    "CHZZK_USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
)
# 성인/구독자 전용 VOD 접근 시 필요한 로그인 쿠키 (선택)
CHZZK_NID_AUT = _env_str("CHZZK_NID_AUT", "")
CHZZK_NID_SES = _env_str("CHZZK_NID_SES", "")

CHAT_REQUEST_DELAY = _env_float("CHZZK_CHAT_DELAY", 0.12)   # 매너 타임(초)
CHAT_MAX_PAGES = _env_int("CHZZK_CHAT_MAX_PAGES", 20000)
# 채팅이 중간에서 끊겨도 그대로 진행할지. 기본은 멈춤.
#   갓 올라온 VOD 는 채팅 다시보기가 아직 채워지는 중이라 중간에서 끊깁니다.
#   그걸 모르고 진행하면 없는 구간이 "사건 없음"으로 둔갑합니다. (실측: 16시간
#   방송을 5시간 12분만 받고 88분을 태웠습니다)
ALLOW_PARTIAL_CHAT = _env_bool("CHZZK_ALLOW_PARTIAL_CHAT", False)
CHAT_MAX_RETRY = _env_int("CHZZK_CHAT_MAX_RETRY", 3)
# 도배 방어. 실제 채팅은 평균 3자 안팎이라 120자면 정상 발화는 안 잘립니다.
# (상한이 없으면 1000자 도배 220건이 프롬프트 13만 자로 들어가 컨텍스트가 터집니다)
CHAT_MAX_MESSAGE_LEN = _env_int("CHZZK_CHAT_MAX_MSG_LEN", 120)
CHAT_SLICE_MAX_CHARS = _env_int("CHZZK_CHAT_SLICE_MAX_CHARS", 12000)

# ---------------------------------------------------------------- 피크(Peak) 탐지 전략
# 탐지 민감도. 아래 임계값들을 이 값으로 나눕니다(클수록 많이 잡음).
#
# 2026-09-14 정답 8편(계춘회 7 + 독케익 1)으로 잰 후보 재현율:
#     민감도    1.0    1.3    1.6    2.0    2.5
#     재현율  83.8%  88.6%  93.1%  95.0%  95.8%
#     과잉    2.73배 3.11배 3.57배 3.79배 3.93배
# 8편 전부 단조 증가였고 2.0 에서 거의 평평해집니다. 1.0 은 후보를 11%p 버리고
# 있었습니다. 과잉이 늘면 LLM 호출도 그만큼(약 40%) 늘어 시간이 더 걸립니다.
#
# 2026-12-25 재측정 (tools/baseline.py, 정답 8편 709개, 허용 +-90초):
#     민감도    1.0    1.2    1.5    2.0    2.5    3.0    4.0
#     재현율  88.0%  91.5%  94.9%  97.0%  97.3%  98.3%  98.3%
#     과잉    2.7배  2.9배  3.4배  3.6배  3.6배  3.7배  3.7배
# 위 표는 2.5 에서 끊고 "평평해졌다"고 결론냈는데, 3.0 에 한 계단이 더 있었습니다.
# (상한 400 때와 같은 실수입니다 - 스윕을 끊은 자리를 천장으로 착각했습니다)
# 3.0 에서 포화하고 4.0 은 완전히 같습니다. 2.0 -> 3.0 은 정답 9개를 더 잡는 대신
# 피크가 3.7%만 늘어서, 재현율 우선 원칙상 거의 공짜입니다.
#   # 저쪽 PC 가 2.0 으로 내렸던 값입니다. .env 의 CHZZK_PEAK_SENSITIVITY 가
#      이 기본값을 덮어쓰므로, 양쪽 다 .env 를 확인해야 실제로 적용됩니다.
PEAK_SENSITIVITY = _env_float("CHZZK_PEAK_SENSITIVITY", 3.0)
PEAK_SPIKE_RATIO = _env_float("CHZZK_PEAK_RATIO", 2.5)      # 이동평균 대비 배율
PEAK_MIN_CHATS = _env_int("CHZZK_PEAK_MIN_CHATS", 20)       # 최소 채팅 수(잡음 제거)
PEAK_LAUGH_THRESHOLD = _env_int("CHZZK_PEAK_LAUGH", 15)
PEAK_MENTION_THRESHOLD = _env_int("CHZZK_PEAK_MENTION", 2)
PEAK_MA_WINDOW = _env_int("CHZZK_PEAK_MA_WINDOW", 5)        # 이동평균 창(분)
# ------------------------------------------------------------------
# 이 간격(분) 이내의 피크는 하나로 병합합니다.
#
# 기본값이 4였는데, 이게 재현율의 최대 병목이었습니다. (2026-08-26 실측)
# 사람이 쓴 정답 4편을 보면 항목 간격 중앙값이 3.5~8.3분이고,
# **연속 항목의 26~58%가 4분 이내**입니다. 즉 4분 병합은 사람이 별개로
# 찍는 순간들을 통째로 뭉갭니다.
#
# 낚시방법 편(정답 99개) 단계별 실측:
#     후보 탐지 346개 → 정답 83.8% 커버
#     4분 병합 108개 → 54.5%   (병합에서만 29건 증발)
#     상한 적용 108개 → 54.5%   (상한은 아무 일도 안 함)
#
# 정답 4편 평균 (상한 200, 허용오차 90초):
#     gap=1  피크 198  재현율 79.9%  정밀도 36.8%  F1 50.1%
#     gap=2  피크 160  재현율 68.6%  정밀도 39.3%  F1 49.6%   ← 기본값
#     gap=3  피크 128  재현율 56.2%  정밀도 40.4%  F1 46.6%
#     gap=4  피크 106  재현율 47.4%  정밀도 41.6%  F1 43.9%   (옛 기본값)
#
# 2026-08-31 재측정 — 위 표는 상한 200 에서 잰 것이었습니다.
#
# "상한은 아무 일도 안 한다"고 결론 냈던 게 병합 4분 시절 이야기입니다.
# 그때는 병합에서 이미 108개로 뭉개져 상한 200 에 닿을 일이 없었습니다.
# 병합을 2로 낮추면서 피크가 218개로 늘었고, 그 순간부터 상한이 병목으로
# 바뀌었는데 다시 재지 않았습니다. 조건이 바뀌면 "무관"도 다시 재야 합니다.
#
# 정답 5편 평균 (허용오차 90초) — 병합 × 상한:
#     병합1 상한150  피크 150  후보재현 99.1%  선별재현 64.7%
#     병합1 상한200  피크 200  후보재현 99.1%  선별재현 74.6%
#     병합1 상한300  피크 284  후보재현 99.1%  선별재현 95.3%
#     병합1 상한400  피크 320  후보재현 99.1%  선별재현 99.1%   ← 기본값
#     병합2 상한300  피크 218  후보재현 84.7%  선별재현 84.7%
#     병합3 상한300  피크 166  후보재현 69.6%  선별재현 69.6%
#
# 끝까지 돌린 실측 (14930091 · 정답 96개):
#     병합2 상한200 → 재현율 71.9%  과잉 1.86배
#     병합1 상한400 → 재현율 86.5%  과잉 2.49배
#
# 상한이 커도 짧은 영상에선 걸리지 않습니다. 피크가 그만큼 안 나오니까요.
# 긴 영상에서만 작동하는데, 긴 영상일수록 항목이 더 필요합니다.
# 대신 STT 시간이 피크 수에 비례합니다. (13시간 영상 · 272구간 · 약 40분)
# 재검증: python tools/diagnose_recall.py --video <ID> --truth <정답> --sweep
# ------------------------------------------------------------------
# 섹션(【 】 대문단)은 영상 하나에 LLM 호출 1회뿐이라 토큰을 아낄 이유가 없습니다.
# 추론 모델(gpt-oss-20b)은 187개 목록을 받으면 "Cluster 30" 까지 세다가
# 2,500 토큰을 다 쓰고 JSON 을 시작도 못 합니다. (2026-09-01 실측: finish=length,
# 응답 5,663자가 전부 사고 과정) 그래서 이 호출만 따로 크게 잡습니다.
LLM_SECTION_MAX_TOKENS = _env_int("CHZZK_LLM_SECTION_MAX_TOKENS", 8000)

# 섹션(【 】 큰 제목) 단계만 다른 모델/제공자를 쓰게 하는 손잡이. 비우면 소제목과 같은 모델.
#
# 2026-09-15 실측: 섹션은 gpt-oss-20b 가 못 합니다. 정답 8편 40개 구간으로
#   ① 방송 전체를 한 번에 → 채팅 유무와 무관하게 전부 '저챗'
#   ② 정답 경계를 주고 구간별로 이름만 → 절반쯤 맞지만 실행마다 뒤집힘
#      (SCP 가 1차엔 맞고 2차엔 옆 구간). 근거 없으면 '롤' 을 지어내고,
#      한국 줄임말(데바데·마썸카)은 모르고, 제목의 마지막 게임을 전 구간에 바름
#   ③ "지어내지 마" 를 넣으면 → 정말 다 '저챗'
# 소제목 200번은 이 모델로 충분하지만, 섹션은 방송당 1번이라 강한 모델을 써도
# 비용이 거의 없습니다. 여기에 넣으세요. (worklog/18)
SECTION_LLM_PROVIDER = _env_str("CHZZK_SECTION_PROVIDER", "")
SECTION_LLM_MODEL = _env_str("CHZZK_SECTION_MODEL", "")

PEAK_MERGE_GAP_MIN = _env_int("CHZZK_PEAK_MERGE_GAP", 1)
# LLM/STT 비용 상한. 점수에 조용히 영향을 주므로 민감도를 바꾸면 같이 재야 합니다.
#
# 2026-12-25 정답 9편(709+23=732개)으로 잰 후보 재현율, 민감도 3.0:
#     상한      400     600     800    1200
#     재현율  98.4%   98.6%   98.6%   98.6%     <- 600 에서 포화
#     피크     3031    3086    3086    3086
# 민감도를 2.0 -> 3.0 으로 올리자 데바데와 극기주1일차가 정확히 400 에 걸렸고,
# 데바데는 오히려 95.9% -> 94.5% 로 **떨어졌습니다**. 상한이 좋은 후보를 자른 겁니다.
# 600 으로 올리니 데바데가 97.3% 로 회복(민감도 2.0 때보다도 높음), 최악 편도
# 95.8% -> 96.9% 가 됐습니다. 피크는 1.8%만 늘어납니다.
#   # 이게 이 프로젝트에서 네 번째로 같은 함정입니다 - 한 손잡이를 바꾸면
#      "무관하다"고 판정해 둔 다른 손잡이를 반드시 다시 재야 합니다. (worklog/19)
MAX_PEAKS = _env_int("CHZZK_MAX_PEAKS", 600)

# ------------------------------------------------------------------
# 합방 감지 사전
#
# 현실: 시청자는 정식 이름을 안 씁니다. "뚜띠"가 아니라 "뚜하", "뚜디" 처럼
#       줄임말·애칭으로 부르고, 그마저도 "오 왔네" 한 줄이 전부일 때가 많습니다.
#       그래서 이름 사전은 '별칭까지' 등록해야 실제로 걸립니다.
#
# streamers.txt 로 직접 관리할 수 있습니다. (한 줄에 하나)
#     뚜띠: 뚜하, 뚜디
#     탬탬: 탬탬버린, 탬탬
#     우왁굳            <- 별칭이 없으면 이름만 써도 됩니다
# ------------------------------------------------------------------
DEFAULT_STREAMER_ALIASES: dict[str, list[str]] = {
    "뚜띠": ["뚜띠", "뚜하", "뚜디"],
    "탬탬": ["탬탬", "탬탬버린", "탬버린"],
    "독케익": ["독케익", "독케", "케익"],
    "우왁굳": ["우왁굳", "왁굳", "왁"],
    "아이네": ["아이네", "이네"],
    "징버거": ["징버거", "버거"],
    "릴파": ["릴파"],
    "주르르": ["주르르", "쥬르르", "르르"],
    "고세구": ["고세구", "세구"],
    "비챤": ["비챤", "챤"],
    "풍월량": ["풍월량", "풍월", "월량"],
    "괴물쥐": ["괴물쥐", "괴쥐"],
    "한동숙": ["한동숙", "동숙"],
    "침착맨": ["침착맨", "침착", "이슈"],
    "룩삼": ["룩삼"],
    "서새봄": ["서새봄", "새봄"],
    "케인": ["케인", "케장"],
    "따효니": ["따효니", "따효"],
    "김뿡": ["김뿡", "뿡"],
    "연리": ["연리"],
    "모라라": ["모라라", "모라"],
    "카린": ["카린"],
    "아리사": ["아리사"],
    "에리스": ["에리스"],
    "샤메이": ["샤메이"],
    "만디": ["만디"],
    "지누": ["지누"],
}


def load_streamer_aliases() -> dict[str, list[str]]:
    """
    streamers.txt 가 있으면 그걸 쓰고, 없으면 기본 사전을 씁니다.
    형식:  정식이름: 별칭1, 별칭2
    반환:  {정식이름: [검색할 문자열들]}
    """
    path = BASE_DIR / "streamers.txt"
    if not path.exists():
        return DEFAULT_STREAMER_ALIASES

    table: dict[str, list[str]] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            name, _, rest = line.partition(":")
            aliases = [a.strip() for a in rest.split(",") if a.strip()]
        else:
            name, aliases = line, []
        name = name.strip()
        if not name:
            continue
        # 이름 자체도 검색어에 포함하고, 2글자 미만은 오탐이 심해 제외합니다.
        table[name] = sorted({a for a in [name, *aliases] if len(a) >= 2})
    return table or DEFAULT_STREAMER_ALIASES


LAUGH_PATTERN = r"ㅋ|ㅎ|ㄷㄷ|ㄹㅈㄷ|레전드|미쳤|오지|대박|와[ㅏ아]*|헐|실화|소름|개웃|찢었"

# 누군가 방송에 등장했을 때 시청자가 치는 '짧고 정보 없는' 반응들.
# 실제 채팅은 "뚜띠 난입ㅋㅋ" 이 아니라 "오 왔네", "누구임?", "ㅎㅇ" 가 전부입니다.
# 한 줄만으로는 의미가 없고, 이런 말이 '동시에 몰릴 때' 합방 신호가 됩니다.
ARRIVAL_PATTERN = (
    r"누구|뉘신|왔[다네어]|오셨|온다|들어왔|입장|난입|ㅎㅇ|하이|안녕|"
    r"목소리|소리\s*나|뒤에\s*누|옆에\s*누|또\s*누|어\?|엇|헉"
)
# 등장 반응이 이 비율 이상 몰리면 '누가 왔다'로 판단합니다. (분당 채팅 대비)
ARRIVAL_RATIO_THRESHOLD = _env_float("CHZZK_ARRIVAL_RATIO", 0.18)
ARRIVAL_MIN_COUNT = _env_int("CHZZK_ARRIVAL_MIN", 6)

# ---------------------------------------------------------------- STT (WhisperX)
WHISPER_MODEL = _env_str("CHZZK_WHISPER_MODEL", "large-v2")   # medium 으로 낮추면 2배 빠름
WHISPER_LANGUAGE = _env_str("CHZZK_WHISPER_LANG", "ko")
# ------------------------------------------------------------------
# 컴퓨터를 독차지하지 않게 하는 손잡이들.
#
# 2026-12-31: 음성 분석이 GPU 100%, VRAM 11.5/12.3GB 를 쓰는 바람에 주인장
# 컴퓨터가 렉이 걸렸습니다. 다른 작업을 하면서 돌릴 수 있어야 합니다.
#
#   GPU_MEMORY_FRACTION  이 프로세스가 쓸 VRAM 상한 (0.0~1.0, 0이면 제한 없음)
#                        0.7 이면 12.3GB 중 8.6GB 까지만 씁니다.
#                        모자라면 batch_size 가 알아서 내려갑니다.
#   LOW_PRIORITY         프로세스 우선순위를 낮춥니다. 화면이 버벅이는 것은
#                        대개 CPU 경쟁 탓이라 이쪽이 체감에 더 큽니다.
#
# 둘 다 켜면 음성 분석 자체는 조금 느려지지만, 돌리는 동안 컴퓨터를 쓸 수
# 있습니다. 밤새 돌릴 때는 .env 에서 꺼도 됩니다.
# ------------------------------------------------------------------
GPU_MEMORY_FRACTION = _env_float("CHZZK_GPU_FRACTION", 0.7)
LOW_PRIORITY = _env_bool("CHZZK_LOW_PRIORITY", True)

WHISPER_BATCH_SIZE = _env_int("CHZZK_WHISPER_BATCH", 4)       # VRAM 부족 시 자동으로 더 낮춥니다
WHISPER_COMPUTE_TYPE = _env_str("CHZZK_COMPUTE_TYPE", "")     # 비우면 자동 선택
# ------------------------------------------------------------------
# 채팅만 모드 - 오디오와 음성 분석을 통째로 건너뜁니다.
#
# 2026-12-31 실측: 사람이 쓴 정답 제목의 근거가 어디에 있는지 쟀더니
# (tools/source_of_titles.py, 정답 4편 371개)
#
#     채팅에 근거가 있는 제목   68.2%
#     음성에 근거가 있는 제목   41.2%
#     음성에만 있는 제목        11.9%   <- 끄면 잃는 몫
#     양쪽 다 없는 제목         19.9%   <- 화면을 봐야 아는 것
#
# 고유명사는 채팅 쪽이 압도적입니다("계토 스구루", "상탈 펩" 은 채팅에
# 그대로 있고 음성 점수는 0.00). STT 가 고유명사를 못 알아듣기 때문입니다.
#
# 음성 분석이 파이프라인 시간의 78% 인데 고유 기여는 12% 라서, 먼저 채팅만
# 으로 한 번 뽑고 안 풀린 구간만 음성으로 보강하는 편이 낫습니다.
#
#   6시간 방송 기준: 채팅45초 + 오디오90초 + 음성32분 + 소제목7분 = 41분
#                 -> 채팅45초 +                    소제목7분 =  8분
#
# 발화 없이 채팅만 줘도 LLM 이 제목을 만드는 것은 확인했습니다
# (14865344 8구간 8/8 성공, 구간당 1.6초).
# ------------------------------------------------------------------
SKIP_STT = _env_bool("CHZZK_SKIP_STT", False)

ENABLE_DIARIZATION = _env_bool("CHZZK_DIARIZATION", True)     # 화자 분리 (HF 토큰 필요)
HF_TOKEN = _env_str("HF_TOKEN", "") or _env_str("HUGGINGFACE_TOKEN", "")

CHUNK_LEAD_SEC = _env_int("CHZZK_CHUNK_LEAD", 60)             # 피크 이전 여유
CHUNK_DURATION_SEC = _env_int("CHZZK_CHUNK_DURATION", 240)    # 분석 길이(총 4분)

# 겹치는 구간을 한 덩어리로 묶어 한 번만 전사할 때, 한 덩어리의 최대 길이.
#   구간이 4분인데 병합간격이 1분이라 2분 간격 피크 둘이 각각 4분씩 떠서
#   2분이 겹칩니다. 2026-12-29 정답 10편(방송 110시간)으로 재니:
#       전사한 오디오 207.5시간 / 방송 110.2시간 = 1.88배
#       구간 합집합은 109.7시간 = 방송의 99%
#   즉 '채팅으로 자리를 찍어 조금만 전사한다'는 설계의 장점이 사라지고,
#   전체를 다 듣고 그 위에 88%를 덤으로 더 듣고 있었습니다.
#   겹친 것만 빼면 STT 가 47% 줄어듭니다(정보 손실 0).
#   덩어리가 너무 길면 한 번에 메모리에 올릴 오디오가 커지므로 상한을 둡니다.
STT_BLOCK_MAX_SEC = _env_int("CHZZK_STT_BLOCK_MAX", 1800)     # 30분

# LLM 이 답한 시각을 얼마나 믿을 것인가 (피크 시각 기준 허용 반경, 초).
# 0 이면 LLM 의 시각을 무시하고 항상 채팅 폭발 지점을 씁니다.
#
# ⚠️ 예전에는 분석 구간(피크-60초 ~ +180초) 안이기만 하면 LLM 시각을 그대로 썼습니다.
#    그 자유가 재현율을 통째로 깎고 있었습니다. 정답 4편으로 측정한 결과:
#
#      반경    호그와트  데바데  4주년  낚시   평균
#        0초     81.5%  69.9%  77.0%  70.7%  74.8%   ← 기본값
#       30초     79.4%  68.4%  76.2%  69.2%  73.3%
#       60초     78.2%  66.7%  76.3%  67.4%  72.1%
#      구간자유   71.7%  62.3%  67.9%  60.8%  65.7%   ← 옛 동작
#
#    단조 감소입니다. 자유를 줄수록 손해라 0 을 골랐습니다.
#    이유: 사람이 찍은 정답은 채팅 폭발 지점 바로 위에 있습니다.
#    (정답 - 피크) 중앙값 -3.8초, 앞선 경우 51% / 뒤선 경우 49% 로 완전히 대칭이라
#    되찾을 체계적 편차 자체가 없습니다. LLM 이 시각을 옮기면 그냥 잡음입니다.
#
#    다만 STT 를 읽은 LLM 이 사건의 진짜 시작점을 더 잘 안다는 가설은 아직
#    반증되지 않았습니다(위 표는 'LLM 이 반경 안에서 무작위'라는 최악 가정입니다).
#    STT 캐시가 있으니 GPU 머신에서 이 값만 바꿔 재실행하면 싸게 판별됩니다.
#    결과 항목의 time_source / time_shift_sec 필드가 그 판별용 기록입니다.
LLM_TIME_TRUST_RADIUS_SEC = _env_int("CHZZK_TIME_TRUST_RADIUS", 0)

# ---------------------------------------------------------------- LLM
# ------------------------------------------------------------------
# 기본 모델은 tools/find_models.py 로 **실측해서** 정했습니다.
# (NVIDIA 카탈로그 95개 중 채팅 가능 후보 26개를 실제 호출한 결과)
#
#   모델                                        점수  응답    비고
#   openai/gpt-oss-20b                           99   1.9초
#   meta/llama-3.1-70b-instruct                  98   2.5초  ← 기본값
#   meta/llama-3.1-8b-instruct                   98   2.5초  가장 가벼움
#   nvidia/llama-3.3-nemotron-super-49b-v1       98   2.7초
#   minimaxai/minimax-m3                         97   3.3초
#   google/gemma-4-31b-it                        90  59.7초  느림
#   deepseek-ai/deepseek-v4-flash-0731           90  64.7초  느림
#   moonshotai/kimi-k3                           90  81.2초  느림
#
# 404가 나는 모델이 많습니다. 카탈로그(/v1/models)는 인증 없이도 열리는
# 공개 목록이라 "있다=쓸 수 있다"가 아닙니다. 반드시 find_models.py로 확인하세요.
# nemotron-3 계열은 추론 텍스트를 길게 뱉어 JSON을 자주 어깁니다.
# ------------------------------------------------------------------
LLM_PROVIDERS = {
    "nvidia": {
        "url": "https://integrate.api.nvidia.com/v1/chat/completions",
        # ⚠️ /v1/models 목록에 있다고 호출까지 되는 게 아닙니다. 무료 티어는 일부만 열립니다.
        #    실측으로 호출까지 확인된 모델만 기본값으로 씁니다. (tools/find_models.py)
        #
        # 2026-09-14 실측: meta/llama-3.3-70b-instruct 는 2026-08-26 부로 서비스 종료
        #   (HTTP 410 Gone). 아래 주석들이 "기본 모델인 gpt-oss-20b" 라고 쓰고 있었는데
        #   실제 값은 죽은 llama 였습니다. 같은 날 gpt-oss-120b · llama-3.1-70b ·
        #   llama-4-maverick · qwen3-next-80b · nemotron-super-49b 도 전부 410 이었고,
        #   gpt-oss-20b 만 호출이 됐습니다.
        # 2026-12-23 실측: gpt-oss-20b 도 2026-11-18 부로 서비스 종료(410 Gone).
        #   카탈로그가 95개 → 33개로 통째로 갈렸습니다. 그날 호출까지 된 건
        #   nemotron-3-ultra-550b-a55b 하나뿐이었습니다. (1.4초, 한국어 정상)
        #   lightning-30b · qwen4-35b · nemotron-3-nano 는 응답이 비어서 오고,
        #   gemma-3-12b/4b 는 404 입니다.
        #
        # ⚠️ 모델은 주기적으로 죽습니다. "키가 죽었다"로 오진하기 쉬운데,
        #    모든 모델이 한꺼번에 실패하면 그건 키 문제입니다. 하나만 실패하면
        #    모델 문제입니다. 상태코드를 보세요 - 410 Gone 이면 서비스 종료입니다.
        # 2026-12-29 실측: lightning-30b-a3b 는 사고만 끄면 1.4초입니다.
        #   ultra-550b 는 80초라 198구간이면 그것만으로 4시간이 넘습니다.
        #   (사고 끄기는 LLM_THINKING 주석의 표를 보세요)
        #
        #    .env 의 CHZZK_NVIDIA_MODEL 이 이 기본값을 덮어씁니다. 거기 죽은 모델이
        #    박혀 있으면 코드를 고쳐도 소용없습니다. 그쪽을 먼저 보세요.
        "model": _env_str("CHZZK_NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        "label": "NVIDIA NIM",
    },
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "model": _env_str("CHZZK_OPENAI_MODEL", "gpt-4o-mini"),
        "label": "OpenAI",
    },
    "deepseek": {
        "url": "https://api.deepseek.com/v1/chat/completions",
        "model": _env_str("CHZZK_DEEPSEEK_MODEL", "deepseek-chat"),
        "label": "DeepSeek",
    },
}
DEFAULT_PROVIDER = _env_str("CHZZK_LLM_PROVIDER", "nvidia")
LLM_TEMPERATURE = _env_float("CHZZK_LLM_TEMP", 0.7)
# 추론형 모델(nemotron 등)은 답 앞에 생각을 길게 늘어놓습니다.
# 여기서 잘리면 정작 JSON을 못 뱉고 끝나므로 넉넉히 잡습니다.
# ------------------------------------------------------------------
# 900 이었는데, 그게 결과를 갉아먹고 있었습니다. (2026-08-26 실측)
#
# 기본 모델인 openai/gpt-oss-20b 는 추론형이라 JSON 앞에 생각을 길게 씁니다.
# ("We need to produce a JSON with time, title, type, confidence...")
# 한 구간에 실제로 1,333 토큰을 썼는데 한도가 900 이라 답을 뱉기도 전에
# 잘렸습니다(finish=length). 그러면 JSON 파싱이 실패하고 형식 재요청이
# 한 번 더 나갑니다.
#
#     max_tokens=900   finish=length  파싱 실패 → 재요청
#     max_tokens=2500  finish=stop    파싱 성공
#
# 실측 재생에서 158구간 중 68%가 이 재요청 경로를 탔습니다. 호출 수가 두 배가
# 되니 분당 요청 상한에 그만큼 더 걸려 느려지고, 재요청마저 실패하면 그 구간은
# 통째로 사라집니다. 넉넉히 잡는 편이 모든 면에서 낫습니다.
# (출력 토큰은 상한일 뿐이라 짧게 끝나면 그만큼만 씁니다)
# ------------------------------------------------------------------
# ------------------------------------------------------------------
# 추론형 모델의 '사고 과정'을 끕니다.
#
# 2026-12-29 실측 (nemotron-3.5-lightning-30b-a3b, 실제 구간 프롬프트 8,398자):
#
#     방법                                  평균초   JSON   출력토큰
#     chat_template_kwargs thinking=false     1.4   2/2       39
#     reasoning_effort=none                   1.4   2/2       41
#     (둘 다 함께)                             1.4   2/2       39   ← 채택
#     system 앞 "detailed thinking off"      56.3   0/2     2500
#     system 뒤 "/no_think"                  70.5   1/2     2500
#     아무것도 안 함                          82.4   0/2     2500
#     max_tokens 를 4000 으로 올림           139.4   1/2     4000
#
# 끄기 전에는 호출마다 영어로 사고 과정을 쓰다가 max_tokens 에서 잘렸습니다
# (finish=length). JSON 이 안 나오니 재요청을 하고, 재요청도 같은 이유로
# 실패해서 제목 자리에 빈 값이나 프롬프트의 예시 문구가 그대로 남았습니다.
#
#   16889956 실측(끄기 전): 198구간 · 재요청 163회 · LLM 단계 163분
#                           결과 128개 중 80개가 빈 제목, 19개가 예시 복사
#
# ⚠️ 토큰을 늘리는 건 처방이 아닙니다. 사고할 공간을 더 주는 꼴이라
#    139초로 오히려 느려졌습니다. 위 표가 그 근거입니다.
#
# "on" 으로 두면 끄지 않습니다. 사고가 필요한 모델로 갈아탈 때만 쓰세요.
# ------------------------------------------------------------------
LLM_THINKING = _env_str("CHZZK_LLM_THINKING", "off").strip().lower()

LLM_MAX_TOKENS = _env_int("CHZZK_LLM_MAX_TOKENS", 2500)

# ------------------------------------------------------------------
# 4분 창 하나에서 뽑을 타임라인 항목 수의 상한.
#
# 1보다 크게 두면 재현율은 오르지만 F1 은 떨어집니다. 실측(낚시방법 편):
#
#     상한   항목수   재현율   정밀도    F1
#      1      147    60.6%   40.8%  48.8%   ← 기본값
#      3      213    69.7%   32.4%  44.2%
#      3*     190    64.6%   33.7%  44.3%   (* 프롬프트·간격을 조인 버전)
#
# 창 하나에 정답이 둘 이상 든 경우가 실제로 있고(158창 중 20창), 정답의
# 79.8% 가 이미 분석 창 안에 들어와 있으므로 이론상 재현율 상한은 79.8% 입니다.
# 그런데 LLM 이 그 판단을 못 합니다. 사람은 창의 12.7% 에서만 두 줄을 쓰는데
# LLM 은 53% 에서 두 줄을 썼습니다. "8개 중 7개는 한 줄" 이라고 못박고 간격
# 기준을 60초로 올려도 과잉이 남습니다.
#
# 재현율이 정밀도보다 중요하면(예: 초안을 넓게 뽑아 사람이 지우는 방식)
# CHZZK_LLM_MAX_ITEMS=3 으로 올리세요. 지울 줄이 1.4배로 늘어납니다.
# ------------------------------------------------------------------
LLM_MAX_ITEMS_PER_WINDOW = max(1, _env_int("CHZZK_LLM_MAX_ITEMS", 1))
# NVIDIA NIM은 모델이 잠들어 있으면 첫 호출에 40초 이상 걸립니다(콜드스타트).
# 너무 짧게 잡으면 멀쩡한 모델을 실패로 처리하게 됩니다.
LLM_TIMEOUT = _env_int("CHZZK_LLM_TIMEOUT", 150)
LLM_MAX_RETRY = _env_int("CHZZK_LLM_RETRY", 3)
# ------------------------------------------------------------------
# 분당 요청 수(RPM) 제한
#
# build.nvidia.com 은 "Your API Rate Limit: Up to 40 rpm" 을 **계정 정보 아래**에
# 표시합니다. 즉 한도가 키 단위인지 계정 단위인지 문서상 확실하지 않습니다.
#   · 계정 단위라면 → 키를 여러 개 만들어도 총량은 그대로입니다.
#   · 키 단위라면   → 키 개수만큼 늘어납니다.
#
# 확인 전까지는 **계정 단위로 가정**하는 게 안전합니다. (429를 맞으면 그 구간
# 소제목이 통째로 날아가므로, 조금 느린 편이 훨씬 낫습니다)
# 실제로 어느 쪽인지는 아래로 직접 측정할 수 있습니다.
#     python tools/check_rpm.py
# 키 단위로 확인됐다면 CHZZK_LLM_RPM_SCOPE=key 로 바꾸세요.
# ------------------------------------------------------------------
LLM_RPM = _env_int("CHZZK_LLM_RPM", 30)              # 키 하나당 상한
LLM_RPM_TOTAL = _env_int("CHZZK_LLM_RPM_TOTAL", 30)  # 계정 전체 상한
# "account"(기본, 안전) | "key"(키 단위 한도가 확인된 경우)
LLM_RPM_SCOPE = _env_str("CHZZK_LLM_RPM_SCOPE", "account").strip().lower()
# 동시 호출 수. RPM이 낮으면 많이 띄워봐야 리미터에서 줄서기만 하므로 2가 적절합니다.
LLM_CONCURRENCY = _env_int("CHZZK_LLM_CONCURRENCY", 2)

# ---------------------------------------------------------------- 정리(Clean-up)
DELETE_AUDIO_AFTER = _env_bool("CHZZK_DELETE_AUDIO", True)
KEEP_TASK_HISTORY = _env_int("CHZZK_TASK_HISTORY", 20)


def provider_config(name: str) -> dict:
    return LLM_PROVIDERS.get((name or "").lower(), LLM_PROVIDERS[DEFAULT_PROVIDER])
