"""
utils.py - 프로젝트 전역에서 쓰는 순수 함수 모음

외부 의존성이 없으므로 테스트가 쉽고, PyInstaller 패키징에도 안전합니다.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import Any, Iterable

# ------------------------------------------------------------------ 시간 변환
def sec_to_hms(seconds: float | int | None) -> str:
    """초 -> 'HH:MM:SS'. 음수/None은 00:00:00으로 정규화합니다."""
    try:
        total = int(max(0, float(seconds or 0)))
    except (TypeError, ValueError):
        return "00:00:00"
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def hms_to_sec(text: str | int | float | None) -> int:
    """'HH:MM:SS' / 'MM:SS' / '90' -> 초. 파싱 실패 시 0."""
    if text is None:
        return 0
    if isinstance(text, (int, float)):
        return int(max(0, text))

    cleaned = str(text).strip()
    if not cleaned:
        return 0

    # "1시간 24분 15초" 같은 한국어 표기도 흡수
    kor = re.match(r"^(?:(\d+)\s*시간)?\s*(?:(\d+)\s*분)?\s*(?:(\d+)\s*초)?$", cleaned)
    if kor and any(kor.groups()):
        h, m, s = (int(g or 0) for g in kor.groups())
        return h * 3600 + m * 60 + s

    parts = cleaned.split(":")
    try:
        nums = [int(float(p)) for p in parts]
    except ValueError:
        return 0

    if len(nums) == 3:
        h, m, s = nums
    elif len(nums) == 2:
        h, m, s = 0, nums[0], nums[1]
    elif len(nums) == 1:
        h, m, s = 0, 0, nums[0]
    else:
        return 0
    return max(0, h * 3600 + m * 60 + s)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# ------------------------------------------------------------------ JSON 추출
def extract_json_object(text: str) -> dict[str, Any] | None:
    """
    LLM 응답에서 첫 번째 완전한 JSON 오브젝트를 뽑아냅니다.

    ```json ... ``` 펜스, 앞뒤 잡담, 중첩 중괄호, 문자열 안의 중괄호까지
    모두 견디도록 괄호 균형을 직접 세는 방식으로 구현했습니다.
    """
    if not text:
        return None

    # 추론형 모델의 <think>...</think> 블록을 먼저 걷어냅니다.
    # (그 안에 예시 JSON이 들어 있어 엉뚱한 값을 집어올 수 있습니다)
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"^.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)

    # 코드펜스 제거
    fenced = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)

    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:idx + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break            # 이 후보는 실패 -> 다음 '{' 부터 재시도
                    if isinstance(parsed, dict):
                        return parsed
                    break
        start = text.find("{", start + 1)
    return None


# ------------------------------------------------------------------ 텍스트 정리
_WHITESPACE = re.compile(r"\s+")


def normalize_title(title: str, max_len: int = 60) -> str:
    """LLM이 뱉은 제목의 따옴표/개행/과도한 길이를 정리합니다."""
    if not title:
        return ""
    cleaned = _WHITESPACE.sub(" ", str(title)).strip()
    cleaned = cleaned.strip("\"'`“”‘’ ")
    cleaned = re.sub(r"^(제목|title)\s*[:：]\s*", "", cleaned, flags=re.IGNORECASE)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def _grams(s: str) -> set[str]:
    s = re.sub(r"[^0-9A-Za-z가-힣]", "", s or "")
    return {s[i:i + 2] for i in range(len(s) - 1)} or ({s} if s else set())


def similarity(a: str, b: str) -> float:
    """제목 중복 제거용 간단한 문자 bigram 자카드 유사도 (0.0 ~ 1.0)."""
    ga, gb = _grams(a), _grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def containment(a: str, b: str) -> float:
    """
    짧은 쪽이 긴 쪽에 얼마나 들어있는지 (0.0 ~ 1.0).

    자카드는 한쪽이 길면 분모가 같이 커져서 '포함'을 놓칩니다. 제목을 슬래시로
    여러 화제를 잇게 한 뒤로 이게 실제로 샜습니다.

      실측 (극기주1일차):
        01:27  인간 진주 그거 편도가 가끔씩 주는 간식 아님? / 가짜사랑 열창 / 굿즈나 사라고
        01:29  인간 진주 그거 편도가 가끔씩 주는 간식 아님?
      뒤엣것이 앞엣것에 통째로 들어있는데 자카드는 0.56 이라 기준 0.72 를
      넘지 못했고, 둘 다 살아남았습니다.
    """
    ga, gb = _grams(a), _grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / min(len(ga), len(gb))


# 제목이 비슷하다고 지우는 건 '같은 사건을 두 번 뽑았을 때'만 옳습니다.
# 몇 시간 떨어진 항목까지 제목만 보고 지우면 멀쩡한 정답이 날아갑니다.
# 실측: 낚시 방송의 'vs 참치'와 'vs 거대 피라냐'는 4시간 떨어진 별개 사건인데
#       서로를 지웠습니다. 사람이 쓴 정답 4편 366건을 그대로 통과시켜 보면
#       전역 비교는 97.0%, 10분 창 비교는 97.5% 가 살아남습니다.
TITLE_DUP_WINDOW_SEC = 600
# 포함 판정을 적용할 최소 길이(문자 bigram 수). 약 9글자.
#   이보다 짧은 제목은 우연한 포함이 잦아서, 지우기보다 남기는 쪽을 택합니다.
DUP_MIN_GRAMS = 8


def dedupe_timeline(items: list[dict], min_gap_sec: int = 60,
                    title_threshold: float = 0.72,
                    title_window_sec: int = TITLE_DUP_WINDOW_SEC,
                    containment_threshold: float = 0.85) -> list[dict]:
    """
    시간이 너무 가깝거나, 가까운 시간대에 제목이 거의 같은 항목을 제거합니다.
    (LLM이 인접 구간에서 같은 사건을 두 번 뽑는 경우 방어)
    """
    result: list[dict] = []
    for item in sorted(items, key=lambda x: hms_to_sec(x.get("time"))):
        sec = hms_to_sec(item.get("time"))
        duplicated = False
        for kept in result:
            gap = abs(hms_to_sec(kept.get("time")) - sec)
            if gap < min_gap_sec:
                duplicated = True
                break
            if gap > title_window_sec:
                continue
            kept_title, item_title = kept.get("title", ""), item.get("title", "")
            if similarity(kept_title, item_title) >= title_threshold:
                duplicated = True
                break
            # 한쪽이 다른 쪽에 통째로 들어있으면 같은 사건을 또 뽑은 것입니다.
            # (자카드만으로는 긴 제목에 묻혀 안 걸립니다 - containment 주석 참고)
            #
            # 다만 짧은 제목은 우연히 긴 제목 안에 들어가기 쉽습니다. 이 프로젝트는
            # '과잉 생성보다 누락이 더 나쁘다'가 원칙이라, 애매하면 남깁니다.
            # 그래서 짧은 쪽이 일정 길이는 돼야 포함으로 지웁니다.
            if (min(len(_grams(kept_title)), len(_grams(item_title)))
                    >= DUP_MIN_GRAMS
                    and containment(kept_title, item_title) >= containment_threshold):
                duplicated = True
                break
        if not duplicated:
            result.append(item)
    return result


# ------------------------------------------------------------------ 외부 도구
def find_ffmpeg() -> str | None:
    """PATH에서 ffmpeg 실행 파일을 찾습니다. 없으면 None."""
    return shutil.which("ffmpeg")


def ffmpeg_available() -> bool:
    exe = find_ffmpeg()
    if not exe:
        return False
    try:
        subprocess.run([exe, "-version"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=10, check=True,
                       creationflags=_no_window_flag())
        return True
    except Exception:
        return False


def _no_window_flag() -> int:
    """Windows에서 서브프로세스 콘솔창이 깜빡이지 않도록."""
    import sys
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def parse_video_no(vod_url_or_id: str) -> str | None:
    """
    'https://chzzk.naver.com/video/1234567?xx=1' -> '1234567'
    숫자만 들어와도 그대로 통과시킵니다.
    """
    if not vod_url_or_id:
        return None
    text = str(vod_url_or_id).strip()
    if text.isdigit():
        return text
    match = re.search(r"/video/(\d+)", text)
    if match:
        return match.group(1)
    # 쿼리스트링만 남은 경우 대비
    match = re.search(r"(?:videoNo|video_no)=(\d+)", text)
    return match.group(1) if match else None


def chunked(seq: Iterable, size: int):
    """리스트를 size 단위로 잘라 순회합니다."""
    bucket = []
    for item in seq:
        bucket.append(item)
        if len(bucket) >= size:
            yield bucket
            bucket = []
    if bucket:
        yield bucket


TYPE_META = {
    "join":          {"icon": "🚪", "label": "합방/난입"},
    "member_join":   {"icon": "🚪", "label": "합방/난입"},
    "topic_change":  {"icon": "🎮", "label": "주제 전환"},
    "highlight":     {"icon": "🔥", "label": "텐션 폭발"},
    "funny":         {"icon": "😂", "label": "웃음 포인트"},
    "donation":      {"icon": "💸", "label": "후원/이벤트"},
}


def normalize_type(value) -> str:
    # LLM은 type 에 숫자·리스트·None 을 넣기도 합니다. 실측으로 확인했습니다.
    # 여기서 죽으면 그 구간의 타임라인 항목이 통째로 날아갑니다.
    if not isinstance(value, str):
        value = "" if value is None else str(value)
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    if key in TYPE_META:
        return "join" if key == "member_join" else key
    return "highlight"
