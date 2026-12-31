"""
chat_crawler.py - [1단계 뇌] 치지직 VOD 채팅 수집 + 피크(Peak) 구간 탐지

핵심 전략:
  12시간짜리 영상을 통째로 AI에 넣으면 비용/시간이 폭발하므로,
  "채팅이 평소보다 폭발한 순간"만 수학적으로 골라내어 그 구간만 정밀 분석합니다.

pandas 없이 순수 파이썬으로 통계를 계산합니다.
(PyInstaller 용량 절감 + 설치 실패 리스크 감소)
"""
from __future__ import annotations

import bisect
import json
import re
import time
from typing import Callable

import requests

import config
from modules.chzzk_api import create_session
from modules.utils import sec_to_hms

ProgressFn = Callable[[str, float], None]


def _noop(_message: str, _ratio: float) -> None:
    pass


# ==================================================================== 수집
# 마지막 수집의 결말. 호출한 쪽이 "끝까지 받았는지" 확인할 수 있어야 합니다.
#   # 2026-12-25: 16시간 VOD 를 5시간 12분만 받고도 "수집 완료"를 찍었습니다.
#      루프의 탈출구가 6개인데 전부 같은 완료 메시지로 빠져나와서, 뒤의 단계는
#      채팅이 통째로 다 있는 줄 알고 10시간 42분을 없는 셈 쳤습니다.
#      그래서 '왜 끝났는지'와 '어디까지 받았는지'를 남깁니다.
LAST_REPORT: dict = {}

# 커버리지가 이 비율에 못 미치면 중간에 끊긴 것으로 봅니다.
# (채팅이 방송 맨 끝까지 꽉 차는 일은 드물어서 1.0 으로 두면 멀쩡한 수집도 걸립니다)
COVERAGE_OK_RATIO = 0.95


def fetch_chzzk_chat(video_no: str,
                     duration_sec: int = 0,
                     progress: ProgressFn | None = None,
                     should_cancel: Callable[[], bool] | None = None) -> list[dict]:
    """
    치지직 다시보기 채팅을 처음부터 끝까지 수집합니다.

    페이징은 playerMessageTime(영상 재생 위치, ms) 커서 방식입니다.
      GET /service/v1/videos/{videoNo}/chats?playerMessageTime={ms}
    응답의 content.nextPlayerMessageTime 이 다음 커서이며, None이면 종료입니다.

    ⚠️ previousVideoChatSize 를 같이 보내면 서버가 400("잘못된 값을 입력했습니다")을
       돌려줍니다. 실측으로 확인했습니다. 파라미터는 playerMessageTime 하나만 보냅니다.
    """
    progress = progress or _noop
    should_cancel = should_cancel or (lambda: False)

    session = create_session()
    url = f"{config.CHZZK_API_BASE}/service/v1/videos/{video_no}/chats"

    chat_log: list[dict] = []
    seen: set[tuple] = set()
    cursor = 0
    pages = 0
    attempts = 0
    consecutive_errors = 0
    stop_reason = "페이지 상한"

    # ⚠️ pages 는 '성공한 페이지'만 세므로 재시도 경로에서는 늘지 않습니다.
    #    그것만 종료 조건으로 두면 서버가 429/오류를 계속 뱉을 때 영원히 돕니다.
    #    (실측: 429를 계속 주는 서버에 붙이면 취소 버튼 없이는 못 빠져나왔습니다)
    #    그래서 '시도 횟수' 상한을 따로 둬서 어떤 경우에도 루프가 끝나게 합니다.
    max_attempts = config.CHAT_MAX_PAGES + config.CHAT_MAX_RETRY * 20

    while pages < config.CHAT_MAX_PAGES and attempts < max_attempts:
        if should_cancel():
            stop_reason = "사용자 취소"
            break

        attempts += 1
        params = {"playerMessageTime": cursor}
        try:
            response = session.get(url, params=params, timeout=10)
        except requests.RequestException as exc:
            consecutive_errors += 1
            if consecutive_errors >= config.CHAT_MAX_RETRY:
                print(f"[chat] 네트워크 오류로 수집 중단: {exc}")
                stop_reason = f"네트워크 오류: {exc}"
                break
            time.sleep(1.5 * consecutive_errors)
            continue

        if response.status_code == 429:      # 과도한 요청 -> 물러섰다 재시도
            consecutive_errors += 1
            if consecutive_errors >= config.CHAT_MAX_RETRY * 3:
                print(f"[chat] 429가 {consecutive_errors}회 연속 - 수집 중단 "
                      f"(치지직이 요청을 계속 거부합니다. 잠시 후 다시 시도해 주세요)")
                stop_reason = "429 연속 거부"
                break
            time.sleep(min(3.0 * consecutive_errors, 30.0))
            continue
        if response.status_code != 200:
            print(f"[chat] 응답 코드 {response.status_code} - 수집 종료")
            stop_reason = f"HTTP {response.status_code}"
            break

        try:
            content = (response.json() or {}).get("content") or {}
        except ValueError:
            stop_reason = "응답이 JSON 이 아님"
            break

        consecutive_errors = 0
        items = content.get("videoChats") or content.get("chats") or []

        for raw in items:
            parsed = _parse_chat_item(raw)
            if parsed is None:
                continue
            key = (parsed["offset_ms"], parsed["author"], parsed["content"])
            if key in seen:
                continue
            seen.add(key)
            chat_log.append(parsed)

        next_cursor = content.get("nextPlayerMessageTime")
        if next_cursor is None:
            # 서버가 "더 없다"고 한 것일 뿐, 방송 끝이라는 뜻은 아닙니다.
            # 갓 올라온 VOD 는 채팅 다시보기를 뒤에서부터 채워 넣는 중이라
            # 중간에서 None 이 옵니다. 판단은 아래 커버리지 검사에 맡깁니다.
            stop_reason = "서버가 다음 커서를 주지 않음"
            break
        try:
            next_cursor = int(next_cursor)
        except (TypeError, ValueError):
            stop_reason = "커서 값이 숫자가 아님"
            break
        if next_cursor <= cursor:            # 커서가 안 늘면 무한루프 -> 종료
            stop_reason = "커서 정체"
            break
        cursor = next_cursor

        pages += 1
        if pages % 10 == 0:
            ratio = min(0.98, cursor / (duration_sec * 1000)) if duration_sec else 0.0
            progress(
                f"채팅 수집 중... {sec_to_hms(cursor / 1000)} 지점 ({len(chat_log):,}개)",
                ratio,
            )

        if config.CHAT_REQUEST_DELAY > 0:
            time.sleep(config.CHAT_REQUEST_DELAY)

    chat_log.sort(key=lambda c: c["offset_ms"])

    # ---------------------------------------------- 어디까지 받았나 (필수 검사)
    # 위 루프는 탈출구가 8개인데, 예전엔 어디로 빠져나오든 "수집 완료"를 찍었습니다.
    # 그래서 '방송 끝까지 받음'과 '중간에 포기함'이 호출한 쪽에서 똑같아 보였습니다.
    reached_sec = chat_log[-1]["offset_ms"] / 1000 if chat_log else 0.0
    coverage = (reached_sec / duration_sec) if duration_sec else 0.0
    complete = (not duration_sec) or coverage >= COVERAGE_OK_RATIO

    LAST_REPORT.clear()
    LAST_REPORT.update({
        "video_no": str(video_no),
        "count": len(chat_log),
        "reached_sec": reached_sec,
        "duration_sec": duration_sec,
        "coverage": coverage,
        "complete": complete,
        "stop_reason": stop_reason,
        "pages": pages,
    })

    if complete:
        progress(f"채팅 수집 완료 ({len(chat_log):,}개)", 1.0)
    else:
        # 조용히 넘어가면 뒤 단계가 없는 구간을 '사건 없음'으로 처리합니다.
        missing = duration_sec - reached_sec
        print(f"[chat] ⚠️ 채팅이 {sec_to_hms(reached_sec)} 에서 끊겼습니다 "
              f"(방송 {sec_to_hms(duration_sec)}, {coverage:.0%}만 수집). "
              f"사유: {stop_reason}")
        progress(
            f"⚠️ 채팅이 {coverage:.0%}만 수집됐습니다 "
            f"({sec_to_hms(missing)} 누락 · {stop_reason})",
            1.0,
        )
    return chat_log


def _parse_chat_item(raw: dict) -> dict | None:
    """치지직 채팅 1건을 내부 표준 스키마로 변환합니다."""
    if not isinstance(raw, dict):
        return None

    message = raw.get("content") or raw.get("message") or ""
    if not isinstance(message, str) or not message.strip():
        return None

    offset_ms = raw.get("playerMessageTime")
    if offset_ms is None:
        offset_ms = raw.get("videoOffset", 0)
    try:
        offset_ms = max(0, int(offset_ms))
    except (TypeError, ValueError):
        offset_ms = 0

    profile = raw.get("profile")
    if isinstance(profile, str) and profile.strip().startswith("{"):
        try:
            profile = json.loads(profile)
        except json.JSONDecodeError:
            profile = None

    nickname = raw.get("nickname")
    role = "common_user"
    if isinstance(profile, dict):
        nickname = nickname or profile.get("nickname")
        # 치지직은 채팅 역할을 그대로 내려줍니다. 실측으로 확인한 값:
        #   common_user / streamer / streaming_chat_manager
        # 매니저는 대개 다른 스트리머입니다. 실제로 매니저 6명 중 5명이
        # 사람이 쓴 정답 타임라인의 제목 그 자체였습니다. (니니아·유세라·소니쇼·만디·연리)
        role = str(profile.get("userRoleCode") or "common_user")

    # 도배 방어: 지나치게 긴 메시지는 앞부분만 남깁니다.
    # 정상 채팅은 몇 글자라 잘릴 일이 없고, 1000자 도배만 걸립니다.
    message = message.strip()
    if len(message) > config.CHAT_MAX_MESSAGE_LEN:
        message = message[: config.CHAT_MAX_MESSAGE_LEN] + "…"

    offset_sec = offset_ms // 1000
    return {
        "offset_ms": offset_ms,
        "sec": offset_sec,
        "minute": offset_sec // 60,
        "time": sec_to_hms(offset_sec),
        "author": nickname or "익명",
        "content": message,
        "role": role,
    }


# ==================================================================== 분석
_LAUGH_RE = re.compile(config.LAUGH_PATTERN)
_ARRIVAL_RE = re.compile(config.ARRIVAL_PATTERN)


# ------------------------------------------------------------------ 초 보정
# 사람이 쓴 정답 744개 중 **90.6% 가 초를 가지고 있습니다**(분 경계는 9.4%뿐).
# 초 자리는 거의 고르게 퍼져 있어(평균 26.9초) 분 경계로 내리면 구조적으로
# 평균 27초가 일러집니다. 주인장: "앵간하면 앞에 있어야해 ... 플마 5초에서
# 이른 10초 정도가 베스트" (2027-01-01).
#
# 정답 732개 주변 채팅 밀도를 재보니 최고점이 **정답보다 +15초 뒤**였습니다:
#   -90~-10초 1.07~1.25 (평탄)  /  0초 1.34  /  +10초 1.99 (최고)  /  +20초 1.74
# worklog/15 가 "되찾을 체계적 편차가 없다" 고 한 것은 분 단위로만 봤기 때문입니다.
#
# ⚠️ 아래 숫자는 정답 10편으로 고른 값입니다. 다른 방송에서 그대로 들을지는
#    확인하지 않았습니다.
PEAK_REFINE_WINDOW = 30      # 몇 초짜리 창으로 몰린 정도를 세는지
PEAK_REFINE_SPAN = 45        # 분 경계에서 앞뒤로 몇 초까지 뒤지는지
PEAK_REFINE_LAG = 10         # 찾은 최고점에서 몇 초 당기는지 (반응보다 사건이 앞섬)
PEAK_REFINE_SHARPNESS = 1.8  # 최고점이 그 범위 평균의 몇 배는 돼야 믿는지


def _refine_peak_sec(sorted_secs: list[int], minute_sec: int) -> int:
    """
    분 경계 피크를 초 단위로 당깁니다. 뚜렷하지 않으면 분 경계 그대로 둡니다.

    주인장 기준으로 잰 값 (정답 732개, 지나침 = 클릭하면 이미 지나간 것):

                              베스트(-10~+5초)   쓸만(-30~+5초)   지나침   중앙
      분 경계 그대로                 24.2%           60.9%        0.0%   -27초
      항상 보정                      32.0%           51.1%       11.7%   -17초
      뚜렷할 때만 (이 함수)           32.7%           61.1%        5.7%   -20초

    '뚜렷할 때만' 이 핵심입니다. 그게 없으면 쓸만한 것(61%)을 10%p 깎아먹습니다.
    """
    if not sorted_secs:
        return minute_sec

    best = None
    best_n = -1
    total = 0
    tries = 0
    for u in range(minute_sec - PEAK_REFINE_SPAN, minute_sec + PEAK_REFINE_SPAN + 1, 2):
        lo = bisect.bisect_left(sorted_secs, u)
        hi = bisect.bisect_right(sorted_secs, u + PEAK_REFINE_WINDOW)
        n = hi - lo
        total += n
        tries += 1
        if n > best_n:
            best_n = n
            best = u

    if best is None or tries == 0:
        return minute_sec
    # 밋밋하면 손대지 않습니다. 분 경계는 '절대 안 지나친다' 는 장점이 있습니다.
    if best_n < (total / tries) * PEAK_REFINE_SHARPNESS:
        return minute_sec
    return max(0, best - PEAK_REFINE_LAG)


def analyze_chat_peaks(chat_log: list[dict],
                       max_peaks: int | None = None,
                       sensitivity: float | None = None,
                       chunk_lead: int | None = None,
                       chunk_duration: int | None = None,
                       extra_aliases: dict[str, list[str]] | None = None) -> list[dict]:
    """
    분당 채팅 통계를 내고 '평소보다 튄 구간'을 피크로 추출합니다.

    sensitivity: 기본은 config.PEAK_SENSITIVITY(2.0). 값이 클수록 임계값이 완화되어 더 많이 잡습니다.

    반환 항목은 문자열이 아니라 '초 단위 정수'를 기준으로 삼습니다.
    (기존 코드의 시간 문자열 파싱 오류를 원천 차단)
    """
    # 캐시 JSON 등 외부에서 온 목록도 받을 수 있으므로 형태가 깨진 항목은 건너뜁니다.
    # (KeyError 로 죽으면 수십 분짜리 수집 결과가 통째로 날아갑니다)
    chat_log = [c for c in (chat_log or [])
                if isinstance(c, dict) and isinstance(c.get("minute"), int)
                and c["minute"] >= 0 and isinstance(c.get("content"), str)]
    if not chat_log:
        return []

    max_peaks = max_peaks or config.MAX_PEAKS
    sensitivity = max(0.3, min(3.0, float(sensitivity or config.PEAK_SENSITIVITY)))
    chunk_lead = config.CHUNK_LEAD_SEC if chunk_lead is None else max(0, int(chunk_lead))
    chunk_duration = (config.CHUNK_DURATION_SEC if chunk_duration is None
                      else max(30, int(chunk_duration)))
    aliases = dict(config.load_streamer_aliases())
    if extra_aliases:
        aliases.update(extra_aliases)      # 학습으로 새로 알게 된 이름

    # 초 보정에 쓸 정렬된 초 목록 (분 경계를 초 단위로 당깁니다)
    sorted_secs = sorted(int(c.get("offset_ms", 0)) // 1000 for c in chat_log)

    # ---- 분당 집계 -------------------------------------------------
    last_minute = max(c["minute"] for c in chat_log)
    size = last_minute + 1
    counts = [0] * size
    laughs = [0] * size
    mentions = [0] * size
    arrivals = [0] * size
    mentioned_names: list[set[str]] = [set() for _ in range(size)]

    # 매니저·방송인이 직접 친 채팅. 이들은 거의 안 칩니다(9시간에 매니저 16건).
    # 칠 때가 곧 사건이고, 특히 '그 사람이 처음 등장한 분'은 타임라인 항목 그 자체입니다.
    # (실측: 매니저 5명 전원이 사람이 쓴 정답 타임라인의 제목이었습니다)
    insiders = [0] * size
    insider_names: list[set[str]] = [set() for _ in range(size)]
    first_seen: dict[str, int] = {}

    for chat in chat_log:
        m = chat["minute"]
        text = chat["content"]
        counts[m] += 1

        role = chat.get("role")
        if role in ("streaming_chat_manager", "streamer"):
            who = str(chat.get("author") or "").strip()
            insiders[m] += 1
            if who:
                insider_names[m].add(who)
                first_seen.setdefault(who, m)
        if _LAUGH_RE.search(text):
            laughs[m] += 1
        # 실제 채팅은 "오 왔네", "누구임?" 처럼 짧고 정보가 없습니다.
        # 한 줄로는 의미 없지만 이런 반응이 몰리면 누가 등장한 것입니다.
        if _ARRIVAL_RE.search(text):
            arrivals[m] += 1
        # 시청자는 정식 이름 대신 별칭을 쓰므로 별칭까지 훑습니다.
        for canonical, keywords in aliases.items():
            if any(keyword in text for keyword in keywords):
                mentions[m] += 1
                mentioned_names[m].add(canonical)

    # ---- 이동평균 (직전 N분 평균) ----------------------------------
    window = max(1, config.PEAK_MA_WINDOW)
    moving_avg: list[float] = []
    running = 0
    for i, value in enumerate(counts):
        running += value
        if i >= window:
            running -= counts[i - window]
        moving_avg.append(running / min(i + 1, window))

    overall_avg = sum(counts) / size if size else 0.0

    # ⚠️ 새벽처럼 시청자가 빠진 구간을 살리려고 기준선을 '그 시간대 수준'으로
    #    바꿔봤지만, 실측 결과 F1 이 60.5% -> 58.9% 로 떨어졌습니다.
    #    조용한 구간에서 저품질 후보가 대량으로 들어와 좋은 후보를 밀어냅니다.
    #    가설은 맞았어도(놓친 정답의 44%가 평균 이하 구간) 이 처방은 틀렸습니다.
    #    전역 평균 기준선을 그대로 유지합니다.

    # ---- 임계값 (sensitivity로 완화/강화) ---------------------------
    ratio_th = config.PEAK_SPIKE_RATIO / sensitivity
    min_chats_th = max(3, int(config.PEAK_MIN_CHATS / sensitivity))
    laugh_th = max(3, int(config.PEAK_LAUGH_THRESHOLD / sensitivity))
    mention_th = max(1, int(round(config.PEAK_MENTION_THRESHOLD / sensitivity)))

    arrival_ratio_th = config.ARRIVAL_RATIO_THRESHOLD / sensitivity
    arrival_min = max(2, int(config.ARRIVAL_MIN_COUNT / sensitivity))

    candidates: list[dict] = []
    for minute, count in enumerate(counts):
        # 방송 초반처럼 표본이 적을 때 과민반응하지 않도록 바닥값을 둡니다.
        baseline = max(moving_avg[minute], overall_avg * 0.3, 1.0)

        arrival_ratio = arrivals[minute] / count if count else 0.0

        is_spike = count > baseline * ratio_th and count >= min_chats_th
        is_laugh = laughs[minute] >= laugh_th
        is_named = mentions[minute] >= mention_th and len(mentioned_names[minute]) >= 1
        # 이름이 안 나와도 "오 왔네 / 누구임?" 이 몰리면 등장으로 봅니다.
        is_arrival = arrivals[minute] >= arrival_min and arrival_ratio >= arrival_ratio_th
        # 이 분에 '처음 등장한' 매니저/방송인이 있는가.
        # 채팅이 전혀 안 튀어도 이건 그 자체로 타임라인 후보입니다.
        debut = sorted(w for w in insider_names[minute] if first_seen.get(w) == minute)
        is_debut = bool(debut)
        is_join = is_named or is_arrival or is_debut

        if not (is_spike or is_laugh or is_join):
            continue

        score = (count / baseline) + (laughs[minute] / max(count, 1)) * 2.0
        if is_debut:
            score += 2.5          # 가장 확실한 신호. 실측 적중률 100%였습니다.
        elif is_named:
            score += 1.5          # 이름까지 나오면 확실도가 높음
        elif is_arrival:
            score += 1.0
        if insiders[minute] and not is_debut:
            score += 0.5          # 재등장은 약하게만

        candidates.append({
            "minute": minute,
            "peak_sec": minute * 60,
            "type": "join" if is_join else ("funny" if is_laugh else "highlight"),
            "chat_volume": count,
            "laugh_count": laughs[minute],
            "arrival_count": arrivals[minute],
            "arrival_ratio": round(arrival_ratio, 3),
            "mentions": sorted(mentioned_names[minute]),
            "named": is_named,
            "insiders": sorted(insider_names[minute]),
            "debut": debut,          # 이 분에 처음 나타난 매니저/방송인
            "score": round(score, 3),
            "spike_ratio": round(count / baseline, 2),
        })

    merged = _merge_adjacent(candidates, gap=config.PEAK_MERGE_GAP_MIN)

    # 점수 상위 N개만 남기고 다시 시간순 정렬 (STT/LLM 비용 상한)
    merged.sort(key=lambda p: p["score"], reverse=True)
    selected = merged[:max_peaks]
    selected.sort(key=lambda p: p["peak_sec"])

    for peak in selected:
        # 분석 구간(STT 로 들을 범위, 채팅을 자를 범위)은 분 경계 기준 그대로입니다.
        peak["start_sec"] = max(0, peak["peak_sec"] - chunk_lead)
        peak["duration_sec"] = chunk_duration
        peak["end_sec"] = peak["start_sec"] + chunk_duration
        # 구간을 다 정한 뒤에 '보여줄 시각' 만 초 단위로 당깁니다.
        # 여기서 당기지 않고 peak_sec 자체를 바꾸면 들을 구간까지 같이 밀립니다.
        peak["anchor_sec"] = peak["peak_sec"]          # 분 경계 (구간의 기준)
        peak["peak_sec"] = _refine_peak_sec(sorted_secs, peak["peak_sec"])
        peak["time"] = sec_to_hms(peak["peak_sec"])
    return selected


def _merge_adjacent(peaks: list[dict], gap: int) -> list[dict]:
    """
    연속/근접한 분(minute) 피크를 하나로 묶습니다. (디바운싱)
    12분·13분·14분이 동시에 터졌다면 점수가 가장 높은 분을 대표로 씁니다.

    ⚠️ 기준은 '그룹의 시작점'입니다. 직전 피크를 기준으로 삼으면 채팅이 계속
    활발한 구간에서 12→13→14→…→200분이 줄줄이 이어붙어 방송 전체가
    챕터 1개로 뭉개집니다. 시작점 기준이면 그룹 폭이 항상 gap 이내로 제한됩니다.
    """
    if not peaks:
        return []

    peaks = sorted(peaks, key=lambda p: p["minute"])
    groups: list[list[dict]] = [[peaks[0]]]
    for peak in peaks[1:]:
        if peak["minute"] - groups[-1][0]["minute"] <= gap:
            groups[-1].append(peak)
        else:
            groups.append([peak])

    merged: list[dict] = []
    for group in groups:
        # 매니저가 처음 나타난 분이 그룹에 있으면 그 분을 대표로 씁니다.
        # 사람이 찍는 시각도 '등장한 바로 그 순간'이지 채팅이 제일 많은 분이 아닙니다.
        debuts = [p for p in group if p.get("debut")]
        best = dict(min(debuts, key=lambda p: p["minute"]) if debuts
                    else max(group, key=lambda p: p["score"]))
        best["chat_volume"] = max(p["chat_volume"] for p in group)
        best["laugh_count"] = max(p["laugh_count"] for p in group)
        best["arrival_count"] = max(p.get("arrival_count", 0) for p in group)
        best["score"] = round(max(p["score"] for p in group), 3)
        best["merged_count"] = len(group)
        insiders: set[str] = set()
        debut_names: set[str] = set()
        for p in group:
            insiders.update(p.get("insiders") or [])
            debut_names.update(p.get("debut") or [])
        best["insiders"] = sorted(insiders)
        best["debut"] = sorted(debut_names)
        # 그룹 내에 합방 신호가 하나라도 있으면 join 을 우선합니다.
        if any(p["type"] == "join" for p in group):
            best["type"] = "join"
            best["named"] = any(p.get("named") for p in group)
            names: set[str] = set()
            for p in group:
                names.update(p.get("mentions") or [])
            best["mentions"] = sorted(names)
        merged.append(best)
    return merged


def chat_between(chat_log: list[dict], start_sec: int, end_sec: int) -> list[dict]:
    """
    구간의 채팅을 '전부' 돌려줍니다. (샘플링 없음)

    slice_chat_around 는 LLM 토큰을 아끼려고 220건으로 균등 샘플링하는데,
    빈도 통계를 낼 때 그걸 쓰면 안 됩니다. 1,000여 건을 220건으로 줄이면
    낱말 빈도가 3 미만으로 흩어져 분위기 요약이 통째로 비어버립니다.
    (실측: 노래방 구간 1,012건 → 곡명이 잡히지만, 220건 샘플 → 빈 문자열)
    """
    return [c for c in chat_log if start_sec <= c["sec"] <= end_sec]


def slice_chat_around(chat_log: list[dict], start_sec: int, end_sec: int,
                      limit: int = 220) -> list[dict]:
    """
    특정 구간의 채팅만 잘라냅니다. (LLM 컨텍스트 절약)
    너무 많으면 균등 샘플링해서 흐름은 유지하되 토큰만 줄입니다.
    """
    window = [c for c in chat_log if start_sec <= c["sec"] <= end_sec]
    if len(window) > limit:
        step = len(window) / limit
        window = [window[int(i * step)] for i in range(limit)]

    # 건수만 제한하면 긴 메시지가 섞였을 때 프롬프트가 터집니다.
    # 총 글자수 예산을 넘으면 거기서 끊습니다. (실측: 220건 × 1000자 = 13만 자)
    budget = config.CHAT_SLICE_MAX_CHARS
    used = 0
    trimmed: list[dict] = []
    for item in window:
        used += len(item.get("content", "")) + 20   # 시각·닉네임 오버헤드 감안
        if used > budget and trimmed:
            break
        trimmed.append(item)
        # 첫 항목 하나가 예산보다 크더라도 빈 목록을 돌려주면 안 됩니다.
        # LLM이 채팅을 한 줄도 못 보게 되어 그 구간이 통째로 무의미해집니다.
        if used > budget:
            break
    return trimmed
