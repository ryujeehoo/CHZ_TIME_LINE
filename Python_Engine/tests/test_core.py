"""
test_core.py - 무거운 의존성(torch/whisperx/ffmpeg) 없이 도는 핵심 로직 테스트

실행:
    python tests/test_core.py          # pytest 없이도 실행됨
    pytest tests/                      # pytest가 있으면 이것도 가능
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import config
from modules import llm_prompt, trigger_learner
from modules.chat_crawler import _merge_adjacent, _parse_chat_item, analyze_chat_peaks, slice_chat_around
from modules.llm_prompt import KeyPool, RateLimiter, sanitize_chapter
from modules.trigger_learner import (
    collect_chat_roles,
    extract_guests_from_title,
    discover_names,
    extract_title_candidates,
    find_verbal_triggers,
    summarize_speakers,
)
from modules.task_store import TaskStore
from modules.title_style import polish, style_flags, style_score
from modules.utils import (
    dedupe_timeline,
    extract_json_object,
    hms_to_sec,
    normalize_title,
    normalize_type,
    parse_video_no,
    sec_to_hms,
    similarity,
)


# ==================================================================== utils
def test_time_conversion():
    assert sec_to_hms(0) == "00:00:00"
    assert sec_to_hms(5055) == "01:24:15"
    assert sec_to_hms(43510) == "12:05:10"
    assert sec_to_hms(-5) == "00:00:00"          # 음수 방어
    assert sec_to_hms(None) == "00:00:00"

    assert hms_to_sec("01:24:15") == 5055
    assert hms_to_sec("04:10") == 250            # MM:SS
    assert hms_to_sec("90") == 90
    assert hms_to_sec("1시간 2분 3초") == 3723    # 한국어 표기
    assert hms_to_sec("헛소리") == 0              # 파싱 실패 -> 0
    assert hms_to_sec(None) == 0

    # 왕복 변환이 값을 보존해야 함
    for sec in (0, 59, 60, 3599, 3600, 43199):
        assert hms_to_sec(sec_to_hms(sec)) == sec


def test_extract_json_object():
    # 코드펜스로 감싼 경우 (LLM이 자주 하는 짓)
    assert extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    # 앞뒤 잡담
    assert extract_json_object('네 알겠습니다! {"time":"01:00:00"} 이상입니다')["time"] == "01:00:00"
    # 문자열 안에 중괄호가 있어도 균형을 정확히 셈
    assert extract_json_object('{"t":"}{","x":1}')["x"] == 1
    # 중첩 객체
    assert extract_json_object('{"a":{"b":{"c":2}}}')["a"]["b"]["c"] == 2
    # 앞쪽에 깨진 JSON이 있어도 뒤의 온전한 것을 찾아냄
    assert extract_json_object('{깨짐 {"ok": true}')["ok"] is True
    # 추론형 모델의 <think> 블록 뒤 JSON
    assert extract_json_object('<think>음... 시간은</think>\n{"title":"x"}')["title"] == "x"
    assert extract_json_object("JSON 없음") is None
    assert extract_json_object("") is None


def test_parse_video_no():
    assert parse_video_no("https://chzzk.naver.com/video/1234567") == "1234567"
    assert parse_video_no("https://chzzk.naver.com/video/1234567?tab=chat") == "1234567"
    assert parse_video_no("1234567") == "1234567"
    assert parse_video_no("https://chzzk.naver.com/live/abc") is None
    assert parse_video_no("") is None


def test_normalize():
    assert normalize_title('  "제목: 개웃긴 장면"  ') == "개웃긴 장면"
    assert normalize_title("여러\n줄\t공백") == "여러 줄 공백"
    assert len(normalize_title("가" * 100)) <= 60
    assert normalize_type("member_join") == "join"
    assert normalize_type("TOPIC-CHANGE") == "topic_change"
    assert normalize_type("이상한값") == "highlight"       # 모르는 값은 안전한 기본값


def test_dedupe_timeline():
    items = [
        {"time": "01:00:00", "title": "공포게임 시작"},
        {"time": "01:00:30", "title": "완전 다른 사건"},   # 30초 차 -> 중복 처리
        {"time": "01:05:00", "title": "공포게임 시작함"},   # 5분 내 제목 유사 -> 중복
        {"time": "03:00:00", "title": "노래방 타임"},
    ]
    result = dedupe_timeline(items)
    assert [i["time"] for i in result] == ["01:00:00", "03:00:00"]
    assert similarity("공포게임 시작", "공포게임 시작함") > 0.7


def test_dedupe_keeps_similar_titles_far_apart():
    """
    제목만 보고 지우면 몇 시간 떨어진 별개 사건이 날아갑니다.
    실측: 낚시 방송의 'vs 참치'와 'vs 거대 피라냐'가 서로를 지웠습니다.
    """
    items = [
        {"time": "01:00:00", "title": "vs 참치"},
        {"time": "05:00:00", "title": "vs 참치"},   # 4시간 뒤 = 다른 사건
    ]
    assert len(dedupe_timeline(items)) == 2, "먼 곳의 같은 제목까지 지우면 안 됩니다"


def test_dedupe_survives_human_ground_truth():
    """
    사람이 쓴 정답을 그대로 통과시켜 보는 시험입니다.
    사람 기준을 많이 깎아내는 중복 제거는 그 자체가 결함입니다.
    """
    from tools.score_timeline import parse_truth
    total = kept = 0
    for path in sorted((Path(__file__).resolve().parent / "fixtures").glob("gt_*.txt")):
        items, _ = parse_truth(path)
        rows = [{"time": i["time"], "title": i["title"], "time_sec": i["time_sec"]}
                for i in items]
        total += len(rows)
        kept += len(dedupe_timeline(rows))
    assert total > 300, "정답 파일을 못 읽었습니다"
    survival = kept / total
    assert survival >= 0.97, f"사람 정답이 {survival:.1%} 밖에 안 남았습니다"


# ==================================================================== 채팅 파싱
def test_parse_chat_item():
    # 치지직 실제 응답 형태 (profile이 JSON 문자열로 옴)
    raw = {
        "playerMessageTime": 5055000,
        "content": "ㅋㅋㅋㅋ 레전드",
        "profile": json.dumps({"nickname": "테스트유저", "userIdHash": "abc"}),
    }
    parsed = _parse_chat_item(raw)
    assert parsed["sec"] == 5055
    assert parsed["minute"] == 84
    assert parsed["time"] == "01:24:15"
    assert parsed["author"] == "테스트유저"
    assert parsed["content"] == "ㅋㅋㅋㅋ 레전드"

    # profile이 이미 dict인 변형
    assert _parse_chat_item({"playerMessageTime": 0, "content": "x",
                             "profile": {"nickname": "딕트유저"}})["author"] == "딕트유저"
    # 구버전 필드명(videoOffset/message)도 흡수
    assert _parse_chat_item({"videoOffset": 60000, "message": "구형"})["sec"] == 60
    # 닉네임 없으면 익명
    assert _parse_chat_item({"playerMessageTime": 0, "content": "x"})["author"] == "익명"
    # 빈 메시지/잘못된 타입은 버림
    assert _parse_chat_item({"playerMessageTime": 0, "content": "   "}) is None
    assert _parse_chat_item({"playerMessageTime": 0}) is None
    assert _parse_chat_item("문자열") is None
    # 시간이 깨져도 죽지 않음
    assert _parse_chat_item({"playerMessageTime": "이상함", "content": "x"})["sec"] == 0


# ==================================================================== 피크 탐지
def make_chat(minute: int, count: int, text: str = "그렇구나 잘하고 있네"):
    """특정 분에 count개의 채팅을 생성합니다."""
    return [
        {"offset_ms": minute * 60000 + i, "sec": minute * 60, "minute": minute,
         "time": sec_to_hms(minute * 60), "author": f"유저{i}", "content": text}
        for i in range(count)
    ]


def test_analyze_chat_peaks_finds_spike():
    chat = []
    for m in range(60):                      # 60분간 잔잔하게 분당 10개
        chat += make_chat(m, 10)
    chat += make_chat(30, 200, "ㅋㅋㅋㅋㅋ 레전드 미쳤다")   # 30분에 폭발

    peaks = analyze_chat_peaks(chat)
    minutes = [p["minute"] for p in peaks]
    assert 30 in minutes, f"급증 구간을 못 잡음: {minutes}"

    spike = next(p for p in peaks if p["minute"] == 30)
    assert spike["chat_volume"] >= 200
    assert spike["spike_ratio"] > 2.5
    assert spike["start_sec"] == 30 * 60 - 60         # 기본 lead 60초
    assert spike["end_sec"] == spike["start_sec"] + 240


def test_default_sensitivity_comes_from_config():
    """
    민감도 기본값이 네 군데(config · crawler · API · 확장)에 따로 박혀 있었습니다.
    crawler 가 config 를 따르는지, 그리고 그 값이 실측으로 고른 값인지 묶어 둡니다.
    (정답 8편: 1.0 → 83.8%, 2.0 → 95.0%. config.PEAK_SENSITIVITY 주석의 표)
    """
    chat = []
    for m in range(60):
        chat += make_chat(m, 10)
    chat += make_chat(30, 200, "ㅋㅋㅋㅋㅋ 레전드 미쳤다")
    # 1.0 에선 못 잡고 2.0 에선 잡히는 크기. 기존 10건 + 6건 = 16건:
    #   배율 1.6 (임계 2.5 vs 1.25) · 건수 16 (임계 20 vs 10). 웃음 임계에 안 걸리게 ㅋ 없이.
    chat += make_chat(45, 6, "이건 좀 신기하네")

    assert config.PEAK_SENSITIVITY >= 2.0, "민감도 기본값이 실측값 밑으로 내려갔습니다"
    default = {p["minute"] for p in analyze_chat_peaks(chat)}
    explicit = {p["minute"] for p in analyze_chat_peaks(chat, sensitivity=config.PEAK_SENSITIVITY)}
    assert default == explicit, "sensitivity=None 이 config 기본값을 안 따릅니다"
    strict = {p["minute"] for p in analyze_chat_peaks(chat, sensitivity=1.0)}
    assert 45 in default and 45 not in strict, f"기본값이 1.0 보다 많이 잡아야 합니다: 기본 {sorted(default)} · 1.0 {sorted(strict)}"


def test_analyze_chat_peaks_detects_join():
    chat = []
    for m in range(30):
        chat += make_chat(m, 10)
    chat += make_chat(15, 12, "뚜띠 왔다 탬탬도 있네")     # 스트리머 2명 언급

    peaks = analyze_chat_peaks(chat)
    join = [p for p in peaks if p["type"] == "join"]
    assert join, "합방 신호를 못 잡음"
    assert set(join[0]["mentions"]) >= {"뚜띠", "탬탬"}


def test_peak_merge_debounce():
    """12·13·14분처럼 연속으로 터진 피크는 하나로 합쳐져야 합니다."""
    peaks = [
        {"minute": 12, "peak_sec": 720, "type": "highlight", "chat_volume": 100,
         "laugh_count": 10, "mentions": [], "score": 3.0, "spike_ratio": 3.0},
        {"minute": 13, "peak_sec": 780, "type": "join", "chat_volume": 150,
         "laugh_count": 20, "mentions": ["뚜띠"], "score": 5.0, "spike_ratio": 4.0},
        {"minute": 14, "peak_sec": 840, "type": "highlight", "chat_volume": 90,
         "laugh_count": 5, "mentions": [], "score": 2.0, "spike_ratio": 2.6},
        {"minute": 40, "peak_sec": 2400, "type": "funny", "chat_volume": 80,
         "laugh_count": 30, "mentions": [], "score": 4.0, "spike_ratio": 2.8},
    ]
    merged = _merge_adjacent(peaks, gap=4)
    assert len(merged) == 2, f"병합 실패: {[m['minute'] for m in merged]}"
    first = merged[0]
    assert first["minute"] == 13          # 점수 최고인 분이 대표
    assert first["type"] == "join"        # 그룹 내 합방 신호 우선
    assert first["merged_count"] == 3
    assert first["chat_volume"] == 150


def test_merge_does_not_chain_runaway():
    """
    회귀 방지: 채팅이 계속 활발해 모든 분이 후보가 되면,
    예전 로직은 전부 하나로 이어붙여 방송 전체를 챕터 1개로 만들어버렸습니다.
    """
    peaks = [
        {"minute": m, "peak_sec": m * 60, "type": "highlight", "chat_volume": 50,
         "laugh_count": 5, "mentions": [], "score": 3.0, "spike_ratio": 3.0}
        for m in range(120)                       # 120분 내내 연속 후보
    ]
    merged = _merge_adjacent(peaks, gap=4)
    assert len(merged) >= 20, f"연속 후보가 통째로 뭉개짐: {len(merged)}개"
    spans = [g["minute"] for g in merged]
    assert max(spans) - min(spans) > 100, "결과가 방송 전체에 퍼져 있어야 함"


def test_arrival_detection_without_names():
    """이름이 안 나와도 '오 왔네 / 누구임?' 이 몰리면 등장으로 잡아야 합니다."""
    chat = [c for m in range(40) for c in make_chat(m, 20)]
    chat += make_chat(20, 5, "오 왔네")
    chat += make_chat(20, 5, "누구임?")
    chat += make_chat(20, 4, "ㅎㅇ")
    chat += make_chat(20, 3, "어? 목소리")

    peaks = analyze_chat_peaks(chat)
    target = [p for p in peaks if p["minute"] == 20]
    assert target, "등장 반응 구간을 못 잡음"
    assert target[0]["type"] == "join"
    assert target[0]["arrival_count"] >= 6
    assert target[0]["named"] is False          # 이름 없이 잡은 것


def test_max_peaks_and_sensitivity():
    chat = []
    for m in range(200):
        chat += make_chat(m, 5)
        if m % 10 == 0:                                   # 20번의 급증
            chat += make_chat(m, 120, "ㅋㅋㅋ 대박 레전드")

    capped = analyze_chat_peaks(chat, max_peaks=5)
    assert len(capped) <= 5
    assert capped == sorted(capped, key=lambda p: p["peak_sec"]), "결과가 시간순이 아님"

    strict = analyze_chat_peaks(chat, max_peaks=100, sensitivity=0.5)
    loose = analyze_chat_peaks(chat, max_peaks=100, sensitivity=2.0)
    assert len(loose) >= len(strict), "민감도를 올렸는데 결과가 줄어듦"


def test_custom_chunk_params():
    """패널 설정의 구간 길이/앞 여유가 실제로 반영되어야 합니다."""
    chat = [c for m in range(40) for c in make_chat(m, 10)]
    chat += make_chat(20, 200, "ㅋㅋㅋ 미쳤다")

    peaks = analyze_chat_peaks(chat, chunk_lead=30, chunk_duration=600)
    target = next(p for p in peaks if p["minute"] == 20)
    assert target["start_sec"] == 20 * 60 - 30
    assert target["duration_sec"] == 600
    assert target["end_sec"] == target["start_sec"] + 600

    # 영상 시작 부분이면 음수로 내려가지 않아야 함
    early = analyze_chat_peaks(make_chat(0, 5) + make_chat(1, 300, "ㅋㅋㅋ"),
                               chunk_lead=300)
    assert all(p["start_sec"] >= 0 for p in early)


def test_slice_chat_around():
    chat = [c for m in range(100) for c in make_chat(m, 3)]
    window = slice_chat_around(chat, 600, 840)          # 10분~14분
    assert window and all(600 <= c["sec"] <= 840 for c in window)

    big = [{"sec": i, "content": "x", "author": "a", "time": "00:00:00"} for i in range(5000)]
    assert len(slice_chat_around(big, 0, 5000, limit=100)) == 100   # 샘플링 상한


def test_empty_input_is_safe():
    assert analyze_chat_peaks([]) == []
    assert _merge_adjacent([], 4) == []
    assert slice_chat_around([], 0, 100) == []


# ==================================================================== LLM 후처리
def test_sanitize_chapter_corrects_hallucinated_time():
    peak = {"start_sec": 4920, "end_sec": 5160, "peak_sec": 4980, "chat_volume": 300}

    # 구간 안의 정상 응답 -> 그대로 사용
    ok = sanitize_chapter({"time": "01:23:00", "title": "합방 시작", "type": "join"}, peak)
    assert ok["time"] == "01:23:00" and ok["type"] == "join"

    # 구간을 벗어난 환각 시간 -> 피크 시각으로 교정
    fixed = sanitize_chapter({"time": "09:99:99", "title": "말도 안 되는 시간"}, peak)
    assert fixed["time_sec"] == 4980
    fixed2 = sanitize_chapter({"time": "00:00:10", "title": "너무 이른 시간"}, peak)
    assert fixed2["time_sec"] == 4980

    # 제목이 비면 버림
    assert sanitize_chapter({"time": "01:23:00", "title": ""}, peak) is None
    assert sanitize_chapter({"time": "01:23:00", "title": "없음"}, peak) is None

    # confidence 는 LLM 말이 아니라 '근거'로 정합니다.
    # (실측: STT가 통째로 없는데도 LLM은 4건 전부 0.8을 줬습니다)
    high = sanitize_chapter({"time": "01:23:00", "title": "x", "confidence": 9}, peak)
    assert high["confidence"] <= 0.55, "음성이 없으면 0.55를 넘으면 안 된다"
    bad = sanitize_chapter({"time": "01:23:00", "title": "x", "confidence": "이상"}, peak)
    assert 0.1 <= bad["confidence"] <= 1.0

    # LLM이 스스로 낮게 봤다면 그 겸손은 존중합니다
    humble = sanitize_chapter({"time": "01:23:00", "title": "x", "confidence": 0.15}, peak)
    assert humble["confidence"] <= 0.15


def test_evidence_confidence_reflects_actual_evidence():
    from modules.llm_prompt import evidence_confidence

    nothing = evidence_confidence({}, None, {})
    assert nothing < 0.3, f"근거가 없는데 {nothing}"

    # 음성이 없으면 아무리 근거가 쌓여도 상한이 걸린다.
    # (무슨 일이 있었는지는 결국 추측이 된다)
    loaded = evidence_confidence(
        {"debut": ["만디"], "arrival_count": 99, "laugh_count": 99,
         "chat_volume": 999}, None,
        {"title_candidates": [{"kind": "복붙밈"}], "verbal": [{}],
         "insider_chats": [{}]})
    assert loaded <= 0.55, f"음성 없이 {loaded} 은 과합니다"

    # 등장 반응이 매니저 첫 등장보다 강한 신호다.
    #
    # 예전엔 반대로 단언했었다("매니저 첫 등장이 더 확실하다"). 정답 4편의
    # 피크 641개로 실제 효과를 재보니 arrival>=6 이 +30.0%p, debut 이 +11.6%p 로
    # 순서가 뒤집혔다. debut 은 표본이 13개뿐이라 원래 근거도 약했다.
    dialogue = [{"text": "x"}] * 12
    debut = evidence_confidence({"debut": ["니니아"]}, dialogue, {})
    arrival = evidence_confidence({"arrival_count": 99}, dialogue, {})
    assert arrival > debut, f"등장 반응 {arrival} 이 첫 등장 {debut} 보다 높아야 한다"


def test_rate_limiter():
    limiter = RateLimiter(rpm=3)
    started = time.monotonic()
    for _ in range(3):
        limiter.acquire()
    assert time.monotonic() - started < 0.2, "한도 내 요청이 지연됨"
    assert len(limiter._hits) == 3


# ==================================================================== 트리거 학습
def _msg(author, text):
    return {"author": author, "content": text}


def test_title_candidates_adopts_crowd_meme():
    """여러 사람이 똑같이 친 말이 그 장면의 이름입니다."""
    chat = [_msg("u1", "ㅋㅋㅋㅋㅋ"), _msg("u2", "ㅇㅇ"), _msg("u3", "오")]
    chat += [_msg(f"v{i}", "대리 뛰다가 죽음") for i in range(8)]

    candidates = extract_title_candidates(chat)
    assert candidates
    assert candidates[0]["text"] == "대리 뛰다가 죽음"
    assert candidates[0]["kind"] == "복붙밈"
    assert candidates[0]["authors"] == 8


def test_title_candidates_ignores_single_spammer():
    """한 명이 20번 도배한 건 여론이 아니라 광고입니다."""
    chat = [_msg("스팸", "내 채널 놀러오세요") for _ in range(20)]
    memes = [c for c in extract_title_candidates(chat) if c["kind"] == "복붙밈"]
    assert not memes, "1인 도배가 밈으로 채택됨"


def test_title_candidates_merge_tail_repeats():
    """'왔네ㅋㅋㅋㅋ' 와 '왔네ㅋ' 는 같은 말로 묶여야 합니다."""
    chat = [
        _msg("u1", "현타 제대로 왔네ㅋㅋㅋㅋㅋ"),
        _msg("u2", "현타 제대로 왔네ㅋㅋ"),
        _msg("u3", "현타 제대로 왔네!!!"),
    ]
    candidates = extract_title_candidates(chat)
    assert candidates and candidates[0]["authors"] == 3


def test_title_candidates_reject_pure_reactions():
    """순수 리액션은 제목이 될 수 없습니다."""
    chat = [_msg(f"u{i}", "ㅋㅋㅋㅋㅋ") for i in range(20)]
    chat += [_msg(f"w{i}", "ㄹㅈㄷ") for i in range(20)]
    memes = [c for c in extract_title_candidates(chat) if c["kind"] == "복붙밈"]
    assert not memes


def test_discover_names_finds_burst_token():
    """방송 내내 고른 단어는 유행어, 한 순간에 몰린 단어는 사람 이름입니다."""
    chat = []
    for minute in range(60):
        chat += [dict(minute=minute, content="그래서 어떻게 됐는데") for _ in range(5)]
    # 20분에 '핑맨'이 몰려서 불림
    chat += [dict(minute=20, content="핑맨 왔다") for _ in range(30)]
    # '개꿀잼'은 방송 내내 고르게 -> 이름 아님
    for minute in range(60):
        chat += [dict(minute=minute, content="개꿀잼") for _ in range(3)]

    names = [n["name"] for n in discover_names(chat)]
    assert "핑맨" in names, f"몰려서 불린 이름을 못 찾음: {names}"
    assert "개꿀잼" not in names, "고르게 퍼진 유행어를 이름으로 오인"


def test_verbal_triggers():
    dialogue = [
        {"time_sec": 100, "time": "00:01:40", "text": "아 그거 있잖아"},
        {"time_sec": 160, "time": "00:02:40", "text": "잠깐 디코 들어가볼게"},
        {"time_sec": 300, "time": "00:05:00", "text": "자 오늘 해볼 게임은 이거야"},
    ]
    hits = find_verbal_triggers(dialogue)
    kinds = {h["type"] for h in hits}
    assert "join" in kinds and "topic_change" in kinds
    assert hits[0]["time_sec"] == 160        # 첫 트리거 시각이 정확해야 시작점 보정이 됨


def test_summarize_speakers():
    dialogue = [
        {"speaker": "SPEAKER_00", "time_sec": 10},
        {"speaker": "SPEAKER_00", "time_sec": 20},
        {"speaker": "SPEAKER_01", "time_sec": 35},
    ]
    summary = summarize_speakers(dialogue)
    assert summary["count"] == 2             # 목소리 2명 = 합방 신호
    assert summary["first_seen"]["SPEAKER_01"] == 35


def test_verbal_trigger_fixes_hallucinated_time():
    """LLM이 엉뚱한 시간을 주면 말버릇 트리거 지점으로 교정되어야 합니다."""
    peak = {"start_sec": 600, "end_sec": 840, "peak_sec": 660}
    hints = {"verbal": [{"time_sec": 705, "time": "00:11:45",
                         "type": "join", "label": "디스코드 합류", "quote": "디코 들어갈게"}]}
    fixed = sanitize_chapter({"time": "23:59:59", "title": "말도 안 되는 시간"}, peak, hints)
    assert fixed["time_sec"] == 705, "말버릇 트리거 시각으로 교정되지 않음"

    # 트리거가 없으면 피크 시각으로
    plain = sanitize_chapter({"time": "23:59:59", "title": "x"}, peak, {"verbal": []})
    assert plain["time_sec"] == 660


def test_llm_time_does_not_drift_off_peak():
    """
    ⚠️ 이 테스트가 막고 있는 것: LLM 이 답한 시각을 그대로 쓰는 동작입니다.

    예전에는 분석 구간(피크-60초 ~ +180초) 안이기만 하면 통과시켰습니다.
    정답 4편으로 재 보니 그 자유가 재현율을 74.8% → 65.7% 로 깎았습니다.
    사람이 찍은 시각은 채팅 폭발 지점 위에 있습니다(중앙값 -3.8초, 앞뒤 51:49).
    """
    peak = {"start_sec": 600, "end_sec": 840, "peak_sec": 660}

    # 구간 안이지만 피크에서 2분 뒤 -> 채점 허용오차(±90초) 밖으로 밀려납니다
    drifted = sanitize_chapter({"time": "00:13:20", "title": "낚시 성공"}, peak)
    assert drifted["time_sec"] == 660, "LLM 시각이 그대로 채택되면 안 됩니다"
    assert drifted["time_source"] == "peak"
    assert drifted["time_shift_sec"] == 0


def test_llm_time_trusted_within_configured_radius():
    """반경을 열어주면 그만큼은 LLM 시각을 따릅니다 (GPU 머신에서 A/B 하기 위한 손잡이)."""
    peak = {"start_sec": 600, "end_sec": 840, "peak_sec": 660}
    original = config.LLM_TIME_TRUST_RADIUS_SEC
    try:
        config.LLM_TIME_TRUST_RADIUS_SEC = 45
        near = sanitize_chapter({"time": "00:11:30", "title": "낚시 성공"}, peak)   # +30초
        assert near["time_sec"] == 690 and near["time_source"] == "llm"
        assert near["time_shift_sec"] == 30
        far = sanitize_chapter({"time": "00:13:20", "title": "낚시 성공"}, peak)    # +140초
        assert far["time_sec"] == 660 and far["time_source"] == "peak"
    finally:
        config.LLM_TIME_TRUST_RADIUS_SEC = original


def test_verbal_trigger_beats_peak_when_llm_points_at_it():
    """트리거는 우리 코드가 STT 에서 찾은 시각입니다. LLM 이 그걸 가리켰다면 존중합니다."""
    peak = {"start_sec": 600, "end_sec": 840, "peak_sec": 660}
    hints = {"verbal": [{"time_sec": 800, "type": "join",
                         "label": "디스코드 합류", "quote": "디코 들어갈게"}]}
    out = sanitize_chapter({"time": "00:13:15", "title": "테리랑 디코 시작"}, peak, hints)
    assert out["time_sec"] == 800 and out["time_source"] == "verbal"

    # 트리거와 상관없는 곳을 가리켰으면 지어낸 것으로 봅니다
    off = sanitize_chapter({"time": "00:11:55", "title": "x"}, peak, hints)
    assert off["time_sec"] == 660 and off["time_source"] == "peak"


def test_keypool_rotation_and_failover():
    pool = KeyPool(["A", "B"], rpm=10, total_rpm=10, scope="key")
    assert [pool.acquire() for _ in range(4)] == ["A", "B", "A", "B"]
    pool.mark_dead("A")
    assert pool.alive == ["B"]
    assert pool.acquire() == "B"


def test_keypool_account_scope_caps_total():
    """계정 단위 한도면 키를 늘려도 총량이 안 늘어야 합니다."""
    pool = KeyPool(["A", "B"], rpm=100, total_rpm=3, scope="account")
    for _ in range(3):
        pool.acquire()
    assert pool._total.try_acquire() is False, "계정 총량 상한이 안 걸림"

    loose = KeyPool(["A", "B"], rpm=100, total_rpm=3, scope="key")
    for _ in range(6):
        loose.acquire()          # 키 단위면 3 x 2 = 6회까지 통과


# ==================================================================== 진행률
def test_task_store_progress_is_monotonic():
    store = TaskStore()
    task = store.create("https://chzzk.naver.com/video/1", "1")

    seen = []
    for step in (1, 2, 3, 4):
        store.set_step(task.task_id, step)
        for ratio in (0.0, 0.5, 1.0):
            store.set_progress(task.task_id, f"{step}단계", ratio)
            seen.append(store.get(task.task_id).progress)

    assert seen == sorted(seen), f"진행률이 역행함: {seen}"
    assert 0.99 <= seen[-1] <= 1.0

    store.finish(task.task_id, {"timeline": []})
    done = store.get(task.task_id).to_dict()
    assert done["status"] == "success" and done["percent"] == 100.0


def test_task_store_cancel_and_history():
    store = TaskStore()
    task = store.create("https://chzzk.naver.com/video/9", "9")
    assert store.find_active_by_video("9") is task      # 중복 실행 방지용 조회
    assert store.cancel(task.task_id) is True
    assert store.is_cancelled(task.task_id) is True
    store.fail(task.task_id, "중단")
    assert store.get(task.task_id).status == "cancelled"
    assert store.cancel(task.task_id) is False          # 끝난 작업은 취소 불가
    assert store.find_active_by_video("9") is None


# ==================================================================== 러너

# ==================================================================== 말투 규범
def test_polish_strips_explainer_tail_only_when_safe():
    # 명사 뒤의 군더더기는 뗀다
    assert polish("고래 발견 장면") == "고래 발견"
    # 관형형 뒤는 떼면 말이 깨지므로 남긴다
    assert polish("고래를 발견하는 장면") == "고래를 발견하는 장면"
    # 표기 정리
    assert polish('  "니니아"  ') == "니니아"
    assert polish("1. 새벽텐션 ㅋㅋㅋㅋ") == "새벽텐션 ㅋㅋㅋㅋ"
    assert polish("알겠어요, 망추네 씨.") == "알겠어요, 망추네 씨"
    # 여운 표현은 살린다
    assert polish("토트넘 4대0이라는데...? (3대0으로 종료)").endswith("(3대0으로 종료)")


def test_style_flags_catch_llm_default_voice():
    assert style_flags("니니아") == []
    assert style_flags("고래다!") == []
    assert any("설명체" in f for f in style_flags("게스트가 등장하는 장면"))
    assert any("설명체" in f for f in style_flags("웃음이 터지는 순간"))
    # 대사 통인용은 길어도 통과해야 한다 (정답 데이터에 실재하는 형태)
    assert style_flags("얘들아 그거 알아? 대머리독수리는 대머리대머리수리야") == []


def test_activity_words_and_section_scoring():
    """
    주인장 지적: 16937979 는 방송 제목이 "트위치밈 월드컵" 인데 섹션 7개에
    월드컵이 한 번도 안 들어갔습니다. 방송의 주 활동이 통째로 빠진 것입니다.

    방송 제목에서 활동만 뽑아내고(사람 이름·날짜·괄호는 버림), 섹션 묶음이
    그 활동을 담았는지 점수를 매겨 여러 벌 중에서 고릅니다.
    """
    from modules.timeline_group import activity_words, score_sections

    assert activity_words("트위치밈 월드컵 (w.춘회)") == ["트위치밈", "월드컵"]
    assert activity_words("260824 낚시 방법 (w. 모라라, 해블린, 연리)") \
        == ["낚시", "방법"]
    assert activity_words("") == []

    words = ["트위치밈", "월드컵"]
    good = [{"title": "버츄얼 월드컵"}, {"title": "저챗"}]
    bad = [{"title": "전라모텔"}, {"title": "저챗"}]
    assert score_sections(good, words) == (1, 2)
    assert score_sections(bad, words) == (0, 2)
    # 활동을 담은 쪽이 항상 이겨야 합니다 (섹션 수보다 우선).
    assert score_sections(good, words) > score_sections(
        [{"title": "a"}, {"title": "b"}, {"title": "c"}], words)
    assert score_sections([], words) == (0, 0)

    # ⚠️ 2순위를 '전체 섹션 수' 로 했다가 회귀를 냈습니다. 14865344 에서
    #    【 래프트 】×8 이 들어간 11개짜리가 3개짜리를 이겼습니다.
    #    많다고 좋은 게 아니라 서로 달라야 좋습니다.
    fish = ["낚시", "방법"]
    many = [{"title": "저챗"}] + [{"title": "래프트"}] * 8 + [{"title": "저챗"}] * 2
    few = [{"title": "저챗"}, {"title": "래프트"}, {"title": "낚시 방법"}]
    assert score_sections(many, fish) == (0, 2)
    assert score_sections(few, fish) == (1, 3)
    assert score_sections(few, fish) > score_sections(many, fish)


def test_activity_spans_ignores_passing_mentions():
    """
    활동 이름만 "반드시 넣어라" 고 시켰더니 16937979 에서 【 트위치밈 월드컵 】
    이 01:05 에 열렸습니다. 실제 시작은 02:43 입니다. 채팅의 "월드컵" 17건은
    02:20~04:30 에 몰려 있고 01:10 에는 지나가는 말 1건뿐이었는데, 그 1건을
    보고 거기에 연 것입니다. 몇 건 이상 몰린 구간만 후보로 줍니다.
    """
    from modules.timeline_group import activity_spans

    chat = (
        [{"content": "그거 월드컵으로 알아보는거임?", "offset_ms": 4200 * 1000}]  # 지나가는 말
        + [{"content": f"월드컵 ㅋㅋ {i}", "offset_ms": (8600 + i) * 1000}
           for i in range(4)]                                          # 몰린 곳
        + [{"content": "ㅋㅋㅋ", "offset_ms": 100 * 1000}]
    )
    spans = activity_spans(chat, ["월드컵"], bucket=600, min_hits=2)
    assert len(spans) == 1, spans
    start, end = spans[0]
    assert start <= 8600 < end          # 몰린 곳은 들어오고
    assert not (start <= 4200 < end)    # 지나가는 말 한 건은 빠집니다

    # 활동어가 없거나 채팅이 없으면 힌트를 안 붙입니다 (빈 목록)
    assert activity_spans(chat, []) == []
    assert activity_spans(None, ["월드컵"]) == []
    assert activity_spans([], ["월드컵"]) == []


def test_squash_repeats_merges_consecutive_sections():
    """바로 이어지는 같은 섹션 제목은 묶음 역할을 못 하므로 합칩니다."""
    from modules.timeline_group import squash_repeats

    many = [{"title": "저챗"}] + [{"title": "래프트"}] * 8 + [{"title": "저챗"}] * 2
    assert [s["title"] for s in squash_repeats(many)] == ["저챗", "래프트", "저챗"]
    # 떨어져 있는 같은 제목은 그대로 둡니다 (저챗 -> 게임 -> 저챗 은 정상)
    apart = [{"title": "저챗"}, {"title": "래프트"}, {"title": "저챗"}]
    assert len(squash_repeats(apart)) == 3
    assert squash_repeats([]) == []


def test_chat_author_prefix_is_stripped_but_parens_survive():
    """
    채팅을 "[시각] 작성자: 내용" 으로 넘기다 보니 LLM 이 작성자까지 베낍니다.
    실측(14865344): 322개 중 10개, (16937979): 113개 중 5개.

    다만 괄호 접두사는 정답에서 정상으로 쓰는 표기라 살아남아야 합니다.
    처음 만든 정규식이 "(맥락) 믿힌 살인성게다" 의 "(맥락) " 까지 떼어갔습니다.
    """
    from modules.title_style import polish, strip_chat_author

    # 떼야 하는 것
    assert polish("다음팟tv: 애기랑 애기엄마 타있는 좌석 다른곳 보냈는데") \
        == "애기랑 애기엄마 타있는 좌석 다른곳 보냈는데"
    assert polish("계춘회) 난 이딴 ㅈ같은 옷도 소화가능한 외모다") \
        == "난 이딴 ㅈ같은 옷도 소화가능한 외모다"

    # 살려야 하는 것
    assert polish("(맥락) 믿힌 살인성게다") == "(맥락) 믿힌 살인성게다"
    assert polish("(소리주의) 레제 생ㄹ 3일컷 할듯") == "(소리주의) 레제 생ㄹ 3일컷 할듯"
    assert polish("쌍룡냥이 등장") == "쌍룡냥이 등장"          # 콜론이 없으면 안 건드림
    assert polish("오늘의 결론: 안 됨") == "오늘의 결론: 안 됨"   # 앞머리에 공백이 있으면 안 건드림

    # 이름 목록을 주면 그 목록에 있을 때만 뗍니다
    assert strip_chat_author("루이에욤: 추네 배고파", {"루이에욤"}) == "추네 배고파"
    assert strip_chat_author("루이에욤: 추네 배고파", {"딴사람"}) == "루이에욤: 추네 배고파"

    # 주인장이 두 번째로 찾아낸 꼴: 콜론도 괄호도 없이 그냥 붙습니다.
    #   "02:48:00 LOWSCREAM 더빙 개잘하시네"
    #   (LOWSCREAM 이 실제 작성자이고 02:48:05 에 "더빙 개잘하시네" 를 쳤습니다)
    # 이건 이름 목록이 있어야만 가립니다.
    names = {"LOWSCREAM", "쌍룡냥이"}
    assert strip_chat_author("LOWSCREAM 더빙 개잘하시네", names) == "더빙 개잘하시네"
    # 짐작으로 떼면 안 됩니다 - 목록이 없으면 그대로 둡니다
    assert strip_chat_author("LOWSCREAM 더빙 개잘하시네") == "LOWSCREAM 더빙 개잘하시네"
    # 이름이 곧 사건인 제목은 살립니다 (떼면 "등장" 만 남아 뜻이 없음)
    assert strip_chat_author("쌍룡냥이 등장", names) == "쌍룡냥이 등장"
    # 목록에 없는 이름(스트리머 등)은 안 건드립니다
    assert strip_chat_author("해블린 보바통", names) == "해블린 보바통"


def test_style_checker_accepts_real_human_titles():
    """
    사람이 쓴 정답 타임라인을 검사기가 통과시켜야 한다. 방송별로 각각 확인한다.
    오탐률이 5%를 넘으면 검사기 규칙이 현실과 어긋난 것이다.

    한 방송만 보면 과적합된다. 실제로 첫 방송만으로 만든 규칙이 두 번째 방송에서
    11% 오탐을 냈고, 거기서 '등장'·'이야기'가 금지어가 아님을 알았다.
    """
    import re
    fixtures = sorted((Path(__file__).resolve().parent / "fixtures").glob("gt_*.txt"))
    if not fixtures:
        return  # 정답 데이터가 없는 환경에서는 건너뜀

    pattern = re.compile(r"^(?:-\s*)?(?:\d+:)?\d{1,2}:\d{2}\s*[-–—.]?\s+(.*)$")
    checked = 0

    # 시각으로 시작하는 줄은 전부 제목이 뽑혀야 합니다.
    # ⚠️ 예전에는 '50건 이상'으로 검사했는데, 그건 파싱이 아니라 방송 길이를
    #    재는 자였습니다. 항목 46개짜리 정답(독케익 하우스2)이 들어오자
    #    파싱은 멀쩡한데 실패했습니다. 편수에 안 흔들리는 기준으로 바꿉니다.
    stamped = re.compile(r"^(?:-\s*)?(?:\d+:)?\d{1,2}:\d{2}\b")

    for fixture in fixtures:
        titles = []
        stamp_lines = 0
        for line in fixture.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if stamped.match(line):
                stamp_lines += 1
            match = pattern.match(line)
            if match and match.group(1).strip():
                titles.append(match.group(1).strip())

        # ⚠️ 2026-12-29: 여기 '>= 20' 이 남아 있었습니다. 바로 위 주석이
        #    "편수에 안 흔들리는 기준으로 바꿉니다" 라고 해놓고 편수 기준을
        #    그대로 둔 겁니다. 12개짜리 정답(16889956, 시간당 1.8개)이 들어오자
        #    파싱은 멀쩡한데 또 실패했습니다. 이 검사의 목적은 '파일이 아예
        #    안 읽혔나' 하나뿐이고, 그건 아래 85% 비율이 이미 봅니다.
        assert stamp_lines >= 5, f"{fixture.name} 을 못 읽었습니다: {stamp_lines}줄"
        # 제목 없이 시각만 적은 줄이 정답에도 몇 개 있습니다(예: "- 02:11:24").
        assert len(titles) >= stamp_lines * 0.85, (
            f"{fixture.name} 파싱이 덜 됨: 시각 줄 {stamp_lines}개 중 {len(titles)}개만 제목이 나옴")
        flagged = [t for t in titles if style_flags(t)]
        rate = len(flagged) / len(titles)
        # 성긴 정답(12개)에서는 1건만 걸려도 8%라 비율 기준이 과민해집니다.
        # 이 검사가 잡으려는 건 '규칙이 사람 말투와 체계적으로 어긋남'이지
        # 한 건의 애매한 제목이 아닙니다. 그래서 1건은 봐줍니다.
        #   (예전에 이 기준 때문에 제목을 지어내 fixture 에 넣은 적이 있습니다.
        #    사람이 쓴 말만 들어가야 이 테스트가 의미를 가집니다)
        assert len(flagged) <= max(1, len(titles) * 0.05), (
            f"{fixture.name}: 사람 제목 {len(flagged)}/{len(titles)}건({rate:.1%})을 오탐. "
            f"예: {flagged[:3]}"
        )
        assert sum(style_score(t) for t in titles) / len(titles) >= 0.95
        checked += 1

    assert checked >= 1


def test_generate_titles_passes_keypool_not_executor():
    """
    회귀: _generate_titles 안에서 KeyPool 변수명이 ThreadPoolExecutor 에 가려지면
    실행 시점에 executor 객체가 API 키 자리로 넘어가 401 이 나고 전량 실패한다.
    """
    from modules import pipeline
    import inspect

    source = inspect.getsource(pipeline._generate_titles)
    assert "as executor:" in source, "executor 변수명이 pool 로 되돌아갔습니다"
    assert "key_pool" in source, "KeyPool 변수명이 key_pool 이 아닙니다"

    # 클로저가 실제로 KeyPool 을 넘기는지 확인
    captured = {}

    def fake_generate(api_key, *args, **kwargs):
        captured["api_key"] = api_key
        return None

    original = pipeline.llm_prompt.generate_timeline_chapter
    pipeline.llm_prompt.generate_timeline_chapter = fake_generate
    try:
        task = pipeline.store.create("https://chzzk.naver.com/video/1", "1")
        peak = {"start_sec": 0, "end_sec": 60, "peak_sec": 30, "chat_volume": 5}
        stt = {0: {"peak": peak, "dialogue": [{"time_sec": 1, "speaker": "S1", "text": "안녕"}]}}
        pipeline._generate_titles(
            task.task_id, stt, [], "key-a,key-b", "nvidia", None, lambda: False,
        )
    finally:
        pipeline.llm_prompt.generate_timeline_chapter = original

    assert "api_key" in captured, "work() 가 호출되지 않았습니다"
    assert isinstance(captured["api_key"], pipeline.llm_prompt.KeyPool), (
        f"API 키 자리에 {type(captured['api_key']).__name__} 가 넘어갔습니다 "
        "— 변수 섀도잉이 되살아났습니다"
    )



# ==================================================================== 극한 상황 방어
def test_chat_crawl_escapes_persistent_429():
    """회귀: 429만 계속 오는 서버에서 취소 없이도 루프가 끝나야 한다."""
    import json as _json
    import requests as _rq
    from modules import chat_crawler as cc

    class Always429:
        headers = {}
        def __init__(self): self.calls = 0
        def get(self, url, params=None, timeout=None):
            self.calls += 1
            r = _rq.Response(); r.status_code = 429; r._content = b"{}"
            return r

    sess = Always429()
    orig_session, orig_sleep = cc.create_session, cc.time.sleep
    cc.create_session, cc.time.sleep = (lambda: sess), (lambda _s: None)
    try:
        cc.fetch_chzzk_chat("1", 600)          # should_cancel 없이 호출
    finally:
        cc.create_session, cc.time.sleep = orig_session, orig_sleep
    assert sess.calls < 50, f"429에서 빠져나오지 못함 ({sess.calls}회 요청)"

    # 커서가 안 늘어나는 악성 응답도 즉시 끝나야 한다
    class StuckCursor:
        headers = {}
        def __init__(self): self.calls = 0
        def get(self, url, params=None, timeout=None):
            r = _rq.Response(); r.status_code = 200
            self.calls += 1
            r._content = _json.dumps(
                {"content": {"videoChats": [], "nextPlayerMessageTime": 0}}).encode()
            return r

    sess2 = StuckCursor()
    cc.create_session, cc.time.sleep = (lambda: sess2), (lambda _s: None)
    try:
        cc.fetch_chzzk_chat("1", 600)
    finally:
        cc.create_session, cc.time.sleep = orig_session, orig_sleep
    assert sess2.calls < 10, f"커서 고정 응답에서 무한루프 ({sess2.calls}회)"


def test_overlapping_stt_windows_are_transcribed_once():
    """
    구간은 4분인데 피크는 2분 간격으로도 나와서, 피크마다 따로 자르면 같은
    오디오를 두 번씩 전사합니다.

    실측 2026-12-29 (정답 10편, 방송 110.2시간):
        전사한 오디오 207.5시간 / 방송 110.2시간 = 1.88배
        구간 합집합 109.7시간 = 방송의 99%
    '채팅으로 자리를 찍어 조금만 전사한다'는 설계의 장점이 사라지고, 전체를
    다 듣고 그 위에 88%를 덤으로 더 듣고 있었습니다.
    """
    from modules.stt_engine import group_peaks_into_blocks, slice_dialogue

    def peak(sec, dur=240):
        return {"peak_sec": sec, "start_sec": sec, "duration_sec": dur}

    # 2분 간격 피크 5개 -> 창이 전부 겹치므로 한 덩어리여야 한다
    peaks = [peak(s) for s in (0, 120, 240, 360, 480)]
    blocks = group_peaks_into_blocks(peaks, block_max_sec=1800)
    assert len(blocks) == 1, f"겹치는 창이 안 묶였다: {len(blocks)}덩어리"
    assert blocks[0]["start"] == 0 and blocks[0]["end"] == 720
    raw = sum(p["duration_sec"] for p in peaks)          # 1200초
    cut = blocks[0]["end"] - blocks[0]["start"]          # 720초
    assert cut < raw, "덩어리가 원래 합보다 커졌다"

    # 멀리 떨어진 피크는 따로 묶여야 한다
    far = group_peaks_into_blocks([peak(0), peak(9999)], block_max_sec=1800)
    assert len(far) == 2, "안 겹치는 창까지 한 덩어리로 묶었다"

    # 상한을 넘기면 쪼개져야 한다 (긴 오디오를 한 번에 올리면 메모리가 터집니다)
    many = [peak(s) for s in range(0, 3600, 120)]
    capped = group_peaks_into_blocks(many, block_max_sec=600)
    assert capped, "덩어리가 하나도 안 나왔다"
    assert all(b["end"] - b["start"] <= 600 for b in capped), \
        f"상한을 넘은 덩어리가 있다: {[b['end'] - b['start'] for b in capped]}"

    # 어느 경우든 피크가 사라지면 안 된다
    for blks, src in ((blocks, peaks), (far, [peak(0), peak(9999)]),
                      (capped, many)):
        assert sum(len(b["peaks"]) for b in blks) == len(src), "피크가 유실됐다"
        for b in blks:
            for pk in b["peaks"]:
                s0 = pk["start_sec"]
                s1 = s0 + pk["duration_sec"]
                assert b["start"] <= s0 and s1 <= b["end"], \
                    f"창이 덩어리 밖으로 삐져나왔다: {s0}-{s1}"

    # 덩어리 전사 결과를 창별로 자르면 그 창의 발화만 나와야 한다
    whole = [{"time_sec": t, "text": f"발화{t}"} for t in (10, 130, 250, 700)]
    assert [d["time_sec"] for d in slice_dialogue(whole, 120, 360)] == [130, 250]
    assert slice_dialogue(whole, 1000, 1240) == [], "창 밖 발화가 섞여 들어왔다"
    # 경계: 시작은 포함, 끝은 제외
    assert [d["time_sec"] for d in slice_dialogue(whole, 10, 130)] == [10]


def test_dedupe_catches_title_contained_in_longer_one():
    """
    제목을 슬래시로 여러 화제를 잇게 한 뒤로, 짧은 제목이 긴 제목에 통째로
    들어있어도 중복으로 안 걸렸습니다. 자카드는 한쪽이 길면 분모가 커져서
    포함 관계를 놓칩니다.

    실측 (극기주1일차 16806576):
      01:27  인간 진주 그거 편도가 가끔씩 주는 간식 아님? / 가짜사랑 열창 / 굿즈나 사라고
      01:29  인간 진주 그거 편도가 가끔씩 주는 간식 아님?
    자카드 0.59 라 기준 0.72 를 못 넘어 둘 다 살아남았습니다.
    """
    from modules.utils import dedupe_timeline, similarity, containment

    long_t = "인간 진주 그거 편도가 가끔씩 주는 간식 아님? / 가짜사랑 열창 / 굿즈나 사라고"
    short_t = "인간 진주 그거 편도가 가끔씩 주는 간식 아님?"

    assert similarity(long_t, short_t) < 0.72, "자카드가 이미 걸렸다면 이 테스트는 무의미"
    assert containment(long_t, short_t) > 0.9, "포함도가 포함 관계를 못 잡는다"

    kept = dedupe_timeline([{"time": "01:27:00", "title": long_t},
                            {"time": "01:29:00", "title": short_t}])
    assert len(kept) == 1, f"포함 관계 중복이 안 걸렸다: {[k['title'] for k in kept]}"
    assert kept[0]["time"] == "01:27:00", "더 풍부한 앞엣것이 남아야 한다"

    # 짧은 제목까지 지우면 누락이 됩니다. 이 프로젝트는 과잉보다 누락이 더 나쁩니다.
    tiny = [{"time": "02:40:00", "title": "하면 하지"},
            {"time": "02:42:00", "title": "하면 하지 / 라면 냄새 같은 거야"}]
    assert len(dedupe_timeline(tiny)) == 2, \
        "짧은 제목은 우연한 포함이 잦아 남겨야 하는데 지워졌다"

    # 서로 다른 사건은 당연히 둘 다 남아야 합니다.
    diff = [{"time": "03:00:00", "title": "절반을 버려 물감 1980만 원 똥색 루프"},
            {"time": "03:05:00", "title": "개떡이 98퍼 진돗개 골든리트리버 인간 스포이드"}]
    assert len(dedupe_timeline(diff)) == 2, "다른 사건을 중복으로 지웠다"


def test_partial_chat_is_not_reported_as_complete():
    """
    갓 올라온 VOD 는 채팅 다시보기가 아직 채워지는 중이라, 서버가 방송 중간에서
    nextPlayerMessageTime=None 을 돌려줍니다. 그건 '채팅 끝'이 아니라 '아직 없음'인데
    둘이 똑같이 생겼습니다.

    실제로 2026-12-23 에 16시간 방송(57,242초)을 5시간 12분(18,720초)까지만 받고도
    "채팅 수집 완료"를 찍었고, 뒤 단계가 그걸 믿고 88분을 태워 1/3짜리 타임라인을
    만들었습니다. 없는 구간은 '사건 없음'과 구분이 안 돼서 재채점도 못 합니다.
    """
    import json as _json
    import requests as _rq
    from modules import chat_crawler as cc

    class HalfWay:
        """영상 절반쯤에서 next=None 을 주는 서버."""
        headers = {}
        def __init__(self): self.t = 0
        def get(self, url, params=None, timeout=None):
            r = _rq.Response(); r.status_code = 200
            self.t += 60_000                      # 한 페이지에 1분씩
            chats = [{"playerMessageTime": self.t,
                      "profile": '{"nickname":"ㄱ"}',
                      "content": "ㅋㅋ"}]
            # 600초(=방송 1200초의 절반)를 넘기면 "더 없다"고 답한다
            nxt = None if self.t >= 600_000 else self.t
            r._content = _json.dumps(
                {"content": {"videoChats": chats, "nextPlayerMessageTime": nxt}}).encode()
            return r

    orig_session, orig_sleep = cc.create_session, cc.time.sleep
    cc.create_session, cc.time.sleep = (lambda: HalfWay()), (lambda _s: None)
    try:
        log = cc.fetch_chzzk_chat("1", 1200)       # 방송은 1200초
    finally:
        cc.create_session, cc.time.sleep = orig_session, orig_sleep

    rep = cc.LAST_REPORT
    assert log, "채팅은 받아져야 한다"
    assert rep.get("complete") is False, \
        f"절반만 받고도 완료로 보고했다 (coverage={rep.get('coverage')})"
    assert rep["coverage"] < 0.6, f"커버리지 계산이 틀렸다: {rep}"
    assert rep["stop_reason"], "종료 사유가 비어 있다"

    # 끝까지 받은 경우는 완료로 나와야 한다 (경고가 늘 뜨면 아무도 안 본다)
    class ToTheEnd(HalfWay):
        def get(self, url, params=None, timeout=None):
            r = _rq.Response(); r.status_code = 200
            self.t += 60_000
            chats = [{"playerMessageTime": self.t,
                      "profile": '{"nickname":"ㄱ"}',
                      "content": "ㅋㅋ"}]
            nxt = None if self.t >= 1_200_000 else self.t
            r._content = _json.dumps(
                {"content": {"videoChats": chats, "nextPlayerMessageTime": nxt}}).encode()
            return r

    cc.create_session, cc.time.sleep = (lambda: ToTheEnd()), (lambda _s: None)
    try:
        cc.fetch_chzzk_chat("1", 1200)
    finally:
        cc.create_session, cc.time.sleep = orig_session, orig_sleep
    assert cc.LAST_REPORT.get("complete") is True, \
        f"끝까지 받았는데 미완료로 봤다: {cc.LAST_REPORT}"


def test_parse_chat_item_truncates_spam():
    """1000자 도배가 그대로 통과하면 프롬프트가 터진다."""
    spam = "ㅋ" * 1000
    parsed = _parse_chat_item({"playerMessageTime": 0, "content": spam,
                               "nickname": "도배범"})
    assert parsed is not None
    assert len(parsed["content"]) <= config.CHAT_MAX_MESSAGE_LEN + 1,         f"도배가 안 잘림: {len(parsed['content'])}자"
    # 정상 채팅은 건드리면 안 된다
    ok = _parse_chat_item({"playerMessageTime": 0, "content": "오 왔네",
                           "nickname": "시청자"})
    assert ok["content"] == "오 왔네"


def test_slice_chat_caps_total_chars():
    """건수만 제한하면 긴 메시지가 섞였을 때 컨텍스트가 폭발한다."""
    spam = "가" * 500
    chat = [{"offset_ms": i * 1000, "sec": i, "minute": 0, "time": "",
             "author": f"u{i}", "content": spam} for i in range(300)]
    sliced = slice_chat_around(chat, 0, 300)
    total = sum(len(c["content"]) for c in sliced)
    assert total <= config.CHAT_SLICE_MAX_CHARS + 500, f"총 {total:,}자나 넘어감"
    assert sliced, "전부 잘려나가면 안 된다"


def test_collapse_hallucinated_repeats():
    """무음 구간에서 Whisper가 뱉는 동일 문장 반복을 접는다."""
    from modules.stt_engine import collapse_hallucinated_repeats

    halluc = [{"time_sec": i * 3, "time": "", "speaker": "S", "text": "감사합니다"}
              for i in range(60)]
    out = collapse_hallucinated_repeats(halluc)
    assert len(out) <= 3, f"환각 반복이 안 접힘: {len(out)}줄"
    assert "60회" in out[-1]["text"], "반복 횟수 표시가 없음"

    # 정상 대화는 그대로 둬야 한다
    normal = [{"time_sec": i, "time": "", "speaker": "S", "text": t}
              for i, t in enumerate(["어 왔어", "누구야", "어 왔어", "ㅋㅋㅋ"])]
    assert len(collapse_hallucinated_repeats(normal)) == 4
    # 두 번 반복은 자연스러운 말이므로 살린다
    twice = [{"time_sec": i, "time": "", "speaker": "S", "text": "아니야"}
             for i in range(2)]
    assert len(collapse_hallucinated_repeats(twice)) == 2
    assert collapse_hallucinated_repeats([]) == []



# ==================================================================== 2단 구조
def test_attach_subitems_matches_human_nesting():
    """
    정답 데이터의 서브 항목 20개를 휴리스틱이 재현해야 한다.
    (부모는 전부 '손님 등장'이었고, 시간차 최대 11분·자식 최대 4개였다)
    """
    import re
    from modules.timeline_group import attach_subitems

    fixture = (Path(__file__).resolve().parent
               / "fixtures" / "gt_14833297_계춘회_4주년.txt")
    if not fixture.exists():
        return

    pattern = re.compile(r"^(-\s*)?((?:\d+:)?\d{1,2}:\d{2})\s*[-–—.]?\s+(.*)$")
    truth = []
    for line in fixture.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("【"):
            continue
        match = pattern.match(line)
        if not match:
            continue
        truth.append({"time_sec": hms_to_sec(match.group(2)),
                      "title": match.group(3).strip(),
                      "human_sub": bool(match.group(1))})

    # 사람이 부모로 삼은 '손님 등장' 항목들
    parents = {"1:49:52", "2:01:40", "2:07:00", "2:20:30", "2:27:55", "2:44:05",
               "2:54:40", "3:03:15", "3:10:30", "3:23:25", "3:58:10", "4:17:17"}
    parent_secs = {hms_to_sec(p) for p in parents}
    for item in truth:
        item["type"] = "join" if item["time_sec"] in parent_secs else "highlight"

    out = attach_subitems([dict(i) for i in truth])
    by_sec = {i["time_sec"]: i for i in out}

    tp = sum(1 for i in truth if i["human_sub"] and by_sec[i["time_sec"]]["level"] == 1)
    fn = sum(1 for i in truth if i["human_sub"] and by_sec[i["time_sec"]]["level"] == 0)
    fp = sum(1 for i in truth if not i["human_sub"] and by_sec[i["time_sec"]]["level"] == 1)

    assert fn == 0, f"사람이 묶은 걸 {fn}개 놓침"
    assert tp == 20, f"서브 항목 {tp}개만 재현 (20개여야 함)"
    assert fp <= 3, f"과잉 묶음 {fp}개 — 창이 너무 넓다"


def test_attach_subitems_guards():
    from modules.timeline_group import attach_subitems, SUB_MAX_CHILDREN

    # 손님이 없으면 전부 평평해야 한다
    flat = [{"time_sec": i * 60, "type": "funny", "title": f"t{i}"} for i in range(6)]
    assert all(i["level"] == 0 for i in attach_subitems(flat))

    # 자식 개수 상한
    many = [{"time_sec": 0, "type": "join", "title": "니니아"}]
    many += [{"time_sec": 60 * i, "type": "funny", "title": f"t{i}"} for i in range(1, 9)]
    out = attach_subitems(many)
    assert sum(1 for i in out if i["level"] == 1) == SUB_MAX_CHILDREN

    # 너무 멀면 안 묶는다
    far = [{"time_sec": 0, "type": "join", "title": "카린"},
           {"time_sec": 60 * 60, "type": "funny", "title": "한참 뒤"}]
    assert attach_subitems(far)[1]["level"] == 0
    assert attach_subitems([]) == []


def test_section_prompt_gets_what_streamer_actually_said():
    """
    ⚠️ 이 테스트가 막는 것: 섹션 LLM 에게 소제목만 주고 구간 제목을 시키는 동작입니다.

    소제목은 'ㅋㅋㅋ 대참사' 같은 10자짜리라 무슨 게임인지가 안 적혀 있습니다.
    근거 없이 지으라고 시키면 못 만들거나 지어냅니다. 방송인이 한 말은
    이미 STT 로 뽑아놓고 제목만 만들고 버리던 것입니다.
    """
    from modules.timeline_group import _build_listing, _speech_map

    items = [{"time_sec": 600, "time": "0:10:00", "title": "ㅋㅋㅋ 대참사"},
             {"time_sec": 4200, "time": "1:10:00", "title": "이거 왜 이래"}]
    stt = {
        600: {"peak": {}, "dialogue": [{"text": "자 래프트 시작할게요"},
                                       {"text": "상어 온다 상어"}]},
        4200: {"peak": {}, "dialogue": [{"text": "낚시대 어디 갔지"}]},
    }
    listing = _build_listing(items, _speech_map(stt))
    assert "래프트" in listing, "방송인이 한 말이 프롬프트에 안 들어갔습니다"
    assert "낚시대" in listing
    assert "ㅋㅋㅋ 대참사" in listing, "소제목도 그대로 남아 있어야 합니다"

    # STT 가 없으면(=예전 동작) 근거 줄이 아예 없습니다. 그 상태를 구분할 수 있어야 합니다.
    assert "말:" not in _build_listing(items, {})


def test_chat_topic_words_surface_the_game_name():
    """
    ⚠️ 이 테스트가 막는 것: 섹션 근거로 STT 만 쓰는 동작입니다.

    STT 만 주면 LLM 이 '들리는 말'로 이름을 짓습니다. 실측으로 `노움 강도단` 을
    '사악한 노움 전투', `엑스컴 2` 를 '트럼프 보이스 모드 & 클린봇' 이라고
    불렀습니다. 시청자는 게임 이름을 정확히 칩니다 — 그 구간 채팅에
    '노움' 70번, '엑스컴' 23번이 있었습니다.
    """
    from modules.timeline_group import (_topic_index, _topic_words,
                                        TOPIC_BUCKET_SEC)

    chat = []
    # 방송 내내 나오는 말은 화제어가 되면 안 됩니다. 게임 이름만 뒤쪽에 몰립니다.
    for bucket in range(12):
        base = bucket * TOPIC_BUCKET_SEC
        for n in range(30):
            chat.append({"sec": base + n, "content": "ㅋㅋㅋ 개웃기네"})
        if bucket >= 8:
            for n in range(30, 60):
                chat.append({"sec": base + n, "content": "노움 강도단 재밌다"})

    index = _topic_index(chat)
    late = _topic_words(index, 10 * TOPIC_BUCKET_SEC)
    early = _topic_words(index, 1 * TOPIC_BUCKET_SEC)

    assert "노움" in late, f"게임 이름이 화제어에 없습니다: {late}"
    assert "노움" not in early, "게임을 안 하던 구간에 이름이 새면 안 됩니다"
    assert "개웃기네" not in late, f"방송 내내 나오는 말이 섞였습니다: {late}"


def test_section_prompt_carries_chat_topic_words():
    """화제어를 뽑아만 두고 프롬프트에 안 넣으면 아무 소용이 없습니다."""
    from modules.timeline_group import _build_listing, TOPIC_BUCKET_SEC

    chat = []
    for bucket in range(12):
        base = bucket * TOPIC_BUCKET_SEC
        for n in range(30):
            chat.append({"sec": base + n, "content": "ㅋㅋㅋ 개웃기네"})
        if bucket >= 8:
            for n in range(30, 60):
                chat.append({"sec": base + n, "content": "노움 강도단 재밌다"})

    items = [{"time_sec": 10 * TOPIC_BUCKET_SEC, "time": "1:40:00",
              "title": "ㅋㅋㅋ 대참사"}]
    listing = _build_listing(items, {}, chat)
    assert "채팅:" in listing, "화제어 줄이 프롬프트에 없습니다"
    assert "노움" in listing, f"게임 이름이 프롬프트에 안 실렸습니다:\n{listing}"

    # 채팅을 안 주면(=예전 동작) 그 줄이 아예 없습니다.
    assert "채팅:" not in _build_listing(items, {}, None)


def test_build_sections_wires_chat_into_the_prompt():
    """
    함수는 멀쩡한데 호출부가 채팅을 안 넘기면 아무 일도 안 일어납니다.
    실제로 프롬프트에 실려 나가는지를 LLM 호출을 가로채서 확인합니다.
    """
    from modules import llm_prompt, timeline_group
    from modules.timeline_group import build_sections, TOPIC_BUCKET_SEC

    sent: dict = {}

    def fake_post(url, pool, payload):
        sent["prompt"] = payload["messages"][-1]["content"]
        return {"choices": [{"message": {"content": '{"sections":[]}'},
                             "finish_reason": "stop"}]}

    chat = []
    for bucket in range(12):
        base = bucket * TOPIC_BUCKET_SEC
        for n in range(30):
            chat.append({"sec": base + n, "content": "ㅋㅋㅋ 개웃기네"})
        if bucket >= 8:
            for n in range(30, 60):
                chat.append({"sec": base + n, "content": "노움 강도단 재밌다"})

    timeline = [{"time_sec": 8 * TOPIC_BUCKET_SEC + i * 60,
                 "time": sec_to_hms(8 * TOPIC_BUCKET_SEC + i * 60),
                 "title": f"항목{i}", "level": 0} for i in range(10)]

    original = llm_prompt._post_with_retry
    try:
        llm_prompt._post_with_retry = fake_post
        timeline_group.build_sections(timeline, "key", chat_log=chat)
    finally:
        llm_prompt._post_with_retry = original

    assert sent.get("prompt"), "LLM 호출 자체가 안 갔습니다"
    assert "노움" in sent["prompt"], "채팅이 프롬프트까지 배선되지 않았습니다"


def test_returning_to_a_game_still_shows_its_name():
    """
    ⚠️ 사람은 같은 게임으로 돌아옵니다. 정답 6편에도 콜 오브 듀티·데드 바이
    데이라이트가 두 번씩 나옵니다. 화제어를 누적으로 지우면 두 번째 구간에서
    게임 이름이 사라져 '돌아왔다'는 신호가 통째로 없어집니다.
    """
    from modules.timeline_group import _build_listing, TOPIC_BUCKET_SEC

    chat = []
    for bucket in range(30):
        base = bucket * TOPIC_BUCKET_SEC
        for n in range(30):
            chat.append({"sec": base + n, "content": "ㅋㅋㅋ 개웃기네"})
        # 게임 → 저챗 → 같은 게임
        if bucket < 8 or bucket >= 22:
            for n in range(30, 60):
                chat.append({"sec": base + n, "content": "노움 강도단 재밌다"})

    items = [{"time_sec": b * TOPIC_BUCKET_SEC,
              "time": sec_to_hms(b * TOPIC_BUCKET_SEC),
              "title": f"항목{b}"} for b in range(30)]
    listing = _build_listing(items, {}, chat)

    tail = listing[len(listing) // 2:]
    assert "노움" in tail, "게임으로 돌아온 뒤에도 이름이 보여야 합니다"


def test_section_stage_can_use_its_own_model():
    """
    섹션은 방송당 호출 1번이라 강한 모델을 써도 비용이 없는데, 소제목 200번과
    같은 모델을 강제하고 있었습니다. gpt-oss-20b 는 섹션을 못 합니다(정답 8편
    40구간 실측 — config.SECTION_LLM_MODEL 주석). 단계별로 갈라져야 합니다.
    """
    from modules.timeline_group import resolve_section_model

    saved = (config.SECTION_LLM_PROVIDER, config.SECTION_LLM_MODEL)
    try:
        config.SECTION_LLM_PROVIDER, config.SECTION_LLM_MODEL = "", ""
        assert resolve_section_model("nvidia", "openai/gpt-oss-20b") == ("nvidia", "openai/gpt-oss-20b")

        config.SECTION_LLM_MODEL = "deepseek-chat"
        config.SECTION_LLM_PROVIDER = "deepseek"
        assert resolve_section_model("nvidia", "openai/gpt-oss-20b") == ("deepseek", "deepseek-chat")

        config.SECTION_LLM_MODEL = ""          # 제공자만 바꾸면 그 제공자의 기본 모델
        assert resolve_section_model("nvidia", "openai/gpt-oss-20b") == ("deepseek", None)
    finally:
        config.SECTION_LLM_PROVIDER, config.SECTION_LLM_MODEL = saved


def test_build_sections_honours_section_model_override():
    """설정을 읽기만 하고 실제 호출에 안 쓰면 소용없습니다. 나가는 payload 를 봅니다."""
    from modules import llm_prompt, timeline_group

    sent: dict = {}

    def fake_post(url, pool, payload):
        sent["model"] = payload["model"]
        sent["url"] = url
        return {"choices": [{"message": {"content": '{"sections":[]}'},
                             "finish_reason": "stop"}]}

    timeline = [{"time_sec": 600 * i, "time": sec_to_hms(600 * i),
                 "title": f"항목{i}", "level": 0} for i in range(10)]
    saved = (config.SECTION_LLM_PROVIDER, config.SECTION_LLM_MODEL)
    original = llm_prompt._post_with_retry
    try:
        llm_prompt._post_with_retry = fake_post
        config.SECTION_LLM_PROVIDER, config.SECTION_LLM_MODEL = "openai", "gpt-4o"
        timeline_group.build_sections(timeline, "key", "nvidia", "openai/gpt-oss-20b")
    finally:
        llm_prompt._post_with_retry = original
        config.SECTION_LLM_PROVIDER, config.SECTION_LLM_MODEL = saved

    assert sent.get("model") == "gpt-4o", f"섹션 모델 설정이 호출에 안 실렸습니다: {sent}"
    assert "openai.com" in sent.get("url", ""), "제공자 설정이 호출에 안 실렸습니다"


def test_chat_topic_words_survive_broken_chat():
    """채팅이 깨진 모양으로 와도 섹션 생성이 죽으면 안 됩니다."""
    from modules.timeline_group import _topic_index, _topic_words

    assert _topic_words(_topic_index(None), 0) == []
    broken = [None, "문자열", {"sec": None}, {"content": None}, {}]
    assert _topic_words(_topic_index(broken), 0) == []


def test_section_evidence_survives_broken_stt():
    """STT 가 깨진 모양으로 와도 섹션 생성이 죽으면 안 됩니다."""
    from modules.timeline_group import _speech_map

    assert _speech_map(None) == {}
    assert _speech_map({"x": None, 1: {"dialogue": None},
                        2: {"dialogue": [{"text": None}, "문자열"]},
                        3: {"dialogue": [{"text": "  "}]}}) == {}


def test_section_coverage_counts_only_its_own_range():
    """
    ⚠️ 예전 버그: '시작 시각 이후의 모든 항목'을 세서 앞 섹션은 무조건 통과했습니다.
    세야 하는 건 다음 섹션 전까지, 즉 그 섹션이 실제로 덮는 범위입니다.
    """
    from modules.timeline_group import _sanitize_sections

    # 앞쪽에 항목 2개뿐인 구간 + 뒤쪽에 5개인 구간
    items = [{"time_sec": s} for s in (0, 600, 3600, 4200, 4800, 5400, 6000)]
    out = _sanitize_sections(
        [{"start": "0:00:00", "title": "저챗"}, {"start": "1:00:00", "title": "래프트"}],
        items)
    titles = [s["title"] for s in out]
    assert "래프트" in titles, "항목 5개짜리 구간이 탈락하면 안 됩니다"
    assert "저챗" not in titles, "항목 2개짜리 구간이 통과하면 안 됩니다"


def test_sections_reject_hallucinated_times():
    """LLM이 목록에 없는 시각을 주면 실제 항목으로 스냅해야 한다."""
    from modules.timeline_group import _sanitize_sections

    items = [{"time_sec": s} for s in (0, 600, 1800, 3600, 5400, 7200)]

    # 목록에 없는 시각(0:31:07)은 가장 가까운 실제 항목(0:30:00)으로 붙어야 한다
    out = _sanitize_sections(
        [{"start": "0:31:07", "title": "래프트", "note": "w. 유봄냥"}], items)
    assert out, "환각 시각이라고 통째로 버리면 안 된다"
    assert out[0]["start_sec"] == 1800, f"스냅 실패: {out[0]['start_sec']}"
    assert out[0]["note"] == "w. 유봄냥"

    # 끝자락으로 스냅돼 덮는 항목이 얼마 없으면 섹션으로 치지 않는다
    assert _sanitize_sections([{"start": "99:99:99", "title": "래프트"}], items) == []

    # 제목이 비었거나 지나치게 길면 버린다
    assert _sanitize_sections([{"start": "0:10:00", "title": ""}], items) == []
    assert _sanitize_sections([{"start": "0:10:00", "title": "가" * 40}], items) == []
    # 서로 너무 가까운 섹션은 하나만 남는다
    close = _sanitize_sections(
        [{"start": "0:00:00", "title": "가"}, {"start": "0:10:00", "title": "나"}], items)
    assert len(close) == 1


def test_render_timeline_uses_human_notation():
    from modules.timeline_group import render_timeline

    timeline = [
        {"time_sec": 100, "time": "0:01:40", "title": "니니아", "type": "join", "level": 0},
        {"time_sec": 300, "time": "0:05:00", "title": "니아야 내일 볼까?",
         "type": "funny", "level": 1},
        {"time_sec": 900, "time": "0:15:00", "title": "고래다!", "type": "highlight",
         "level": 0},
    ]
    sections = [{"start_sec": 900, "start": "0:15:00", "title": "래프트",
                 "note": "w. 유봄냥"}]
    text = render_timeline(timeline, sections)
    assert "【 래프트 】 w. 유봄냥" in text
    assert "- 0:05:00 니아야 내일 볼까?" in text
    assert "0:01:40 니니아" in text
    # 섹션 헤더는 해당 항목 앞에 와야 한다
    assert text.index("래프트") < text.index("고래다!")



# ==================================================================== 게스트 이름
def test_extract_guests_from_title():
    """VOD 제목의 '(w. A, B, C)' 표기는 공짜로 얻는 정답이다."""
    assert extract_guests_from_title(
        "260803 새벽세시 데바데 (w. 모라라, 해블린, 연리, 유봄냥)"
    ) == ["모라라", "해블린", "연리", "유봄냥"]
    assert extract_guests_from_title(
        "260822 4주년 기념 뒷풀이 / 래프트 (w. 유봄냥, 해블린, 연리)"
    ) == ["유봄냥", "해블린", "연리"]
    # 다른 표기들
    assert extract_guests_from_title("공포게임 [with 뚜띠]") == ["뚜띠"]
    assert extract_guests_from_title("합방 (feat. 아이네 / 징버거)") == ["아이네", "징버거"]
    assert extract_guests_from_title("노래방 (w. 유봄냥님)") == ["유봄냥"]
    # 게스트 표기가 없으면 빈 목록
    assert extract_guests_from_title("그냥 혼자 하는 방송") == []
    assert extract_guests_from_title("") == []


def test_discover_names_finds_steady_cohosts():
    """
    회귀: 합방 게스트는 방송 내내 고르게 언급돼서 버스트니스로는 안 잡힌다.
    (실측: 15.8시간 합방에서 게스트 4명 중 0명 검출)
    제목 파싱과 호격("연리야") 두 경로로 잡아야 한다.
    """
    chat = []
    # 200분 동안 고르게 언급되는 공동 방송인 — 버스트 신호가 없다
    for minute in range(0, 200, 4):
        chat.append({"minute": minute, "sec": minute * 60, "author": f"시청자{minute % 40}",
                     "content": "초코냥아 이쪽"})
    # 같은 빈도의 일반 명사 (호격으로는 안 부른다)
    for minute in range(0, 200, 4):
        chat.append({"minute": minute, "sec": minute * 60, "author": f"시청자{minute % 40}",
                     "content": "발전기 돌려"})

    found = discover_names(chat, title="데바데 (w. 모라라)")
    names = {n["name"] for n in found}
    assert "초코냥" in names, f"호격으로 불린 이름을 놓침: {names}"
    assert "모라라" in names, "제목의 게스트를 놓침"
    assert "발전기" not in names, "호격 아닌 일반 명사가 이름으로 잡힘"


def test_burst_score_is_length_independent():
    """
    회귀: 예전 burst = peak/(total/전체분) 는 영상이 길수록 값이 폭발해서
    드문 단어가 전부 1위를 먹었다. (15.8시간에서 점수 1300)
    """
    def build(total_minutes):
        chat = []
        for i in range(26):     # 5분에 26번 몰려서 불림 = 진짜 등장
            chat.append({"minute": 5, "sec": 300 + i, "author": f"u{i}",
                         "content": "칠구링 왔다"})
        chat.append({"minute": total_minutes - 1, "sec": (total_minutes - 1) * 60,
                     "author": "u0", "content": "끝"})
        return chat

    short = {n["name"]: n["burst"] for n in discover_names(build(60))}
    long = {n["name"]: n["burst"] for n in discover_names(build(950))}
    assert "칠구링" in short and "칠구링" in long
    assert abs(short["칠구링"] - long["칠구링"]) < 1.0, (
        f"영상 길이에 따라 버스트가 달라짐: 60분 {short['칠구링']} vs 950분 {long['칠구링']}")
    assert long["칠구링"] < 100, f"버스트 값이 비정상적으로 큼: {long['칠구링']}"



def test_collect_chat_roles_finds_managers():
    """
    치지직은 profile.userRoleCode 로 역할을 준다.
    매니저는 대개 동료 스트리머라 이름 소스로서 가장 정확하다.
    (실측: 매니저 6명 중 5명이 정답 타임라인 제목 그 자체)
    """
    chat = [
        {"minute": 0, "sec": 0, "author": "계춘회", "content": "비상",
         "role": "streamer"},
        {"minute": 1, "sec": 60, "author": "만디 2", "content": "ㅋㅋ",
         "role": "streaming_chat_manager"},
        {"minute": 2, "sec": 120, "author": "연 리", "content": "fm이뭐야??",
         "role": "streaming_chat_manager"},
        {"minute": 3, "sec": 180, "author": "그냥시청자", "content": "ㅋㅋㅋ",
         "role": "common_user"},
        {"minute": 4, "sec": 240, "author": "만디 2", "content": "또",
         "role": "streaming_chat_manager"},
    ]
    roles = collect_chat_roles(chat)
    assert roles["streamer"] == "계춘회"
    # 닉네임 군더더기 정리: "만디 2" -> "만디", "연 리" -> "연리"
    assert roles["managers"] == ["만디", "연리"], roles["managers"]
    assert len(roles["streamer_says"]) == 1
    assert roles["streamer_says"][0]["content"] == "비상"

    # 역할 정보가 없는 옛 데이터에서도 죽지 않아야 한다
    empty = collect_chat_roles([{"minute": 0, "sec": 0, "author": "a", "content": "b"}])
    assert empty["streamer"] is None and empty["managers"] == []
    assert collect_chat_roles([])["managers"] == []


def test_discover_names_promotes_managers():
    chat = [{"minute": i, "sec": i * 60, "author": "시청자", "content": "ㅋㅋ",
             "role": "common_user"} for i in range(30)]
    chat.append({"minute": 5, "sec": 300, "author": "소니쇼", "content": "헉",
                 "role": "streaming_chat_manager"})
    found = discover_names(chat)
    assert "소니쇼" in {n["name"] for n in found}
    top = found[0]
    assert top["source"] == "매니저", f"매니저가 최우선이어야 함: {top}"



# ==================================================================== 악의적 입력 방어
def test_normalize_type_survives_non_string():
    """
    회귀: LLM이 type 에 숫자를 넣으면 그 구간 항목이 통째로 날아갔다.
    ({"type": 999} -> AttributeError: 'int' object has no attribute 'strip')
    """
    assert normalize_type(999) == "highlight"
    assert normalize_type(None) == "highlight"
    assert normalize_type([1, 2]) == "highlight"
    assert normalize_type({"a": 1}) == "highlight"
    assert normalize_type("join") == "join"          # 정상 동작은 유지


def test_llm_garbage_response_never_crashes():
    """LLM 응답은 신뢰할 수 없는 입력이다. 파싱되는 JSON이면 뭐든 들어올 수 있다."""
    peak = {"start_sec": 4920, "end_sec": 5160, "peak_sec": 4980, "chat_volume": 300}
    garbage = [
        {"time": "01:23:00", "title": 123, "type": "join"},
        {"time": "01:23:00", "title": ["리스트"], "confidence": 0.5},
        {"time": "01:23:00", "title": "x", "type": 999, "confidence": [1]},
        {"time": None, "title": "널 시간", "confidence": None},
        {"time": 123456, "title": "숫자 시간"},
        {"time": "01:23:00", "title": "x", "confidence": "높음"},
        {"time": "01:23:00", "title": "x", "confidence": -5},
        {"title": "시간 필드가 아예 없음"},
    ]
    for parsed in garbage:
        out = sanitize_chapter(parsed, peak, None, None)
        if out is not None:
            assert isinstance(out["title"], str)
            assert isinstance(out["type"], str)
            assert 0.0 <= out["confidence"] <= 1.0
            assert peak["start_sec"] <= out["time_sec"] <= peak["end_sec"]


def test_generate_chapter_returns_item_without_network():
    """
    회귀: generate_timeline_chapter 의 마지막 줄이 존재하지 않는 이름(dialogue)을
    참조해 NameError 로 죽던 버그. (매개변수 이름은 dialogue_log 다)

    LLM 호출은 전부 성공했는데 조립 단계에서 터지므로 로그에는
    '구간 처리 실패(건너뜀): name 'dialogue' is not defined' 만 남고
    타임라인이 통째로 비어 나온다. 108구간 실측에서 결과 0개가 나왔다.

    기존 파이프라인 테스트는 이 함수 자체를 가짜로 갈아끼워서 진짜 본문이
    한 번도 실행되지 않았고, 그래서 57개 테스트가 전부 통과하고도 못 잡았다.
    여기서는 네트워크만 막고 함수 본문은 실제로 끝까지 통과시킨다.
    """
    from modules import llm_prompt

    peak = {"start_sec": 5540, "end_sec": 5780, "peak_sec": 5605, "chat_volume": 120}
    dialogue = [{"time_sec": 5600, "speaker": "SPEAKER_00", "text": "와 이거 거미게다"}]
    chat = [{"time_sec": 5605, "text": "ㅋㅋㅋㅋ"}]

    original = llm_prompt._post_with_retry
    llm_prompt._post_with_retry = lambda *a, **kw: {
        "choices": [{"message": {"content":
            '{"time":"01:33:25","title":"와 이거 거미게","type":"highlight","confidence":0.8}'},
            "finish_reason": "stop"}]
    }
    try:
        items = llm_prompt.generate_timeline_chapter(
            "test-key", dialogue, chat, peak, "nvidia", None, {})
    finally:
        llm_prompt._post_with_retry = original

    assert items, "정상 응답인데 빈 목록이 나왔다 (조립 단계에서 실패)"
    assert items[0]["title"] == "와 이거 거미게"
    assert peak["start_sec"] <= items[0]["time_sec"] <= peak["end_sec"]


def test_window_can_yield_multiple_events():
    """
    회귀: 4분 창 하나에서 항목을 하나만 뽑느라 재현율이 묶여 있던 문제.

    실측(낚시방법 편): 정답 99개 중 79개가 이미 분석 창 안에 들어와 있는데
    재현율은 60.6% 였다. 창 20개가 정답을 2~3개씩 품고 있었고, 창당 하나만
    내보내느라 최대 21개를 못 냈다.

    두 번째 항목은 피크(채팅 폭발)가 설명하지 못하는 사건이므로 시각을
    피크로 끌어오면 안 된다. 그러면 첫 항목과 겹쳐 사라진다. STT 대사
    시각에 맞추고, 대사로 뒷받침되지 않으면 버린다.

    ⚠️ 기본값은 창당 1개다. 다중 추출은 재현율을 60.6% → 69.7% 로 올리지만
    정밀도가 40.8% → 32.4% 로 떨어져 F1 이 48.8% → 44.2% 로 나빠졌다.
    그래서 config.LLM_MAX_ITEMS_PER_WINDOW 뒤에 두고 껐다. 이 테스트는
    그 기능 자체가 살아 있는지만 확인한다.
    """
    import config
    from modules import llm_prompt

    peak = {"start_sec": 5540, "end_sec": 5780, "peak_sec": 5605, "chat_volume": 120}
    dialogue = [
        {"time_sec": 5600, "text": "와 이거 거미게다"},
        {"time_sec": 5700, "text": "아 복어한테 또 죽었어"},
    ]
    parsed = {"items": [
        {"time": "01:33:25", "title": "거미게 등장", "type": "highlight"},
        {"time": "01:35:00", "title": "복어한테 또 죽음", "type": "highlight"},
    ]}

    original = config.LLM_MAX_ITEMS_PER_WINDOW
    try:
        # 기본값(1)에서는 첫 항목만 나와야 한다
        config.LLM_MAX_ITEMS_PER_WINDOW = 1
        one = llm_prompt.sanitize_chapters(parsed, peak, {}, dialogue)
        assert len(one) == 1, f"기본값은 창당 1개여야 한다: {one}"

        config.LLM_MAX_ITEMS_PER_WINDOW = 3
        items = llm_prompt.sanitize_chapters(parsed, peak, {}, dialogue)
        assert len(items) == 2, f"두 사건이 다 나와야 한다: {items}"
        assert items[0]["time_sec"] != items[1]["time_sec"], "시각이 겹치면 중복 제거에 사라진다"
        assert items[1]["time_sec"] == 5700, "두 번째는 STT 대사 시각에 맞춰야 한다"

        # 대사로 뒷받침되지 않는 두 번째 항목은 버린다
        lonely = llm_prompt.sanitize_chapters(
            {"items": [
                {"time": "01:33:25", "title": "거미게 등장"},
                {"time": "01:36:50", "title": "근거 없는 사건"},   # 대사가 없는 시각
            ]}, peak, {}, dialogue)
        assert len(lonely) == 1, f"근거 없는 항목은 버려야 한다: {lonely}"
    finally:
        config.LLM_MAX_ITEMS_PER_WINDOW = original

    # 옛 형식(단일 객체)도 계속 받아야 한다
    legacy = llm_prompt.sanitize_chapters(
        {"time": "01:33:25", "title": "거미게 등장"}, peak, {}, dialogue)
    assert len(legacy) == 1


def test_peak_sec_refines_to_seconds_without_overshooting():
    """
    peak_sec 은 초 단위로 당기되, **사건보다 늦어서는 안 된다**.

    이 테스트는 원래 "peak_sec 은 항상 분 경계여야 한다" 였습니다.
    근거가 "분의 시작을 쓰면 편차가 0초(실측)" 였는데, 2027-01-01 에 정답
    744개로 직접 재보니 **분 경계는 정답보다 중앙 27초 이릅니다**. 정답의
    90.6% 가 초를 가지고 있고 그 초 자리가 거의 고르게 퍼져 있어서(평균
    26.9초), 분 경계로 내리는 한 평균 27초가 일러지는 건 산수입니다.
    옛 근거가 무엇을 쟀는지는 모르겠으나 이 수치와 맞지 않습니다.

    주인장: "앵간하면 앞에 있어야해 사건보다 이른 시간에 타임라인이 찍혀야해
    앵간하면 나는 플마 5초에서 이른10초 정도가 베스트라고 봐"

    그래서 지켜야 할 성질이 '분 경계' 자체가 아니라 두 가지로 바뀌었습니다:
      1) 밋밋한 구간은 건드리지 않는다 (분 경계는 '절대 안 지나친다'는 장점)
      2) 당기더라도 사건 시작을 넘어가지 않는다
    """
    chat = []
    # 12분대에 채팅이 몰리되, 몰림의 무게중심은 분 후반부에 둔다.
    for sec in range(700, 760):
        chat.append({"minute": sec // 60, "sec": sec, "offset_ms": sec * 1000,
                     "time": sec_to_hms(sec), "author": f"u{sec}",
                     "content": "ㅋㅋㅋㅋ 미쳤다", "role": ""})
    for minute in range(0, 30):
        for i in range(3):
            sec = minute * 60 + i
            chat.append({"minute": minute, "sec": sec, "offset_ms": sec * 1000,
                         "time": sec_to_hms(sec), "author": f"bg{sec}",
                         "content": "ㅇㅇ", "role": ""})

    peaks = analyze_chat_peaks(chat, 50, 1.0)
    assert peaks, "피크가 하나도 안 잡혔다"

    # 이 합성 데이터에서 사건은 700초부터입니다(그때부터 ㅋㅋ 가 쏟아짐).
    spike = [p for p in peaks if 660 <= p["peak_sec"] <= 760]
    assert spike, f"몰린 구간을 못 잡음: {[p['peak_sec'] for p in peaks]}"
    for peak in spike:
        assert peak["peak_sec"] <= 700, (
            f"peak_sec {peak['peak_sec']} 이 사건 시작(700초)을 지나쳤다. "
            "클릭하면 이미 지난 장면이 나온다"
        )

    # 분석 구간은 분 경계 기준 그대로여야 합니다. 여기까지 밀리면 STT 가
    # 들을 범위와 채팅을 자를 범위가 같이 어긋납니다.
    for peak in peaks:
        assert peak["anchor_sec"] % 60 == 0, (
            f"anchor_sec {peak['anchor_sec']} 이 분 경계가 아니다")
        assert peak["anchor_sec"] == peak["minute"] * 60
        assert peak["start_sec"] <= peak["peak_sec"] <= peak["end_sec"], (
            "보여줄 시각이 분석 구간 밖으로 나갔다")

    # 밋밋한 구간(배경 채팅만 있는 분)은 분 경계 그대로 둡니다.
    flat = [p for p in peaks if not (660 <= p["peak_sec"] <= 760)]
    for peak in flat:
        assert peak["peak_sec"] == peak["minute"] * 60, (
            f"밋밋한 {peak['minute']}분을 건드렸다 -> {peak['peak_sec']}")


def test_merge_gap_smaller_than_human_spacing():
    """
    회귀: 병합 간격이 재현율의 최대 병목이었다. (2026-08-26)

    사람이 쓴 정답은 연속 항목의 26~58%가 4분 이내 간격이다. 그런데 기본
    병합 간격이 4분이라, 사람이 별개로 찍는 순간들을 하나로 뭉갰다.

    낚시방법 편 실측: 후보 346개가 정답의 83.8%를 커버하는데,
    4분 병합이 108개로 줄이면서 54.5%로 떨어졌다. (병합에서만 29건 증발)

    간격을 다시 키우려는 사람을 위해 근거를 여기 박아둔다.
    """
    from pathlib import Path
    import config

    fixtures = sorted(Path(__file__).parent.joinpath("fixtures").glob("gt_*.txt"))
    assert fixtures, "정답 파일이 있어야 이 테스트가 의미 있다"

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools.score_timeline import parse_truth

    tight_ratios = []
    for path in fixtures:
        items, _ = parse_truth(path)
        gaps = [(items[i + 1]["time_sec"] - items[i]["time_sec"]) / 60
                for i in range(len(items) - 1)]
        assert gaps, f"{path.name}: 항목이 너무 적다"
        tight = sum(1 for g in gaps if g <= config.PEAK_MERGE_GAP_MIN)
        tight_ratios.append(tight / len(gaps))

    worst = max(tight_ratios)
    assert worst <= 0.35, (
        f"병합 간격 {config.PEAK_MERGE_GAP_MIN}분이면 사람이 별개로 찍은 항목의 "
        f"{worst * 100:.0f}%가 뭉개진다. 간격을 줄여라. "
        f"(근거: tools/diagnose_recall.py)"
    )


def test_bare_name_title_is_flagged():
    """
    회귀: 말투 규칙이 '손님이 오면 이름만 써라, 그게 표준형'이라고 했는데,
    정답 366건 중 이름만 쓴 제목은 2건(0.5%)뿐이었다. 2건을 표준형으로
    일반화한 규칙이었고, 그 결과 LLM 출력의 6%가 "샤메이", "추네" 처럼
    아무 정보 없는 이름 한 줄이 됐다.

    이름만 있는 제목은 잡고, 이름 뒤에 사건이 붙으면 통과시켜야 한다.
    """
    from modules.title_style import style_flags

    for bare in ("연리", "모라라", "  릴파  "):
        flags = style_flags(bare)
        assert any("이름만" in f for f in flags), f"{bare!r} 를 못 잡았다: {flags}"

    for ok in ("연리 계속하자", "테리랑 디코 시작", "독케익 너도 슬리데린이야",
               "선장 모자", "그게 뭔데"):
        flags = style_flags(ok)
        assert not any("이름만" in f for f in flags), f"{ok!r} 를 오탐했다: {flags}"


def test_confidence_separates_strong_and_weak_evidence():
    """
    회귀: 신뢰도가 아무것도 구분하지 못하던 문제. (2026-08-26)

    옛 공식은 신호가 없는 named 에 +0.15(피크의 72%가 해당), 가장 센 신호인
    arrival 에는 +0.05 만 줬다. 게다가 has_voice 에 +0.25 를 줬는데 이제는
    모든 구간에 STT 결과가 있어 상수다. 그래서 맞은 항목과 틀린 항목의
    신뢰도 중앙값이 똑같이 0.65 로 나왔다. 정렬해도 걸러도 쓸모가 없었다.

    실측 효과(정답 4편 피크 641개, 기준 적중률 42.4%):
        arrival>=6  +30.0%p / laugh>=15 +26.2%p / debut +11.6%p
        named -0.6%p (신호 없음) / type=join -0.5%p (신호 없음)
    """
    from modules.llm_prompt import evidence_confidence

    dialogue = [{"text": "말"} for _ in range(12)]
    strong = evidence_confidence(
        {"arrival_count": 20, "laugh_count": 40, "debut": ["연리"],
         "chat_volume": 300, "named": True},
        dialogue, {})
    weak = evidence_confidence(
        {"arrival_count": 0, "laugh_count": 0, "chat_volume": 10, "named": True},
        dialogue, {})

    assert strong > weak + 0.2, (
        f"강한 근거({strong})와 약한 근거({weak})가 충분히 안 갈린다")

    # named 만 다른 두 피크는 같은 값이어야 한다. (측정상 신호가 없다)
    base = {"arrival_count": 0, "laugh_count": 0, "chat_volume": 10}
    assert (evidence_confidence({**base, "named": True}, dialogue, {})
            == evidence_confidence({**base, "named": False}, dialogue, {})), \
        "named 는 실측상 신호가 없다. 가중치를 주면 안 된다"


def test_max_tokens_fits_reasoning_model():
    """
    회귀: max_tokens 가 900이라 추론형 모델의 답이 잘리던 문제. (2026-08-26)

    기본 모델 openai/gpt-oss-20b 는 JSON 앞에 생각을 길게 쓴다. 한 구간에
    1,333 토큰을 썼는데 한도가 900 이라 답을 뱉기 전에 잘렸고(finish=length),
    파싱 실패 → 형식 재요청으로 이어졌다. 158구간 중 68%가 이 경로를 탔다.
    호출 수가 두 배가 되어 느려지고, 재요청도 실패하면 그 구간은 사라진다.
    """
    import config
    assert config.LLM_MAX_TOKENS >= 2000, (
        f"max_tokens={config.LLM_MAX_TOKENS} 는 추론형 모델에 부족하다. "
        "1,333 토큰을 쓴 실측 사례가 있다."
    )


def test_section_title_cannot_forge_markup():
    """
    회귀: 섹션 제목은 LLM이 쓴 글자가 그대로 사용자 클립보드로 간다.
    '】' 나 개행이 통과하면 가짜 섹션과 링크가 유튜브 설명란까지 붙는다.
      LLM 출력: "래프트 】\n【 후원 링크 http://악성"
      렌더 결과: 【 래프트 】 【 후원 링크 http://악성 】
    """
    from modules.timeline_group import _sanitize_sections, render_timeline

    items = [{"time_sec": s} for s in range(0, 7200, 600)]
    evil = [{"start": "0:10:00",
             "title": "래프트 】\n【 후원 링크 http://악성",
             "note": "클릭! www.나쁨.com"}]
    out = _sanitize_sections(evil, items)
    assert out, "정상 부분까지 통째로 버리면 안 된다"
    for key in ("title", "note"):
        value = out[0][key]
        assert "】" not in value and "【" not in value, f"{key} 에 괄호 통과: {value!r}"
        assert "\n" not in value and "\r" not in value
        assert "http" not in value and "www." not in value, f"{key} 에 링크 통과: {value!r}"

    text = render_timeline([{"time_sec": 600, "time": "0:10:00", "title": "x"}], out)
    assert text.count("【") == 1, f"섹션이 위조됨:\n{text}"


def test_render_timeline_survives_broken_items():
    from modules.timeline_group import render_timeline

    for broken in ([], [{}], [{"time_sec": None}], [{"title": None, "time_sec": 0}], None):
        assert isinstance(render_timeline(broken, None), str)
    # 섹션에 필드가 없어도 죽지 않는다
    render_timeline([{"time_sec": 0, "title": "x"}], [{"start_sec": 0}])
    render_timeline([{"time_sec": 0, "title": "x"}], [{"title": "제목만"}])

    # 모든 항목보다 뒤에서 시작하는 섹션이 조용히 사라지면 안 된다
    text = render_timeline(
        [{"time_sec": 100, "time": "0:01:40", "title": "앞"}],
        [{"start_sec": 99999, "title": "미래섹션"}])
    assert "미래섹션" in text


def test_slice_chat_never_returns_empty_window():
    """
    회귀: 첫 메시지 하나가 글자수 예산보다 크면 결과가 통째로 비어
    LLM이 채팅을 한 줄도 못 보게 된다.
    """
    huge = [{"sec": 0, "minute": 0, "content": "가" * (config.CHAT_SLICE_MAX_CHARS + 999)}]
    assert slice_chat_around(huge, 0, 10), "구간에 채팅이 있는데 빈 목록을 돌려줬다"
    # 구간이 역전돼도 죽지 않는다
    assert isinstance(slice_chat_around(huge, 100, 50), list)


def test_analysis_skips_malformed_chat_items():
    """
    캐시 JSON 등 외부 목록도 들어온다. KeyError 로 죽으면
    수십 분짜리 수집 결과가 통째로 날아간다.
    """
    from modules.trigger_learner import discover_names as _discover

    malformed = [
        {},                                             # 필드 없음
        {"minute": 0},                                  # content 없음
        {"minute": "문자", "content": "x"},              # 타입 이상
        {"minute": -5, "content": "x", "author": "a"},   # 음수 (리스트 크기가 음수가 됨)
        "문자열",                                        # dict 조차 아님
    ]
    assert analyze_chat_peaks(malformed) == []
    assert _discover(malformed) == []

    # 정상 항목이 섞여 있으면 그건 살려야 한다
    mixed = malformed + [
        {"minute": 0, "sec": i, "content": "ㅋㅋㅋ 레전드", "author": f"u{i}"}
        for i in range(60)
    ]
    assert isinstance(analyze_chat_peaks(mixed), list)


def test_style_helpers_tolerate_non_string():
    for bad in (123, None, [], {}, 4.5):
        assert isinstance(polish(bad), str)
        assert isinstance(style_flags(bad), list)
        assert 0.0 <= style_score(bad) <= 1.0


def test_expected_peak_count_handles_bad_duration():
    from modules.title_style import expected_peak_count

    for bad in (None, 0, -1, "문자열", float("nan"), float("inf"), float("-inf")):
        n = expected_peak_count(bad)
        assert isinstance(n, int) and n >= 1, f"{bad!r} -> {n!r}"
    assert expected_peak_count(9.1 * 3600) > expected_peak_count(1 * 3600)


def test_evidence_confidence_tolerates_bad_hints():
    from modules.llm_prompt import evidence_confidence

    for peak in (None, {}, {"debut": None}, {"debut": "문자열"},
                 {"spike_ratio": "abc"}, {"arrival_count": None}):
        for hints in (None, {}, {"speakers": None}, {"speakers": "문자열"},
                      {"title_candidates": "리스트가 아님"},
                      {"title_candidates": ["dict 가 아님"]}):
            value = evidence_confidence(peak, None, hints)
            assert 0.0 <= value <= 1.0


def test_keypool_no_deadlock_under_threads():
    """8스레드가 동시에 키를 잡아도 교착이 없어야 한다."""
    import threading

    pool = KeyPool(["k1", "k2", "k3"], rpm=1000, total_rpm=1000, scope="key")
    errors: list[str] = []

    def worker():
        try:
            for _ in range(60):
                pool.acquire()
        except Exception as exc:          # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)

    assert not any(t.is_alive() for t in threads), "교착 의심 (20초 내 미완료)"
    assert not errors, errors[0]


def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    passed, failed = 0, []

    print("=" * 66)
    print(f"  단위 테스트 {len(tests)}개 실행")
    print("=" * 66)

    for name, fn in tests:
        try:
            fn()
            print(f"  ✅ {name}")
            passed += 1
        except AssertionError as exc:
            print(f"  ❌ {name}\n       {exc}")
            failed.append(name)
        except Exception as exc:
            print(f"  💥 {name}\n       {type(exc).__name__}: {exc}")
            failed.append(name)

    print("=" * 66)
    print(f"  통과 {passed} / 전체 {len(tests)}")
    if failed:
        print(f"  실패: {', '.join(failed)}")
    print("=" * 66)
    return 1 if failed else 0



def test_always_present_person_is_not_an_arrival():
    """
    13시간 합방에서 같은 사람이 열 번 등장할 수는 없습니다.
    시청자는 사람이 들어올 때만 이름을 부르지 않고 말 걸 때도 부르는데,
    그걸 등장으로 읽어서 232개 중 70개가 "누구 등장"이 된 적이 있습니다.
    """
    # 내내 있는 사람: 13시간 내내 10분마다 언급됩니다.
    host = [{"sec": t, "content": "추네 뭐해"} for t in range(0, 48000, 600)]
    # 중간에 잠깐 들른 사람: 두 시점에만 나옵니다.
    guest = [{"sec": t, "content": "독케익 왔다"} for t in (20000, 20100)]
    profile = trigger_learner.presence_profile(host + guest, ["추네", "독케익"])

    assert profile["추네"]["always"] is True
    assert profile["독케익"]["always"] is False

    # 내내 있던 사람은 언제 물어도 '등장 아님'이어야 합니다.
    assert "'등장'으로 쓰지 마" in trigger_learner.describe_presence(profile, "추네", 30000)
    # 처음 나오는 시점은 진짜 등장일 수 있습니다.
    assert "첫 언급" in trigger_learner.describe_presence(profile, "독케익", 19000)


def test_output_example_does_not_teach_arrival_titles():
    """
    출력 형식 예시가 "니니아 등장"이면 모델이 그걸 그대로 베낍니다.
    실제로 그 예시 하나 때문에 결과의 30%가 등장 항목이 됐습니다.
    """
    assert "등장" not in llm_prompt._OUTPUT_FORMAT


def test_pipeline_passes_context_hints_to_llm():
    """
    맥락 단서(presence / laugh_notes / mood / 방송 제목)가 실제로 프롬프트까지
    가는지 확인합니다.

    병합 때 pipeline.py 를 통째로 상대 버전으로 받으면서 presence 배선이
    조용히 사라진 적이 있습니다. 프롬프트 규칙과 함수는 남아 있어서
    테스트도 통과하고 실행도 되는데, LLM 은 판정을 못 받는 상태였습니다.
    """
    from modules import pipeline

    captured = {}

    def fake_generate(api_key, dialogue, chat, peak, provider, model, hints):
        captured.update(hints or {})
        return []

    original = pipeline.llm_prompt.generate_timeline_chapter
    pipeline.llm_prompt.generate_timeline_chapter = fake_generate
    try:
        task = pipeline.store.create("https://chzzk.naver.com/video/1", "1")
        peak = {"start_sec": 0, "end_sec": 240, "peak_sec": 60, "chat_volume": 5,
                "laugh_count": 999, "mentions": ["니니아"]}
        stt = {0: {"peak": peak, "dialogue": []}}
        chat = ([{"sec": t, "content": "니니아 뭐해"} for t in range(0, 3000, 60)]
                + [{"sec": 62, "content": "체급으로 밀어버리네 ㅋㅋㅋ"}])
        pipeline._generate_titles(task.task_id, stt, chat, "key-a", "nvidia", None,
                                  lambda: False, "테스트 방송")
    finally:
        pipeline.llm_prompt.generate_timeline_chapter = original

    assert captured, "work() 가 호출되지 않았습니다"
    for key in ("presence", "laugh_notes", "mood", "broadcast_title"):
        assert key in captured, f"hints 에 {key} 가 없습니다 (배선이 끊겼습니다)"
    assert captured["broadcast_title"] == "테스트 방송"
    assert captured["presence"], "언급된 이름이 있는데 presence 판정이 비었습니다"


def test_llm_stage_resumes_from_cache(tmp_path_factory=None):
    """
    절전으로 중간에 죽으면 LLM 단계는 처음부터 다시 하고 있었습니다.
    (오디오·STT 는 이어받는데 이 단계만 아니었습니다)
    두 번째 실행에서 이미 만든 창은 LLM 을 안 부르고 캐시에서 꺼내야 합니다.
    """
    import tempfile
    from pathlib import Path
    from modules import pipeline

    calls = []

    def fake_generate(api_key, dialogue, chat, peak, provider, model, hints):
        calls.append(peak["peak_sec"])
        return [{"time": "00:01:00", "time_sec": 60, "title": "테스트 " + str(peak["peak_sec"])}]

    original_gen = pipeline.llm_prompt.generate_timeline_chapter
    original_dir = config.CACHE_DIR
    pipeline.llm_prompt.generate_timeline_chapter = fake_generate
    config.CACHE_DIR = Path(tempfile.mkdtemp())
    try:
        peaks = {sec: {"peak": {"start_sec": sec, "end_sec": sec + 240, "peak_sec": sec,
                                "chat_volume": 5}, "dialogue": []} for sec in (60, 360, 660)}
        task = pipeline.store.create("https://chzzk.naver.com/video/77", "77")
        first = pipeline._generate_titles(task.task_id, peaks, [], "k", "nvidia", None,
                                          lambda: False, "", video_no="77")
        assert len(calls) == 3 and len(first) == 3

        # 같은 영상을 다시 돌리면 LLM 호출이 0회여야 합니다.
        calls.clear()
        task2 = pipeline.store.create("https://chzzk.naver.com/video/77", "77")
        second = pipeline._generate_titles(task2.task_id, peaks, [], "k", "nvidia", None,
                                           lambda: False, "", video_no="77")
        assert calls == [], f"캐시가 있는데 LLM 을 다시 불렀습니다: {calls}"
        assert [x["title"] for x in second] == [x["title"] for x in first]
    finally:
        pipeline.llm_prompt.generate_timeline_chapter = original_gen
        config.CACHE_DIR = original_dir

if __name__ == "__main__":
    raise SystemExit(main())
