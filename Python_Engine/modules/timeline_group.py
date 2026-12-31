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
import math
import re
from collections import Counter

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
# 섹션은 영상당 1회 호출인데 temperature 0.3 이라 같은 입력에도 답이 달라집니다.
# 16937979(방송 제목 '트위치밈 월드컵') 실측:
#   실제 결과물     7개   ... 【 전라모텔 】 ...            ← 월드컵 없음
#   같은 걸 재실행  8개   ... 【 추네 버츄얼 월드컵 】 ...   ← 나옴
# 주인장이 "2:44 에 월드컵이 들어갔어야 한다" 고 짚은 게 이것입니다. 한 번만
# 뽑고 끝내면 운에 맡기는 셈이라, 몇 벌 뽑아서 방송 제목의 활동명이 들어간
# 쪽을 고릅니다. 호출이 3초라 비용은 거의 없습니다.
SECTION_PICKS = 3              # 몇 벌 뽑아서 고를지 (1 이면 예전처럼 첫 성공 채택)

# 방송 제목에서 활동명을 뽑을 때 버릴 말. 사람 이름·인사는 활동이 아닙니다.
_TITLE_NOISE = re.compile(r"\(.*?\)|\[.*?\]|\bw\.?\s*\S+|[0-9]{6}|함께|합방|방송|다시보기",
                          re.IGNORECASE)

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
      채팅: 노움, 강도단, 미니맵, 프레임
'말:' 은 그 시각에 방송인이 실제로 한 말이야.
'채팅:' 은 그 무렵 시청자들이 유독 많이 친 낱말이야.
**구간 제목은 이 둘을 근거로 지어. 소제목만 보고 게임 이름을 지어내지 마.**

게임 이름은 '채팅:' 쪽이 정확해. 방송인은 게임 이름을 잘 안 부르는데
시청자는 정확히 치거든. 위 예시라면 제목은 '노움 강도단' 이지
'사악한 노움 전투' 가 아니야. 들리는 말로 짓지 말고 채팅이 부르는 이름을 써.
채팅이 줄임말로 부르면(마썸카, 데바데) **그 줄임말을 그대로 써.** 시청자는 다
알아봐. 정식 이름이 뭔지 고민하지 마 — 모르는 이름을 풀어 쓰려고 애쓰다
답을 못 내는 것보다 줄임말 그대로가 훨씬 나아.
채팅에 게임 캐릭터·챔피언·아이템 이름이 여럿 보이면 그 게임이야.
같은 낱말이 30분 넘게 계속 올라오면 그건 저챗이 아니라 그 활동을 하는 중이야.
'채팅:' 에는 그 구간과 상관없는 낱말도 섞여 있어. 전부 쓰라는 게 아니라
게임·활동 이름으로 보이는 것만 골라 써.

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


_WORD = re.compile(r"[0-9a-zA-Z가-힣]{2,}")
_DIGITS = re.compile(r"^\d+$")
TOPIC_BUCKET_SEC = 600         # 화제어를 세는 통
TOPIC_WINDOW_SEC = 60 * 60     # 한 자리에서 훑는 범위 (아래 실측표)
TOPIC_TOP_K = 20               # 자리마다 보여줄 낱말 수
TOPIC_MIN_COUNT = 5


def _topic_index(chat_log: list[dict] | None):
    """
    10분 통마다 '어떤 낱말이 몇 번 나왔나'를 세어 둡니다.

    통을 세는 이유는 흔한 말을 자동으로 걸러내기 위해서입니다. 'ㅋㅋ' 나 이모티콘은
    모든 통에 나오니 점수가 0 에 수렴하고, 게임 이름처럼 특정 시간대에만 몰리는
    낱말이 올라옵니다. (고전적인 tf-idf 입니다)
    """
    buckets: dict[int, Counter] = {}
    for chat in chat_log or []:
        if not isinstance(chat, dict):
            continue
        try:
            bucket = int(chat.get("sec") or 0) // TOPIC_BUCKET_SEC
        except (TypeError, ValueError):
            continue
        # 한 사람이 같은 말을 도배해도 한 줄은 한 번으로 셉니다.
        buckets.setdefault(bucket, Counter()).update(
            w for w in set(_WORD.findall(str(chat.get("content", ""))))
            if not _DIGITS.match(w))
    doc_freq: Counter = Counter()
    for counter in buckets.values():
        doc_freq.update(counter.keys())
    return buckets, doc_freq, max(1, len(buckets))


def _topic_words(index, center_sec: int) -> list[str]:
    """그 시각 언저리에서 시청자들이 유독 많이 친 낱말."""
    buckets, doc_freq, total = index
    if not buckets:
        return []
    half = TOPIC_WINDOW_SEC // 2
    window: Counter = Counter()
    for bucket in range((center_sec - half) // TOPIC_BUCKET_SEC,
                        (center_sec + half) // TOPIC_BUCKET_SEC + 1):
        window.update(buckets.get(bucket, {}))
    scored = [(w, count * math.log(total / doc_freq[w]))
              for w, count in window.items()
              if count >= TOPIC_MIN_COUNT and doc_freq[w] < total]
    scored.sort(key=lambda x: -x[1])
    return [w for w, _ in scored[:TOPIC_TOP_K]]


def _build_listing(items: list[dict], speech: dict[int, str],
                   chat_log: list[dict] | None = None) -> str:
    """
    항목 목록에 근거를 끼워 넣습니다. 길이가 터지지 않게 솎습니다.

    근거는 두 가지입니다.
      말:   방송인이 한 말 (STT)
      채팅: 그 무렵 시청자들이 유독 많이 친 낱말

    ⚠️ 채팅을 넣는 이유. STT 만 주면 LLM 이 '들리는 말'로 이름을 짓습니다.
       실제로 `노움 강도단` 을 '사악한 노움 전투', `엑스컴 2` 를
       '트럼프 보이스 모드 & 클린봇' 이라고 불렀습니다. 그런데 시청자는
       게임 이름을 정확히 칩니다 — 그 두 구간의 채팅에 '노움' 70번,
       '엑스컴' 23번이 있었습니다.

       정답 6편(활동 구간 15개)으로 잰 회수율:
           집계창 30분 47% · 60분 53% · 90분 53%
       천장이 53%처럼 보이지만 글자 비교라 박습니다. 채팅은 '데바데' 라고
       쓰고 정답은 '데드 바이 데이라이트' 라 0 점인데 LLM 은 그 둘을 잇습니다.
       채팅으로도 못 잡는 건 `다양한 동작 프리셋 알아보기`·`머신 파티` 뿐이고,
       둘 다 이름이 아니라 묘사입니다.
    """
    # 근거를 붙일 자리를 고르게 흩뿌립니다. 앞부분에만 몰리면 뒷구간을 못 봅니다.
    step = max(1, len(items) // SECTION_EVIDENCE_SPOTS) if items else 1
    index = _topic_index(chat_log)
    lines: list[str] = []
    # 채팅 근거는 집계 창의 절반 간격으로만 찍습니다. 창이 60분인데 8분마다
    # 찍으면 이웃한 줄이 거의 같은 목록이 되어 프롬프트만 길어집니다.
    topic_gap = TOPIC_WINDOW_SEC // 2
    last_topic_sec: int | None = None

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

        if last_topic_sec is not None and sec - last_topic_sec < topic_gap:
            continue
        # ⚠️ 앞줄과 겹치는 낱말을 빼면 안 됩니다. 실측(15076095)으로 확인했습니다.
        #    "바로 앞자리와 겹치는 것만 빼기"를 했더니 한 줄에 1~3개만 남았고
        #    (`실시` / `핀란드, 데스노트` / `로또, 아저씨`), 게임 이름 `마썸카`는
        #    한 번 나온 뒤 항상 "앞자리에 있었던 것"이라 영영 지워졌습니다.
        #    LLM 은 그 잔여물을 보고 섹션을 '데스노트'라고 지었습니다.
        #    섹션을 정의하는 건 바로 그 '계속 나오는' 낱말입니다. 반복이 신호입니다.
        words = _topic_words(index, sec)
        if words:
            last_topic_sec = sec
            lines.append(f"    채팅: {', '.join(words)}")

    return "\n".join(lines)


def activity_words(vod_title: str) -> list[str]:
    """
    방송 제목에서 '활동' 로 쓸 만한 말만 남깁니다.

      "트위치밈 월드컵 (w.춘회)"        -> ["트위치밈", "월드컵"]
      "260824 낚시 방법 (w. 모라라...)"  -> ["낚시", "방법"]

    사람 이름(w. 뒤), 괄호 안, 날짜는 활동이 아니라 버립니다.
    """
    if not vod_title:
        return []
    cleaned = _TITLE_NOISE.sub(" ", str(vod_title))
    out = []
    for word in cleaned.split():
        word = word.strip("·,.!?~-_|/\\")
        if len(word) >= 2 and word not in out:
            out.append(word)
    return out[:6]


def squash_repeats(sections: list[dict]) -> list[dict]:
    """
    바로 이어지는 같은 제목을 하나로 합칩니다.

    ⚠️ 14865344 실측: 【 래프트 】 가 여덟 번 연속으로 나온 벌이 있었습니다.
       그건 섹션이 아니라 같은 말의 반복이라 묶음 역할을 못 합니다.
    """
    out: list[dict] = []
    for sec in sections:
        title = str(sec.get("title") or "").strip()
        if out and str(out[-1].get("title") or "").strip() == title:
            continue
        out.append(sec)
    return out


def activity_spans(chat_log: list[dict] | None, words: list[str],
                   bucket: int = 600, min_hits: int = 2) -> list[tuple[int, int]]:
    """
    활동 이름이 채팅에 몰리는 시간대를 찾습니다.

    ⚠️ 활동 이름만 "반드시 넣어라" 고 시켰더니 16937979 에서 【 트위치밈 월드컵 】
       이 01:05 에 열렸습니다. 실제 시작은 02:43 입니다. 채팅의 "월드컵" 17건을
       10분 단위로 세어보면 03:30(4) · 03:50(4) · 02:20(2) · 02:30(2) 에 몰려
       있고 01:10 에는 지나가는 말 1건뿐입니다. 그 1건을 보고 거기에 연 것입니다.
       -> 몇 건 이상 몰린 구간만 후보로 줍니다.
    """
    if not chat_log or not words:
        return []
    counts: dict[int, int] = {}
    for chat in chat_log:
        text = str(chat.get("content") or chat.get("message") or "")
        if not any(w in text for w in words):
            continue
        sec = int(chat.get("offset_ms", 0)) // 1000
        counts[sec // bucket] = counts.get(sec // bucket, 0) + 1

    hot = sorted(b for b, n in counts.items() if n >= min_hits)
    if not hot:
        return []
    spans: list[tuple[int, int]] = []
    start = prev = hot[0]
    for b in hot[1:]:
        if b - prev > 1:                 # 한 칸 넘게 벌어지면 다른 구간
            spans.append((start * bucket, (prev + 1) * bucket))
            start = b
        prev = b
    spans.append((start * bucket, (prev + 1) * bucket))
    return spans


def score_sections(sections: list[dict], words: list[str]) -> tuple[int, int]:
    """
    (활동명을 담은 섹션 수, 서로 다른 제목 수) 로 점수를 냅니다.

    방송 제목에 나온 활동이 섹션 제목에 하나도 없으면 그 방송의 주 활동을
    통째로 놓친 것입니다. 그래서 그 개수를 1순위로 봅니다.

    ⚠️ 2순위를 '전체 섹션 수' 로 했다가 회귀를 냈습니다. 14865344 에서
       【 래프트 】 ×8 이 들어간 11개짜리가 3개짜리를 이겨버렸습니다.
       많다고 좋은 게 아니라 **서로 달라야** 좋습니다.
    """
    if not sections:
        return (0, 0)
    hit = 0
    for sec in sections:
        title = str(sec.get("title") or "")
        if any(w in title for w in words):
            hit += 1
    distinct = len({str(s.get("title") or "").strip() for s in sections})
    return (hit, distinct)


def resolve_section_model(provider: str, model: str | None) -> tuple[str, str | None]:
    """섹션 단계에 쓸 (제공자, 모델). 전용 설정이 있으면 그걸, 없으면 소제목 것을 그대로."""
    if config.SECTION_LLM_MODEL:
        return (config.SECTION_LLM_PROVIDER or provider), config.SECTION_LLM_MODEL
    if config.SECTION_LLM_PROVIDER:
        return config.SECTION_LLM_PROVIDER, None      # 그 제공자의 기본 모델
    return provider, model


def build_sections(timeline: list[dict], api_key, provider: str = "nvidia",
                   model: str | None = None, stt_results: dict | None = None,
                   vod_title: str = "", chat_log: list[dict] | None = None) -> list[dict]:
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

    listing = _build_listing(items, _speech_map(stt_results), chat_log)
    words = activity_words(vod_title)
    if vod_title:
        # 방송 제목에 활동이 적혀 있는 경우가 많습니다("낚시 방법 알려드림").
        head = f"방송 제목: {_strip_markup(vod_title)[:80]}"
        if words:
            # 제목만 던져두면 LLM 이 그냥 지나칩니다. 16937979('트위치밈 월드컵')
            # 에서 섹션 7개에 월드컵이 한 번도 안 들어간 적이 있습니다. 활동을
            # 짚어주고 "반드시 찾아라" 고 해야 잡습니다.
            head += ("\n이 방송의 주 활동: " + " · ".join(words)
                     + "\n→ 이 활동을 한 구간이 반드시 섹션에 있어야 해. "
                       "소제목에 그 말이 안 보여도, 준비·세팅·시작 얘기가 오가는 "
                       "대목을 찾아서 그 활동 이름으로 섹션을 열어.")
            spans = activity_spans(chat_log, words)
            if spans:
                # ⚠️ 구간을 4개 그대로 줬더니 LLM 이 구간마다 섹션을 하나씩 열어
                #    【 트위치밈 월드컵 】 이 네 번 나왔습니다(squash_repeats 가
                #    합쳐서 결국 섹션이 2개로 줄었습니다). 월드컵은 02:19 부터
                #    끝까지 이어진 한 활동인데, 채팅에 그 말이 띄엄띄엄 나와서
                #    구간이 쪼개진 것뿐입니다. 처음~끝으로 묶어서 하나로 줍니다.
                spans = [(spans[0][0], spans[-1][1])]
                # 위치까지 일러주지 않으면 엉뚱한 데 엽니다(01:05 vs 실제 02:43).
                where = " , ".join(f"{sec_to_hms(a)}~{sec_to_hms(b)}" for a, b in spans)
                # ⚠️ "이 안에서 시작해, 밖에 열지 마" 라고만 했더니 다른 섹션까지
                #    안 만들어서 5개가 1~2개로 줄었습니다. 범위 제약은 그 활동
                #    섹션 하나에만 건다고 똑똑히 밝혀야 합니다.
                head += (f"\n→ 시청자가 그 활동을 입에 올린 때: {where}\n"
                         "   **그 활동 이름을 단 섹션은 하나만**, 이 범위 안에서 시작해.\n"
                         "   같은 이름으로 여러 번 열지 마. 중간에 딴짓을 했으면 "
                         "그건 그 딴짓 이름으로 따로 열어.\n"
                         "   나머지 섹션은 평소대로 소재가 바뀌는 곳마다 나눠. "
                         "이 범위와 상관없이 만들어.")
        listing = f"{head}\n\n{listing}"

    # 섹션만 다른 모델을 쓸 수 있습니다. 소제목용 소형 모델은 이 일을 못 합니다
    # (config.SECTION_LLM_MODEL 주석의 실측). 설정이 비어 있으면 소제목과 같은 모델.
    provider, model = resolve_section_model(provider, model)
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
    llm_prompt.apply_thinking_mode(payload)

    # 추론 모델은 같은 입력에도 어떤 날은 사고 과정만 쓰다가 끝납니다.
    # 영상 하나에 한 번뿐인 호출이라 몇 번 더 물어보는 편이 쌉니다.
    # (2026-09-01 실측: 같은 목록으로 1회차 0개 / 2회차 7개)
    if words:
        print(f"[section] 방송 제목의 활동: {', '.join(words)}")

    best: list[dict] = []
    best_score = (-1, -1)
    picks = max(1, SECTION_PICKS) if words else 1
    tries = picks + SECTION_ATTEMPTS - 1      # 빈 결과가 섞여도 picks 벌은 채우게

    got = 0
    for attempt in range(tries):
        if got >= picks:
            break
        try:
            data = llm_prompt._post_with_retry(provider_cfg["url"], pool, payload)
            text, finish = llm_prompt._read_choice(data)
            sections = _sanitize_sections(_extract(text), items)
            if not sections:
                print(f"[section] {attempt + 1}회차 빈 결과 (finish={finish})")
                continue
            got += 1
            score = score_sections(sections, words)
            print(f"[section] {attempt + 1}회차 섹션 {score[1]}개 · "
                  f"활동명 일치 {score[0]}개")
            if score > best_score:
                best, best_score = sections, score
            # 활동명이 잡혔으면 더 뽑을 필요가 없습니다.
            if score[0] > 0:
                break
        except Exception as exc:
            print(f"[section] {attempt + 1}회차 실패: {exc}")

    if best:
        best = squash_repeats(best)
        if words and best_score[0] == 0:
            # 못 잡았어도 섹션 자체는 내보냅니다. 없는 것보다는 낫습니다.
            print(f"[section] 방송 제목의 활동({', '.join(words)})을 "
                  f"{got}벌 모두 못 잡았습니다. 가장 나은 것으로 진행합니다.")
        return best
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
