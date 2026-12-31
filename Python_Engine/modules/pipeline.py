"""
pipeline.py - 4단계 분석 파이프라인 오케스트레이션

  1단계 채팅 수집 + 피크 탐지    (chat_crawler)
  2단계 오디오 다운로드          (yt-dlp)
  3단계 피크 구간 STT + 화자 분리 (WhisperX)
  4단계 LLM 소제목 생성          (NVIDIA / OpenAI / DeepSeek)

채팅 분석을 다운로드보다 먼저 하는 이유:
  피크가 0개로 나오면 수 GB짜리 오디오 다운로드가 통째로 헛수고가 되기 때문입니다.

각 단계 사이에 취소(cancel) 체크포인트가 있습니다.
"""
from __future__ import annotations

import io
import json
import random
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import config
from modules import (chat_crawler, downloader, llm_prompt, stt_engine,
                     title_style, timeline_group, trigger_learner)
from modules.chzzk_api import fetch_video_meta
from modules.task_store import store
from pathlib import Path

from modules.utils import dedupe_timeline, parse_video_no, sec_to_hms


class CancelledError(RuntimeError):
    pass


def run_pipeline(task_id: str, vod_url: str, api_key: str,
                 provider: str = "nvidia", model: str | None = None,
                 max_peaks: int | None = None, sensitivity: float | None = None,
                 chunk_lead: int | None = None, chunk_duration: int | None = None,
                 whisper_model: str | None = None,
                 skip_stt: bool | None = None) -> None:
    """백그라운드 스레드에서 실행되는 본체. 예외는 여기서 모두 흡수합니다."""
    audio_path: str | None = None

    def cancelled() -> bool:
        return store.is_cancelled(task_id)

    def guard() -> None:
        if cancelled():
            raise CancelledError()

    def progress(step: int):
        return lambda message, ratio: store.set_progress(task_id, message, ratio)

    try:
        video_no = parse_video_no(vod_url)
        if not video_no:
            raise ValueError("치지직 VOD 주소가 아닙니다. (예: https://chzzk.naver.com/video/123456)")

        if config.MOCK_MODE:
            _run_mock(task_id, video_no)
            return

        # ---------------------------------------------------- 사전 점검
        meta = fetch_video_meta(video_no)
        if meta["available"]:
            store.log(task_id, f"VOD: {meta['title']} · {sec_to_hms(meta['duration_sec'])}")

        # ---------------------------------------------------- 1단계: 채팅
        # 채팅 분석이 실패하면 수 GB 다운로드가 통째로 낭비되므로 이걸 먼저 합니다.
        store.set_step(task_id, 1, "채팅 수집을 시작합니다...")
        guard()
        chat_log = chat_crawler.fetch_chzzk_chat(
            video_no, meta["duration_sec"], progress(1), cancelled
        )
        guard()
        if not chat_log:
            raise RuntimeError(
                "채팅을 한 건도 수집하지 못했습니다. "
                "VOD가 비공개이거나 채팅 다시보기가 없는 영상일 수 있습니다."
            )

        # 채팅이 중간에서 끊겼으면 여기서 멈춥니다.
        #   # 2026-12-23: 방송 종료 1시간 반 뒤에 16시간 VOD 를 돌렸더니 채팅
        #      다시보기가 아직 색인 중이라 5시간 12분까지만 있었습니다. 그대로
        #      진행해서 STT·LLM 에 88분을 태우고 1/3짜리 타임라인을 얻었습니다.
        #      없는 구간은 '사건 없음'과 구분이 안 되므로 재채점도 불가능합니다.
        #      -> 받다 만 걸 알면 비싼 단계로 넘어가기 전에 멈추는 게 맞습니다.
        report = dict(chat_crawler.LAST_REPORT)
        if report and not report.get("complete", True) and not config.ALLOW_PARTIAL_CHAT:
            reached = sec_to_hms(report["reached_sec"])
            total = sec_to_hms(report["duration_sec"])
            raise RuntimeError(
                f"채팅이 {reached} 에서 끊겼습니다 (방송 {total}, "
                f"{report['coverage']:.0%}만 수집 · {report['stop_reason']}).\n"
                "갓 올라온 VOD 는 채팅 다시보기가 뒤에서부터 채워지는 중일 수 있습니다. "
                "잠시 뒤 다시 시도해 주세요.\n"
                "받은 만큼만으로 진행하려면 CHZZK_ALLOW_PARTIAL_CHAT=1 을 켜세요."
            )
        if report:
            store.log(
                task_id,
                f"채팅 {report['count']:,}개 · {sec_to_hms(report['reached_sec'])} 까지 "
                f"({report['coverage']:.0%})",
            )

        # 사전에 없는 이름도 잡아내기 위해 채팅에서 직접 이름을 학습합니다.
        # (방송 주인장 본인 이름은 제외해야 매 분 걸려서 노이즈가 됩니다)
        # 제목의 "(w. 모라라, 해블린)" 표기는 공짜로 얻는 정답이라 같이 넘깁니다.
        # 합방처럼 게스트가 내내 있는 경우엔 채팅 통계만으로는 못 잡습니다.
        discovered = trigger_learner.discover_names(
            chat_log,
            exclude={meta.get("channel", ""), meta.get("title", "")[:6]},
            title=meta.get("title", ""),
        )
        promoted = trigger_learner.save_learned(discovered)
        extra_aliases = trigger_learner.active_aliases([d["name"] for d in discovered])

        # 채팅을 캐시에 남깁니다. STT·LLM 은 캐시하면서 채팅만 안 하고 있었습니다.
        # 45초면 다시 받긴 하지만, 캐시가 없으면 "왜 이 사건을 놓쳤나" 를 나중에
        # 조사할 수가 없습니다. 실제로 주인장이 "유튜브 얘기가 빠졌다" 고 짚었을 때
        # 받아둔 채팅이 없어서 확인을 못 했습니다 (2026-12-31).
        # tools/baseline.py 와 같은 형식({meta, chat, extra})이라 서로 읽힙니다.
        _save_chat_cache(video_no, meta, chat_log, extra_aliases)
        if discovered:
            store.log(task_id, "채팅에서 이름 후보 학습: "
                               + ", ".join(d["name"] for d in discovered[:6]))
        if promoted:
            store.log(task_id, f"반복 등장으로 사전에 등록된 이름 {len(promoted)}개")

        peaks = chat_crawler.analyze_chat_peaks(
            chat_log, max_peaks, sensitivity, chunk_lead, chunk_duration, extra_aliases
        )
        if not peaks:
            store.finish(task_id, _empty_result(video_no, meta, len(chat_log)))
            return
        store.log(task_id, f"하이라이트 후보 {len(peaks)}개 선별 완료")

        # 사람이 쓴 정답 타임라인의 밀도(시간당 12.5개)와 비교해서 알려줍니다.
        # 개수 상한을 낮게 잡아두면 놓치는 구간이 많다는 걸 미리 보여주기 위함입니다.
        expected = title_style.expected_peak_count(meta.get("duration_sec", 0))
        if expected and len(peaks) < expected * 0.6:
            store.log(task_id,
                      f"참고: 이 길이면 사람은 보통 {expected}개쯤 찍습니다 "
                      f"(현재 {len(peaks)}개 · 약 {len(peaks)/expected*100:.0f}% 커버). "
                      f"더 촘촘히 원하면 설정의 '최대 타임라인' 값을 올리세요.")

        # ---------------------------------------------- 2·3단계 (채팅만 모드면 건너뜀)
        chat_only = config.SKIP_STT if skip_stt is None else bool(skip_stt)

        if chat_only:
            # 음성 없이 채팅만으로 갑니다. 왜 이래도 되는지는 config.SKIP_STT 주석.
            # 피크마다 빈 발화 목록을 주면 LLM 은 채팅만 보고 제목을 만듭니다.
            store.set_step(task_id, 2, "채팅만 모드 - 오디오를 받지 않습니다")
            store.set_step(task_id, 3, "채팅만 모드 - 음성 분석을 건너뜁니다")
            store.log(task_id, "채팅만 모드: 음성에만 있는 사건(약 12%)은 놓칩니다. "
                               "대신 음성 분석 시간을 통째로 아낍니다.")
            # run_stt_on_peaks 와 같은 모양이어야 합니다:
            #   { peak_sec(int): {"peak": 원본피크, "dialogue": [...] } }
            stt_results = {pk["peak_sec"]: {"peak": pk, "dialogue": []}
                           for pk in peaks}
            guard()
        else:
            # ------------------------------------------------ 2단계: 오디오
            store.set_step(task_id, 2, "오디오 다운로드를 시작합니다...")
            guard()
            audio_path = downloader.download_audio(vod_url, video_no, progress(2), cancelled)
            guard()

            # ------------------------------------------------ 3단계: STT
            store.set_step(task_id, 3, f"AI 음성 분석 준비 중... (총 {len(peaks)}개 구간)")
            stt_results = stt_engine.run_stt_on_peaks(
                audio_path, peaks, progress(3), cancelled, whisper_model,
                video_no=video_no,
            )
            guard()

        # ---------------------------------------------------- 4단계: LLM
        store.set_step(task_id, 4, "타임라인 소제목 생성 중...")
        timeline = _generate_titles(task_id, stt_results, chat_log, api_key,
                                    provider, model, cancelled,
                                    meta.get("title", ""), video_no)
        guard()

        timeline = dedupe_timeline(timeline)

        # ---------------------------------------------------- 2단 구조로 묶기
        # 사람이 쓰는 타임라인은 평평하지 않습니다.
        #   【 섹션 】 아래에 본 항목, 손님 등장 뒤에는 '- ' 서브 항목이 붙습니다.
        timeline = timeline_group.attach_subitems(timeline)
        # 섹션 제목("무슨 게임 중이었나")은 소제목만 봐서는 알 수 없습니다.
        # 방송인이 실제로 한 말(STT)을 그대로 넘깁니다.
        sections = timeline_group.build_sections(
            timeline, api_key, provider, model,
            stt_results=stt_results, vod_title=meta.get("title", ""),
            chat_log=chat_log,
        )
        if sections:
            store.log(task_id, "구간 묶음: "
                               + " / ".join(s["title"] for s in sections))

        store.finish(task_id, {
            "vod_id": video_no,
            "vod_title": meta["title"],
            "channel": meta["channel"],
            "total_duration": sec_to_hms(meta["duration_sec"]),
            "total_duration_sec": meta["duration_sec"],
            "chat_count": len(chat_log),
            "peak_count": len(peaks),
            "chat_only": chat_only,
            "timeline": timeline,
            "sections": sections,
        })

    except CancelledError:
        store.fail(task_id, "사용자가 작업을 취소했습니다.")
    except Exception as exc:
        traceback.print_exc()
        store.fail(task_id, f"{type(exc).__name__}: {exc}")
    finally:
        if audio_path:
            downloader.cleanup_audio(audio_path)


# ==================================================================== 4단계 상세
def _save_chat_cache(video_no: str, meta: dict, chat_log: list[dict],
                     extra: dict | None) -> None:
    """
    받아온 채팅을 캐시에 남깁니다. 실패해도 파이프라인은 그대로 갑니다.

    형식은 tools/baseline.py 와 같습니다: {"meta":..., "chat":..., "extra":...}
    그래야 기준선 측정·채점 도구들이 같은 파일을 읽습니다.
    """
    try:
        path = Path(config.CACHE_DIR) / f"chat_{video_no}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"meta": meta, "chat": chat_log, "extra": extra or {}},
            ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        print(f"[pipeline] 채팅 캐시를 남기지 못했습니다: {exc}")


def _llm_cache_path(video_no: str | None, model: str | None) -> Path | None:
    """창별 LLM 결과 캐시. STT 캐시와 같은 자리, 같은 이유입니다."""
    if not video_no:
        return None
    tag = (model or "default").replace("/", "_")
    return Path(config.CACHE_DIR) / f"llm_{video_no}_{tag}.json"


def _load_llm_cache(path: Path | None) -> dict[str, list[dict]]:
    if not path or not path.exists():
        return {}
    try:
        return json.load(io.open(path, encoding="utf-8"))
    except Exception:
        return {}


def _generate_titles(task_id, stt_results, chat_log, api_key, provider, model, cancelled,
                     broadcast_title: str = "", video_no: str | None = None):
    """
    구간별 LLM 호출. 네트워크 대기가 대부분이라 스레드로 병렬 처리합니다.
    (동시 호출 수는 config.LLM_CONCURRENCY 로 제한 — 무료 티어 rate limit 방어)
    """
    items = list(stt_results.values())
    total = len(items)
    if total == 0:
        return []

    timeline: list[dict] = []
    done = 0

    # 키를 여러 개 넣었으면 하나의 풀로 묶어 모든 스레드가 공유합니다.
    # ⚠️ 이름을 executor 와 겹치게 두면 안 됩니다. work() 가 클로저로 이 변수를 읽는데,
    #    with 문에서 같은 이름을 재바인딩하면 실행 시점에 executor 가 API 키 자리로
    #    넘어가 401 이 나고 모든 키가 죽은 것으로 처리됩니다. (실측으로 확인)
    key_pool = llm_prompt.KeyPool(llm_prompt._as_key_list(api_key))

    # 창별 결과를 그때그때 씁니다. 사용자가 컴퓨터를 오래 못 켜둬서 절전으로
    # 중간에 죽는 일이 있는데, 오디오·STT 는 이미 이어받는데 이 단계만 처음부터
    # 다시 하고 있었습니다. 12시간 영상이면 15분치 LLM 호출이 통째로 날아갑니다.
    cache_path = _llm_cache_path(video_no, model or config.provider_config(provider)["model"])
    llm_cache = _load_llm_cache(cache_path)
    cache_lock = threading.Lock()
    if llm_cache:
        store.log(task_id, f"소제목 캐시 {len(llm_cache)}구간 재사용")

    def _remember(peak_sec: int, chapters: list[dict]) -> None:
        if not cache_path:
            return
        with cache_lock:
            llm_cache[str(peak_sec)] = chapters
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".tmp")
                json.dump(llm_cache, io.open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
                tmp.replace(cache_path)
            except Exception:
                pass

    # 이름이 몰렸다고 '등장'이 아닙니다. 방송 전체에서 그 이름이 어떻게 분포하는지
    # 미리 재둬야 "내내 있던 사람"과 "방금 들어온 사람"을 가릅니다.
    presence = trigger_learner.presence_profile(
        chat_log, sorted(trigger_learner.active_aliases()))

    def work(entry: dict):
        peak = entry["peak"]
        dialogue = entry["dialogue"]
        cached = llm_cache.get(str(peak["peak_sec"]))
        if cached is not None:
            return cached
        sliced = chat_crawler.slice_chat_around(
            chat_log, peak["start_sec"], peak["end_sec"]
        )
        # 기계가 미리 잡을 수 있는 단서는 미리 잡아서 LLM에게 넘깁니다.
        hints = {
            "speakers": trigger_learner.summarize_speakers(dialogue),
            "verbal": trigger_learner.find_verbal_triggers(dialogue),
            "arrival_count": peak.get("arrival_count", 0),
            # 시청자들이 만들어낸 표현을 제목 후보로 올려줍니다.
            "title_candidates": trigger_learner.extract_title_candidates(sliced),
            # 스트리머/매니저가 직접 친 채팅은 드물어서(15시간에 100여 건)
            # 나왔다는 것 자체가 신호입니다.
            # 4분 창 하나만 보면 맥락을 모릅니다. 방송 제목과 이 시간대 분위기를
            # 같이 줘야 "(노래방) ..." 같은 괄호 맥락을 붙일 수 있습니다.
            "broadcast_title": broadcast_title,
            "mood": trigger_learner.summarize_mood(
                chat_crawler.chat_between(
                    chat_log, peak["start_sec"] - 600, peak["end_sec"] + 600)),
            # ㅋㅋ 폭발 자체는 "웃겼다" 만 알려주고 무슨 일인지는 안 알려줍니다.
            # 그 옆에 시청자가 본 것을 그대로 적어둔 말이 섞여 있어서 그걸 뽑습니다.
            # (샘플링된 sliced 말고 원본을 씁니다 - 220건으로 줄이면 다 날아갑니다)
            "laugh_notes": trigger_learner.describe_laugh(
                chat_crawler.chat_between(chat_log, peak["peak_sec"] - 30,
                                          peak["peak_sec"] + 40))
            if peak.get("laugh_count", 0) >= config.PEAK_LAUGH_THRESHOLD else [],
            "presence": [
                trigger_learner.describe_presence(presence, name, peak["start_sec"])
                for name in (peak.get("mentions") or [])
            ],
            "insider_chats": [
                c for c in sliced
                if c.get("role") in (trigger_learner.ROLE_STREAMER,
                                     trigger_learner.ROLE_MANAGER)
            ][:6],
        }
        chapters = llm_prompt.generate_timeline_chapter(
            key_pool, dialogue, sliced, peak, provider, model, hints
        )
        _remember(peak["peak_sec"], chapters or [])
        return chapters

    with ThreadPoolExecutor(max_workers=max(1, config.LLM_CONCURRENCY)) as executor:
        # 전부 제출해 병렬로 돌리고, 수집은 시간순으로 하여 진행률이 자연스럽게 올라가게 합니다.
        futures = {executor.submit(work, entry): entry for entry in items}

        for future, entry in futures.items():
            if cancelled():
                break
            try:
                # 한 창에서 여러 항목이 나올 수 있습니다. (4분 안에 사건이 둘 이상)
                chapters = future.result()
                if chapters:
                    timeline.extend(chapters)
            except llm_prompt.LLMError as exc:
                store.log(task_id, f"LLM 오류: {exc}")
                if "API 키" in str(exc):
                    raise
            except Exception as exc:
                store.log(task_id, f"구간 처리 실패(건너뜀): {exc}")
            finally:
                done += 1
                peak_time = sec_to_hms(entry["peak"]["peak_sec"])
                store.set_progress(
                    task_id,
                    f"소제목 생성 중... {peak_time} ({done}/{total})",
                    done / total,
                )

    timeline.sort(key=lambda x: x.get("time_sec", 0))
    return timeline


def _empty_result(video_no: str, meta: dict, chat_count: int) -> dict:
    return {
        "vod_id": video_no,
        "vod_title": meta["title"],
        "channel": meta["channel"],
        "total_duration": sec_to_hms(meta["duration_sec"]),
        "total_duration_sec": meta["duration_sec"],
        "chat_count": chat_count,
        "peak_count": 0,
        "timeline": [],
    }


# ==================================================================== MOCK 모드
_MOCK_TITLES = [
    # 정답 데이터에서 배운 말투 그대로. UI 확인용이면서 목표 말투의 견본이기도 합니다.
    ("이쁘다고 말해~", "highlight"),
    ("니니아", "join"),
    ("자기소개 연습했던 니아", "funny"),
    ("니아야 내일 볼까?", "highlight"),
    ("독케익", "join"),
    ("티배깅 하고 간 요망한 망내", "funny"),
    ("고래다!", "highlight"),
    ("그게 뭔데", "funny"),
    ("얘들아 그거 알아? 대머리독수리는 대머리대머리수리야", "funny"),
    ("나 5분만 / 응~", "highlight"),
    ("4주년 축하 제로투", "donation"),
    ("난파선", "topic_change"),
    ("연리 선장님의 해산 허가", "highlight"),
    ("ㅎㅎㅎㅎㅎㅎㅎㅎㅎㅎㅎ", "funny"),
]


def _run_mock(task_id: str, video_no: str) -> None:
    """
    GPU·ffmpeg·API 키 없이 확장 프로그램 UI 전체를 테스트하기 위한 가짜 파이프라인.
    CHZZK_MOCK=1 환경변수로 켭니다.
    """
    from modules.task_store import STEP_LABELS

    store.log(task_id, "MOCK 모드로 실행 중입니다 (실제 분석 없음)")
    for step in (1, 2, 3, 4):
        store.set_step(task_id, step, f"[MOCK] {STEP_LABELS[step]} 시작")
        for i in range(1, 11):
            if store.is_cancelled(task_id):
                store.fail(task_id, "사용자가 작업을 취소했습니다.")
                return
            store.set_progress(task_id, f"[MOCK] {STEP_LABELS[step]}... {i * 10}%", i / 10)
            time.sleep(0.25)

    sec = random.randint(600, 1800)
    timeline = []
    for title, kind in _MOCK_TITLES:
        # 정답 데이터의 밀도(중앙값 3.5분)에 맞춥니다. 항상 시간순으로 증가.
        sec += random.randint(150, 420)
        timeline.append({
            "time": sec_to_hms(sec),
            "time_sec": sec,
            "title": title,
            "type": kind,
            "confidence": round(random.uniform(0.6, 0.95), 2),
            "chat_volume": random.randint(40, 900),
        })

    # 2단 구조도 목 데이터에 넣어야 UI를 실제로 확인할 수 있습니다.
    timeline = timeline_group.attach_subitems(timeline)
    mid = timeline[len(timeline) // 2]["time_sec"]
    sections = [
        {"start_sec": timeline[1]["time_sec"], "start": timeline[1]["time"],
         "title": "친구들에게 디코/전화", "note": ""},
        {"start_sec": mid, "start": sec_to_hms(mid),
         "title": "래프트", "note": "w. 유봄냥, 해블린"},
    ]

    store.finish(task_id, {
        "vod_id": video_no,
        "vod_title": "[MOCK] 테스트 방송 다시보기",
        "channel": "테스트 채널",
        "total_duration": sec_to_hms(timeline[-1]["time_sec"] + 1800),
        "total_duration_sec": timeline[-1]["time_sec"] + 1800,
        "chat_count": 128_400,
        "peak_count": len(timeline),
        "timeline": timeline,
        "sections": sections,
    })
