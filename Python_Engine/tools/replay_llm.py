"""
replay_llm.py - 캐시된 STT로 4단계(소제목 생성)만 다시 돌립니다.

프롬프트를 한 줄 고칠 때마다 12시간 영상을 30분씩 다시 돌릴 수는 없습니다.
STT 결과(cache/stt_*.json)와 채팅(cache/chat_*.json)이 있으면 GPU 없이
LLM 단계만 재생해서 결과를 바로 채점할 수 있습니다.

무엇보다, 이 단계에서 **항목이 어디로 사라지는지**를 세어 줍니다.
피크 단계에서 정답의 68.6%를 잡는데 최종이 55.6%라면 그 사이 어딘가에서
13%p가 새고 있다는 뜻인데, 경로가 셋이라 세어보지 않으면 모릅니다.
  · LLM이 None을 주거나 제목을 비움 ("별 일 없음" 판정)
  · 시간 교정이 항목을 엉뚱한 곳으로 옮김
  · 중복 제거가 먹어버림

사용법
    # 채팅 캐시 만들기 (한 번만)
    python tools/replay_llm.py --video 14865344 --truth <정답> --prime

    # LLM 단계만 재생 + 채점
    python tools/replay_llm.py --video 14865344 --truth <정답>

    # 실제 호출 없이 손실 경로만 보기 (API 사용량 0)
    python tools/replay_llm.py --video 14865344 --truth <정답> --dry
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import config  # noqa: E402
from modules import chat_crawler, llm_prompt, trigger_learner  # noqa: E402
from modules.chzzk_api import fetch_video_meta  # noqa: E402
from modules.utils import dedupe_timeline  # noqa: E402

LINE = "=" * 66


def _chat_cache(video_no: str) -> Path:
    return Path(config.CACHE_DIR) / f"chat_{video_no}.json"


def prime(video_no: str) -> int:
    """채팅을 받아 캐시에 저장합니다."""
    path = _chat_cache(video_no)
    meta = fetch_video_meta(video_no)
    print(f"VOD: {meta['title']} · 채팅 수집 중...")
    chat = chat_crawler.fetch_chzzk_chat(video_no, meta["duration_sec"])
    discovered = trigger_learner.discover_names(
        chat,
        exclude={meta.get("channel", ""), meta.get("title", "")[:6]},
        title=meta.get("title", ""),
    )
    extra = trigger_learner.active_aliases([d["name"] for d in discovered])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "chat": chat, "extra": extra},
                               ensure_ascii=False), encoding="utf-8")
    print(f"저장: {path} (채팅 {len(chat):,}건)")
    return 0


def _load(video_no: str, whisper_model: str):
    chat_path = _chat_cache(video_no)
    if not chat_path.exists():
        print(f"❌ 채팅 캐시가 없습니다. 먼저 --prime 을 돌리세요: {chat_path}")
        return None
    stt_path = Path(config.CACHE_DIR) / f"stt_{video_no}_{whisper_model}.json"
    if not stt_path.exists():
        print(f"❌ STT 캐시가 없습니다: {stt_path}")
        print("   (한 번은 실제 파이프라인을 완주해야 캐시가 생깁니다)")
        return None
    data = json.loads(chat_path.read_text(encoding="utf-8"))
    stt = json.loads(stt_path.read_text(encoding="utf-8"))
    return data, stt


def _covered(truth, secs, tol=90) -> int:
    """정답 중 몇 개가 secs 안의 어떤 시각과 tol초 이내인지 (1:1 대응)."""
    used, hits = set(), 0
    for item in truth:
        best, best_gap = None, tol + 1
        for idx, sec in enumerate(secs):
            if idx in used:
                continue
            gap = abs(sec - item["time_sec"])
            if gap < best_gap:
                best, best_gap = idx, gap
        if best is not None and best_gap <= tol:
            used.add(best)
            hits += 1
    return hits


def replay(video_no: str, truth_path: Path, whisper_model: str,
           max_peaks: int, dry: bool, api_key: str) -> int:
    from tools.score_timeline import parse_truth
    truth, _ = parse_truth(truth_path)

    loaded = _load(video_no, whisper_model)
    if loaded is None:
        return 1
    data, stt = loaded

    peaks = chat_crawler.analyze_chat_peaks(
        data["chat"], max_peaks, 1.0, None, None, data["extra"])
    print(f"피크 {len(peaks)}개 · STT 캐시 {len(stt)}구간 · 정답 {len(truth)}개\n")

    # 캐시에 STT가 있는 피크만 재생할 수 있습니다.
    usable = [p for p in peaks if str(p["peak_sec"]) in stt]
    missing = len(peaks) - len(usable)
    if missing:
        print(f"⚠️ 피크 {missing}개는 STT 캐시에 없어 제외합니다. "
              f"(피크 설정을 바꿨다면 정상입니다)\n")

    peak_hits = _covered(truth, [p["peak_sec"] for p in usable])

    if dry:
        print(LINE)
        print(f"  피크 단계 재현율 {peak_hits / len(truth) * 100:.1f}% "
              f"({peak_hits}/{len(truth)})")
        print(LINE)
        return 0

    # ---- LLM 재생 -------------------------------------------------
    from concurrent.futures import ThreadPoolExecutor
    key_pool = llm_prompt.KeyPool(llm_prompt._as_key_list(api_key))

    _presence = trigger_learner.presence_profile(
        data["chat"], sorted(trigger_learner.active_aliases()))

    def work(peak):
        dialogue = stt[str(peak["peak_sec"])]
        sliced = chat_crawler.slice_chat_around(
            data["chat"], peak["start_sec"], peak["end_sec"])
        hints = {
            "speakers": trigger_learner.summarize_speakers(dialogue),
            "verbal": trigger_learner.find_verbal_triggers(dialogue),
            "arrival_count": peak.get("arrival_count", 0),
            "title_candidates": trigger_learner.extract_title_candidates(sliced),
            # 파이프라인과 같은 맥락 블록을 줘야 재생 결과가 실제 실행과 비교됩니다.
            "broadcast_title": (data.get("meta") or {}).get("title", ""),
            "presence": [
                trigger_learner.describe_presence(_presence, name, peak["start_sec"])
                for name in (peak.get("mentions") or [])
            ],
            "mood": trigger_learner.summarize_mood(
                chat_crawler.chat_between(
                    data["chat"], peak["start_sec"] - 600, peak["end_sec"] + 600)),
            "insider_chats": [
                c for c in sliced
                if c.get("role") in (trigger_learner.ROLE_STREAMER,
                                     trigger_learner.ROLE_MANAGER)
            ][:6],
        }
        return peak, llm_prompt.generate_timeline_chapter(
            key_pool, dialogue, sliced, peak, config.DEFAULT_PROVIDER, None, hints)

    raw: list[dict] = []
    dropped_by_llm: list[dict] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, config.LLM_CONCURRENCY)) as pool:
        for peak, items in pool.map(work, usable):
            done += 1
            if done % 20 == 0:
                print(f"  ... {done}/{len(usable)}", flush=True)
            if items:
                raw.extend(items)
            else:
                dropped_by_llm.append(peak)

    deduped = dedupe_timeline(raw)

    # ---- 손실 경로 -------------------------------------------------
    print()
    print(LINE)
    print("  4단계에서 항목이 어디로 사라지는가")
    print(LINE)
    stages = [
        ("피크 (STT 있음)", [p["peak_sec"] for p in usable]),
        ("LLM 통과", [i["time_sec"] for i in raw]),
        ("중복 제거 후", [i["time_sec"] for i in deduped]),
    ]
    print(f"\n{'단계':<18}{'개수':>7}{'정답 커버':>11}{'재현율':>10}")
    print("-" * 48)
    prev = None
    for name, secs in stages:
        hits = _covered(truth, secs)
        drop = "" if prev is None else f"  (-{prev - hits}건)"
        print(f"{name:<18}{len(secs):>7}{hits:>9}개{hits / len(truth) * 100:>9.1f}%{drop}")
        prev = hits

    print(f"\nLLM이 버린 구간 {len(dropped_by_llm)}개 "
          f"(제목을 못 뽑았거나 '별 일 없음' 판정)")
    if dropped_by_llm:
        lost = _covered(truth, [p["peak_sec"] for p in dropped_by_llm])
        print(f"  그중 정답이 있던 구간: {lost}개  ← 이만큼이 순손실입니다")
    print(f"중복 제거가 버린 항목 {len(raw) - len(deduped)}개")

    # ---- 채점 ------------------------------------------------------
    out = Path(config.CACHE_DIR) / f"replay_{video_no}.json"
    out.write_text(json.dumps({"timeline": deduped}, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\n결과 저장: {out}")
    print("채점:")
    print(f"  python tools/score_timeline.py --truth {truth_path} --result {out}")
    print(LINE)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--model", default=config.WHISPER_MODEL)
    parser.add_argument("--max-peaks", type=int, default=200)
    parser.add_argument("--prime", action="store_true", help="채팅 캐시 생성")
    parser.add_argument("--dry", action="store_true", help="LLM 호출 없이 피크만")
    args = parser.parse_args()

    if args.prime:
        return prime(args.video)
    if not args.truth:
        print("--truth 가 필요합니다.")
        return 1

    key = config._env_str("NVIDIA_API_KEY", "")
    if not key and not args.dry:
        print("❌ .env 에 NVIDIA_API_KEY 가 없습니다.")
        return 1
    return replay(args.video, args.truth, args.model, args.max_peaks, args.dry, key)


if __name__ == "__main__":
    raise SystemExit(main())
