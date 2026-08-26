"""
diagnose_recall.py - 재현율이 어느 단계에서 새는지 추적합니다.

"결과가 정답의 35%밖에 안 잡힌다"는 걸 알아도, 그게
  · 애초에 후보로 안 올라와서인지 (탐지 문제)
  · 후보였는데 병합에 먹혀서인지 (병합 문제)
  · 점수가 낮아 상한에 잘려서인지 (상한 문제)
  · 후보였는데 LLM이 딴소리를 해서인지 (제목 문제)
를 모르면 어디를 고쳐야 할지 알 수 없습니다.

정답 항목 하나하나가 파이프라인 각 단계에서 살아남는지를 세어
'새는 구멍'을 지목합니다. 채팅만 다시 받으면 되므로 GPU·LLM 없이 돌아갑니다.

사용법
    python tools/diagnose_recall.py --video 14865344 \
        --truth tests/fixtures/gt_14865344_계춘회_낚시방법.txt [--tol 90]

    # 파라미터를 바꿔가며 후보 단계 재현율의 천장을 훑어봅니다
    python tools/diagnose_recall.py --video 14865344 --truth <정답> --sweep
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import config  # noqa: E402
from modules import chat_crawler, trigger_learner  # noqa: E402
from modules.chzzk_api import fetch_video_meta  # noqa: E402

LINE = "=" * 66


def _load_truth(path: Path) -> list[dict]:
    from tools.score_timeline import parse_truth
    items, _ = parse_truth(path)
    return items


def _covered(truth: list[dict], peak_secs: list[int], tol: int) -> list[bool]:
    """정답 항목별로 tol초 안에 피크가 있는지."""
    return [any(abs(p - t["time_sec"]) <= tol for p in peak_secs) for t in truth]


def _collect(video_no: str):
    meta = fetch_video_meta(video_no)
    print(f"VOD: {meta['title']} · {meta['duration_sec']}초")
    print("채팅 수집 중... (30초쯤 걸립니다)")
    chat_log = chat_crawler.fetch_chzzk_chat(video_no, meta["duration_sec"])
    print(f"채팅 {len(chat_log):,}건\n")

    discovered = trigger_learner.discover_names(
        chat_log,
        exclude={meta.get("channel", ""), meta.get("title", "")[:6]},
        title=meta.get("title", ""),
    )
    extra_aliases = trigger_learner.active_aliases([d["name"] for d in discovered])
    return meta, chat_log, extra_aliases


def _stage_counts(chat_log, extra_aliases, max_peaks, sensitivity):
    """
    analyze_chat_peaks 내부의 단계별 산출물을 얻기 위해 _merge_adjacent 를
    잠시 감싸 관찰합니다. (원본 로직을 건드리지 않고 계측만 합니다)
    """
    seen = {}
    original = chat_crawler._merge_adjacent

    def spy(peaks, gap):
        seen["raw"] = list(peaks)
        merged = original(peaks, gap)
        seen["merged"] = list(merged)
        return merged

    chat_crawler._merge_adjacent = spy
    try:
        selected = chat_crawler.analyze_chat_peaks(
            chat_log, max_peaks, sensitivity, None, None, extra_aliases
        )
    finally:
        chat_crawler._merge_adjacent = original

    return seen.get("raw", []), seen.get("merged", []), selected


def diagnose(video_no: str, truth_path: Path, tol: int) -> int:
    truth = _load_truth(truth_path)
    if not truth:
        print("❌ 정답을 읽지 못했습니다.")
        return 1

    meta, chat_log, extra_aliases = _collect(video_no)
    raw, merged, selected = _stage_counts(chat_log, extra_aliases, 150, 1.0)

    print(LINE)
    print(f"  재현율 누수 추적 · 정답 {len(truth)}개 · 허용 오차 ±{tol}초")
    print(LINE)

    stages = [
        ("1. 후보 탐지", [p["peak_sec"] for p in raw]),
        ("2. 근접 병합", [p["peak_sec"] for p in merged]),
        ("3. 상한 적용", [p["peak_sec"] for p in selected]),
    ]

    print(f"\n{'단계':<16}{'개수':>8}{'정답 커버':>12}{'재현율':>10}")
    print("-" * 50)
    prev = None
    for name, secs in stages:
        hits = sum(_covered(truth, secs, tol))
        recall = hits / len(truth) * 100
        drop = "" if prev is None else f"  (-{prev - hits}건)"
        print(f"{name:<16}{len(secs):>8}{hits:>10}개{recall:>9.1f}%{drop}")
        prev = hits

    # ---- 어디가 진짜 병목인가 --------------------------------------
    print()
    raw_hits = sum(_covered(truth, [p["peak_sec"] for p in raw], tol))
    sel_hits = sum(_covered(truth, [p["peak_sec"] for p in selected], tol))

    print(f"후보 단계 천장  : {raw_hits / len(truth) * 100:.1f}%")
    print(f"  → 이 위로는 병합·상한·LLM을 아무리 고쳐도 못 올라갑니다.")
    print(f"파이프라인 손실 : {raw_hits - sel_hits}건 "
          f"(병합·상한에서 {(raw_hits - sel_hits) / len(truth) * 100:.1f}%p)")

    if len(selected) < 150:
        print(f"\n⚠️ max_peaks=150 인데 {len(selected)}개만 선별됐습니다.")
        print(f"   상한이 아니라 '후보가 그만큼밖에 안 나온 것'입니다.")
        print(f"   상한을 올려도 소용없고, 탐지 조건(sensitivity·임계값)을 봐야 합니다.")

    # ---- 후보에도 못 든 정답들 -------------------------------------
    never = [t for t, ok in zip(truth, _covered(truth, [p["peak_sec"] for p in raw], tol))
             if not ok]
    if never:
        print(f"\n── 후보에조차 못 든 정답 {len(never)}건 중 앞 15건 ──")
        minute_counts = _minute_counts(chat_log)
        for t in never[:15]:
            m = t["time_sec"] // 60
            vol = minute_counts[m] if m < len(minute_counts) else 0
            print(f"   {t['time']}  {t['title'][:34]:<34} 그 분 채팅 {vol}건")
        avg = sum(minute_counts) / len(minute_counts) if minute_counts else 0
        missed_avg = sum(minute_counts[t['time_sec'] // 60] for t in never
                         if t['time_sec'] // 60 < len(minute_counts)) / len(never)
        print(f"\n   놓친 지점의 평균 채팅량 {missed_avg:.1f}건 · 방송 전체 평균 {avg:.1f}건")
        if missed_avg < avg:
            print("   → 채팅이 조용한 순간들입니다. 채팅 기반으로는 원리적으로 못 잡습니다.")

    print("\n" + LINE)
    return 0


def _minute_counts(chat_log) -> list[int]:
    valid = [c for c in chat_log if isinstance(c.get("minute"), int)]
    if not valid:
        return []
    size = max(c["minute"] for c in valid) + 1
    counts = [0] * size
    for c in valid:
        counts[c["minute"]] += 1
    return counts


def sweep(video_no: str, truth_path: Path, tol: int) -> int:
    """탐지 파라미터를 바꿔가며 후보 단계 재현율이 어디까지 오르는지 봅니다."""
    truth = _load_truth(truth_path)
    meta, chat_log, extra_aliases = _collect(video_no)

    print(LINE)
    print(f"  탐지 파라미터 훑기 · 정답 {len(truth)}개 · ±{tol}초")
    print(LINE)
    print(f"\n{'민감도':>8}{'후보':>8}{'병합후':>8}{'선별':>8}"
          f"{'후보재현':>10}{'최종재현':>10}")
    print("-" * 54)

    for sens in (1.0, 1.5, 2.0, 2.5, 3.0):
        raw, merged, selected = _stage_counts(chat_log, extra_aliases, 150, sens)
        raw_r = sum(_covered(truth, [p["peak_sec"] for p in raw], tol)) / len(truth) * 100
        sel_r = sum(_covered(truth, [p["peak_sec"] for p in selected], tol)) / len(truth) * 100
        print(f"{sens:>8.1f}{len(raw):>8}{len(merged):>8}{len(selected):>8}"
              f"{raw_r:>9.1f}%{sel_r:>9.1f}%")

    print("\n  ⚠️ 선별 개수가 늘면 STT 시간도 그만큼 늘어납니다.")
    print("     (구간당 4분 오디오 · 12시간 영상 기준 108구간에 13분 걸렸습니다)")
    print("\n" + LINE)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="치지직 videoNo")
    parser.add_argument("--truth", required=True, type=Path, help="정답 타임라인 txt")
    parser.add_argument("--tol", type=int, default=90, help="시간 허용 오차(초)")
    parser.add_argument("--sweep", action="store_true", help="파라미터 훑기")
    args = parser.parse_args()

    if args.sweep:
        return sweep(args.video, args.truth, args.tol)
    return diagnose(args.video, args.truth, args.tol)


if __name__ == "__main__":
    raise SystemExit(main())
