"""
baseline.py - 정답 전편에 대한 '후보 재현율' 기준선을 한 번에 잽니다.

왜 이게 필요한가
    최종 타임라인 채점은 STT(GPU) + LLM(유료 API)까지 돌려야 해서 한 편에
    90분씩 듭니다. 그래서 여태 "정답 8편 전체 채점"을 한 번도 완주 못 했고,
    기준선이 없으니 바꾼 게 좋아졌는지 나빠졌는지 아무도 못 잡았습니다.
    (실측: 2026-12-24 에 밀도를 잘못 계산해 "사람과 일치"라고 보고했는데
     기준선이 없어서 하루 동안 아무도 못 걸렀습니다)

    후보 재현율 = 채팅 피크가 정답 시각을 집어내는 비율.
    채팅 캐시만 있으면 GPU 도 API 도 없이 몇 초에 나오고, 이 값이 뒤따르는
    모든 단계의 천장입니다. 여기서 못 잡은 자리는 STT·LLM 이 아무리 좋아도
    절대 복구되지 않습니다.

쓰기
    python tools/baseline.py                  # 캐시 있는 편만
    python tools/baseline.py --fetch          # 없는 편은 받아서 채움
    python tools/baseline.py --by-section     # 구간별(게임/저챗) 분해
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config                                              # noqa: E402
from modules import chat_crawler, trigger_learner          # noqa: E402
from modules.chzzk_api import fetch_video_meta             # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
CACHE = ROOT / "cache"


def ground_truths() -> list[tuple[str, str, Path]]:
    """fixtures 의 gt_<videoNo>_<라벨>.txt 를 전부 찾습니다."""
    out = []
    for p in sorted(FIXTURES.glob("gt_*.txt")):
        m = re.match(r"gt_(\d+)_(.+)\.txt$", p.name)
        if m:
            out.append((m.group(1), m.group(2), p))
    return out


def load_chat(video_no: str, allow_fetch: bool):
    """캐시를 쓰고, 없으면 (허락됐을 때만) 받아서 캐시에 남깁니다."""
    path = CACHE / f"chat_{video_no}.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return d["meta"], d["chat"], d.get("extra") or {}
    if not allow_fetch:
        return None, None, None

    meta = fetch_video_meta(video_no)
    chat = chat_crawler.fetch_chzzk_chat(video_no, meta["duration_sec"])
    rep = dict(chat_crawler.LAST_REPORT)
    if rep and not rep.get("complete", True):
        # 받다 만 채팅으로 기준선을 세우면 그 기준선이 거짓말을 합니다.
        print(f"  건너뜀: 채팅이 {rep['coverage']:.0%}만 수집됨 ({rep['stop_reason']})")
        return None, None, None

    discovered = trigger_learner.discover_names(
        chat, exclude={meta.get("channel", ""), meta.get("title", "")[:6]},
        title=meta.get("title", ""))
    extra = trigger_learner.active_aliases([d["name"] for d in discovered])
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(
        {"meta": meta, "chat": chat, "extra": extra},
        ensure_ascii=False), encoding="utf-8")
    return meta, chat, extra


def score_one(video_no: str, truth_path: Path, chat, extra, tol: int,
              max_peaks: int, sensitivity: float):
    from tools.score_timeline import parse_truth
    truth, _ = parse_truth(truth_path)
    if not truth:
        return None

    peaks = chat_crawler.analyze_chat_peaks(
        chat, max_peaks, sensitivity, None, None, extra)
    secs = [p["start_sec"] for p in peaks]

    hits = [any(abs(s - t["time_sec"]) <= tol for s in secs) for t in truth]
    n_hit = sum(hits)
    return {
        "truth": len(truth),
        "peaks": len(peaks),
        "hits": n_hit,
        "recall": n_hit / len(truth) * 100,
        "over": len(peaks) / len(truth),
        "misses": [t for t, h in zip(truth, hits) if not h],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tol", type=int, default=90, help="시간 허용 오차(초)")
    ap.add_argument("--max-peaks", type=int, default=config.MAX_PEAKS)
    ap.add_argument("--sensitivity", type=float, default=config.PEAK_SENSITIVITY)
    ap.add_argument("--fetch", action="store_true", help="캐시 없는 편은 받아온다")
    ap.add_argument("--misses", action="store_true", help="놓친 항목을 찍는다")
    a = ap.parse_args()

    gts = ground_truths()
    print(f"\n  후보 재현율 기준선 · 정답 {len(gts)}편 · 허용 ±{a.tol}초")
    print(f"  상한 {a.max_peaks} · 민감도 {a.sensitivity}")
    print("=" * 74)
    print(f"  {'영상':<10}{'라벨':<24}{'정답':>5}{'피크':>6}{'맞힘':>6}{'재현율':>8}{'과잉':>7}")
    print("-" * 74)

    rows, skipped = [], []
    for video_no, label, path in gts:
        meta, chat, extra = load_chat(video_no, a.fetch)
        if not chat:
            skipped.append((video_no, label))
            print(f"  {video_no:<10}{label[:22]:<24}{'캐시 없음':>26}")
            continue
        r = score_one(video_no, path, chat, extra, a.tol,
                      a.max_peaks, a.sensitivity)
        if not r:
            skipped.append((video_no, label))
            continue
        r["video"] = video_no
        r["label"] = label
        rows.append(r)
        print(f"  {video_no:<10}{label[:22]:<24}{r['truth']:>5}{r['peaks']:>6}"
              f"{r['hits']:>6}{r['recall']:>7.1f}%{r['over']:>6.1f}배")

    if not rows:
        print("\n  잴 수 있는 편이 없습니다. --fetch 로 채팅을 받아오세요.")
        return 1

    print("-" * 74)
    t_truth = sum(r["truth"] for r in rows)
    t_hits = sum(r["hits"] for r in rows)
    t_peaks = sum(r["peaks"] for r in rows)
    micro = t_hits / t_truth * 100
    macro = sum(r["recall"] for r in rows) / len(rows)
    worst = min(rows, key=lambda r: r["recall"])

    print(f"  {'합계':<10}{f'{len(rows)}편':<24}{t_truth:>5}{t_peaks:>6}"
          f"{t_hits:>6}{micro:>7.1f}%{t_peaks / t_truth:>6.1f}배")
    print("=" * 74)
    print(f"  전체 재현율(micro) {micro:.1f}%   편별 평균(macro) {macro:.1f}%")
    print(f"  최악  {worst['video']} {worst['label'][:20]} {worst['recall']:.1f}%")
    if skipped:
        print(f"  뺀 편 {len(skipped)}: " + ", ".join(v for v, _ in skipped))

    if a.misses:
        print("\n  놓친 항목")
        for r in rows:
            if not r["misses"]:
                continue
            print(f"  · {r['video']} {r['label'][:20]} ({len(r['misses'])}개)")
            for t in r["misses"][:12]:
                print(f"      {t['time']}  {t['title'][:46]}")

    out = ROOT / "baseline_result.json"
    out.write_text(json.dumps({
        "tol": a.tol, "max_peaks": a.max_peaks, "sensitivity": a.sensitivity,
        "micro": micro, "macro": macro,
        "videos": [{k: v for k, v in r.items() if k != "misses"} for r in rows],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
