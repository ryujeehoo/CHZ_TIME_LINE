"""
source_of_titles.py - 정답 제목은 채팅에서 왔나, 음성(STT)에서 왔나?

왜 재는가:
  파이프라인 소요의 대부분이 STT 입니다(17시간 방송이면 80분).
  그런데 사람이 쓴 타임라인 제목을 보면 채팅 문구 같은 것이 많습니다.
      "저분 회 안먹은게 다행인데? 회 먹었으면 진짜 죽을뻔했겠네"
  제목의 근거가 대부분 채팅에 있다면 STT 를 줄이거나 건너뛸 수 있습니다.
  반대로 음성에만 있다면 STT 는 타협 대상이 아닙니다.

재는 법:
  정답 제목마다 그 시각 ±tol 안의 채팅 줄들과 STT 발화들을 모아,
  제목과 가장 비슷한 한 줄을 양쪽에서 각각 찾아 점수를 비교합니다.

쓰는 법:
  .venv/Scripts/python.exe -I tools/source_of_titles.py
  .venv/Scripts/python.exe -I tools/source_of_titles.py --tol 120 --examples 15
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.utils import containment, similarity

# 콘솔이 cp949 면 한글·특수문자에서 죽습니다. -I 로 띄우면
# PYTHONIOENCODING 이 무시되므로 여기서 직접 맞춥니다.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from tools.score_timeline import parse_truth


def load_truth(path: Path) -> list[tuple[int, str]]:
    """
    정답 파일을 (초, 제목) 목록으로.

    정답 파일은 편마다 형식이 다릅니다("7:25- 제목" 처럼 하이픈이 붙은 것도
    있습니다). 직접 정규식을 쓰면 한 편이 통째로 0줄로 집계되므로
    (실제로 14408459 가 그랬습니다) 채점기의 파서를 그대로 씁니다.
    """
    items, _sections = parse_truth(path)
    out = []
    for it in items:
        title = str(it.get("title", "")).strip()
        if not title or title in {"...", "-"}:
            continue
        out.append((int(it.get("sec", it.get("time_sec", 0))), title))
    return out


def best_match(title: str, lines: list[str]) -> tuple[float, str]:
    """제목과 가장 비슷한 한 줄. (점수, 그 줄)"""
    best, best_line = 0.0, ""
    for ln in lines:
        if not ln:
            continue
        # 제목이 그 줄 안에 들어있는지(containment)와 전체 닮음(similarity) 중 큰 쪽.
        score = max(containment(title, ln), similarity(title, ln))
        if score > best:
            best, best_line = score, ln
    return best, best_line


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=int, default=90, help="제목 시각 ±몇 초를 볼지")
    ap.add_argument("--hit", type=float, default=0.35, help="'근거가 있다'고 볼 점수")
    ap.add_argument("--examples", type=int, default=10)
    args = ap.parse_args()

    totals = {"n": 0, "chat": 0, "stt": 0, "both": 0, "neither": 0}
    per_video, samples = [], []

    for gt_path in sorted(Path("tests/fixtures").glob("gt_*.txt")):
        vid = gt_path.stem.split("_")[1]
        stt_path = Path(f"cache/stt_{vid}_large-v2.json")
        chat_path = Path(f"cache/chat_{vid}.json")
        if not stt_path.exists() or not chat_path.exists():
            continue

        truth = load_truth(gt_path)
        stt_blob = json.loads(stt_path.read_text(encoding="utf-8"))
        # {peak_sec: [발화]} 를 전부 펴서 (절대초, 텍스트) 목록으로.
        utter = [(float(d.get("time_sec", -1)), str(d.get("text", "")))
                 for lst in stt_blob.values() for d in lst]
        utter = [u for u in utter if u[0] >= 0]

        chat_blob = json.loads(chat_path.read_text(encoding="utf-8"))
        allchat = chat_blob.get("chat", chat_blob) if isinstance(chat_blob, dict) else chat_blob
        chats = [(c.get("offset_ms", 0) / 1000.0, str(c.get("content", c.get("message", ""))))
                 for c in allchat]

        row = {"vid": vid, "name": gt_path.stem, "n": 0,
               "chat": 0, "stt": 0, "both": 0, "neither": 0}

        for sec, title in truth:
            lo, hi = sec - args.tol, sec + args.tol
            c_lines = [t for s, t in chats if lo <= s <= hi]
            s_lines = [t for s, t in utter if lo <= s <= hi]
            # STT 캐시는 피크 구간만 있습니다. 그 시각이 아예 안 덮였으면 제외.
            if not s_lines and not c_lines:
                continue

            c_score, c_line = best_match(title, c_lines)
            s_score, s_line = best_match(title, s_lines)
            c_hit, s_hit = c_score >= args.hit, s_score >= args.hit

            row["n"] += 1
            if c_hit and s_hit:
                row["both"] += 1
            elif c_hit:
                row["chat"] += 1
            elif s_hit:
                row["stt"] += 1
            else:
                row["neither"] += 1

            if len(samples) < args.examples and (c_hit or s_hit):
                samples.append((title, c_score, c_line[:50], s_score, s_line[:50]))

        if row["n"]:
            per_video.append(row)
            for k in ("n", "chat", "stt", "both", "neither"):
                totals[k] += row[k]

    if not totals["n"]:
        print("잴 수 있는 정답이 없습니다 (STT·채팅 캐시가 둘 다 있는 편이 필요합니다).")
        return 1

    print(f"\n정답 제목이 어디서 왔는가  ·  ±{args.tol}초, 근거 기준 {args.hit}\n")
    print(f"{'편':36s} {'제목':>5} {'채팅만':>7} {'음성만':>7} {'둘다':>6} {'둘다없음':>8}")
    print("-" * 76)
    for r in per_video:
        print(f"{r['name'][:36]:36s} {r['n']:5d} {r['chat']:7d} {r['stt']:7d} "
              f"{r['both']:6d} {r['neither']:8d}")
    print("-" * 76)
    n = totals["n"]
    print(f"{'합계':36s} {n:5d} {totals['chat']:7d} {totals['stt']:7d} "
          f"{totals['both']:6d} {totals['neither']:8d}")

    chat_any = totals["chat"] + totals["both"]
    stt_any = totals["stt"] + totals["both"]
    print(f"\n  채팅에 근거가 있는 제목   {chat_any:4d} / {n}  ({chat_any/n:.1%})")
    print(f"  음성에 근거가 있는 제목   {stt_any:4d} / {n}  ({stt_any/n:.1%})")
    print(f"  음성에만 있는 제목        {totals['stt']:4d} / {n}  ({totals['stt']/n:.1%})"
          f"   <- STT 를 끄면 잃는 몫")
    print(f"  양쪽 다 없는 제목        {totals['neither']:4d} / {n}  ({totals['neither']/n:.1%})"
          f"   <- 화면을 봐야 아는 것")

    if samples:
        print("\n  ── 표본 ──")
        for title, cs, cl, ss, sl in samples:
            print(f"   정답: {title}")
            print(f"     채팅 {cs:.2f}  {cl}")
            print(f"     음성 {ss:.2f}  {sl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
