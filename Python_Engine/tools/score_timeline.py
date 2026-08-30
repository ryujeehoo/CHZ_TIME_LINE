"""
score_timeline.py - 정답 타임라인 대조 채점 + 말투 검사기 자가검증

시청자가 손으로 쓴 정답 타임라인이 유일한 기준입니다.

사용법
    # 1) 말투 검사기가 정답을 오탐하지 않는지 확인 (검사기 자체의 시험)
    python tools/score_timeline.py --audit tests/fixtures/gt_14833297_계춘회_4주년.txt

    # 2) 추출 결과를 정답과 대조 채점
    python tools/score_timeline.py --truth <정답.txt> --result <결과.json> [--tol 90]

    result.json 은 /api/v1/status 응답의 timeline 배열이거나,
    [{"time":"1:23:45","title":"..."}] 형태면 됩니다.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from modules.title_style import style_flags, style_score  # noqa: E402
from modules.utils import hms_to_sec, sec_to_hms, similarity  # noqa: E402

LINE = "=" * 66

# 시각 뒤에 하이픈을 붙이는 표기도 있습니다: "7:25- 뽀찌 안주시나요?"
_TIME_LINE = re.compile(r"^(-\s*)?((?:\d+:)?\d{1,2}:\d{2})\s*[-–—.]?\s+(.*)$")
_SECTION = re.compile(r"^【\s*(.*?)\s*】\s*(.*)$")
_LEADING_DUP_TIME = re.compile(r"^((?:\d+:)?\d{1,2}:\d{2})\s*[-–—.]?\s+(.*)$")


# ------------------------------------------------------------------ 파싱
def parse_truth(path: Path) -> tuple[list[dict], list[str]]:
    """사람이 쓴 타임라인 텍스트를 항목 목록으로 읽습니다."""
    items: list[dict] = []
    sections: list[str] = []

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if _SECTION.match(line):
            sections.append(line)
            continue
        match = _TIME_LINE.match(line)
        if not match:
            continue

        title = match.group(3).strip()
        # "2:35:28 2:36:50 미션 성공" 처럼 시각이 두 번 적힌 줄 처리
        dup = _LEADING_DUP_TIME.match(title)
        if dup:
            title = dup.group(2).strip()

        items.append({
            "sub": bool(match.group(1)),
            "time": match.group(2),
            "time_sec": hms_to_sec(match.group(2)),
            "title": title,
        })

    items.sort(key=lambda x: x["time_sec"])
    return items, sections


def load_result(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        # /api/v1/status 응답을 통째로 저장한 경우 timeline은 result 안에 있습니다.
        # (HANDOFF.md가 안내하는 사용법이라 여기서 풀어줘야 합니다)
        data = data.get("timeline") or data.get("result") or data.get("chapters") or []
    if isinstance(data, dict):
        data = data.get("timeline") or data.get("chapters") or []
    out: list[dict] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        sec = row.get("time_sec")
        if sec is None:
            sec = hms_to_sec(row.get("time"))
        out.append({
            "time_sec": int(sec),
            "time": row.get("time") or sec_to_hms(sec),
            "title": str(row.get("title") or ""),
            "time_source": row.get("time_source"),
            "time_shift_sec": row.get("time_shift_sec"),
        })
    out.sort(key=lambda x: x["time_sec"])
    return out


# ------------------------------------------------------------------ 자가검증
def audit(truth_path: Path) -> int:
    items, sections = parse_truth(truth_path)
    if not items:
        print("❌ 정답 항목을 하나도 못 읽었습니다.")
        return 1

    print(LINE)
    print(f"  말투 검사기 자가검증 · {truth_path.name}")
    print(LINE)
    span = items[-1]["time_sec"] - items[0]["time_sec"]
    hours = span / 3600 or 1
    print(f"\n항목 {len(items)}개 (서브 {sum(i['sub'] for i in items)}개) · 섹션 {len(sections)}개")
    print(f"범위 {items[0]['time']} ~ {items[-1]['time']}  →  시간당 {len(items)/hours:.1f}개")

    lengths = [len(i["title"]) for i in items]
    print(f"길이 중앙값 {statistics.median(lengths):.0f}자 · 평균 "
          f"{statistics.mean(lengths):.1f}자 · 최대 {max(lengths)}자")

    flagged = [(i, style_flags(i["title"])) for i in items]
    bad = [(i, f) for i, f in flagged if f]
    scores = [style_score(i["title"]) for i in items]

    print(f"\n말투 점수 평균 {statistics.mean(scores):.3f}  (1.000이 이상적)")
    print(f"오탐 {len(bad)}/{len(items)}건 ({len(bad)/len(items)*100:.1f}%)")

    if bad:
        print("\n  ── 검사기가 트집 잡은 '사람이 쓴' 제목들 ──")
        for item, flags in bad[:15]:
            print(f"   {item['time']}  {item['title']}")
            print(f"        └ {', '.join(flags)}")
        print("\n  ⚠️ 위 항목은 사람이 실제로 쓴 제목입니다.")
        print("     오탐률이 5%를 넘으면 검사기 규칙이 틀린 겁니다. 규칙을 고치세요.")
    else:
        print("\n  ✅ 오탐 0건 — 검사기가 사람 말투를 전부 통과시킵니다.")

    print("\n" + LINE)
    return 0 if len(bad) / len(items) <= 0.05 else 1


# ------------------------------------------------------------------ 채점
def compare(truth_path: Path, result_path: Path, tol: int) -> int:
    truth, _ = parse_truth(truth_path)
    result = load_result(result_path)
    if not truth or not result:
        print("❌ 정답 또는 결과가 비어 있습니다.")
        return 1

    print(LINE)
    print(f"  타임라인 채점 · 허용 오차 ±{tol}초")
    print(LINE)
    print(f"\n정답 {len(truth)}개  vs  결과 {len(result)}개")

    used: set[int] = set()
    matches: list[tuple[dict, dict, int]] = []

    for gt in truth:
        best, best_gap = None, tol + 1
        for idx, row in enumerate(result):
            if idx in used:
                continue
            gap = abs(row["time_sec"] - gt["time_sec"])
            if gap < best_gap:
                best, best_gap = idx, gap
        if best is not None and best_gap <= tol:
            used.add(best)
            matches.append((gt, result[best], best_gap))

    recall = len(matches) / len(truth)
    precision = len(matches) / len(result)
    f1 = 2 * recall * precision / (recall + precision) if (recall + precision) else 0.0
    # 정답은 시청자 한 명이 손으로 쓴 것이라 "결과에만 있는 항목"이 곧 오답은 아닙니다.
    # 실제로 오답으로 잡힌 것들을 열어보면 정답이 그냥 안 찍은 진짜 사건이 섞여 있습니다.
    # (예: `추네 등장!!!`, 정답의 `레제`와 같은 사건인 `레이저제모`)
    # 그래서 정밀도를 재현율과 동등하게 놓는 F1 은 이 작업의 목표와 어긋납니다.
    # 재현율에 2배 가중을 준 F2 를 주 지표로 봅니다.
    f2 = (5 * recall * precision / (4 * precision + recall)) if (recall + precision) else 0.0
    ratio = len(result) / len(truth) if truth else 0.0

    print(f"\n  재현율 {recall*100:5.1f}%  ({len(matches)}/{len(truth)} 정답을 잡음)")
    print(f"  정밀도 {precision*100:5.1f}%  ({len(matches)}/{len(result)} 결과가 유효)")
    print(f"  F1     {f1*100:5.1f}%  (정밀도를 동등하게 침 - 참고용)")
    print(f"  F2     {f2*100:5.1f}%  ← 주 지표 (재현율 2배 가중)")
    warn = "  ⚠ 과잉" if ratio > 2.5 else ""
    print(f"  과잉배율 {ratio:4.2f}배  (결과 {len(result)} / 정답 {len(truth)}){warn}")

    if matches:
        gaps = [m[2] for m in matches]
        sims = [similarity(m[0]["title"], m[1]["title"]) for m in matches]
        print(f"\n  시간 오차 중앙값 {statistics.median(gaps):.0f}초 (평균 {statistics.mean(gaps):.0f}초)")
        print(f"  제목 유사도 평균 {statistics.mean(sims):.3f}")

    # 항목의 시각을 누가 정했는지. LLM 이 시각을 옮기면 재현율이 깎이므로
    # (config.LLM_TIME_TRUST_RADIUS_SEC 주석의 표 참고) 그 비율을 봅니다.
    sources = [r.get("time_source") for r in result if r.get("time_source")]
    if sources:
        tally = {k: sources.count(k) for k in sorted(set(sources))}
        label = {"peak": "채팅 폭발 지점", "verbal": "말버릇 트리거", "llm": "LLM 이 옮김"}
        print("\n  시각 근거  " + " · ".join(
            f"{label.get(k, k)} {v}건({v/len(sources)*100:.0f}%)" for k, v in tally.items()))
        shifted = [abs(r["time_shift_sec"]) for r in result
                   if isinstance(r.get("time_shift_sec"), int) and r["time_shift_sec"]]
        if shifted:
            print(f"  옮겨진 {len(shifted)}건의 이동량 중앙값 "
                  f"{statistics.median(shifted):.0f}초 (최대 {max(shifted)}초)")

    gen_scores = [style_score(r["title"]) for r in result]
    gt_scores = [style_score(t["title"]) for t in truth]
    print(f"\n  말투 점수  결과 {statistics.mean(gen_scores):.3f}  ·  정답 {statistics.mean(gt_scores):.3f}")
    gen_len = statistics.median([len(r["title"]) for r in result])
    gt_len = statistics.median([len(t["title"]) for t in truth])
    print(f"  길이 중앙값 결과 {gen_len:.0f}자  ·  정답 {gt_len:.0f}자")

    off_style = [r for r in result if style_flags(r["title"])]
    if off_style:
        print(f"\n  ── 말투가 어긋난 결과 {len(off_style)}건 ──")
        for row in off_style[:10]:
            print(f"   {row['time']}  {row['title']}")
            print(f"        └ {', '.join(style_flags(row['title']))}")

    if matches:
        print("\n  ── 맞춘 항목 상위 10건 (정답 → 결과) ──")
        for gt, row, gap in matches[:10]:
            print(f"   {gt['time']} {gt['title']}")
            print(f"     └ {row['time']} {row['title']}  (±{gap}초)")

    missed = [t for t in truth if t not in [m[0] for m in matches]]
    if missed:
        print(f"\n  ── 놓친 정답 {len(missed)}건 중 앞 10건 ──")
        for gt in missed[:10]:
            print(f"   {gt['time']}  {gt['title']}")

    print("\n" + LINE)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(add_help=True, description=__doc__)
    parser.add_argument("--audit", type=Path, help="정답 파일로 말투 검사기 자가검증")
    parser.add_argument("--truth", type=Path, help="정답 타임라인 txt")
    parser.add_argument("--result", type=Path, help="추출 결과 json")
    parser.add_argument("--tol", type=int, default=90, help="시간 허용 오차(초). 기본 90")
    args = parser.parse_args()

    if args.audit:
        return audit(args.audit)
    if args.truth and args.result:
        return compare(args.truth, args.result, args.tol)

    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
