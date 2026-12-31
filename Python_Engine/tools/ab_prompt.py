"""
ab_prompt.py - 프롬프트를 바꾸기 전에 A/B 로 재봅니다.

왜 필요한가:
  프롬프트는 품질에 직결되는데 눈으로는 좋아졌는지 알 수 없습니다. 이
  저장소에서 "그럴듯한데 틀린" 변경을 여러 번 했습니다. 같은 구간에
  원본 프롬프트와 바뀐 프롬프트를 둘 다 돌려서 숫자로 비교합니다.

재는 것:
  · 문장형 비율   - 정답은 10% 인데 우리 결과는 35~58% 입니다 (2026-12-31)
  · 길이          - 정답 중앙값 10자
  · 정답 유사도   - 정답 제목과 얼마나 겹치는지
  · 금지어        - title_style 의 말투 검사

쓰는 법:
  .venv/Scripts/python.exe -I tools/ab_prompt.py 14865344 --n 20
"""
from __future__ import annotations

import argparse
import io
import json
import re
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import config
from modules import chat_crawler, llm_prompt, trigger_learner
from modules.title_style import style_flags
from modules.utils import containment, similarity
from tools.score_timeline import parse_truth

# 한국어 종결어미로 끝나면 문장형으로 봅니다.
ENDING = re.compile(r"(다|요|네|지|냐|까|음|임|함|야|어|아|죠|데|군|구나|는데|잖아|거든|더라|니까)$")


def measure(titles: list[str], truth_titles: list[str]) -> dict:
    titles = [t for t in titles if t]
    if not titles:
        return {}
    lengths = [len(t) for t in titles]
    sent = sum(1 for t in titles if ENDING.search(t.strip()))
    flagged = sum(1 for t in titles if style_flags(t))
    sims = []
    for t in titles:
        best = max((max(containment(t, g), similarity(t, g)) for g in truth_titles),
                   default=0.0)
        sims.append(best)
    return {
        "n": len(titles),
        "문장형": sent / len(titles),
        "길이중앙": st.median(lengths),
        "말투위반": flagged / len(titles),
        "정답유사": st.mean(sims),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video_no")
    ap.add_argument("--n", type=int, default=20, help="몇 구간을 돌릴지")
    ap.add_argument("--truth", default=None)
    ap.add_argument("--drop", default="",
                    help="뺄 힌트를 쉼표로. 예: title_candidates,laugh_notes")
    args = ap.parse_args()

    cache = Path(f"cache/chat_{args.video_no}.json")
    if not cache.exists():
        raise SystemExit(f"채팅 캐시가 없습니다: {cache}")
    blob = json.loads(cache.read_text(encoding="utf-8"))
    chat = blob.get("chat", blob) if isinstance(blob, dict) else blob

    truth_path = args.truth
    if not truth_path:
        found = list(Path("tests/fixtures").glob(f"gt_{args.video_no}_*.txt"))
        truth_path = str(found[0]) if found else None
    truth_titles = []
    if truth_path:
        items, _ = parse_truth(Path(truth_path))
        truth_titles = [str(i["title"]).strip() for i in items if str(i["title"]).strip()]
    print(f"[정답] {len(truth_titles)}개" if truth_titles else "[정답] 없음 (유사도는 건너뜀)")

    peaks = chat_crawler.analyze_chat_peaks(chat, sensitivity=3.0, max_peaks=600)
    # 고르게 퍼지도록 일정 간격으로 고릅니다 (앞부분만 보면 편향됩니다).
    stride = max(1, len(peaks) // args.n)
    picked = peaks[::stride][:args.n]
    print(f"[구간] 피크 {len(peaks)}개 중 {len(picked)}개를 고르게 뽑음\n")

    key = (config._env_str("NVIDIA_API_KEY", "")
           or config._env_str("NVIDIA_API_KEY_2", ""))
    if not key:
        raise SystemExit("NVIDIA_API_KEY 가 없습니다.")

    # ⚠️ hints 를 안 넘기면 실제 파이프라인과 다른 결과가 나옵니다.
    #    처음 만들 때 이걸 빼먹어서 같은 영상인데 전체 322개는 문장형 58%,
    #    이 도구로는 20% 가 나왔습니다. pipeline.py 의 hints 와 같아야 합니다.
    presence = trigger_learner.presence_profile(
        chat, sorted(trigger_learner.active_aliases()))
    broadcast_title = str((blob.get("meta") or {}).get("title") or "")
    print(f"[맥락] 방송 제목: {broadcast_title[:50] or '(없음)'}\n")

    titles: list[str] = []
    t0 = time.time()
    for i, pk in enumerate(picked, 1):
        s = int(pk["start_sec"])
        e = s + config.CHUNK_DURATION_SEC
        win = [c for c in chat if s * 1000 <= c.get("offset_ms", -1) < e * 1000]
        sliced = chat_crawler.slice_chat_around(chat, pk["start_sec"], pk["end_sec"])
        hints = {
            "speakers": trigger_learner.summarize_speakers([]),
            "verbal": trigger_learner.find_verbal_triggers([]),
            "arrival_count": pk.get("arrival_count", 0),
            "title_candidates": trigger_learner.extract_title_candidates(sliced),
            "broadcast_title": broadcast_title,
            "mood": trigger_learner.summarize_mood(
                chat_crawler.chat_between(chat, pk["start_sec"] - 600,
                                          pk["end_sec"] + 600)),
            "laugh_notes": trigger_learner.describe_laugh(
                chat_crawler.chat_between(chat, pk["peak_sec"] - 30,
                                          pk["peak_sec"] + 40))
            if pk.get("laugh_count", 0) >= config.PEAK_LAUGH_THRESHOLD else [],
            "presence": [
                trigger_learner.describe_presence(presence, name, pk["start_sec"])
                for name in (pk.get("mentions") or [])
            ],
            "insider_chats": [
                c for c in sliced
                if c.get("role") in (trigger_learner.ROLE_STREAMER,
                                     trigger_learner.ROLE_MANAGER)
            ],
        }
        for k in [x.strip() for x in args.drop.split(",") if x.strip()]:
            hints[k] = [] if isinstance(hints.get(k), list) else ""
        try:
            items = llm_prompt.generate_timeline_chapter(key, [], win, pk, hints=hints)
        except Exception as exc:
            print(f"  {i}/{len(picked)} 실패: {exc}")
            continue
        for it in items:
            if it.get("title"):
                titles.append(it["title"])
        print(f"  {i:>3}/{len(picked)}  {s:>6}s  {(items[0].get('title') if items else '(빈 결과)')[:46]}")

    print(f"\n{len(titles)}개 제목 · {time.time() - t0:.0f}초\n")

    m = measure(titles, truth_titles or titles)
    print(f"{'지표':12s} {'이번':>9} {'정답':>9}")
    print("-" * 34)
    if truth_titles:
        tm = measure(truth_titles, truth_titles)
        print(f"{'문장형':12s} {m['문장형']:8.0%} {tm['문장형']:9.0%}")
        print(f"{'길이 중앙값':12s} {m['길이중앙']:8.0f}자 {tm['길이중앙']:8.0f}자")
        print(f"{'말투 위반':12s} {m['말투위반']:8.0%} {tm['말투위반']:9.0%}")
        print(f"{'정답 유사도':12s} {m['정답유사']:8.3f} {'-':>9}")
    else:
        for k, v in m.items():
            print(f"{k:12s} {v}")

    out = Path("ab_prompt_result.json")
    out.write_text(json.dumps({"video": args.video_no, "titles": titles,
                               "metrics": {k: float(v) for k, v in m.items()}},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out}  (프롬프트를 고친 뒤 다시 돌려 비교하세요)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
