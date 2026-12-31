"""
hear.py - "그 구간에서 대체 뭐라고 했나" 를 들어봅니다.

왜 필요한가:
  주인장이 "2:44 에 월드컵 얘기가 나왔는데 타임라인에 없다" 고 짚어도,
  그게 음성에 있던 건지 화면에만 있던 건지 확인할 길이 없었습니다.
  probe_stt.py 는 단계별 시간만 재고 내용을 안 보여줍니다.

  이 도구는 한 구간만 받아서 전사하고 그 내용을 그대로 찍습니다.
  채팅만 모드로 놓친 사건이 '음성에는 있었는지' 가리는 데 씁니다.

쓰는 법:
  .venv/Scripts/python.exe -I tools/hear.py 16937979 --at 2:44:00 --dur 600
  .venv/Scripts/python.exe -I tools/hear.py 16937979 --at 9840 --dur 600 --find 월드컵

게임 중이라 GPU 를 양보해야 하면:
  CHZZK_GPU_FRACTION=0.5 CHZZK_ENABLE_DIARIZATION=0 ... (화자분리는 시간의 80%)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import config
from modules import downloader, stt_engine
from modules.utils import sec_to_hms


def parse_at(text: str) -> int:
    """'2:44:00' 도 '9840' 도 받습니다."""
    text = text.strip()
    if ":" not in text:
        return int(text)
    parts = [int(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video_no")
    ap.add_argument("--at", required=True, help="들을 시작 시각 (2:44:00 또는 9840)")
    ap.add_argument("--dur", type=int, default=600, help="몇 초를 들을지")
    ap.add_argument("--find", default="", help="이 말이 나오는지 찾아서 표시")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    start = parse_at(args.at)
    print(f"[설정] VRAM 상한 {config.GPU_MEMORY_FRACTION:.0%} · "
          f"화자분리 {'켜짐' if config.ENABLE_DIARIZATION else '꺼짐'}")
    print(f"[구간] {sec_to_hms(start)} 부터 {args.dur}초 "
          f"({sec_to_hms(start + args.dur)} 까지)\n")

    url = f"https://chzzk.naver.com/video/{args.video_no}"
    t0 = time.time()
    audio = downloader.download_audio(url, args.video_no,
                                     progress=lambda msg, *a: print(f"  {msg}"))
    print(f"[오디오] {time.time() - t0:.0f}초\n")

    chunk = str(config.CHUNK_DIR / f"hear_{args.video_no}_{start}.wav")
    if not stt_engine.crop_audio(audio, start, args.dur, chunk):
        raise SystemExit("구간을 자르지 못했습니다.")

    engine = stt_engine.WhisperXEngine(model_name=args.model)
    t1 = time.time()
    lines = engine.transcribe_chunk(chunk, start)
    print(f"\n[전사] {len(lines)}개 발화 · {time.time() - t1:.0f}초\n")

    needle = args.find.strip()
    hits = 0
    for seg in lines:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        # ⚠️ 키는 time_sec / time 입니다. "start" 로 짐작했다가 모든 발화가
        #    구간 시작 시각으로 찍혔습니다 (stt_engine.py:466 에 그대로 있습니다).
        at = int(seg.get("time_sec", start))
        mark = ""
        if needle and needle in text:
            mark = "  <<<< 여기"
            hits += 1
        print(f"  {sec_to_hms(at)}  {text}{mark}")

    if needle:
        print(f"\n'{needle}' 가 {hits}번 나왔습니다.")
    try:
        Path(chunk).unlink()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
