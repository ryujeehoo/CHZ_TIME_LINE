"""
probe_stt.py - 음성 분석의 세 단계가 각각 얼마나 걸리는지 잽니다.

왜 필요한가:
  음성 분석이 파이프라인 시간의 78% 입니다. 그런데 그 안이 세 단계로
  나뉘는데(전사 -> 정렬 -> 화자분리) 어느 쪽이 무거운지 한 번도 안 쟀습니다.
  화자분리는 소제목 생성에 쓰이긴 하지만(목소리 수, 발화자 라벨), 값에
  비해 비싸면 끌 수 있습니다.

쓰는 법:
  .venv/Scripts/python.exe -I tools/probe_stt.py temp_audio/14408459.wav
  .venv/Scripts/python.exe -I tools/probe_stt.py temp_audio/14408459.wav --start 1800 --dur 240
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
from modules import stt_engine


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--start", type=int, default=1800)
    ap.add_argument("--dur", type=int, default=240)
    ap.add_argument("--model", default=None,
                    help="whisper 모델 (기본: config.WHISPER_MODEL)")
    ap.add_argument("--no-diarize", action="store_true",
                    help="화자분리를 빼고 잽니다")
    args = ap.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        raise SystemExit(f"없는 파일입니다: {audio_path}")

    chunk = config.CHUNK_DIR / "probe_stt_chunk.wav"
    chunk.parent.mkdir(parents=True, exist_ok=True)
    print(f"[자르기] {audio_path.name} 의 {args.start}s 부터 {args.dur}초")
    if not stt_engine.crop_audio(str(audio_path), args.start, args.dur, str(chunk)):
        raise SystemExit("구간을 잘라내지 못했습니다.")

    import whisperx

    engine = stt_engine.WhisperXEngine(model_name=args.model)
    if args.no_diarize:
        engine.diarization_enabled = False
    engine.load_models(lambda *a, **k: None)
    if args.no_diarize:
        engine.diarize_model = None
    print(f"[모델] {args.model or config.WHISPER_MODEL} · device={engine.device}")
    print(f"[화자분리] 사용 가능: {engine.diarize_model is not None}\n")

    audio = whisperx.load_audio(str(chunk))

    t0 = time.time()
    result = engine._transcribe_with_oom_guard(audio)
    t_tr = time.time() - t0
    n_seg = len(result.get("segments") or [])
    language = result.get("language") or config.WHISPER_LANGUAGE

    t0 = time.time()
    try:
        if language not in engine.align_cache:
            engine.align_cache[language] = whisperx.load_align_model(
                language_code=language, device=engine.device)
        model_a, metadata = engine.align_cache[language]
        result = whisperx.align(result["segments"], model_a, metadata,
                                audio, engine.device, return_char_alignments=False)
        align_ok = True
    except Exception as exc:
        print(f"  정렬 실패: {exc}")
        align_ok = False
    t_al = time.time() - t0

    t_di = 0.0
    diar_ok = False
    if engine.diarize_model is not None:
        t0 = time.time()
        try:
            diarize_segments = engine.diarize_model(audio)
            result = whisperx.assign_word_speakers(diarize_segments, result)
            diar_ok = True
        except Exception as exc:
            print(f"  화자분리 실패: {exc}")
        t_di = time.time() - t0

    total = t_tr + t_al + t_di
    print(f"{'단계':16s} {'초':>8} {'비중':>7}")
    print("-" * 34)
    for name, sec, ok in (("전사", t_tr, True), ("정렬", t_al, align_ok),
                          ("화자분리", t_di, diar_ok)):
        mark = "" if ok else "  (실패)"
        print(f"{name:16s} {sec:8.1f} {sec / total:6.0%}{mark}")
    print("-" * 34)
    print(f"{'합계':16s} {total:8.1f}")
    print(f"\n오디오 {args.dur}초 -> {total:.1f}초 걸림 "
          f"(실시간의 {args.dur / total:.1f}배속) · 발화 {n_seg}개")

    if diar_ok and t_di > 0:
        saved = t_di / total
        print(f"\n화자분리를 끄면 음성 분석이 {saved:.0%} 빨라집니다.")
        print(f"  6시간 방송 32분 기준 -> 약 {32 * (1 - saved):.0f}분")

    try:
        chunk.unlink()
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
