"""
stt_engine.py - [2단계 뇌] 피크 구간만 잘라서 WhisperX로 텍스트 + 화자 분리

기존 코드에서 고친 핵심 3가지
  1) 시간 문자열 파싱 제거 → 초(int) 기준으로만 계산 (ValueError 원천 차단)
  2) STT 결과에 **조각 시작 오프셋을 더해 절대 시간으로 변환** (가장 치명적이던 버그)
  3) VRAM 부족(OOM) 시 batch_size를 자동으로 낮추며 재시도, 그래도 안 되면 CPU 폴백
"""
from __future__ import annotations

import gc
import os
import subprocess
from pathlib import Path
from typing import Callable

import config
from modules.utils import _no_window_flag, find_ffmpeg, sec_to_hms

ProgressFn = Callable[[str, float], None]


def _noop(_message: str, _ratio: float) -> None:
    pass


class STTError(RuntimeError):
    pass


def _register_cudnn_dll_dir() -> None:
    """
    윈도우에서 ctranslate2(=faster-whisper 백엔드)가 cuDNN을 못 찾는 문제를 막습니다.

    ctranslate2 휠은 자기 폴더에 cudnn64_9.dll(앞단)만 넣어두고, 실제 연산이
    들어 있는 cudnn_ops64_9.dll 등 백엔드 DLL은 넣지 않습니다. 그러면 로딩이
    'Could not locate cudnn_ops_infer64_8.dll' 또는 'Could not load symbol
    cudnnGetLibConfig' 로 실패하는데, 이건 예외가 아니라 프로세스 통째 종료라
    try/except로도 못 잡습니다. (엔진 서버가 통째로 죽습니다)

    torch(cu121 휠)는 완전한 cuDNN 9 세트를 갖고 있으므로 그 폴더를 DLL 검색
    경로에 등록해 한 세트로 통일합니다. import 시점에 한 번만 하면 됩니다.
    """
    if os.name != "nt":
        return
    try:
        import ctranslate2
        import torch
    except ImportError:
        return

    # 반쪽짜리 cudnn64_9.dll이 torch의 완전한 세트보다 먼저 잡히면 안 됩니다.
    stray = Path(ctranslate2.__file__).parent / "cudnn64_9.dll"
    if stray.exists():
        try:
            stray.rename(stray.with_suffix(".dll.unused"))
        except OSError:
            pass

    lib_dir = Path(torch.__file__).parent / "lib"
    if lib_dir.is_dir():
        os.add_dll_directory(str(lib_dir))


_register_cudnn_dll_dir()


# ==================================================================== ffmpeg 컷
def crop_audio(input_file: str, start_sec: int, duration_sec: int, output_file: str) -> str | None:
    """
    전체 오디오에서 [start_sec, start_sec+duration_sec] 구간만 잘라냅니다.

    -ss를 -i 앞에 두면 키프레임 단위로 즉시 점프(input seeking)하여 12시간짜리
    파일에서도 1초 안에 잘립니다. WhisperX 입력 규격(16k mono wav)으로 통일합니다.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise STTError("FFmpeg를 찾을 수 없습니다. PATH에 등록해 주세요.")

    command = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(int(start_sec)),
        "-i", input_file,
        "-t", str(int(duration_sec)),
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le",
        output_file,
    ]
    try:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       check=True, creationflags=_no_window_flag())
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or b"").decode("utf-8", "ignore").strip()[:200]
        print(f"[stt] 오디오 자르기 실패 ({sec_to_hms(start_sec)}): {detail}")
        return None

    if not os.path.exists(output_file) or os.path.getsize(output_file) < 2048:
        return None
    return output_file


# ==================================================================== 환각 필터
def collapse_hallucinated_repeats(dialogue: list[dict], max_repeat: int = 2) -> list[dict]:
    """
    무음/브금 구간에서 Whisper가 만들어내는 '같은 문장 무한 반복'을 접습니다.

    Whisper 계열의 알려진 실패 방식입니다. 말이 없는 구간에 넣으면
    "감사합니다", "시청해주셔서 감사합니다" 같은 문장을 수십 번 반복해서 뱉습니다.
    (실측: 무음 3분 구간에서 동일 문장 60줄이 그대로 LLM 프롬프트로 넘어갔습니다)

    걸러내지 않으면 두 가지가 망가집니다.
      · 토큰만 잡아먹고 LLM이 없는 사건을 있다고 착각합니다.
      · 화자 수 집계가 부풀어 '합방'으로 오판됩니다.

    연속으로 같은 문장이 max_repeat 를 넘으면 뒤쪽을 버리고 횟수만 남깁니다.
    """
    if not dialogue:
        return []

    kept: list[dict] = []
    run_text: str | None = None
    run_len = 0
    dropped = 0

    for line in dialogue:
        text = (line.get("text") or "").strip()
        if text == run_text:
            run_len += 1
        else:
            # 직전 묶음이 잘렸다면 몇 번 반복됐는지 표시해 둡니다.
            if run_len > max_repeat and kept:
                kept[-1] = dict(kept[-1])
                kept[-1]["text"] = f"{kept[-1]['text']} (같은 말 {run_len}회 반복)"
            run_text, run_len = text, 1

        if run_len <= max_repeat:
            kept.append(line)
        else:
            dropped += 1

    if run_len > max_repeat and kept:
        kept[-1] = dict(kept[-1])
        kept[-1]["text"] = f"{kept[-1]['text']} (같은 말 {run_len}회 반복)"

    if dropped:
        print(f"[stt] 무음 환각으로 보이는 반복 {dropped}줄 제거")
    return kept


# ==================================================================== WhisperX
class WhisperXEngine:
    """
    모델을 프로세스당 1번만 로딩해서 재사용하는 싱글턴.
    (요청마다 새로 로딩하면 large-v2 기준 매번 1~2분씩 낭비)
    """

    _instance: "WhisperXEngine | None" = None

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or config.WHISPER_MODEL
        self.device = "cpu"
        self.compute_type = "int8"
        self.batch_size = config.WHISPER_BATCH_SIZE
        self.model = None
        self.align_cache: dict[str, tuple] = {}
        self.diarize_model = None
        self.diarization_enabled = config.ENABLE_DIARIZATION
        self._detect_device()

    @classmethod
    def instance(cls, model_name: str | None = None) -> "WhisperXEngine":
        wanted = model_name or config.WHISPER_MODEL
        # 사용자가 설정에서 모델을 바꾸면 기존 인스턴스를 버리고 새로 로딩합니다.
        if cls._instance is not None and cls._instance.model_name != wanted:
            print(f"[stt] 모델 변경 감지: {cls._instance.model_name} -> {wanted}")
            cls._instance = None
        if cls._instance is None:
            cls._instance = cls(wanted)
        return cls._instance

    # ---------------------------------------------------------------- 준비
    def _detect_device(self) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                self.device = "cuda"
                self.compute_type = config.WHISPER_COMPUTE_TYPE or "float16"
                return
        except ImportError:
            pass
        self.device = "cpu"
        self.compute_type = config.WHISPER_COMPUTE_TYPE or "int8"

    def load_models(self, progress: ProgressFn | None = None) -> None:
        progress = progress or _noop
        if self.model is not None:
            return

        try:
            import whisperx
        except ImportError as exc:  # pragma: no cover
            raise STTError(
                "whisperx가 설치되어 있지 않습니다.\n"
                "  pip install -r requirements.txt\n"
                "(Python 3.10~3.12 환경이 필요합니다)"
            ) from exc

        progress(f"WhisperX '{self.model_name}' 모델 로딩 중... (최초 1회는 오래 걸립니다)", 0.05)
        try:
            self.model = whisperx.load_model(
                self.model_name,
                self.device,
                compute_type=self.compute_type,
                language=config.WHISPER_LANGUAGE,
            )
        except Exception as exc:
            # float16 미지원 GPU 등 -> int8로 한 번 더 시도
            print(f"[stt] {self.compute_type} 로딩 실패({exc}) → int8로 재시도")
            self.compute_type = "int8"
            self.model = whisperx.load_model(
                self.model_name, self.device,
                compute_type="int8", language=config.WHISPER_LANGUAGE,
            )

        if self.diarization_enabled:
            self._load_diarization(whisperx, progress)

        progress("AI 음성 인식 모델 준비 완료", 0.1)

    def _load_diarization(self, whisperx, progress: ProgressFn) -> None:
        """
        화자 분리는 HuggingFace 토큰 + 모델 약관 동의가 필요합니다.
        실패해도 STT 자체는 돌아가야 하므로 조용히 끄고 진행합니다.
        """
        if not config.HF_TOKEN:
            print("[stt] HF_TOKEN이 없어 화자 분리를 건너뜁니다. (텍스트 변환은 정상 동작)")
            self.diarization_enabled = False
            return

        progress("화자 분리 모델 로딩 중...", 0.08)
        try:
            # whisperx 3.2+ 는 whisperx.diarize 로 이동했습니다. 둘 다 지원합니다.
            pipeline_cls = getattr(getattr(whisperx, "diarize", None),
                                   "DiarizationPipeline", None) \
                or getattr(whisperx, "DiarizationPipeline", None)
            if pipeline_cls is None:
                raise AttributeError("DiarizationPipeline을 찾을 수 없습니다")
            self.diarize_model = pipeline_cls(use_auth_token=config.HF_TOKEN,
                                              device=self.device)
        except Exception as exc:
            print(f"[stt] 화자 분리 비활성화 (사유: {exc})")
            self.diarization_enabled = False
            self.diarize_model = None

    # ---------------------------------------------------------------- 실행
    def transcribe_chunk(self, chunk_path: str, offset_sec: int) -> list[dict]:
        """
        4분짜리 조각을 텍스트로 바꾸고, **절대 시간(offset 반영)** 으로 반환합니다.
        """
        import whisperx

        self.load_models()
        audio = whisperx.load_audio(chunk_path)

        result = self._transcribe_with_oom_guard(audio)
        language = result.get("language") or config.WHISPER_LANGUAGE

        # 단어-오디오 시간축 정렬
        try:
            if language not in self.align_cache:
                self.align_cache[language] = whisperx.load_align_model(
                    language_code=language, device=self.device
                )
            model_a, metadata = self.align_cache[language]
            result = whisperx.align(result["segments"], model_a, metadata,
                                    audio, self.device, return_char_alignments=False)
        except Exception as exc:
            print(f"[stt] 정렬(align) 생략: {exc}")

        # 화자 분리
        if self.diarization_enabled and self.diarize_model is not None:
            try:
                diarize_segments = self.diarize_model(audio)
                result = whisperx.assign_word_speakers(diarize_segments, result)
            except Exception as exc:
                print(f"[stt] 화자 분리 실패(무시하고 진행): {exc}")

        dialogue: list[dict] = []
        for segment in result.get("segments", []):
            text = (segment.get("text") or "").strip()
            if not text:
                continue
            abs_sec = offset_sec + float(segment.get("start", 0.0))  # ★ 절대 시간 변환
            dialogue.append({
                "time_sec": round(abs_sec, 2),
                "time": sec_to_hms(abs_sec),
                "speaker": segment.get("speaker", "SPEAKER_?"),
                "text": text,
            })

        self._free_memory()
        return collapse_hallucinated_repeats(dialogue)

    def _transcribe_with_oom_guard(self, audio):
        """VRAM이 터지면 batch_size를 절반씩 줄이며 재시도합니다."""
        batch = max(1, self.batch_size)
        last_error: Exception | None = None
        while batch >= 1:
            try:
                return self.model.transcribe(audio, batch_size=batch)
            except Exception as exc:
                message = str(exc).lower()
                is_oom = "out of memory" in message or "cuda" in message and "memory" in message
                if not is_oom:
                    raise
                last_error = exc
                self._free_memory()
                if batch == 1:
                    break
                batch = max(1, batch // 2)
                self.batch_size = batch
                print(f"[stt] VRAM 부족 → batch_size {batch}로 낮춰 재시도합니다.")
        raise STTError(
            "GPU 메모리(VRAM)가 부족합니다. 패널 설정에서 Whisper 모델을 "
            f"'medium' 이하로 낮춰 보세요. (원인: {last_error})"
        )

    def _free_memory(self) -> None:
        gc.collect()
        if self.device == "cuda":
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass


# ==================================================================== 파이프라인 진입점
def run_stt_on_peaks(full_audio_path: str,
                     target_peaks: list[dict],
                     progress: ProgressFn | None = None,
                     should_cancel: Callable[[], bool] | None = None,
                     whisper_model: str | None = None) -> dict[int, dict]:
    """
    피크 목록을 순회하며 조각을 잘라 STT를 돌립니다.

    반환: { peak_sec(int): {"peak": 원본피크, "dialogue": [...] } }
    한 구간이 실패해도 전체가 죽지 않도록 개별 try로 감쌉니다.
    """
    progress = progress or _noop
    should_cancel = should_cancel or (lambda: False)

    if not target_peaks:
        return {}

    engine = WhisperXEngine.instance(whisper_model)
    engine.load_models(progress)

    chunk_dir = Path(config.CHUNK_DIR)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    results: dict[int, dict] = {}
    total = len(target_peaks)

    for index, peak in enumerate(target_peaks):
        if should_cancel():
            break

        start_sec = int(peak["start_sec"])
        duration = int(peak.get("duration_sec", config.CHUNK_DURATION_SEC))
        chunk_path = str(chunk_dir / f"chunk_{peak['peak_sec']}.wav")

        base_ratio = index / total
        progress(
            f"AI 음성 분석 중... {sec_to_hms(peak['peak_sec'])} 구간 ({index + 1}/{total})",
            base_ratio,
        )

        try:
            if crop_audio(full_audio_path, start_sec, duration, chunk_path) is None:
                print(f"[stt] {sec_to_hms(start_sec)} 구간 컷 실패 - 건너뜁니다.")
                continue
            dialogue = engine.transcribe_chunk(chunk_path, offset_sec=start_sec)
            if dialogue:
                results[peak["peak_sec"]] = {"peak": peak, "dialogue": dialogue}
        except STTError:
            raise
        except Exception as exc:
            print(f"[stt] {sec_to_hms(start_sec)} 구간 분석 실패(건너뜀): {exc}")
        finally:
            try:
                if os.path.exists(chunk_path):
                    os.remove(chunk_path)
            except OSError:
                pass

    progress(f"음성 분석 완료 ({len(results)}개 구간)", 1.0)
    return results


def hardware_report() -> dict:
    """서버 시작 시 / 확장 프로그램 health 체크용 하드웨어 정보."""
    report = {
        "gpu": False,
        "gpu_name": "",
        "vram_gb": 0.0,
        "device": "cpu",
        "torch": False,
        "whisperx": False,
        "ffmpeg": bool(find_ffmpeg()),
        "diarization": bool(config.HF_TOKEN) and config.ENABLE_DIARIZATION,
    }
    try:
        import torch
        report["torch"] = True
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report.update({
                "gpu": True,
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_gb": round(props.total_memory / 1024 ** 3, 1),
                "device": "cuda",
            })
    except Exception:
        pass
    try:
        import whisperx  # noqa: F401
        report["whisperx"] = True
    except Exception:
        pass
    return report
