"""
stt_engine.py - [2단계 뇌] 피크 구간만 잘라서 WhisperX로 텍스트 + 화자 분리

기존 코드에서 고친 핵심 3가지
  1) 시간 문자열 파싱 제거 → 초(int) 기준으로만 계산 (ValueError 원천 차단)
  2) STT 결과에 **조각 시작 오프셋을 더해 절대 시간으로 변환** (가장 치명적이던 버그)
  3) VRAM 부족(OOM) 시 batch_size를 자동으로 낮추며 재시도, 그래도 안 되면 CPU 폴백
"""
from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

import config
from modules.utils import _no_window_flag, find_ffmpeg, sec_to_hms

ProgressFn = Callable[[str, float], None]


def _noop(_message: str, _ratio: float) -> None:
    pass


class STTError(RuntimeError):
    pass


# 화자 분리가 실제로 쓰는 모델들. speaker-diarization-3.1 은 껍데기라
# 여기에만 동의하면 되는 줄 알기 쉬운데, 안쪽 segmentation-3.0 에도
# 따로 동의해야 합니다. (실측: 후자만 403 이라 원인 찾기가 어려웠습니다)
#
# 권한 확인은 반드시 '실제 파일'로 해야 합니다. /api/models/... 나
# .../tree/main 같은 메타데이터 경로는 동의하지 않은 gated 모델에도
# 200 을 돌려주기 때문에 통과한 것처럼 보입니다.
_DIARIZATION_REPOS = (
    ("pyannote/speaker-diarization-3.1", "config.yaml"),
    ("pyannote/segmentation-3.0", "pytorch_model.bin"),
)


def _diagnose_diarization_failure() -> list[str]:
    """
    화자 분리가 안 될 때 '무엇을 하면 되는지'를 알려줍니다.

    pyannote 는 실패 사유를 뭉뚱그려 "토큰이 없거나 gated 모델입니다"로만
    말해서, 토큰이 멀쩡한데도 토큰을 의심하게 만듭니다. 실제로는 모델별
    약관 동의가 개별이라 하나만 빠져도 이 메시지가 뜹니다.
    어느 저장소가 막혔는지 직접 확인해서 링크까지 찍어 줍니다.
    """
    if not config.HF_TOKEN:
        return ["HF_TOKEN 이 비어 있습니다. .env 에 넣어 주세요."]

    try:
        import requests
    except ImportError:
        return []

    headers = {"Authorization": f"Bearer {config.HF_TOKEN}"}
    try:
        who = requests.get("https://huggingface.co/api/whoami-v2",
                           headers=headers, timeout=10)
        if who.status_code != 200:
            return [f"HF 토큰이 거부됐습니다 (HTTP {who.status_code}). "
                    "https://huggingface.co/settings/tokens 에서 다시 발급하세요."]
    except requests.RequestException:
        return []

    blocked = []
    for repo, probe_file in _DIARIZATION_REPOS:
        try:
            resp = requests.head(
                f"https://huggingface.co/{repo}/resolve/main/{probe_file}",
                headers=headers, timeout=10, allow_redirects=True)
            if resp.status_code in (401, 403):
                blocked.append(repo)
        except requests.RequestException:
            return []

    if not blocked:
        return ["HF 접근 권한은 정상입니다. 라이브러리 버전 충돌일 수 있습니다."]

    lines = ["토큰은 유효하지만 아래 모델의 약관에 동의하지 않았습니다:"]
    lines += [f"  https://huggingface.co/{repo}  (동의 버튼 클릭)" for repo in blocked]
    lines.append("동의 후 다시 실행하면 화자 분리가 켜집니다.")
    return lines


def _patch_hf_use_auth_token() -> None:
    """
    pyannote(화자 분리)가 huggingface_hub 1.x 에서 못 뜨는 문제를 막습니다.

    pyannote.audio 3.4.0 은 모델을 받을 때 `hf_hub_download(use_auth_token=...)`
    를 호출하는데, huggingface_hub 1.0 에서 이 인자가 `token` 으로 이름이
    바뀌면서 삭제됐습니다. 그래서 토큰이 멀쩡해도 이렇게 실패합니다:

        hf_hub_download() got an unexpected keyword argument 'use_auth_token'

    'HF 토큰이 잘못됐나' 로 오진하기 딱 좋은 메시지지만 토큰 문제가 아닙니다.

    정공법은 pyannote 4.x 업그레이드지만, 이 프로젝트의 의존성 조합은
    이미 아슬아슬합니다. (whisperx 는 ctranslate2<4.5 를 요구하는데 그 버전대는
    cuDNN 문제로 못 쓰고, speechbrain 은 1.0.3 에 고정돼 있습니다)
    돌아가는 STT 를 흔들지 않기 위해, 옛 인자명을 새 인자명으로 옮겨주는
    얇은 호환층만 둡니다. pyannote 를 4.x 로 올리면 이 함수는 지워도 됩니다.
    """
    try:
        import huggingface_hub
    except ImportError:
        return

    download = getattr(huggingface_hub, "hf_hub_download", None)
    if download is None or getattr(download, "_chzzk_shimmed", False):
        return

    import inspect
    try:
        params = inspect.signature(download).parameters
    except (TypeError, ValueError):
        return
    # 아직 use_auth_token 을 받는 구버전이면 건드릴 필요가 없습니다.
    if "use_auth_token" in params or "token" not in params:
        return

    def shimmed(*args, **kwargs):
        if "use_auth_token" in kwargs:
            token = kwargs.pop("use_auth_token")
            kwargs.setdefault("token", token)
        return download(*args, **kwargs)

    shimmed._chzzk_shimmed = True
    huggingface_hub.hf_hub_download = shimmed
    # pyannote 는 `from huggingface_hub import hf_hub_download` 로 이미 자기
    # 이름공간에 복사해 뒀을 수 있으므로 그쪽도 같이 바꿔줍니다.
    for name in ("pyannote.audio.core.pipeline", "pyannote.audio.core.model"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "hf_hub_download"):
            module.hf_hub_download = shimmed


_patch_hf_use_auth_token()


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
def _limit_resources() -> None:
    """
    컴퓨터를 독차지하지 않도록 VRAM 상한과 프로세스 우선순위를 낮춥니다.

    음성 분석이 GPU 100% · VRAM 11.5/12.3GB 를 쓰는 바람에 주인장 컴퓨터가
    렉이 걸린 적이 있습니다(2026-12-31). 돌리는 동안에도 컴퓨터를 쓸 수
    있어야 합니다. 밤새 돌릴 때는 .env 에서 둘 다 끄면 됩니다.

    둘 중 하나가 실패해도 음성 분석은 그대로 진행합니다. 속도 손잡이지
    정확도와는 무관하기 때문입니다.
    """
    frac = config.GPU_MEMORY_FRACTION
    if frac and 0 < frac < 1:
        try:
            import torch
            torch.cuda.set_per_process_memory_fraction(frac)
            total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"[stt] VRAM 상한 {frac:.0%} ({total * frac:.1f}GB / {total:.1f}GB)")
        except Exception as exc:
            print(f"[stt] VRAM 상한을 걸지 못했습니다: {exc}")

    if config.LOW_PRIORITY:
        # psutil 을 쓰면 간단하지만 이것 하나 때문에 의존성을 늘리지 않습니다.
        # 윈도우는 ctypes 로 SetPriorityClass 를, 그 외는 os.nice 를 씁니다.
        try:
            if sys.platform == "win32":
                import ctypes
                from ctypes import wintypes
                BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
                k32 = ctypes.windll.kernel32
                # restype 을 지정하지 않으면 ctypes 가 핸들을 32비트 int 로
                # 받아 64비트에서 잘립니다. 그러면 SetPriorityClass 가 조용히
                # 0 을 돌려줍니다 (실측으로 확인).
                k32.GetCurrentProcess.restype = wintypes.HANDLE
                k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
                k32.SetPriorityClass.restype = wintypes.BOOL
                if not k32.SetPriorityClass(k32.GetCurrentProcess(),
                                            BELOW_NORMAL_PRIORITY_CLASS):
                    raise OSError(f"SetPriorityClass 실패 "
                                  f"(GetLastError={ctypes.get_last_error()})")
            else:
                os.nice(10)
            print("[stt] 프로세스 우선순위를 낮췄습니다 (화면 버벅임 완화)")
        except Exception as exc:
            print(f"[stt] 우선순위를 낮추지 못했습니다: {exc}")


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
                _limit_resources()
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
            # whisperx 3.2+ 는 whisperx.diarize 로 옮겼습니다. 둘 다 지원합니다.
            #
            # ⚠️ getattr(whisperx, "diarize") 로 찾으면 안 됩니다. 3.4.5 는
            # __init__ 에서 하위 모듈을 끌어올리지 않아서, whisperx.diarize 가
            # 분명히 존재하는데도 getattr 은 None 을 돌려줍니다. 그러면
            # "DiarizationPipeline을 찾을 수 없습니다" 로 조용히 꺼집니다.
            # 반드시 import 로 확인해야 합니다.
            pipeline_cls = getattr(whisperx, "DiarizationPipeline", None)
            if pipeline_cls is None:
                from whisperx.diarize import DiarizationPipeline as pipeline_cls
            self.diarize_model = pipeline_cls(use_auth_token=config.HF_TOKEN,
                                              device=self.device)
        except Exception as exc:
            print(f"[stt] 화자 분리 비활성화 (사유: {exc})")
            for line in _diagnose_diarization_failure():
                print(f"[stt]   {line}")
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
def _stt_cache_path(video_no: str | None, model: str) -> Path | None:
    """구간별 STT 결과를 담아둘 파일. video_no 를 모르면 캐시하지 않습니다."""
    if not video_no:
        return None
    safe_model = re.sub(r"[^0-9A-Za-z._-]", "_", model)
    return Path(config.CACHE_DIR) / f"stt_{video_no}_{safe_model}.json"


def _load_stt_cache(path: Path | None) -> dict[str, list[dict]]:
    if path is None or not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_stt_cache(path: Path | None, cache: dict[str, list[dict]]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        print(f"[stt] 캐시 저장 실패(무시): {exc}")


def group_peaks_into_blocks(peaks: list[dict],
                            block_max_sec: int | None = None) -> list[dict]:
    """
    겹치는 구간들을 한 덩어리로 묶습니다.

    구간이 4분인데 피크는 2분 간격으로도 나오니, 피크마다 따로 자르면 같은
    오디오를 두 번씩 전사하게 됩니다. (실측: 방송 110시간에 전사 207시간 = 1.88배)
    덩어리로 묶어 한 번만 전사한 뒤 발화를 시각으로 갈라 나눠주면 결과는 같고
    STT 만 절반으로 줄어듭니다.

    반환: [{"start": 초, "end": 초, "peaks": [피크, ...]}, ...]
    각 피크는 자기 창을 그대로 들고 있어서, 나중에 time_sec 으로 잘라냅니다.
    """
    block_max = block_max_sec or config.STT_BLOCK_MAX_SEC
    spans = []
    for pk in peaks:
        start = int(pk["start_sec"])
        dur = int(pk.get("duration_sec", config.CHUNK_DURATION_SEC))
        spans.append((start, start + dur, pk))
    spans.sort(key=lambda x: x[0])

    blocks: list[dict] = []
    for start, end, pk in spans:
        cur = blocks[-1] if blocks else None
        # 겹치거나 맞닿고, 합쳐도 상한을 넘지 않으면 같은 덩어리에 넣습니다.
        if (cur is not None and start <= cur["end"]
                and max(cur["end"], end) - cur["start"] <= block_max):
            cur["end"] = max(cur["end"], end)
            cur["peaks"].append(pk)
        else:
            blocks.append({"start": start, "end": end, "peaks": [pk]})
    return blocks


def slice_dialogue(dialogue: list[dict], start_sec: int, end_sec: int) -> list[dict]:
    """덩어리 전사 결과에서 한 피크의 창에 해당하는 발화만 골라냅니다."""
    return [d for d in dialogue
            if start_sec <= float(d.get("time_sec", -1)) < end_sec]


def run_stt_on_peaks(full_audio_path: str,
                     target_peaks: list[dict],
                     progress: ProgressFn | None = None,
                     should_cancel: Callable[[], bool] | None = None,
                     whisper_model: str | None = None,
                     video_no: str | None = None) -> dict[int, dict]:
    """
    피크 목록을 순회하며 조각을 잘라 STT를 돌립니다.

    반환: { peak_sec(int): {"peak": 원본피크, "dialogue": [...] } }
    한 구간이 실패해도 전체가 죽지 않도록 개별 try로 감쌉니다.

    같은 영상·같은 모델의 구간 결과는 캐시에 남겨 재사용합니다.
    12시간 영상의 STT 가 20분 걸리는데, 프롬프트나 피크 설정만 바꿔가며
    결과를 비교할 때 매번 그걸 다시 기다릴 이유가 없습니다.
    (오디오와 모델이 같으면 같은 구간의 STT 결과도 같습니다)
    """
    progress = progress or _noop
    should_cancel = should_cancel or (lambda: False)

    if not target_peaks:
        return {}

    engine = WhisperXEngine.instance(whisper_model)
    model_name = engine.model_name
    cache_path = _stt_cache_path(video_no, model_name)
    cache = _load_stt_cache(cache_path)

    # 캐시가 전부 채워져 있으면 모델 로딩(수십 초)조차 건너뜁니다.
    needed = [p for p in target_peaks if str(p["peak_sec"]) not in cache]
    if needed:
        engine.load_models(progress)

    chunk_dir = Path(config.CHUNK_DIR)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    results: dict[int, dict] = {}
    total = len(target_peaks)
    cache_hits = 0
    new_since_save = 0

    # 캐시에 있는 건 먼저 담고, 남은 것만 덩어리로 묶어 전사합니다.
    todo: list[dict] = []
    for peak in target_peaks:
        cached = cache.get(str(peak["peak_sec"]))
        if cached is not None:
            cache_hits += 1
            if cached:
                results[peak["peak_sec"]] = {"peak": peak, "dialogue": cached}
        else:
            todo.append(peak)

    blocks = group_peaks_into_blocks(todo)
    if blocks:
        cut = sum(b["end"] - b["start"] for b in blocks)
        raw = sum(int(p.get("duration_sec", config.CHUNK_DURATION_SEC)) for p in todo)
        if raw:
            print(f"[stt] {len(todo)}구간을 {len(blocks)}덩어리로 묶었습니다 "
                  f"({raw / 3600:.1f}h -> {cut / 3600:.1f}h, "
                  f"{1 - cut / raw:.0%} 절약)")

    done = len(results)
    for block in blocks:
        if should_cancel():
            break

        b_start, b_end = block["start"], block["end"]
        chunk_path = str(chunk_dir / f"block_{b_start}.wav")

        progress(
            f"AI 음성 분석 중... {sec_to_hms(b_start)} 부터 "
            f"{(b_end - b_start) // 60}분 ({done + 1}/{total})",
            done / total if total else 0.0,
        )

        try:
            if crop_audio(full_audio_path, b_start, b_end - b_start,
                          chunk_path) is None:
                print(f"[stt] {sec_to_hms(b_start)} 덩어리 컷 실패 - 건너뜁니다.")
                continue
            whole = engine.transcribe_chunk(chunk_path, offset_sec=b_start)

            # 덩어리 하나를 전사해 놓고, 피크별 창으로 갈라 나눠줍니다.
            for peak in block["peaks"]:
                p_start = int(peak["start_sec"])
                p_end = p_start + int(peak.get("duration_sec",
                                               config.CHUNK_DURATION_SEC))
                dialogue = slice_dialogue(whole, p_start, p_end)
                cache[str(peak["peak_sec"])] = dialogue
                new_since_save += 1
                if dialogue:
                    results[peak["peak_sec"]] = {"peak": peak,
                                                 "dialogue": dialogue}
            done += len(block["peaks"])

            # 12시간짜리 작업이 중간에 죽어도 여태 한 건 살아남게 주기적으로 씁니다.
            # 덩어리 하나가 여러 피크를 채우므로 덩어리마다 씁니다.
            if new_since_save >= 5:
                _save_stt_cache(cache_path, cache)
                new_since_save = 0
        except STTError:
            raise
        except Exception as exc:
            print(f"[stt] {sec_to_hms(b_start)} 덩어리 분석 실패(건너뜀): {exc}")
        finally:
            try:
                if os.path.exists(chunk_path):
                    os.remove(chunk_path)
            except OSError:
                pass

    _save_stt_cache(cache_path, cache)
    if cache_hits:
        print(f"[stt] 캐시 재사용 {cache_hits}/{total}구간")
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
