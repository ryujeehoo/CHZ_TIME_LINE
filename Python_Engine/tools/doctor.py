"""
doctor.py - 새 PC에서 제일 먼저 돌리는 환경 진단

GPU 있는 컴퓨터로 옮겼을 때, 뭐가 되고 뭐가 안 되는지 한 번에 확인합니다.

    python tools/doctor.py

결과는 화면에 나오고 `doctor_report.txt` 로도 저장됩니다.
막히면 그 파일을 그대로 보여주시면 됩니다. (키는 자동으로 가려집니다)
"""
from __future__ import annotations

import io
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

LINE = "=" * 66
_buffer = io.StringIO()


def say(text: str = "") -> None:
    print(text)
    _buffer.write(text + "\n")


def mask(secret: str) -> str:
    secret = str(secret or "")
    return f"{secret[:8]}…{secret[-4:]} ({len(secret)}자)" if len(secret) > 14 else "(짧음)"


def head(title: str) -> None:
    say("")
    say(LINE)
    say(f"  {title}")
    say(LINE)


# ---------------------------------------------------------------- 1) 파이썬
def check_python() -> list[str]:
    problems: list[str] = []
    head("1. 파이썬")
    say(f"  버전   : {sys.version.split()[0]}")
    say(f"  실행파일: {sys.executable}")
    say(f"  OS     : {platform.platform()}")

    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        problems.append(f"파이썬이 {major}.{minor} 입니다. 3.10 이상이 필요합니다.")
    if (major, minor) >= (3, 14):
        problems.append("파이썬 3.14는 whisperx 의존 휠이 없을 수 있습니다. 3.12 권장.")
    # free-threaded 빌드 감지 (PyTorch 미지원)
    if "free-threading" in sys.version or getattr(sys, "_is_gil_enabled", lambda: True)() is False:
        problems.append("free-threaded(3.13t) 빌드입니다. PyTorch가 지원하지 않습니다. "
                        "일반 CPython을 쓰세요.")
        say("  ⚠️ free-threaded 빌드 감지")
    return problems


# ---------------------------------------------------------------- 2) ffmpeg
def check_ffmpeg() -> list[str]:
    problems: list[str] = []
    head("2. FFmpeg (오디오 자르기에 필수)")
    from modules.utils import find_ffmpeg

    path = find_ffmpeg() or shutil.which("ffmpeg")
    if not path:
        say("  ❌ 못 찾음")
        problems.append("FFmpeg 이 없습니다. 설치 후 PATH 에 등록하세요. "
                        "(winget install Gyan.FFmpeg)")
        return problems

    say(f"  경로: {path}")
    try:
        out = subprocess.run([path, "-version"], capture_output=True, text=True, timeout=15)
        say(f"  {out.stdout.splitlines()[0] if out.stdout else '(버전 출력 없음)'}")
        say("  ✅ 동작")
    except Exception as exc:
        say(f"  ❌ 실행 실패: {exc}")
        problems.append(f"FFmpeg 실행 실패: {exc}")
    return problems


# ---------------------------------------------------------------- 3) GPU / STT
def check_gpu() -> list[str]:
    problems: list[str] = []
    head("3. GPU · STT (3단계에 필요 — 여기가 이 프로젝트의 마지막 미검증 구간)")

    try:
        import torch
    except ImportError:
        say("  ❌ torch 미설치")
        problems.append(
            "torch 가 없습니다. CUDA 빌드로 먼저 설치하세요:\n"
            "     pip install torch torchaudio --index-url "
            "https://download.pytorch.org/whl/cu121")
        return problems

    say(f"  torch  : {torch.__version__}")
    cuda = torch.cuda.is_available()
    say(f"  CUDA   : {'✅ 사용 가능' if cuda else '❌ 사용 불가 (CPU 모드는 며칠 걸립니다)'}")
    if cuda:
        try:
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            say(f"  GPU    : {name}  ·  VRAM {vram:.1f}GB")
            if vram < 6:
                say("  ⚠️ VRAM 6GB 미만 — WHISPER_MODEL 을 medium 이하로 낮추세요")
                problems.append(f"VRAM 이 {vram:.1f}GB 입니다. "
                                "CHZZK_WHISPER_MODEL=medium 을 권장합니다.")
        except Exception as exc:
            say(f"  GPU 정보 조회 실패: {exc}")
    else:
        problems.append("CUDA 를 못 씁니다. torch 가 CPU 빌드일 수 있습니다. "
                        "cu121 인덱스로 재설치해 보세요.")

    try:
        import whisperx  # noqa: F401
        say("  whisperx: ✅ 설치됨")
    except ImportError:
        say("  whisperx: ❌ 미설치")
        problems.append("whisperx 가 없습니다. pip install -r requirements.txt")
    except Exception as exc:
        say(f"  whisperx: ⚠️ import 실패 — {exc}")
        problems.append(f"whisperx import 실패: {exc}")

    import config
    say(f"  모델 설정: {config.WHISPER_MODEL} (언어 {config.WHISPER_LANGUAGE})")
    if config.ENABLE_DIARIZATION:
        if not config.HF_TOKEN:
            say("  화자 분리: ⚠️ 켜짐인데 HF_TOKEN 이 없음 → 텍스트 변환만 동작")
            return problems
        # 토큰이 '있다'와 '쓸 수 있다'는 다릅니다. pyannote 는 모델마다 약관
        # 동의가 따로라, 하나만 빠져도 실행 시점에 조용히 꺼집니다.
        # 그걸 여기서 미리 알려주지 않으면 12시간짜리 분석을 다 돌리고 나서야
        # 화자 분리가 없다는 걸 알게 됩니다.
        try:
            from modules.stt_engine import _diagnose_diarization_failure
            blockers = _diagnose_diarization_failure()
        except Exception as exc:
            say(f"  화자 분리: ⚠️ 확인 실패 — {exc}")
            return problems

        if blockers and "정상" in blockers[0]:
            say("  화자 분리: ✅ 켜짐 (토큰·약관 동의 확인됨)")
        elif blockers:
            say("  화자 분리: ⚠️ 텍스트 변환만 동작합니다")
            for line in blockers:
                say(f"      {line}")
            problems.append("화자 분리: pyannote 모델 약관 동의가 필요합니다 "
                            "(위 링크 참고). STT 자체는 정상 동작합니다.")
        else:
            say("  화자 분리: ✅ 켜짐 (HF 토큰 있음)")
    return problems


# ---------------------------------------------------------------- 4) yt-dlp
def check_ytdlp() -> list[str]:
    problems: list[str] = []
    head("4. yt-dlp (2단계 오디오 다운로드)")
    try:
        import yt_dlp
        say(f"  버전: {yt_dlp.version.__version__}")
        say("  ✅ 설치됨")
    except ImportError:
        say("  ❌ 미설치")
        problems.append("yt-dlp 가 없습니다. pip install -r requirements.txt")
    return problems


# ---------------------------------------------------------------- 5) 치지직 API
def check_chzzk() -> list[str]:
    problems: list[str] = []
    head("5. 치지직 API (1단계 채팅 수집)")
    try:
        from modules.chzzk_api import create_session, fetch_video_meta
        import config

        meta = fetch_video_meta("14833297")
        if meta["available"]:
            say(f"  메타데이터: ✅ {meta['title'][:34]}")
        else:
            say("  메타데이터: ⚠️ 조회 실패 (그 VOD 가 내려갔을 수도 있습니다)")

        session = create_session()
        url = f"{config.CHZZK_API_BASE}/service/v1/videos/14833297/chats"
        res = session.get(url, params={"playerMessageTime": 0}, timeout=15)
        count = len((res.json().get("content") or {}).get("videoChats") or []) \
            if res.status_code == 200 else 0
        say(f"  채팅 조회 : HTTP {res.status_code} · {count}건")
        if res.status_code != 200 or count == 0:
            problems.append(f"치지직 채팅 API 응답이 이상합니다 (HTTP {res.status_code}). "
                            "스키마가 바뀌었을 수 있습니다 → tools/check_chzzk.py 실행")
        else:
            say("  ✅ 정상")
    except Exception as exc:
        say(f"  ❌ {type(exc).__name__}: {exc}")
        problems.append(f"치지직 API 확인 실패: {exc}")
    return problems


# ---------------------------------------------------------------- 6) LLM 키·모델
def check_llm() -> list[str]:
    problems: list[str] = []
    head("6. LLM API 키 · 모델 (4단계 소제목 생성)")
    import config
    import requests

    keys: list[str] = []
    for name in ("NVIDIA_API_KEY", "CHZZK_API_KEY"):
        if os.environ.get(name):
            keys.append(os.environ[name])
    env_path = config.BASE_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith(("NVIDIA_API_KEY", "CHZZK_API_KEY")) and "=" in line:
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value and value not in keys:
                    keys.append(value)

    if not keys:
        say("  ❌ 키를 못 찾았습니다.")
        say(f"     {env_path} 에 NVIDIA_API_KEY=... 를 넣거나,")
        say("     확장 프로그램 설정창의 API 키 칸에 직접 입력하세요.")
        problems.append("LLM API 키가 없습니다.")
        return problems

    say(f"  키 {len(keys)}개 발견")
    cfg = config.provider_config("nvidia")
    model = cfg["model"]
    say(f"  기본 모델: {model}")
    say("")

    usable = 0
    for index, key in enumerate(keys, 1):
        say(f"  [키{index}] {mask(key)}")
        try:
            listing = requests.get(cfg["url"].replace("/chat/completions", "/models"),
                                   headers={"Authorization": f"Bearer {key}"}, timeout=25)
            say(f"     모델 목록 조회 : HTTP {listing.status_code}")
        except Exception as exc:
            say(f"     모델 목록 조회 실패: {exc}")
            continue

        try:
            call = requests.post(
                cfg["url"],
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": model, "messages": [{"role": "user", "content": "ping"}],
                      "max_tokens": 1},
                timeout=90)
        except Exception as exc:
            say(f"     실제 호출 실패: {exc}")
            continue

        if call.status_code == 200:
            say("     실제 호출     : ✅ 200 — 이 키로 쓸 수 있습니다")
            usable += 1
        elif call.status_code == 401:
            say("     실제 호출     : ❌ 401 — 키가 틀렸습니다")
        elif call.status_code == 403:
            hint = "키는 살아있고 이 모델만 안 열린 것" if listing.status_code == 200 \
                else "키가 만료·소진된 것"
            say(f"     실제 호출     : ❌ 403 — {hint}으로 보입니다")
        else:
            say(f"     실제 호출     : ❌ HTTP {call.status_code} {call.text[:80]}")

    say("")
    if usable:
        say(f"  ✅ 쓸 수 있는 키 {usable}/{len(keys)}개")
    else:
        say("  ❌ 쓸 수 있는 키가 없습니다.")
        problems.append(
            "어떤 키로도 모델 호출이 안 됩니다.\n"
            "     · /v1/models 는 95개를 보여줘도 실제 호출되는 건 일부뿐입니다.\n"
            "     · python tools/find_models.py 로 되는 모델을 찾아 바꿔 보세요.")
    return problems


# ---------------------------------------------------------------- 7) 코드 자체
def check_code() -> list[str]:
    problems: list[str] = []
    head("7. 코드 무결성 (단위 테스트 · 고문 테스트)")
    root = Path(__file__).resolve().parent.parent
    for label, script in (("단위 테스트", "tests/test_core.py"),
                          ("고문 테스트", "tools/torture_test.py")):
        try:
            out = subprocess.run([sys.executable, str(root / script)],
                                 capture_output=True, text=True, timeout=600,
                                 encoding="utf-8", errors="replace", cwd=str(root))
            # 구분선(====)이 아니라 실제 결과 줄을 뽑습니다.
            lines = [l.strip() for l in (out.stdout or "").splitlines()
                     if l.strip() and set(l.strip()) != {"="}]
            summary = next((l for l in reversed(lines)
                            if "통과" in l or "버팀" in l or "문제" in l), "")
            mark = "✅" if out.returncode == 0 else "❌"
            say(f"  {mark} {label}: {summary or (lines[-1] if lines else '(출력 없음)')}")
            if out.returncode != 0:
                problems.append(f"{label} 실패 — 코드가 깨졌을 수 있습니다.")
        except Exception as exc:
            say(f"  ⚠️ {label} 실행 실패: {exc}")
    return problems


# ---------------------------------------------------------------- main
def main() -> int:
    say(LINE)
    say("  치지직 타임라인 엔진 · 환경 진단")
    say(LINE)

    problems: list[str] = []
    for step in (check_python, check_ffmpeg, check_gpu, check_ytdlp,
                 check_chzzk, check_llm, check_code):
        try:
            problems += step()
        except Exception as exc:
            say(f"  ⚠️ 진단 중 오류: {type(exc).__name__}: {exc}")
            problems.append(f"{step.__name__} 진단 실패: {exc}")

    head("결과")
    if problems:
        say(f"  ❌ 해결할 것 {len(problems)}건\n")
        for i, p in enumerate(problems, 1):
            say(f"  {i}. {p}")
    else:
        say("  ✅ 전부 정상입니다. 실제 VOD 로 한 번 완주해 보세요:")
        say("")
        say("     1) python main.py            (엔진 켜기)")
        say("     2) 크롬에서 치지직 VOD 열고 패널의 '타임라인 생성'")
        say("     3) 짧은 영상(1~2시간)부터 — 설정에서 '최대 타임라인' 25 로 시작")

    import config
    report = Path(config.BASE_DIR) / "doctor_report.txt"
    try:
        report.write_text(_buffer.getvalue(), encoding="utf-8")
        say("")
        say(f"  📄 진단 결과를 저장했습니다: {report}")
        say("     막히면 이 파일 내용을 그대로 보여주시면 됩니다. (키는 가려져 있습니다)")
    except Exception as exc:
        say(f"  (보고서 저장 실패: {exc})")

    say(LINE)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
