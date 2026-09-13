"""
main.py - 치지직 AI 타임라인 추출기 로컬 엔진 (FastAPI)

라우팅만 담당하는 얇은 레이어입니다. 실제 분석 로직은 modules/pipeline.py에 있습니다.

실행:  python main.py
문서:  http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

# PyInstaller/직접 실행 모두에서 'import config' 가 동작하도록 경로를 보장합니다.
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _force_utf8_console() -> None:
    """
    한국어 윈도우의 기본 콘솔 코드페이지는 cp949라, 이모지나 일부 한글을 print하면
    UnicodeEncodeError로 서버가 통째로 죽습니다. 어떤 출력보다 먼저 UTF-8로 고정합니다.
    (PyInstaller --windowed 처럼 stdout이 None인 경우도 안전하게 통과)
    """
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_force_utf8_console()

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

import config
from modules import llm_prompt, pipeline, stt_engine
from modules.chzzk_api import fetch_video_meta
from modules.task_store import store
from modules.utils import ffmpeg_available, parse_video_no


# ==================================================================== 스키마
class ExtractRequest(BaseModel):
    vod_url: str = Field(..., description="치지직 VOD 주소 또는 videoNo")
    api_key: str = Field("", description="LLM API 키 (줄바꿈/쉼표로 여러 개 입력 시 번갈아 사용)")
    llm_provider: str = Field(config.DEFAULT_PROVIDER, description="nvidia | openai | deepseek")
    model: str | None = Field(None, description="모델 이름 직접 지정 (선택)")
    # 실측: 15.8시간 VOD에서 25개면 사람이 찍은 73개 중 19%만 잡습니다.
    # 150개까지 올리면 74%. STT 시간과의 교환이라 사용자가 고르게 합니다.
    max_peaks: int | None = Field(None, ge=1, le=400, description="최대 타임라인 개수")
    sensitivity: float = Field(config.PEAK_SENSITIVITY, ge=0.3, le=3.0, description="탐지 민감도 (높을수록 많이 잡음)")
    chunk_lead: int | None = Field(None, ge=0, le=600, description="피크 이전 여유 시간(초)")
    chunk_duration: int | None = Field(None, ge=30, le=900, description="구간 분석 길이(초)")
    whisper_model: str | None = Field(None, description="large-v3 | large-v2 | medium | small | base")


class VerifyRequest(BaseModel):
    api_key: str
    llm_provider: str = config.DEFAULT_PROVIDER
    model: str | None = None


# ==================================================================== 앱
def banner() -> None:
    report = stt_engine.hardware_report()
    line = "=" * 58
    print(line)
    print(f"  ⚡ 치지직 AI 타임라인 추출기 엔진 v{config.APP_VERSION}")
    print(line)
    if report["gpu"]:
        print(f"  ✅ GPU 감지: {report['gpu_name']} (VRAM {report['vram_gb']}GB)")
        if report["vram_gb"] and report["vram_gb"] < 6:
            print("  ⚠️  VRAM 6GB 미만입니다. 모델을 'medium'으로 낮추길 권장합니다.")
    else:
        print("  ❌ NVIDIA GPU(CUDA) 미감지 → CPU 모드")
        print("     12시간 영상 분석에 수 일이 걸릴 수 있습니다.")
    print(f"  {'✅' if report['ffmpeg'] else '❌'} FFmpeg      "
          f"{'사용 가능' if report['ffmpeg'] else '미설치 (PATH 등록 필요)'}")
    print(f"  {'✅' if report['whisperx'] else '❌'} WhisperX    "
          f"{'준비됨' if report['whisperx'] else '미설치 (pip install -r requirements.txt)'}")
    print(f"  {'✅' if report['diarization'] else '➖'} 화자 분리   "
          f"{'활성' if report['diarization'] else '비활성 (HF_TOKEN 없음)'}")
    if config.MOCK_MODE:
        print("  🧪 MOCK 모드 — 실제 분석 없이 가짜 결과를 반환합니다.")
    print(line)
    print(f"  서버 주소: http://{config.HOST}:{config.PORT}")
    print(f"  API 문서 : http://{config.HOST}:{config.PORT}/docs")
    print(line)
    print("  준비 완료! 치지직 VOD 페이지에서 [타임라인 생성]을 눌러주세요.\n")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    banner()
    yield
    print("\n엔진을 종료합니다.")


app = FastAPI(
    title="Chzzk Timeline Engine",
    version=config.APP_VERSION,
    lifespan=lifespan,
)


class PrivateNetworkMiddleware(BaseHTTPMiddleware):
    """
    Chrome의 Private Network Access(PNA) 대응.
    https 페이지 → http://127.0.0.1 요청은 preflight에서 이 헤더를 요구합니다.
    """

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS":
            response = JSONResponse(content=None, status_code=200)
        else:
            response = await call_next(request)
        response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response


app.add_middleware(PrivateNetworkMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,   # "*" 와 credentials=True 는 브라우저가 거부하는 조합
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=600,
)


# ==================================================================== 엔드포인트
@app.get("/")
async def root():
    return {"name": "Chzzk Timeline Engine", "version": config.APP_VERSION, "docs": "/docs"}


@app.get("/api/v1/health")
async def health():
    """확장 프로그램이 '엔진 켜져 있나?'를 확인하는 용도."""
    report = stt_engine.hardware_report()
    report["ffmpeg"] = ffmpeg_available()
    return {
        "status": "ok",
        "version": config.APP_VERSION,
        "mock_mode": config.MOCK_MODE,
        "hardware": report,
        "providers": {
            key: {"label": value["label"], "model": value["model"]}
            for key, value in config.LLM_PROVIDERS.items()
        },
        "default_provider": config.DEFAULT_PROVIDER,
        "rpm_per_key": config.LLM_RPM,
        "llm_concurrency": config.LLM_CONCURRENCY,
        "whisper_models": ["large-v3", "large-v2", "medium", "small", "base"],
        "current_whisper_model": config.WHISPER_MODEL,
        "ready": config.MOCK_MODE or (report["whisperx"] and report["ffmpeg"]),
    }


@app.get("/api/v1/vod/{video_no}")
async def vod_meta(video_no: str):
    """패널 헤더에 VOD 제목/길이를 미리 보여주기 위한 조회."""
    return fetch_video_meta(video_no)


@app.post("/api/v1/verify")
async def verify(request: VerifyRequest):
    """설정창의 [연결 테스트] 버튼."""
    ok, message = llm_prompt.verify_api_key(
        request.api_key, request.llm_provider, request.model
    )
    key_count = len(llm_prompt._as_key_list(request.api_key))
    return {"ok": ok, "message": message, "key_count": key_count}


@app.post("/api/v1/extract")
async def start_extraction(request: ExtractRequest, background_tasks: BackgroundTasks):
    """분석 시작. 무거운 작업은 백그라운드로 넘기고 task_id만 즉시 반환합니다."""
    video_no = parse_video_no(request.vod_url)
    if not video_no:
        raise HTTPException(
            status_code=400,
            detail="치지직 VOD 주소가 아닙니다. (예: https://chzzk.naver.com/video/123456)",
        )
    if not request.api_key and not config.MOCK_MODE:
        raise HTTPException(status_code=400, detail="LLM API 키가 필요합니다. 확장 프로그램 설정에서 등록해 주세요.")

    # 같은 VOD가 이미 돌고 있으면 그 작업에 붙여줍니다. (중복 실행 방지)
    existing = store.find_active_by_video(video_no)
    if existing:
        return {"status": "started", "task_id": existing.task_id,
                "message": "이미 진행 중인 작업에 연결했습니다.", "reused": True}

    task = store.create(request.vod_url, video_no)
    print(f"🚀 추출 요청 수신: {request.vod_url} (task={task.task_id[:8]})")

    background_tasks.add_task(
        _run_in_thread,
        task.task_id, request.vod_url, request.api_key,
        request.llm_provider, request.model, request.max_peaks, request.sensitivity,
        request.chunk_lead, request.chunk_duration, request.whisper_model,
    )
    return {"status": "started", "task_id": task.task_id,
            "message": "백그라운드에서 분석이 시작되었습니다.", "reused": False}


def _run_in_thread(*args) -> None:
    """
    파이프라인은 동기 + CPU/GPU 블로킹 작업이므로 별도 스레드에서 돌립니다.
    (BackgroundTasks에서 직접 돌리면 이벤트 루프가 멈춥니다)
    """
    thread = threading.Thread(target=pipeline.run_pipeline, args=args, daemon=True)
    thread.start()


@app.get("/api/v1/status/{task_id}")
async def get_status(task_id: str):
    task = store.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return task.to_dict()


@app.post("/api/v1/cancel/{task_id}")
async def cancel_task(task_id: str):
    if not store.cancel(task_id):
        raise HTTPException(status_code=409, detail="취소할 수 없는 작업입니다.")
    return {"status": "cancelling", "task_id": task_id}


@app.get("/api/v1/tasks")
async def list_tasks():
    return {"tasks": store.list_all()}


# ==================================================================== 실행
if __name__ == "__main__":
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning")
