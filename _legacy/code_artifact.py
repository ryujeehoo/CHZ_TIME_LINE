import os
import torch
import yt_dlp
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import uuid
import json
import asyncio
from typing import Dict, Optional

# 우리가 만든 커스텀 모듈 임포트 (새로 추가된 모듈들 반영)
from modules.chat_crawler import fetch_chzzk_chat, analyze_chat_peaks
from modules.stt_engine import run_stt_on_peaks
from modules.llm_prompt import generate_timeline_chapter

# 확프(Extension)에서 넘어올 데이터 규격 (Blueprint 2.1)
class ExtractRequest(BaseModel):
    vod_url: str
    api_key: str
    llm_provider: str = "nvidia"

class TaskStatus(BaseModel):
    status: str # "pending", "processing", "success", "failed"
    current_step: int
    total_steps: int = 4
    message: str
    result: Optional[dict] = None

# 임시 메모리 DB (작업 상태 저장용)
tasks_db: Dict[str, TaskStatus] = {}

app = FastAPI(title="Chzzk Timeline Engine", version="1.0")

# 크롬 확장 프로그램에서 로컬 서버로 API 요청을 보낼 수 있도록 CORS 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # 실제 배포시 크롬 확장 프로그램 ID나 치지직 도메인으로 제한 가능
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def check_hardware():
    """
    프로그램 시작 시 NVIDIA GPU 사용 가능 여부를 체크합니다.
    """
    print("="*50)
    print("🖥️  시스템 하드웨어 점검 중...")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"✅ GPU 감지됨: {gpu_name}")
        print("⚡ WhisperX 가속 준비 완료!")
    else:
        print("❌ 경고: NVIDIA GPU(CUDA)가 감지되지 않았습니다!")
        print("⚠️  CPU 모드로 작동하면 12시간 영상 분석에 수 일이 걸릴 수 있습니다.")
        # 배포 시에는 여기서 sys.exit()으로 프로그램을 강제 종료시킬 수도 있습니다.
    print("="*50)

def download_audio(vod_url: str, output_dir: str = "./temp_audio"):
    """
    치지직 VOD URL에서 영상은 제외하고 오디오만 초고속으로 다운로드합니다.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"📥 다운로드 시작: {vod_url}")
    
    # yt-dlp 설정: 비디오 무시, 최고 음질 오디오만 추출
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': f'{output_dir}/%(id)s.%(ext)s',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'quiet': False, # 진행 상황을 콘솔에서 보기 위해 False
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(vod_url, download=True)
            filename = ydl.prepare_filename(info)
            # mp3로 변환되므로 확장자 변경
            mp3_filename = filename.rsplit('.', 1)[0] + '.mp3'
            print(f"✅ 오디오 다운로드 완료: {mp3_filename}")
            return mp3_filename
    except Exception as e:
        print(f"❌ 다운로드 실패: {e}")
        raise e

async def process_vod_pipeline(task_id: str, request: ExtractRequest):
    """
    백그라운드에서 실행되는 실제 4단계 분석 파이프라인.
    설계서 1.1에 명시된 '체크포인트' 로직이 포함됩니다.
    """
    checkpoint_file = f"./temp_audio/{task_id}_checkpoint.json"
    
    try:
        # [1단계] 오디오 다운로드
        tasks_db[task_id].message = "오디오 다운로드 중... (1/4)"
        tasks_db[task_id].current_step = 1
        # 비동기 환경에서 동기 함수를 안전하게 실행
        audio_file_path = await asyncio.to_thread(download_audio, request.vod_url)
        
        # [2단계] 채팅 크롤링 및 Peak(하이라이트) 분석
        tasks_db[task_id].message = "채팅 하이라이트 구간 분석 중... (2/4)"
        tasks_db[task_id].current_step = 2
        
        vod_id = request.vod_url.split("/")[-1]
        
        chat_logs = await asyncio.to_thread(fetch_chzzk_chat, vod_id)
        target_peaks = await asyncio.to_thread(analyze_chat_peaks, chat_logs)
        
        print(f"[{task_id}] 2단계 완료: LLM에 넘길 타겟 구간 {len(target_peaks)}개 압축 완료!")
        
        # [3단계] WhisperX 화자 분리 및 STT 변환
        tasks_db[task_id].message = f"AI 화자 분리 중... (총 {len(target_peaks)}개 구간) (3/4)"
        tasks_db[task_id].current_step = 3
        
        # 앞서 찾은 꿀잼 구간들(target_peaks)만 오디오를 잘라 STT로 변환합니다.
        stt_results = await asyncio.to_thread(run_stt_on_peaks, audio_file_path, target_peaks)
        print(f"[{task_id}] 3단계 완료: 총 {len(stt_results)}개 구간 STT 텍스트 변환 완료")
        
        # [4단계] NVIDIA LLM 타임라인 생성 (프롬프트 전송)
        tasks_db[task_id].message = "NVIDIA AI 타임라인 소제목 생성 중... (4/4)"
        tasks_db[task_id].current_step = 4
        
        final_timeline = []
        
        for peak_time, data in stt_results.items():
            dialogue_log = data['dialogue']
            
            # 해당 피크 시간대(분)의 앞뒤 2분 채팅만 추려냅니다 (LLM 컨텍스트 절약)
            peak_minute = int(peak_time)
            sliced_chat = [c for c in chat_logs if peak_minute - 2 <= c['minute'] <= peak_minute + 2]
            
            # LLM 호출!
            chapter_info = await asyncio.to_thread(
                generate_timeline_chapter, 
                request.api_key, 
                dialogue_log, 
                sliced_chat
            )
            
            if chapter_info:
                # LLM이 성공적으로 JSON을 뱉었을 경우 최종 리스트에 추가
                final_timeline.append(chapter_info)
        
        # [최종 성공 반환] Blueprint 2.3 규격
        tasks_db[task_id].status = "success"
        tasks_db[task_id].message = "타임라인 추출이 완료되었습니다!"
        
        # 시간 순으로 정렬하여 반환
        final_timeline = sorted(final_timeline, key=lambda x: x.get('time', '00:00:00'))
        
        tasks_db[task_id].result = {
            "vod_id": vod_id,
            "total_duration": "12:00:00", # 실제로는 yt-dlp 메타데이터에서 가져와야 함
            "timeline": final_timeline
        }
        
        # 클린업 (Clean-up) 로직: 1GB짜리 오디오 파일 삭제
        if os.path.exists(audio_file_path):
            os.remove(audio_file_path)
            print(f"[{task_id}] 🧹 임시 오디오 파일 삭제 완료 (용량 확보)")

    except Exception as e:
        tasks_db[task_id].status = "failed"
        tasks_db[task_id].message = f"에러 발생: {str(e)}"
        print(f"❌ [{task_id}] 파이프라인 중단: {str(e)}")

@app.post("/api/v1/extract")
async def start_extraction(request: ExtractRequest, background_tasks: BackgroundTasks):
    """
    확장 프로그램에서 '타임라인 추출' 버튼을 눌렀을 때 호출되는 API.
    실제 작업은 백그라운드로 넘기고, Task ID만 즉시 반환합니다.
    """
    print(f"🚀 타임라인 추출 요청 수신! (대상 URL: {request.vod_url})")
    
    # 작업 고유 ID 생성 (UUID)
    task_id = str(uuid.uuid4())
    
    # 상태 초기화
    tasks_db[task_id] = TaskStatus(
        status="processing",
        current_step=0,
        message="작업 대기 중..."
    )
    
    # 무거운 작업(1시간짜리)을 백그라운드로 던짐! 
    # (이렇게 해야 브라우저가 타임아웃 뻗지 않음)
    background_tasks.add_task(process_vod_pipeline, task_id, request)
    
    return {
        "status": "started", 
        "task_id": task_id,
        "message": "백그라운드에서 분석이 시작되었습니다."
    }

@app.get("/api/v1/status/{task_id}")
async def get_status(task_id: str):
    """
    확장 프로그램이 3초마다 '지금 몇 퍼센트야?' 하고 물어볼 엔드포인트 (Polling)
    """
    if task_id not in tasks_db:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return tasks_db[task_id]

async def start_extraction(request: ExtractRequest, background_tasks: BackgroundTasks):
    """
    확장 프로그램에서 '타임라인 추출' 버튼을 눌렀을 때 호출되는 API
    """
    print(f"🚀 타임라인 추출 요청 수신! (대상 URL: {request.vod_url})")
    print(f"🔑 API Key 등록 확인 (제공자: {request.llm_provider})")

    # TODO: 원래는 백그라운드 태스크로 넘겨야 하지만, 
    # 현재 테스트를 위해 직접 다운로드 함수를 호출해봅니다.
    try:
        # 1단계: 오디오 다운로드 테스트
        audio_file_path = download_audio(request.vod_url)
        
        return {
            "status": "success", 
            "message": "오디오 다운로드 성공", 
            "file_path": audio_file_path
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.on_event("startup")
async def startup_event():
    # 서버 켜질 때 GPU 체크
    check_hardware()

if __name__ == "__main__":
    # 로컬 서버 구동 (127.0.0.1:8000)
    print("🌐 치지직 타임라인 백그라운드 엔진을 시작합니다...")
    uvicorn.run(app, host="127.0.0.1", port=8000)