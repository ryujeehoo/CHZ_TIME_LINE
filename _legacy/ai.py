import os
import subprocess
import whisperx
import gc
import torch

def crop_audio(input_file: str, start_time_str: str, duration: int, output_file: str):
    """
    FFmpeg를 사용하여 전체 오디오에서 특정 시간대만 잘라냅니다.
    12시간 전체를 분석하지 않고, 채팅창이 터진 특정 분(minute)의 앞뒤 4분만 분석하기 위함입니다.
    """
    try:
        # ffmpeg 명령어 조합 (재인코딩 없이 고속 복사: -c copy)
        command = [
            'ffmpeg', '-y', 
            '-i', input_file, 
            '-ss', start_time_str, 
            '-t', str(duration), 
            '-c', 'copy', 
            output_file
        ]
        # 콘솔 출력을 숨기고 조용히 실행
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return output_file
    except subprocess.CalledProcessError as e:
        print(f"❌ 오디오 자르기 실패 ({start_time_str}): {e}")
        return None

class WhisperXEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # VRAM 터짐 방지: 8GB 이하 그래픽카드를 위해 int8 혹은 float16 사용
        self.compute_type = "float16" if self.device == "cuda" else "int8"
        self.model = None
        self.diarize_model = None

    def load_models(self):
        """AI 모델을 메모리에 올립니다. (무거운 작업)"""
        if self.model is None:
            print("⏳ WhisperX 모델 로딩 중... (최초 1회 시간이 걸립니다)")
            # large-v2 또는 v3가 한국어 인식이 그나마 낫습니다. 속도를 위해선 medium 타협 가능.
            self.model = whisperx.load_model("large-v2", self.device, compute_type=self.compute_type)
            
            # 화자 분리(누가 말했는가?) 모델 로딩 (HuggingFace 토큰 필요할 수 있음, 여기선 생략된 로직 가정)
            self.diarize_model = whisperx.DiarizationPipeline(use_auth_token=os.environ.get("HF_TOKEN", False), device=self.device)
            print("✅ AI 음성 인식 모델 로딩 완료!")

    def process_chunk(self, chunk_audio_path: str):
        """잘라진 4분짜리 오디오의 텍스트와 화자를 뽑아냅니다."""
        if self.model is None:
            self.load_models()

        # 1. 오디오 로드 및 기본 STT (텍스트만 뽑기)
        audio = whisperx.load_audio(chunk_audio_path)
        result = self.model.transcribe(audio, batch_size=4) # VRAM 절약을 위해 batch_size 낮게 설정

        # 2. 텍스트와 오디오 시간축 강제 정렬 (Align)
        model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=self.device)
        result = whisperx.align(result["segments"], model_a, metadata, audio, self.device, return_char_alignments=False)

        # 3. 화자 분리 (누가 말했는지 태그 달기)
        diarize_segments = self.diarize_model(audio)
        result = whisperx.assign_word_speakers(diarize_segments, result)

        # 결과물 정리
        dialogue_log = []
        for segment in result["segments"]:
            speaker = segment.get("speaker", "SPEAKER_UNKNOWN")
            text = segment.get("text", "").strip()
            start_time = segment.get("start", 0.0)
            
            if text:
                dialogue_log.append({
                    "time_sec": start_time,
                    "speaker": speaker,
                    "text": text
                })
        
        # 메모리 정리 (OOM 방지)
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return dialogue_log

def run_stt_on_peaks(full_audio_path: str, target_peaks: list) -> dict:
    """
    메인 파이프라인에서 호출되는 함수.
    target_peaks (예: 1시간 24분)를 순회하며 4분씩 잘라내어 분석합니다.
    """
    engine = WhisperXEngine()
    final_results = {}
    temp_dir = "./temp_audio/chunks"
    
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    for i, peak in enumerate(target_peaks):
        # 시간 계산 (피크 시점 기준 앞 1분 ~ 뒤 3분 = 총 4분)
        # HH:MM 형식을 초(second)로 변환하는 로직 필요 (여기선 단순 예시)
        time_str = peak['time'] 
        hours, minutes = map(int, time_str.split(":"))
        peak_sec = hours * 3600 + minutes * 60
        
        start_sec = max(0, peak_sec - 60) # 음수 방지
        duration = 240 # 4분
        
        # 초(sec)를 다시 FFmpeg용 HH:MM:SS 스트링으로 변환
        start_str = f"{start_sec//3600:02d}:{(start_sec%3600)//60:02d}:{start_sec%60:02d}"
        
        chunk_file = f"{temp_dir}/chunk_{i}.mp3"
        print(f"✂️ 타임라인 구간 분석 준비 중... ({start_str} 부터 4분간)")
        
        if crop_audio(full_audio_path, start_str, duration, chunk_file):
            print(f"🎙️ AI 화자 분리 분석 중... (구간 {i+1}/{len(target_peaks)})")
            dialogue = engine.process_chunk(chunk_file)
            
            final_results[time_str] = {
                "peak_type": peak['type'],
                "dialogue": dialogue
            }
            
            # 분석 끝난 조각 파일 삭제
            os.remove(chunk_file)
            
    return final_results