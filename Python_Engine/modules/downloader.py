"""
downloader.py - yt-dlp로 치지직 VOD의 '오디오만' 내려받습니다.

영상(수십 GB)을 받으면 디스크와 시간이 낭비되므로 bestaudio만 받고,
WhisperX가 가장 좋아하는 16kHz mono wav 로 바로 변환합니다.
(mp3 재인코딩 대비 품질 손실 없음 + 후속 ffmpeg 컷이 빨라짐)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import config
from modules.utils import find_ffmpeg

ProgressFn = Callable[[str, float], None]


def _noop(_message: str, _ratio: float) -> None:
    pass


class DownloadError(RuntimeError):
    pass


def download_audio(vod_url: str,
                   video_no: str,
                   progress: ProgressFn | None = None,
                   should_cancel: Callable[[], bool] | None = None) -> str:
    """
    오디오를 내려받아 wav 경로를 반환합니다.
    이미 받아둔 파일이 있으면 재사용합니다. (재시도 시 시간 절약)
    """
    progress = progress or _noop
    should_cancel = should_cancel or (lambda: False)

    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - 설치 안내용
        raise DownloadError(
            "yt-dlp가 설치되어 있지 않습니다.  pip install -r requirements.txt"
        ) from exc

    if not find_ffmpeg():
        raise DownloadError(
            "FFmpeg를 찾을 수 없습니다. ffmpeg.exe를 설치하고 시스템 환경변수 PATH에 등록해 주세요."
        )

    out_dir = Path(config.TEMP_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{video_no}.wav"

    if target.exists() and target.stat().st_size > 1024:
        progress(f"기존 오디오 파일 재사용 ({target.name})", 1.0)
        return str(target)

    class _Hook:
        """yt-dlp 진행률을 UI 진행률로 변환."""

        def __call__(self, status: dict) -> None:
            if should_cancel():
                raise DownloadError("사용자가 작업을 취소했습니다.")
            if status.get("status") != "downloading":
                return
            total = status.get("total_bytes") or status.get("total_bytes_estimate") or 0
            done = status.get("downloaded_bytes") or 0
            ratio = (done / total) if total else 0.0
            speed = status.get("speed") or 0
            mb = done / 1024 / 1024
            speed_txt = f" · {speed / 1024 / 1024:.1f}MB/s" if speed else ""
            self_msg = f"오디오 다운로드 중... {mb:,.0f}MB{speed_txt}"
            if total:
                self_msg = f"오디오 다운로드 중... {ratio * 100:.0f}% ({mb:,.0f}MB){speed_txt}"
            progress(self_msg, min(ratio, 0.99))

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / f"{video_no}.%(ext)s"),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
        }],
        # WhisperX 표준 입력 규격: 16kHz mono
        "postprocessor_args": {"extractaudio": ["-ar", "16000", "-ac", "1"]},
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [_Hook()],
        "retries": 5,
        "fragment_retries": 5,
        "concurrent_fragment_downloads": 4,
        "http_headers": {"User-Agent": config.USER_AGENT},
    }

    progress("오디오 다운로드 준비 중...", 0.0)
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.extract_info(vod_url, download=True)
    except DownloadError:
        raise
    except Exception as exc:
        raise DownloadError(f"오디오 다운로드 실패: {exc}") from exc

    if not target.exists():
        # 후처리 확장자가 다르게 떨어진 경우를 위한 보정
        for candidate in sorted(out_dir.glob(f"{video_no}.*")):
            if candidate.suffix.lower() in (".wav", ".mp3", ".m4a", ".opus", ".webm"):
                target = candidate
                break

    if not target.exists():
        raise DownloadError("다운로드는 끝났지만 오디오 파일을 찾지 못했습니다.")

    size_mb = target.stat().st_size / 1024 / 1024
    progress(f"오디오 준비 완료 ({size_mb:,.0f}MB)", 1.0)
    return str(target)


def cleanup_audio(path: str | None) -> None:
    """분석이 끝난 대용량 오디오 파일을 삭제합니다."""
    if not path or not config.DELETE_AUDIO_AFTER:
        return
    try:
        if os.path.exists(path):
            os.remove(path)
            print(f"[cleanup] 임시 오디오 삭제: {path}")
    except OSError as exc:
        print(f"[cleanup] 삭제 실패(무시): {exc}")
