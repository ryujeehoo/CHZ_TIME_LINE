"""
downloader.py - 치지직 VOD의 '오디오만' 내려받습니다.

영상(수십 GB)을 받으면 디스크와 시간이 낭비되므로 bestaudio만 받고,
WhisperX가 가장 좋아하는 16kHz mono wav 로 바로 변환합니다.
(mp3 재인코딩 대비 품질 손실 없음 + 후속 ffmpeg 컷이 빨라짐)

------------------------------------------------------------------
왜 yt-dlp를 그대로 안 쓰나
------------------------------------------------------------------
치지직 VOD(ABR_HLS 상태)의 DASH 매니페스트는 오디오 트랙을
파일 하나를 byte-range로 쪼개 스트리밍합니다:

    <Initialization range="0-134446"/>
    <SegmentURL mediaRange="134447-200781"/>   <!-- media(sourceURL) 없음 -->

yt-dlp의 범용 MPD 파서(extractor/common.py의 extract_Initialization)는
sourceURL이 없는 Initialization을 처리하지 못해 KeyError('sourceURL')로
죽습니다. (2026.08.19 최신 버전에서도 재현됨 - 상류 미수정 버그)

세그먼트가 전부 '같은 파일'의 byte range라는 뜻은, 굳이 11,000여 개
세그먼트를 이어붙일 필요 없이 그 Representation의 BaseURL 파일 하나를
통째로 받으면 된다는 뜻입니다. 그래서 yt-dlp를 거치지 않고 직접
매니페스트를 받아 오디오 Representation의 BaseURL을 찾아 내려받습니다.
(실패하면 yt-dlp로 폴백 - 라이브 중계 등 다른 vodStatus 대비)
"""
from __future__ import annotations

import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable

import requests

import config
from modules.chzzk_api import build_headers
from modules.utils import _no_window_flag, find_ffmpeg

ProgressFn = Callable[[str, float], None]

_MPD_NS = {"m": "urn:mpeg:dash:schema:mpd:2011"}


def _noop(_message: str, _ratio: float) -> None:
    pass


class DownloadError(RuntimeError):
    pass


def _find_chzzk_audio_base_url(video_no: str) -> str | None:
    """
    치지직 API에서 DASH 매니페스트를 받아 오디오 트랙의 BaseURL을 찾습니다.
    라이브 중계 등 ABR_HLS가 아니거나 구조가 다르면 None (yt-dlp 폴백 신호).
    """
    headers = build_headers()
    meta_url = f"{config.CHZZK_API_BASE}/service/v3/videos/{video_no}"
    resp = requests.get(meta_url, headers=headers, timeout=15)
    resp.raise_for_status()
    content = (resp.json() or {}).get("content") or {}
    if content.get("vodStatus") != "ABR_HLS":
        return None

    manifest_url = f"https://apis.naver.com/neonplayer/vodplay/v1/playback/{content['videoId']}"
    manifest_headers = {**headers, "Accept": "application/dash+xml, text/xml, */*"}
    params = {"key": content["inKey"], "env": "real", "lc": "en_US", "cpl": "en_US"}
    resp = requests.get(manifest_url, headers=manifest_headers, params=params, timeout=20)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    best_bandwidth = -1
    best_base_url = None
    for adaptation_set in root.findall(".//m:AdaptationSet", _MPD_NS):
        mime_type = adaptation_set.get("mimeType", "")
        if not mime_type.startswith("audio"):
            continue
        for representation in adaptation_set.findall("m:Representation", _MPD_NS):
            segment_list = representation.find("m:SegmentList", _MPD_NS)
            if segment_list is None:
                continue
            # SegmentURL이 media(별도 파일 URL) 없이 mediaRange만 갖고 있어야
            # "BaseURL 하나 = 전체 파일" 가정이 성립합니다.
            segment_urls = segment_list.findall("m:SegmentURL", _MPD_NS)
            if any(s.get("media") for s in segment_urls):
                continue
            base_url_el = representation.find("m:BaseURL", _MPD_NS)
            if base_url_el is None or not base_url_el.text:
                continue
            bandwidth = int(representation.get("bandwidth") or 0)
            if bandwidth > best_bandwidth:
                best_bandwidth = bandwidth
                best_base_url = base_url_el.text
    return best_base_url


def _find_chzzk_rewind_hls(video_no: str) -> str | None:
    """
    아직 VOD 변환이 안 끝난 방송(vodStatus=UPLOAD)의 HLS 주소를 찾습니다.

    방송이 끝난 직후에는 inKey 가 null 이라 일반 재생 경로가 막힙니다.
    (v3 videos API 의 vodStatus 가 ABR_HLS 로 바뀌어야 열립니다)
    그동안 웹 플레이어는 liveRewindPlaybackJson 안의 '라이브 되감기' HLS 로
    재생합니다. 여기에 vod_playlist.m3u8 주소가 서명 토큰과 함께 들어 있습니다.

    ⚠️ 이 주소는 서명 만료(hdnts 의 exp)가 있어서 하루 정도 지나면 죽습니다.
       캐시하지 말고 쓸 때마다 새로 받아야 합니다.
    """
    resp = requests.get(f"{config.CHZZK_API_BASE}/service/v3/videos/{video_no}",
                        headers=build_headers(), timeout=15)
    resp.raise_for_status()
    content = (resp.json() or {}).get("content") or {}
    raw = content.get("liveRewindPlaybackJson")
    if not raw:
        return None
    try:
        playback = json.loads(raw)
    except (TypeError, ValueError):
        return None
    for media in playback.get("media") or []:
        path = media.get("path") or ""
        if ".m3u8" in path:
            return path
    return None


def _download_chzzk_rewind(video_no: str, out_path: Path,
                           progress: ProgressFn, should_cancel: Callable[[], bool]) -> bool:
    """
    라이브 되감기 HLS 를 ffmpeg 로 바로 wav 로 만듭니다.

    DASH 경로와 달리 '파일 하나'가 아니라 세그먼트 재생목록이라, 받아서 변환하는
    두 단계로 나눌 게 없습니다. ffmpeg 가 m3u8 을 그대로 읽습니다.
    (영상 스트림에서 NAL 경고가 쏟아지는데 -vn 이라 무관합니다)
    """
    try:
        url = _find_chzzk_rewind_hls(video_no)
    except Exception:
        return False
    if not url:
        return False

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False

    progress("오디오 받는 중... (변환 전 방송이라 되감기 경로로 받습니다)", 0.05)
    try:
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", url, "-vn", "-ar", "16000", "-ac", "1", str(out_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=7200, creationflags=_no_window_flag(),
        )
    except Exception:
        out_path.unlink(missing_ok=True)
        return False
    if proc.returncode != 0:
        out_path.unlink(missing_ok=True)
        return False
    return out_path.exists() and out_path.stat().st_size > 1024


def _download_chzzk_direct(video_no: str, out_path: Path,
                            progress: ProgressFn, should_cancel: Callable[[], bool]) -> bool:
    """직접 매니페스트를 읽어 오디오 원본 파일을 받습니다. 실패하면 False (yt-dlp 폴백)."""
    try:
        base_url = _find_chzzk_audio_base_url(video_no)
    except Exception:
        return False
    if not base_url:
        return False

    raw_path = out_path.with_suffix(".m4a")
    headers = {**build_headers(), "Accept": "*/*"}
    try:
        with requests.get(base_url, headers=headers, timeout=30, stream=True) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            done = 0
            with open(raw_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if should_cancel():
                        raise DownloadError("사용자가 작업을 취소했습니다.")
                    if not chunk:
                        continue
                    fh.write(chunk)
                    done += len(chunk)
                    mb = done / 1024 / 1024
                    ratio = (done / total) if total else 0.0
                    if total:
                        progress(f"오디오 다운로드 중... {ratio * 100:.0f}% ({mb:,.0f}MB)", min(ratio * 0.9, 0.89))
                    else:
                        progress(f"오디오 다운로드 중... {mb:,.0f}MB", 0.0)
    except DownloadError:
        raw_path.unlink(missing_ok=True)
        raise
    except Exception:
        raw_path.unlink(missing_ok=True)
        return False

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raw_path.unlink(missing_ok=True)
        return False

    progress("오디오 변환 중...", 0.92)
    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", str(raw_path), "-vn", "-ar", "16000", "-ac", "1", str(out_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=1800, check=True, creationflags=_no_window_flag(),
        )
    except Exception:
        return False
    finally:
        raw_path.unlink(missing_ok=True)

    return out_path.exists() and out_path.stat().st_size > 1024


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

    progress("오디오 다운로드 준비 중...", 0.0)
    # 방송이 갓 끝나 아직 VOD 변환 중이면 일반 경로가 막힙니다. 되감기 HLS 로 받습니다.
    if _download_chzzk_rewind(video_no, target, progress, should_cancel):
        size_mb = target.stat().st_size / 1024 / 1024
        progress(f"오디오 준비 완료 ({size_mb:,.0f}MB)", 1.0)
        return str(target)

    if _download_chzzk_direct(video_no, target, progress, should_cancel):
        size_mb = target.stat().st_size / 1024 / 1024
        progress(f"오디오 준비 완료 ({size_mb:,.0f}MB)", 1.0)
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
