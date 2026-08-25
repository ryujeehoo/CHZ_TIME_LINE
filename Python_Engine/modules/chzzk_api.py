"""
chzzk_api.py - 치지직 비공식 API 클라이언트

VOD 메타데이터(길이/제목/채널)를 가져옵니다.
비공식 API라 스키마가 바뀔 수 있으므로 모든 접근을 .get() 기반 방어 코드로 작성했습니다.
"""
from __future__ import annotations

import requests

import config


def build_headers() -> dict:
    headers = {
        "User-Agent": config.USER_AGENT,
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "ko-KR,ko;q=0.9",
        "Origin": config.CHZZK_WEB_BASE,
        "Referer": f"{config.CHZZK_WEB_BASE}/",
        "Front-Client-Platform-Type": "PC",
        "Front-Client-Product-Type": "web",
    }
    cookies = []
    if config.CHZZK_NID_AUT:
        cookies.append(f"NID_AUT={config.CHZZK_NID_AUT}")
    if config.CHZZK_NID_SES:
        cookies.append(f"NID_SES={config.CHZZK_NID_SES}")
    if cookies:
        headers["Cookie"] = "; ".join(cookies)
    return headers


def create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(build_headers())
    return session


def fetch_video_meta(video_no: str, session: requests.Session | None = None) -> dict:
    """
    VOD 메타데이터 조회.
    실패해도 파이프라인이 멈추지 않도록 항상 dict를 반환합니다.
    """
    session = session or create_session()
    fallback = {
        "video_no": str(video_no),
        "title": f"VOD {video_no}",
        "channel": "",
        "duration_sec": 0,
        "publish_date": "",
        "thumbnail": "",
        "adult": False,
        "available": False,
    }

    for version in ("v3", "v2"):
        url = f"{config.CHZZK_API_BASE}/service/{version}/videos/{video_no}"
        try:
            response = session.get(url, timeout=10)
            if response.status_code != 200:
                continue
            content = (response.json() or {}).get("content") or {}
            if not content:
                continue
            channel = content.get("channel") or {}
            return {
                "video_no": str(content.get("videoNo", video_no)),
                "title": content.get("videoTitle") or fallback["title"],
                "channel": channel.get("channelName", ""),
                "duration_sec": int(content.get("duration") or 0),
                "publish_date": content.get("publishDate") or "",
                "thumbnail": content.get("thumbnailImageUrl") or "",
                "adult": bool(content.get("adult")),
                "available": True,
            }
        except (requests.RequestException, ValueError, TypeError):
            continue

    return fallback
