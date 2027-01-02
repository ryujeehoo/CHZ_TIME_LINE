# -*- coding: utf-8 -*-
"""
새 다시보기에 누가 왔는지 확인합니다.

주인장: "채팅창만 따와서 정말 가볍게 여러 동영상 쫙다 해서 디코 누구온거 있는
다시보기 영상 찾아내고 언젠지 알아내는거 하자"

음성도 AI 도 안 씁니다. 채팅만 받아서 역할이 붙은 사람(동료 스트리머·매니저)을
찾습니다. 받은 채팅은 캐시에 남으니 tools/who.py 가 바로 대시보드로 만듭니다.

  python tools/new_vods.py                     # 아는 채널의 새 VOD 확인
  python tools/new_vods.py --video 16936330    # 영상 하나만
  python tools/new_vods.py --size 10 --fetch   # 10개까지 보고 채팅까지 받기

⚠️ 채팅 수집이 대부분의 시간입니다 (영상 길이에 따라 1~5분). --fetch 없이
   돌리면 목록만 보여주고 받지는 않습니다.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 방송 제목에 이모지가 들어갑니다. -I(isolated) 로 돌리면 PYTHONIOENCODING 이
# 무시돼서 cp949 로 찍다가 UnicodeEncodeError 로 죽습니다.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import requests                                   # noqa: E402

import config                                     # noqa: E402
from modules.chat_crawler import fetch_chzzk_chat  # noqa: E402
from modules.utils import sec_to_hms               # noqa: E402

HEADERS = {"Referer": "https://chzzk.naver.com/",
           "User-Agent": "Mozilla/5.0"}

# 채널의 다시보기 목록. v3/videos 의 channel.channelId 로 찾습니다.
CHANNEL_VIDEOS = config.CHZZK_API_BASE + "/service/v1/channels/{cid}/videos"
VIDEO_META = config.CHZZK_API_BASE + "/service/v3/videos/{no}"

OWNER_ROLE = "streamer"
GUEST_ROLES = ("streaming_chat_manager", "streaming_channel_manager")


def _get(url: str, **params) -> dict:
    try:
        r = requests.get(url, params=params or None, headers=HEADERS, timeout=30)
        if r.status_code != 200:
            return {}
        return r.json().get("content") or {}
    except (requests.RequestException, ValueError):
        return {}


def video_meta(video_no: str) -> dict:
    return _get(VIDEO_META.format(no=video_no))


def known_channels(cache_dir: Path) -> dict[str, str]:
    """받아둔 채팅에 나온 채널들을 찾습니다. 한 번 본 채널은 계속 봅니다."""
    found: dict[str, str] = {}
    for path in sorted(cache_dir.glob("chat_*.json")):
        no = path.stem[5:]
        meta = video_meta(no)
        ch = meta.get("channel") or {}
        cid = ch.get("channelId")
        if cid and cid not in found:
            found[cid] = ch.get("channelName") or "?"
        time.sleep(0.2)
    return found


CHANNEL_VIDEOS_MAX = 40        # 넘기면 치지직이 빈 목록을 돌려줍니다


def channel_videos(channel_id: str, size: int = 20) -> list[dict]:
    # size=60 으로 불렀더니 오류 없이 0편이 와서, 17개 채널이 전부 비어 보였습니다.
    size = min(size, CHANNEL_VIDEOS_MAX)
    data = _get(CHANNEL_VIDEOS.format(cid=channel_id), size=size).get("data") or []
    return [{"video_no": str(v.get("videoNo")),
             "title": str(v.get("videoTitle") or ""),
             "date": str(v.get("publishDate") or "")[:10],
             "duration": int(v.get("duration") or 0)} for v in data]


def fetch_chat(video_no: str) -> dict | None:
    """채팅을 받아 캐시에 남깁니다. 이미 있으면 그대로 씁니다."""
    path = Path(config.CACHE_DIR) / f"chat_{video_no}.json"
    if path.exists():
        try:
            return json.load(io.open(path, encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    meta = video_meta(video_no)
    if not meta:
        return None
    dur = int(meta.get("duration") or 0)
    chat = fetch_chzzk_chat(video_no, dur)
    if not chat:
        return None
    out = {"meta": {"video_no": video_no,
                    "title": str(meta.get("videoTitle") or ""),
                    "channel": str((meta.get("channel") or {}).get("channelName") or ""),
                    "publish_date": str(meta.get("publishDate") or ""),
                    "duration_sec": dur},
           "chat": chat, "extra": {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, io.open(path, "w", encoding="utf-8"), ensure_ascii=False)
    return out


def guests_in(chat: list[dict]) -> list[dict]:
    """역할이 붙은 사람의 처음·끝. 방송 주인은 늘 있으니 뺍니다."""
    span: dict[str, dict] = {}
    for c in chat:
        role = str(c.get("role") or "")
        if role not in GUEST_ROLES:
            continue
        name = str(c.get("author") or "").strip()
        if not name:
            continue
        sec = int(c.get("offset_ms", 0)) // 1000
        s = span.setdefault(name, {"name": name, "role": role,
                                   "first": sec, "last": sec, "n": 0})
        s["first"] = min(s["first"], sec)
        s["last"] = max(s["last"], sec)
        s["n"] += 1
    return sorted(span.values(), key=lambda g: g["first"])


def main() -> int:
    ap = argparse.ArgumentParser(description="새 다시보기에 누가 왔는지")
    ap.add_argument("--video", action="append", default=[], help="영상 번호 (여러 번 가능)")
    ap.add_argument("--size", type=int, default=8, help="채널마다 몇 개까지 볼지")
    ap.add_argument("--fetch", action="store_true", help="채팅까지 받기 (시간이 걸립니다)")
    args = ap.parse_args()

    if args.video:
        targets = [{"video_no": v, "title": "", "date": "", "duration": 0}
                   for v in args.video]
    else:
        chans = known_channels(Path(config.CACHE_DIR))
        if not chans:
            print("아는 채널이 없습니다. --video 로 영상 번호를 주세요.")
            return 1
        print("아는 채널: " + ", ".join(chans.values()))
        targets = []
        for cid in chans:
            targets += channel_videos(cid, args.size)

    have = {p.stem[5:] for p in Path(config.CACHE_DIR).glob("chat_*.json")}
    fresh = [t for t in targets if t["video_no"] not in have]
    print(f"다시보기 {len(targets)}개 · 아직 안 본 것 {len(fresh)}개")
    if not args.fetch:
        for t in fresh[:20]:
            print(f"   {t['video_no']}  {t['date']}  {t['title'][:40]}")
        if fresh:
            print("\n--fetch 를 붙이면 채팅까지 받아서 누가 왔는지 알려줍니다.")
        return 0

    for t in fresh:
        print(f"\n{t['video_no']} {t['title'][:34]} — 채팅 받는 중...", flush=True)
        data = fetch_chat(t["video_no"])
        if not data:
            print("   받지 못했습니다 (비공개이거나 변환 중일 수 있습니다)")
            continue
        gs = guests_in(data["chat"])
        print(f"   채팅 {len(data['chat']):,}건 · 다녀간 사람 {len(gs)}명")
        for g in gs:
            kind = "매니저" if g["role"].endswith("channel_manager") else "스트리머"
            print(f"     {sec_to_hms(g['first'])}  {g['name']} ({kind}, {g['n']}건)")
    print("\n받은 채팅은 캐시에 남았습니다. tools/who.py 로 대시보드를 새로 만드세요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
