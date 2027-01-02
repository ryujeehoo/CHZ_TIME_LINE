# -*- coding: utf-8 -*-
"""조정에 안 쓴 VOD 로 초 보정을 검증합니다. 정답은 VOD 댓글에서 받습니다."""
import sys, re, json, io, time
sys.path.insert(0, "Z:/Projects/CHZ_TIME_LINE/Python_Engine")
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
import requests, config
from modules.chat_crawler import fetch_chzzk_chat

H = {"Referer": "https://chzzk.naver.com/", "User-Agent": "Mozilla/5.0"}
PAT = re.compile(r"^\s*(?:\d+\.\s*)?(\d{1,2}):(\d{2})(?::(\d{2}))?\s+(.+)$")
VIDS = ["16936330", "16464296", "16448828", "16515063", "16399656", "16822564"]
OUT = "C:/Users/ryuje/AppData/Local/Temp/claude/s/812734983539/scratchpad/holdout"

import os
os.makedirs(OUT, exist_ok=True)

def truth_of(no):
    """댓글 중 시각이 가장 많은 것을 정답으로 봅니다."""
    r = requests.get(f"https://apis.naver.com/nng_main/nng_comment_api/v1/type/"
                     f"STREAMING_VIDEO/id/{no}/comments", headers=H, timeout=30)
    items = ((r.json().get("content") or {}).get("comments") or {}).get("data") or []
    best, best_n = "", 0
    for x in items:
        t = str((x.get("comment") or {}).get("content") or "")
        n = sum(1 for ln in t.splitlines() if PAT.match(ln.strip()))
        if n > best_n:
            best_n, best = n, t
    out = []
    for ln in best.splitlines():
        m = PAT.match(ln.strip())
        if not m:
            continue
        h, mi, s2, title = m.groups()
        # "1:23:45" 는 시:분:초, "12:34" 는 분:초가 아니라 시:분으로 씁니다
        sec = (int(h) * 3600 + int(mi) * 60 + int(s2 or 0)) if s2 else (int(h) * 3600 + int(mi) * 60)
        out.append({"time_sec": sec, "title": title.strip()})
    return out

for no in VIDS:
    tp = f"{OUT}/truth_{no}.json"
    cp = f"{config.CACHE_DIR}/chat_{no}.json"
    if not os.path.exists(tp):
        t = truth_of(no)
        json.dump(t, io.open(tp, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{no}: 정답 {len(t)}개", flush=True)
    if not os.path.exists(cp):
        print(f"{no}: 채팅 받는 중...", flush=True)
        meta = requests.get(f"{config.CHZZK_API_BASE}/service/v3/videos/{no}",
                            headers=H, timeout=30).json().get("content") or {}
        dur = int(meta.get("duration") or 0)
        chat = fetch_chzzk_chat(no, dur)
        json.dump({"meta": {"video_no": no, "title": meta.get("videoTitle") or "",
                            "channel": (meta.get("channel") or {}).get("channelName") or "",
                            "publish_date": meta.get("publishDate") or "",
                            "duration_sec": dur},
                   "chat": chat, "extra": {}},
                  io.open(cp, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{no}: 채팅 {len(chat):,}건", flush=True)
    else:
        print(f"{no}: 이미 있음", flush=True)
print("준비 끝")
