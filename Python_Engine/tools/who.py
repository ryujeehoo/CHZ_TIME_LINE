# -*- coding: utf-8 -*-
"""
누가 언제 디코에 왔나 - 받아둔 채팅만으로 여러 방송을 한눈에 봅니다.

이 프로젝트의 원래 출발점이 이것이었습니다. 주인장:
  "스트리머들끼리 대화 하는거 보고 싶어서 디코 들어오면 누구왓다 아니면
   춘하 독하 처럼 인사하는거 따서 알아내기"

치지직이 채팅마다 역할을 붙여주기 때문에 추측이 필요 없습니다 (실측 11편):

  streamer                    2명  계춘회, 엘리                  <- 방송 주인
  streaming_chat_manager     11명  독케익, 해블린, 모라라, 이글콥...  <- 동료 스트리머
  streaming_channel_manager   1명  이 설화 (5건뿐)               <- 진짜 매니저로 보임

주인장: "동료스트리머가 매니저로 곧잘 온다매 ㄹㅇ 매니저는 좀 필요없긴한대
구별이 가려나" -> 역할이 다르게 찍혀서 갈립니다.

음성도 AI 도 안 씁니다. 받아둔 채팅만 읽습니다.

  python tools/who.py                 # 캐시에 있는 것 전부
  python tools/who.py --open          # 만들고 바로 열기
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config                                    # noqa: E402
from modules.utils import sec_to_hms              # noqa: E402

# 방송 주인은 처음부터 있으니 '왔다' 가 아닙니다. 00:00:03 에 잡히던 게 이것입니다.
OWNER_ROLE = "streamer"
GUEST_ROLES = ("streaming_chat_manager", "streaming_channel_manager")
# 진짜 매니저와 동료 스트리머를 가르는 역할 이름
REAL_MANAGER_ROLE = "streaming_channel_manager"


def _load_caches(cache_dir: Path) -> list[dict]:
    """받아둔 채팅 캐시를 전부 읽습니다."""
    out = []
    for path in sorted(cache_dir.glob("chat_*.json")):
        try:
            data = json.load(io.open(path, encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        chat = data.get("chat") or []
        if not chat:
            continue
        meta = data.get("meta") or {}
        out.append({
            "video_no": str(meta.get("video_no") or path.stem[5:]),
            "title": str(meta.get("title") or "?"),
            "channel": str(meta.get("channel") or ""),
            "date": str(meta.get("publish_date") or "")[:10],
            "duration": int(meta.get("duration_sec") or 0),
            "chat": chat,
        })
    return out


def collect(videos: list[dict]) -> dict:
    """영상마다 '누가 언제부터 언제까지 있었나' 를 뽑습니다."""
    people: dict[str, dict] = {}
    pairs: Counter = Counter()
    rows = []

    for vid in videos:
        # 한 사람이 그 방송에서 친 채팅의 처음·끝·횟수
        span: dict[str, dict] = defaultdict(
            lambda: {"first": None, "last": 0, "count": 0, "role": ""})
        for chat in vid["chat"]:
            role = str(chat.get("role") or "")
            if role not in GUEST_ROLES and role != OWNER_ROLE:
                continue
            name = str(chat.get("author") or "").strip()
            if not name:
                continue
            sec = int(chat.get("offset_ms", 0)) // 1000
            s = span[name]
            if s["first"] is None or sec < s["first"]:
                s["first"] = sec
            s["last"] = max(s["last"], sec)
            s["count"] += 1
            s["role"] = role

        guests = []
        for name, s in span.items():
            kind = ("owner" if s["role"] == OWNER_ROLE else
                    "manager" if s["role"] == REAL_MANAGER_ROLE else "streamer")
            entry = {
                "name": name,
                "kind": kind,
                "first_sec": int(s["first"] or 0),
                "last_sec": int(s["last"]),
                "chats": int(s["count"]),
            }
            guests.append(entry)
            p = people.setdefault(name, {"name": name, "kind": kind, "videos": 0, "chats": 0})
            p["videos"] += 1
            p["chats"] += s["count"]
            # 한 사람이 방송마다 역할이 다를 수 있습니다. 손님 쪽을 우선합니다.
            if p["kind"] == "owner" and kind != "owner":
                p["kind"] = kind

        guests.sort(key=lambda g: g["first_sec"])
        # 같이 나온 짝 (방송 주인은 빼고 - 늘 있으니 짝이 아닙니다)
        names = sorted(g["name"] for g in guests if g["kind"] != "owner")
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pairs[(a, b)] += 1

        rows.append({**{k: v for k, v in vid.items() if k != "chat"},
                     "guests": guests,
                     "chat_total": len(vid["chat"])})

    rows.sort(key=lambda r: (r["date"], r["video_no"]))
    return {
        "videos": rows,
        "people": sorted(people.values(), key=lambda p: (-p["videos"], -p["chats"])),
        "pairs": [{"a": a, "b": b, "n": n} for (a, b), n in pairs.most_common(40)],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="누가 언제 디코에 왔나")
    ap.add_argument("--out", default="", help="HTML 저장 위치")
    ap.add_argument("--json", action="store_true", help="HTML 대신 JSON 만 출력")
    ap.add_argument("--open", action="store_true", help="만들고 바로 열기")
    args = ap.parse_args()

    videos = _load_caches(Path(config.CACHE_DIR))
    if not videos:
        print("받아둔 채팅이 없습니다. 먼저 영상을 한 번 돌려주세요.")
        return 1

    data = collect(videos)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2)[:4000])
        return 0

    from tools.who_render import render           # 화면 만들기는 따로 둡니다
    out = Path(args.out) if args.out else Path("C:/Users/ryuje/Downloads/CHZ_타임라인") / "누가_언제_왔나.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    io.open(out, "w", encoding="utf-8").write(render(data))

    g = sum(1 for p in data["people"] if p["kind"] != "owner")
    print(f"방송 {len(data['videos'])}편 · 손님 {g}명 · 짝 {len(data['pairs'])}가지")
    print(f"저장: {out}")
    if args.open:
        import webbrowser
        webbrowser.open(out.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
