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
# 진짜 매니저(streaming_channel_manager)는 뺍니다.
# 주인장: "ㄹㅇ 매니저는 좀 필요없긴한대" / "이설화는 스트리머가 아닌데" (2027-01-02)
# 보고 싶은 건 동료 스트리머가 디코에 들어온 순간입니다.
GUEST_ROLES = ("streaming_chat_manager",)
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


FOLLOWER_FLOOR = 1000          # 이 아래면 스트리머로 안 봅니다
# 채팅 뱃지가 봇에도 달립니다. 픽셀봇이 32편에 나와서 짝 분석을 망치고 있었습니다.
# 주인장: "일단 bot은 걸르죠. bot은 필요 없고" (2027-01-02)
BOT_MARKS = ("봇", "bot")
CHANNEL_CACHE = "channel_followers.json"
SEARCH_URL = "https://api.chzzk.naver.com/service/v1/search/channels"


def followers(names: list[str], cache_dir: Path) -> dict[str, int]:
    """이름으로 치지직 채널을 찾아 팔로워 수를 돌려줍니다.

    치지직 역할값은 동료 스트리머와 매니저가 똑같이 streaming_chat_manager 라서
    역할만으로는 못 가릅니다. 주인장: "야튀 디그컷 먼지덩이는 그냥 매니저 아님?"
    (2027-01-02) — 실제로 digCutter 는 채널이 없고 먼지덩이는 팔로워 7명,
    야튀는 1만 명이었습니다. 그래서 채널이 있는지로 가릅니다.
    한 번 찾은 것은 파일에 적어두고 다시 묻지 않습니다.
    """
    import json as _json
    path = cache_dir / CHANNEL_CACHE
    known: dict[str, int] = {}
    if path.exists():
        try:
            known = _json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            known = {}

    missing = [n for n in names if n not in known]
    if missing:
        import time
        import requests
        head = {"User-Agent": "Mozilla/5.0", "Referer": "https://chzzk.naver.com/"}
        for name in missing:
            # "연 리" 는 검색이 안 되고 "연리" 는 3만 명입니다. 띄어쓰기를 뺍니다.
            key = name.replace(" ", "")
            best = 0
            try:
                r = requests.get(SEARCH_URL, params={"keyword": key, "size": 5},
                                 headers=head, timeout=10)
                for hit in (r.json().get("content") or {}).get("data") or []:
                    ch = hit.get("channel", hit)
                    if (ch.get("channelName") or "").replace(" ", "") == key:
                        best = max(best, int(ch.get("followerCount") or 0))
            except Exception:
                best = -1          # 조회 실패. 다음에 다시 물어봅니다
            known[name] = best
            time.sleep(0.25)
        keep = {k: v for k, v in known.items() if v >= 0}
        path.write_text(_json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf-8")
    return known


ROSTER_FILE = "roster.txt"


def read_roster(base: Path) -> tuple[set[str], set[str]]:
    """명단 파일을 읽습니다. (방송 주인, 손님) 두 벌을 돌려줍니다.

    주인장: "일단 나한테 허락받고 추가하자야" (2027-01-02)
    뱃지만 보고 자동으로 넣었더니 78명이 됐습니다. 그래서 명단을 둡니다.
    파일이 없으면 빈 것을 주고, 부르는 쪽에서 예전처럼 전부 셉니다.
    """
    path = base / ROSTER_FILE
    owners: set[str] = set()
    guests: set[str] = set()
    if not path.exists():
        return owners, guests
    bucket = guests
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            bucket = owners if "방송" in line else guests
            continue
        bucket.add(line.replace(" ", ""))
    # 방송 주인은 서로의 방송에 손님으로도 갑니다. 따로 안 적어도 손님으로 셉니다.
    return owners, guests | owners


def is_bot(name: str) -> bool:
    """이름에 봇이 들어가면 봇으로 봅니다. 픽셀봇, 악몽봇 같은 것들."""
    low = name.replace(" ", "").lower()
    return any(m.lower() in low for m in BOT_MARKS)


def collect(videos: list[dict], fans: dict[str, int] | None = None,
            roster: set[str] | None = None) -> dict:
    """영상마다 '누가 언제부터 언제까지 있었나' 를 뽑습니다.

    roster 를 주면 거기 없는 사람은 손님으로 안 치고 '후보' 로만 모읍니다.
    """
    people: dict[str, dict] = {}
    pairs: Counter = Counter()
    rows = []
    waiting: Counter = Counter()          # 명단에 없는 사람 - 방송 편수
    waiting_chats: Counter = Counter()

    # 띄어쓰기만 다른 표기를 모읍니다. 많이 쓰인 표기를 대표로 삼습니다.
    seen: Counter = Counter()
    for vid in videos:
        for chat in vid["chat"]:
            if str(chat.get("role") or "") in GUEST_ROLES or \
               str(chat.get("role") or "") == OWNER_ROLE:
                n = str(chat.get("author") or "").strip()
                if n:
                    seen[n] += 1
    alias: dict[str, str] = {}
    for n, _ in seen.most_common():
        alias.setdefault(n.replace(" ", ""), n)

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
            # "연리" 와 "연 리" 가 따로 잡혔습니다. 같은 채널(팔로워 3만)입니다.
            # 띄어쓰기만 다른 표기를 하나로 모읍니다.
            name = alias.get(name.replace(" ", ""), name)
            if is_bot(name) and role != OWNER_ROLE:
                continue                   # 방송 주인이 봇 이름이면 그건 사람입니다
            sec = int(chat.get("offset_ms", 0)) // 1000
            s = span[name]
            if s["first"] is None or sec < s["first"]:
                s["first"] = sec
            s["last"] = max(s["last"], sec)
            s["count"] += 1
            s["role"] = role

        guests = []
        for name, s in span.items():
            if s["role"] == OWNER_ROLE:
                kind = "owner"
            elif s["role"] == REAL_MANAGER_ROLE:
                kind = "manager"
            elif fans is not None and fans.get(name, 0) < FOLLOWER_FLOOR:
                kind = "manager"           # 채널이 없거나 팔로워가 거의 없음
            elif roster is not None and name.replace(" ", "") not in roster:
                # 명단 밖입니다. 대시보드에는 안 넣고 후보로만 셉니다.
                waiting[name] += 1
                waiting_chats[name] += s["count"]
                continue
            else:
                kind = "streamer"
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
        # 매니저도 뺍니다. 여구리구리(팔로워 16명)가 짝 3위로 올라와 있었습니다.
        names = sorted(g["name"] for g in guests if g["kind"] == "streamer")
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
        # 명단에 없어서 뺀 사람들. 주인장이 보고 고르라고 남겨둡니다.
        "waiting": [{"name": n, "videos": v, "chats": waiting_chats[n]}
                    for n, v in waiting.most_common()],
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

    # 동료 스트리머인지 그냥 매니저인지는 채널이 있는지로 가릅니다.
    names = sorted({
        str(c.get("author") or "").strip()
        for v in videos for c in v["chat"]
        if str(c.get("role") or "") in GUEST_ROLES and str(c.get("author") or "").strip()
    })
    fans = followers(names, Path(config.CACHE_DIR))

    base = Path(__file__).resolve().parent.parent
    owners, guests = read_roster(base)
    if owners:
        # 명단 밖 주인의 방송은 대시보드에서 통째로 뺍니다. 캐시는 그대로 둡니다.
        before = len(videos)
        videos = [v for v in videos if any(
            str(c.get("role") or "") == OWNER_ROLE
            and str(c.get("author") or "").strip().replace(" ", "") in owners
            for c in v["chat"])]
        print(f"명단: 방송 주인 {len(owners)}명 · 손님 {len(guests)}명"
              f" (방송 {before}편 중 {len(videos)}편 남음)")
    data = collect(videos, fans, guests or None)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2)[:4000])
        return 0

    from tools.who_render import render           # 화면 만들기는 따로 둡니다
    out = Path(args.out) if args.out else Path("C:/Users/ryuje/Downloads/CHZ_타임라인") / "누가_언제_왔나.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    io.open(out, "w", encoding="utf-8").write(render(data))

    g = sum(1 for p in data["people"] if p["kind"] == "streamer")
    print(f"방송 {len(data['videos'])}편 · 손님 {g}명 · 짝 {len(data['pairs'])}가지")
    print(f"저장: {out}")
    if args.open:
        import webbrowser
        webbrowser.open(out.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
