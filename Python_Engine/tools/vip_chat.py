"""
vip_chat.py - 매니저·스트리머가 언제 무슨 채팅을 쳤는지만 뽑습니다.

사이드 도구입니다. STT 도 LLM 도 쓰지 않으므로 GPU 0, API 호출 0,
드는 시간은 채팅 수집뿐입니다(6시간 방송 기준 약 45초, 캐시가 있으면 즉시).

누구를 VIP 로 보는가:
  · role 이 streamer         - 방송 주인
  · role 이 *_manager        - 매니저 (streaming_chat_manager 등)
  · learned_streamers.json 의 names 에 있는 사람 - 놀러 온 다른 스트리머
    (다른 스트리머는 시청자 자격으로 들어오므로 role 로는 구분되지 않습니다)

쓰는 법:
  .venv/Scripts/python.exe -I tools/vip_chat.py 16889956
  .venv/Scripts/python.exe -I tools/vip_chat.py 16889956 --out 결과.txt
  .venv/Scripts/python.exe -I tools/vip_chat.py 14865344 --truth tests/fixtures/gt_14865344_계춘회_낚시방법.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

# 콘솔이 cp949 면 한글·특수문자에서 죽습니다. -I 로 띄우면
# PYTHONIOENCODING 이 무시되므로 여기서 직접 맞춥니다.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from modules import chat_crawler
from modules.utils import containment, sec_to_hms, similarity

LEARNED = Path("learned_streamers.json")


def known_streamer_names() -> set[str]:
    """그동안 학습해 둔 스트리머 이름들. 없으면 빈 집합."""
    if not LEARNED.exists():
        return set()
    try:
        blob = json.loads(LEARNED.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return set()
    names = blob.get("names") or {}
    return {str(n).strip() for n in names if str(n).strip()}


def load_chat(video_no: str, allow_fetch: bool = True) -> list[dict]:
    """캐시가 있으면 그걸 쓰고, 없으면 받아옵니다."""
    cache = Path(f"cache/chat_{video_no}.json")
    if cache.exists():
        blob = json.loads(cache.read_text(encoding="utf-8"))
        return blob.get("chat", blob) if isinstance(blob, dict) else blob
    if not allow_fetch:
        return []
    print(f"[채팅] 캐시가 없어 받아옵니다 (video {video_no}) ...")
    return chat_crawler.get_chat_log(video_no) or []


def classify(msg: dict, known: set[str]) -> str | None:
    """VIP 면 분류 이름을, 아니면 None."""
    role = str(msg.get("role") or "")
    if role == "streamer":
        return "방송주인"

    # 이름 확인을 매니저보다 먼저 합니다. 놀러 온 스트리머는 매니저 권한을
    # 받아서 들어오기 때문입니다 (14408459 실측: 독케익 71건·유봄냥 7건·
    # 해블린 14건이 전부 streaming_chat_manager 였습니다).
    if str(msg.get("author") or "").strip() in known:
        return "스트리머"
    if "manager" in role:
        return "매니저"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video_no")
    ap.add_argument("--out", default=None, help="결과를 저장할 txt 경로")
    ap.add_argument("--truth", default=None, help="정답 파일 - 커버리지도 같이 봅니다")
    ap.add_argument("--tol", type=int, default=90)
    ap.add_argument("--no-fetch", action="store_true", help="캐시만 쓰고 받아오지 않음")
    args = ap.parse_args()

    chat = load_chat(args.video_no, allow_fetch=not args.no_fetch)
    if not chat:
        print("채팅을 가져오지 못했습니다.")
        return 1

    known = known_streamer_names()
    rows = []
    for m in chat:
        kind = classify(m, known)
        if not kind:
            continue
        sec = int(m.get("offset_ms", 0) / 1000)
        rows.append({"sec": sec, "time": m.get("time") or sec_to_hms(sec),
                     "kind": kind, "author": str(m.get("author") or ""),
                     "text": str(m.get("content") or m.get("message") or "")})
    rows.sort(key=lambda r: r["sec"])

    lines = [f"video {args.video_no} · 전체 채팅 {len(chat):,}개 중 VIP {len(rows)}개",
             ""]
    for r in rows:
        lines.append(f"{r['time']}  [{r['kind']}] {r['author']}: {r['text']}")

    text = "\n".join(lines)
    print(text)

    if args.truth:
        from tools.score_timeline import parse_truth
        items, _ = parse_truth(Path(args.truth))
        hit = 0
        for it in items:
            t_sec = int(it.get("time_sec", 0))
            title = str(it.get("title", "")).strip()
            near = [r["text"] for r in rows
                    if abs(r["sec"] - t_sec) <= args.tol]
            if any(max(containment(title, n), similarity(title, n)) >= 0.35
                   for n in near):
                hit += 1
        print(f"\n정답 {len(items)}개 중 VIP 채팅이 근거를 준 것: "
              f"{hit}개 ({hit / max(len(items), 1):.1%})")

    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
