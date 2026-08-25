"""
check_chzzk.py - 치지직 비공식 API 진단 도구

치지직 API는 공식 문서가 없고 스키마가 예고 없이 바뀝니다.
이 스크립트로 '지금 내 PC에서 실제로 어떤 응답이 오는지' 확인할 수 있습니다.

사용법:
    python tools/check_chzzk.py 7654321
    python tools/check_chzzk.py https://chzzk.naver.com/video/7654321

출력이 이상하면 그대로 복사해서 알려주시면 파서를 맞출 수 있습니다.
(닉네임·메시지 내용은 개인정보라 일부만 마스킹해서 보여줍니다)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import config  # noqa: E402
from modules.chat_crawler import _parse_chat_item  # noqa: E402
from modules.chzzk_api import create_session, fetch_video_meta  # noqa: E402
from modules.utils import parse_video_no, sec_to_hms  # noqa: E402

LINE = "=" * 62


def mask(text: str, keep: int = 6) -> str:
    text = str(text or "")
    return text if len(text) <= keep else text[:keep] + "…"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1

    video_no = parse_video_no(sys.argv[1])
    if not video_no:
        print("❌ VOD 번호를 인식하지 못했습니다. 예: python tools/check_chzzk.py 7654321")
        return 1

    session = create_session()

    # ---------------------------------------------------------- 1) 메타데이터
    print(LINE)
    print(f"  치지직 API 진단 · VOD {video_no}")
    print(LINE)
    print("\n[1] 메타데이터 조회 (/service/v3|v2/videos/{no})")
    meta = fetch_video_meta(video_no, session)
    if meta["available"]:
        print(f"  ✅ 성공")
        print(f"     제목  : {meta['title']}")
        print(f"     채널  : {meta['channel']}")
        print(f"     길이  : {sec_to_hms(meta['duration_sec'])} ({meta['duration_sec']}초)")
        print(f"     성인  : {meta['adult']}")
    else:
        print("  ❌ 실패 — 비공개/삭제된 VOD이거나 API 스키마가 바뀌었습니다.")
        print("     성인 인증이 필요한 영상이면 .env에 NID_AUT / NID_SES 쿠키를 넣어보세요.")

    # ---------------------------------------------------------- 2) 채팅 1페이지
    print("\n[2] 채팅 1페이지 조회 (/service/v1/videos/{no}/chats)")
    url = f"{config.CHZZK_API_BASE}/service/v1/videos/{video_no}/chats"
    try:
        response = session.get(
            url, params={"playerMessageTime": 0, "previousVideoChatSize": 0}, timeout=10
        )
    except Exception as exc:
        print(f"  ❌ 네트워크 오류: {exc}")
        return 1

    print(f"  HTTP {response.status_code}")
    if response.status_code != 200:
        print(f"  본문: {response.text[:400]}")
        return 1

    try:
        payload = response.json()
    except ValueError:
        print(f"  ❌ JSON이 아닙니다: {response.text[:300]}")
        return 1

    content = payload.get("content") or {}
    print(f"  최상위 키   : {list(payload.keys())}")
    print(f"  content 키  : {list(content.keys())}")

    items = content.get("videoChats") or content.get("chats") or []
    print(f"  채팅 배열   : {len(items)}건")
    print(f"  다음 커서   : nextPlayerMessageTime = {content.get('nextPlayerMessageTime')}")

    if not items:
        print("\n  ⚠️ 채팅이 0건입니다. 채팅 다시보기가 없는 VOD일 수 있습니다.")
        return 1

    print(f"\n  첫 항목의 키: {list(items[0].keys())}")
    print("\n  ── 원본 샘플 1건 (마스킹) ──")
    sample = dict(items[0])
    for key in ("profile", "extras"):
        if key in sample:
            sample[key] = mask(str(sample[key]), 40)
    if "content" in sample:
        sample["content"] = mask(sample["content"], 10)
    print("  " + json.dumps(sample, ensure_ascii=False, indent=2)[:700].replace("\n", "\n  "))

    # ---------------------------------------------------------- 3) 파서 검증
    print("\n[3] 파서 동작 확인 (_parse_chat_item)")
    parsed_ok = 0
    for raw in items[:20]:
        if _parse_chat_item(raw):
            parsed_ok += 1
    print(f"  {parsed_ok}/{min(20, len(items))}건 파싱 성공")

    if parsed_ok == 0:
        print("  ❌ 파서가 한 건도 못 읽었습니다. 위 '첫 항목의 키'를 알려주세요.")
        return 1

    print("\n  ── 파싱 결과 상위 5건 ──")
    shown = 0
    for raw in items:
        parsed = _parse_chat_item(raw)
        if not parsed:
            continue
        print(f"  [{parsed['time']}] {mask(parsed['author'], 3)}: {mask(parsed['content'], 24)}")
        shown += 1
        if shown >= 5:
            break

    nickname_ok = sum(1 for r in items[:20] if (_parse_chat_item(r) or {}).get("author") != "익명")
    print(f"\n  닉네임 추출: {nickname_ok}/{min(20, len(items))}건")
    if nickname_ok == 0:
        print("  ⚠️ 닉네임을 못 읽고 있습니다. profile 필드 구조가 바뀐 것 같습니다.")

    print("\n" + LINE)
    print("  ✅ 진단 완료 — 위 항목이 모두 정상이면 실제 분석도 동작합니다.")
    print(LINE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
