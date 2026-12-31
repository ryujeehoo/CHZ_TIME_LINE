"""
run_vod.py - VOD 하나를 끝까지 돌리고, 결과를 읽을 수 있는 파일로 남깁니다.

왜 필요한가
    엔진은 JSON 만 내놓고, 앱은 서버(main.py)로만 돌릴 수 있었습니다. 그래서
    돌릴 때마다 임시 스크립트를 손으로 만들었고, 그러다 포맷 버그를 넣고
    결과를 임시 폴더에 흘려 주인장이 파일을 못 찾는 일이 생겼습니다.
    (실측: 극기주1일차 결과를 스크래치패드에만 둬서 "타임라인 왜 안 나옴"을
     여러 번 물어보셨습니다)

쓰기
    python tools/run_vod.py 16806576
    python tools/run_vod.py 16806576 --truth tests/fixtures/gt_16806576_*.txt
    python tools/run_vod.py 16806576 --out "C:/Users/ryuje/Downloads/CHZ_타임라인"

캐시가 있으면 STT·LLM 단계를 건너뛰므로, 중간에 끊겨도 다시 돌리면 이어집니다.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config                                   # noqa: E402
from modules import pipeline                    # noqa: E402
from modules.task_store import store            # noqa: E402
from modules.utils import sec_to_hms            # noqa: E402

DEFAULT_OUT = Path("C:/Users/ryuje/Downloads/CHZ_타임라인")


def render_text(result: dict) -> str:
    """사람이 읽는 타임라인. 섹션 머리말 + 항목."""
    lines = [
        f"{result.get('vod_title', '')} ({result.get('vod_id', '')})"
        f" · {result.get('total_duration', '')}",
        f"CHZ_TIME_LINE 자동 생성 · 항목 {len(result.get('timeline') or [])}개"
        f" · 섹션 {len(result.get('sections') or [])}개",
    ]
    sections = sorted(result.get("sections") or [],
                      key=lambda s: s.get("start_sec") or 0)
    items = sorted(result.get("timeline") or [],
                   key=lambda i: i.get("time_sec") or 0)

    nxt = 0
    for item in items:
        sec = item.get("time_sec") or 0
        # 이 항목보다 앞서 시작한 섹션 머리말을 먼저 찍습니다.
        while nxt < len(sections) and (sections[nxt].get("start_sec") or 0) <= sec:
            s = sections[nxt]
            note = s.get("summary") or s.get("note") or ""
            lines.append("")
            lines.append(f"【 {s.get('title', '')} 】" + (f" {note}" if note else ""))
            nxt += 1
        lines.append(f"{item.get('time', '')} {item.get('title', '')}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="치지직 videoNo 또는 VOD 주소")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="결과를 둘 폴더")
    ap.add_argument("--truth", help="정답 파일. 주면 끝나고 바로 채점합니다")
    ap.add_argument("--max-peaks", type=int)
    ap.add_argument("--sensitivity", type=float)
    ap.add_argument("--model")
    ap.add_argument("--skip-stt", action="store_true",
                    help="채팅만 모드 - 오디오와 음성 분석을 건너뜁니다")
    a = ap.parse_args()

    key = (config._env_str("NVIDIA_API_KEY", "")
           or config._env_str("NVIDIA_API_KEY_2", ""))
    if not key:
        print("NVIDIA_API_KEY 가 없습니다 (.env 확인)")
        return 1

    url = a.video if "://" in a.video else f"https://chzzk.naver.com/video/{a.video}"
    task = store.create(url, a.video)
    tid = task.task_id

    th = threading.Thread(target=pipeline.run_pipeline, kwargs={
        "task_id": tid, "vod_url": url, "api_key": key,
        "provider": "nvidia", "model": a.model,
        "max_peaks": a.max_peaks, "sensitivity": a.sensitivity,
        "skip_stt": a.skip_stt or None,
    }, daemon=True)

    t0 = time.time()
    th.start()
    last = ""
    while th.is_alive():
        t = store.get(tid)
        if t:
            msg = f"[{t.current_step}/{t.total_steps}] {t.message}"
            if msg != last:
                print(f"  {time.time() - t0:6.0f}s  {msg}", flush=True)
                last = msg
        time.sleep(2)
    th.join()

    t = store.get(tid)
    if not t or t.status != "success":
        print(f"\n실패: {getattr(t, 'error', '알 수 없음')}")
        return 1

    result = t.result or {}
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{result.get('vod_title', 'vod')}_{result.get('vod_id', '')}".replace("/", "_")
    json_path = out_dir / f"{stem}.json"
    txt_path = out_dir / f"{stem}.txt"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    txt_path.write_text(render_text(result), encoding="utf-8")

    print(f"\n  끝. {time.time() - t0:.0f}초 "
          f"({(time.time() - t0) / 60:.0f}분)")
    print(f"  항목 {len(result.get('timeline') or [])}개 · "
          f"섹션 {len(result.get('sections') or [])}개 · "
          f"채팅 {result.get('chat_count', 0):,}개 · "
          f"피크 {result.get('peak_count', 0)}개")
    print(f"  {txt_path}")

    if a.truth:
        print()
        from tools.score_timeline import compare
        compare(Path(a.truth), json_path, 90)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
