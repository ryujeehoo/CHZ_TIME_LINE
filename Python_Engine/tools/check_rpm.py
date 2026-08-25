"""
check_rpm.py - 내 계정의 RPM 한도가 '키 단위'인지 '계정 단위'인지 실측

build.nvidia.com 은 "Your API Rate Limit: Up to 40 rpm" 을 **계정 정보 아래**에
표시합니다. 문서만 봐서는 키를 여러 개 만들면 총량이 늘어나는지 알 수 없습니다.
  · 계정 단위라면 → 키를 아무리 만들어도 총량은 그대로
  · 키 단위라면   → 키 개수만큼 늘어남

그래서 직접 때려봅니다.

사용법:
    python tools/check_rpm.py <키1> <키2>        # 두 키를 비교 (권장)
    python tools/check_rpm.py <키1>              # 한 키의 실제 한도만 측정

⚠️ 이 스크립트는 일부러 한도를 넘겨 429를 유발합니다.
   측정이 끝나면 1분 정도는 쿨다운을 두고 실제 분석을 시작하세요.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import requests  # noqa: E402

import config  # noqa: E402

PING = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}


def fire(key: str, model: str, url: str) -> str:
    """요청 1건. 'ok' / '429' / 'HTTP xxx' / 'err' 를 돌려줍니다."""
    try:
        response = requests.post(
            url, json={"model": model, **PING}, timeout=30,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
    except requests.RequestException:
        return "err"
    if response.status_code == 200:
        return "ok"
    if response.status_code == 429:
        return "429"
    return f"HTTP {response.status_code}"


def burst(keys: list[str], count: int, model: str, url: str, label: str) -> dict:
    """
    keys를 번갈아 쓰며 count건을 최대한 빠르게 던지고 결과를 집계합니다.
    """
    results: list[str] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        key = keys[index % len(keys)]
        outcome = fire(key, model, url)
        with lock:
            results.append(outcome)

    started = time.time()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - started

    ok = results.count("ok")
    throttled = results.count("429")
    other = len(results) - ok - throttled
    print(f"  {label:<22} 성공 {ok:>3} · 429 {throttled:>3} · 기타 {other:>3}  ({elapsed:.1f}초)")
    return {"ok": ok, "429": throttled, "other": other, "sec": elapsed}


def main() -> int:
    keys = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not keys:
        print(__doc__)
        return 1

    provider = config.provider_config("nvidia")
    url, model = provider["url"], provider["model"]

    print("=" * 74)
    print(f"  RPM 한도 실측 · {model}")
    print(f"  키 {len(keys)}개: " + ", ".join(f"{k[:10]}…" for k in keys))
    print("=" * 74)
    print("\n먼저 각 키가 살아 있는지 확인합니다.")
    alive: list[str] = []
    for index, key in enumerate(keys, 1):
        outcome = fire(key, model, url)
        print(f"  키{index}: {outcome}")
        if outcome == "ok":
            alive.append(key)

    if not alive:
        print("\n❌ 살아 있는 키가 없습니다. 측정할 수 없습니다.")
        return 1

    burst_size = 50
    print(f"\n[1] 키 1개로 {burst_size}건 동시 발사")
    single = burst(alive[:1], burst_size, model, url, "키 1개")

    if len(alive) < 2:
        print("\n" + "=" * 74)
        print(f"  키가 1개뿐이라 '키 단위 vs 계정 단위' 비교는 못 합니다.")
        print(f"  이 키의 분당 처리량은 대략 {single['ok']}건 수준입니다.")
        print(f"  → config 의 CHZZK_LLM_RPM 을 {max(5, int(single['ok'] * 0.75))} 정도로 잡으면 안전합니다.")
        print("=" * 74)
        return 0

    print("\n  60초 쿨다운...")
    time.sleep(62)

    print(f"[2] 키 {len(alive)}개를 번갈아 쓰며 {burst_size * len(alive)}건 동시 발사")
    multi = burst(alive, burst_size * len(alive), model, url, f"키 {len(alive)}개")

    print("\n" + "=" * 74)
    ratio = multi["ok"] / max(single["ok"], 1)
    print(f"  성공 건수 비율: {multi['ok']} / {single['ok']} = {ratio:.2f}배")
    if ratio >= len(alive) * 0.8:
        print(f"\n  ✅ 키 단위 한도로 보입니다. 키를 늘리면 처리량이 늘어납니다.")
        print(f"     .env 에  CHZZK_LLM_RPM_SCOPE=key  를 넣으세요.")
    elif ratio <= 1.3:
        print(f"\n  ⚠️ 계정 단위 한도로 보입니다. 키를 늘려도 총량은 그대로입니다.")
        print(f"     기본값(CHZZK_LLM_RPM_SCOPE=account)을 그대로 두세요.")
        print(f"     키를 여러 개 넣는 건 '한 키가 죽었을 때 대비' 용도로만 의미가 있습니다.")
    else:
        print(f"\n  🤔 애매합니다({ratio:.2f}배). 안전하게 account 모드를 유지하세요.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
