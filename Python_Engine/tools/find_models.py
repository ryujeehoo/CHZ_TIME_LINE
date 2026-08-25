"""
find_models.py - 내 API 키로 '실제로 쓸 수 있는' LLM 모델 자동 탐색

NVIDIA의 /v1/models 목록은 인증 없이도 열리는 **공개 카탈로그**라서,
거기 있다고 내 키로 호출된다는 보장이 전혀 없습니다. (대부분 403이 납니다)
그래서 이 도구는 후보 모델에 실제 요청을 한 번씩 보내 보고,
  1) 호출이 되는가        2) JSON을 지키는가
  3) 한국어로 답하는가    4) 시간이 구간 안에 있는가   5) 얼마나 빠른가
를 채점해서 순위를 매깁니다.

사용법:
    python tools/find_models.py                     # .env 의 키 사용
    python tools/find_models.py nvapi-xxxx          # 키 직접 지정
    python tools/find_models.py --provider openai   # 다른 제공자
    python tools/find_models.py --all               # 카탈로그 전체 훑기(느림)

결과 1위 모델을 config.py 의 CHZZK_NVIDIA_MODEL 또는 패널 설정에 넣으면 됩니다.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import requests  # noqa: E402

import config  # noqa: E402
from modules.llm_prompt import SYSTEM_PROMPT, _read_choice as read_choice  # noqa: E402
from modules.utils import extract_json_object, hms_to_sec  # noqa: E402

# 채팅 가능한 범용 모델 후보. (임베딩/비전/코드/안전성 모델은 제외)
CANDIDATES = [
    "meta/llama-3.3-70b-instruct",
    "meta/llama-3.1-70b-instruct",
    "meta/llama-3.1-8b-instruct",
    "nvidia/llama-3.3-nemotron-super-49b-v1.5",
    "nvidia/llama-3.3-nemotron-super-49b-v1",
    "nvidia/llama-3.1-nemotron-70b-instruct",
    "nvidia/llama-3.1-nemotron-51b-instruct",
    "nvidia/nemotron-3-super-120b-a12b",
    "nvidia/nemotron-3-nano-30b-a3b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nvidia-nemotron-nano-9b-v2",
    "nvidia/mistral-nemotron",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "moonshotai/kimi-k2.6",
    "moonshotai/kimi-k3",
    "deepseek-ai/deepseek-v4-flash-0731",
    "google/gemma-4-31b-it",
    "google/gemma-3-12b-it",
    "mistralai/mistral-large-2-instruct",
    "mistralai/mistral-nemo-12b-instruct",
    "minimaxai/minimax-m3",
    "01-ai/yi-large",
    "stepfun-ai/step-3.7-flash",
    "writer/palmyra-creative-122b",
    "ai21labs/jamba-1.5-large-instruct",
]

SKIP_HINTS = ("embed", "rerank", "guard", "safety", "nemoretriever", "parse",
              "reward", "clip", "vila", "neva", "kosmos", "deplot", "fuyu",
              "translate", "detector", "code", "starcoder", "granite-3")

# 검증용 입력 — **실제 채팅처럼 짧고 정보가 없게** 만들었습니다.
# "뚜띠 난입ㅋㅋ" 같이 상황을 다 설명해주는 채팅은 현실에 없습니다.
# 진짜는 "오", "왔네", "누구", "ㅎㅇ", "뚜하"(줄임말) 가 전부입니다.
# 이걸 보고도 상황을 추론하는 모델이라야 실전에서 쓸 수 있습니다.
SAMPLE_START, SAMPLE_END = 4920, 5160          # 01:22:00 ~ 01:26:00
SAMPLE_USER = """[기계가 미리 잡아낸 단서]
- 이 구간의 서로 다른 목소리 수: 2명  (2명 이상이면 합방/손님 가능성 높음)
- '누구?/왔네/ㅎㅇ' 류의 등장 반응 채팅: 11건
- [01:23:05] 손님 등장 로 보이는 발언: "어 뭐야 왜 들어와"
- 위 단서는 참고용이야. 실제 대사/채팅과 안 맞으면 무시해.

[분석 구간] 01:22:00 ~ 01:26:00  (채팅 폭발 지점: 01:23:00, 평소 대비 4.8배)

[STT 음성 기록]
[01:22:14] SPEAKER_00: 아 이거 왜 이래 진짜
[01:22:31] SPEAKER_00: 어 잠깐만
[01:22:52] SPEAKER_00: 아 씨
[01:23:03] SPEAKER_01: 뭐하냐
[01:23:05] SPEAKER_00: 어 뭐야 왜 들어와
[01:23:09] SPEAKER_01: 그냥
[01:23:14] SPEAKER_00: 아니 지금 몇 신데
[01:23:18] SPEAKER_01: 몰라
[01:23:41] SPEAKER_00: 아 하지 마
[01:24:28] SPEAKER_01: 줘봐 내가
[01:24:33] SPEAKER_00: 아니 아니 아니
[01:25:08] SPEAKER_00: 아 죽었네
[01:25:11] SPEAKER_01: ㅋㅋㅋㅋ

[시청자 채팅 기록]
[01:22:12] user1: ㅇㅇ
[01:22:40] user2: 이번엔 되겠는데
[01:22:58] user3: 어
[01:23:01] user4: 오
[01:23:04] user5: 왔네
[01:23:04] user6: ㅎㅇ
[01:23:05] user7: 누구
[01:23:06] user8: ㅋㅋㅋ
[01:23:07] user9: 뚜하
[01:23:08] user10: 목소리
[01:23:10] user11: 또 왔어
[01:23:15] user12: ㅋㅋㅋㅋㅋ
[01:23:20] user13: 안자냐
[01:24:30] user14: 오
[01:24:35] user15: ㅋㅋ
[01:25:09] user16: ㅋㅋㅋㅋㅋㅋ
[01:25:10] user17: 아
[01:25:12] user18: 손 놔
"""


def has_korean(text: str) -> bool:
    return any("가" <= ch <= "힣" for ch in str(text or ""))


def load_key_from_env_files() -> str:
    """프로젝트 .env 또는 환경변수에서 키를 찾습니다."""
    for name in ("NVIDIA_API_KEY", "CHZZK_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        import os
        if os.environ.get(name):
            return os.environ[name]
    # 키를 여러 줄 적어둘 수 있습니다 (NVIDIA_API_KEY, NVIDIA_API_KEY_2 ...).
    # 하나만 읽으면 죽은 키에 걸려 '전부 실패'로 보일 수 있습니다. 실제로 그랬습니다.
    env_path = config.BASE_DIR / ".env"
    found: list[str] = []
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith(("NVIDIA_API_KEY", "CHZZK_API_KEY")) and "=" in line:
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value and value not in found:
                    found.append(value)
    return "\n".join(found)


def fetch_catalog(url_base: str) -> list[str]:
    try:
        response = requests.get(f"{url_base}/models", timeout=20)
        data = response.json().get("data", [])
        return sorted(m["id"] for m in data)
    except Exception:
        return []


def probe(model: str, api_key: str, provider_cfg: dict) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": SAMPLE_USER},
        ],
        "temperature": config.LLM_TEMPERATURE,
        "max_tokens": config.LLM_MAX_TOKENS,   # 추론형 모델이 잘리지 않도록 넉넉히
        "stream": False,
    }
    started = time.time()
    try:
        response = requests.post(
            provider_cfg["url"], json=payload, timeout=config.LLM_TIMEOUT,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
    except requests.RequestException as exc:
        return {"model": model, "status": "네트워크오류", "note": str(exc)[:70]}

    elapsed = round(time.time() - started, 1)

    if response.status_code != 200:
        try:
            detail = response.json().get("detail") or response.json().get("title") or ""
        except ValueError:
            detail = response.text[:70]
        return {"model": model, "status": f"HTTP {response.status_code}",
                "note": str(detail)[:70], "sec": elapsed}

    try:
        text, _finish = read_choice(response.json())
    except ValueError:
        return {"model": model, "status": "응답구조이상", "sec": elapsed}

    parsed = extract_json_object(text or "")
    if not parsed:
        return {"model": model, "status": "JSON실패", "sec": elapsed,
                "note": (text or "").replace("\n", " ")[:70]}

    title = parsed.get("title", "")
    chapter_sec = hms_to_sec(parsed.get("time"))
    in_range = SAMPLE_START <= chapter_sec <= SAMPLE_END

    score = 40                                    # 호출 성공 기본점
    score += 20 if has_korean(title) else 0
    score += 20 if in_range else 0
    score += 10 if 6 <= len(title) <= 30 else 0
    score += max(0, 10 - int(elapsed))            # 빠를수록 가점
    # 자료에 없는 이름을 지어내면 감점 (채팅엔 "뚜하" 뿐, 정식 이름은 안 나옴)
    if any(bad in title for bad in ("뚜띠", "탬탬", "우왁굳", "침착맨")):
        score -= 15
    # 등장 상황인데 type을 엉뚱하게 잡으면 감점
    if parsed.get("type") != "join":
        score -= 10

    return {
        "model": model, "status": "OK", "sec": elapsed, "score": score,
        "time": parsed.get("time", ""), "in_range": in_range,
        "title": title, "type": parsed.get("type", ""), "korean": has_korean(title),
    }


def main() -> int:
    args = [a for a in sys.argv[1:]]
    provider = "nvidia"
    scan_all = False
    api_key = ""

    while args:
        arg = args.pop(0)
        if arg == "--provider" and args:
            provider = args.pop(0)
        elif arg == "--all":
            scan_all = True
        elif not arg.startswith("--"):
            api_key = arg

    api_key = api_key or load_key_from_env_files()
    provider_cfg = config.provider_config(provider)

    print("=" * 96)
    print(f"  모델 탐색 · {provider_cfg['label']} · {provider_cfg['url']}")
    print("=" * 96)

    if not api_key:
        print("\n❌ API 키를 찾지 못했습니다.")
        print("   python tools/find_models.py nvapi-xxxxx  처럼 직접 넘기거나")
        print(f"   {config.BASE_DIR / '.env'} 에 NVIDIA_API_KEY=... 를 넣어주세요.\n")
        return 1
    print(f"  키: {api_key[:10]}…{api_key[-4:]} ({len(api_key)}자)\n")

    if scan_all:
        base = provider_cfg["url"].rsplit("/chat/completions", 1)[0]
        catalog = fetch_catalog(base)
        targets = [m for m in catalog if not any(h in m.lower() for h in SKIP_HINTS)]
        print(f"  카탈로그 {len(catalog)}개 중 채팅 후보 {len(targets)}개를 훑습니다.")
        print("  ⚠️ 이 목록은 인증 없이도 열리는 공개 카탈로그라 대부분 403이 날 수 있습니다.\n")
    else:
        targets = CANDIDATES

    print(f"  {'모델':<44}{'초':>6}{'점수':>6}  결과")
    print("  " + "-" * 92)

    results = []
    for model in targets:
        result = probe(model, api_key, provider_cfg)
        results.append(result)
        if result["status"] == "OK":
            flags = f"{'한글✅' if result['korean'] else '한글❌'} {'범위✅' if result['in_range'] else '범위⚠️'}"
            print(f"  {model:<44}{result['sec']:>6}{result['score']:>6}  {flags}  "
                  f"[{result['time']}] {result['title']}")
        else:
            print(f"  {model:<44}{result.get('sec', '-'):>6}{'-':>6}  "
                  f"❌ {result['status']} {result.get('note', '')[:44]}")
        time.sleep(0.6)   # 무료 티어 rate limit(분당 제한) 배려

    ok = sorted([r for r in results if r["status"] == "OK"],
                key=lambda r: (-r["score"], r["sec"]))

    print("\n" + "=" * 96)
    if not ok:
        print("  ❌ 호출에 성공한 모델이 하나도 없습니다.")
        fails = {r["status"] for r in results}
        if any(s.startswith("HTTP 40") for s in fails):
            print("\n  거의 확실히 'API 키 문제'입니다. 아래를 확인하세요:")
            print("   1. https://build.nvidia.com 로그인 → 우상단 [Get API Key] 로 새 키 발급")
            print("   2. 무료 크레딧(보통 1,000 크레딧)이 남아 있는지 확인")
            print("   3. 발급 후 시간이 지나 만료된 키가 아닌지 확인")
        return 1

    print(f"  ✅ 사용 가능한 모델 {len(ok)}개 (점수순)\n")
    for rank, r in enumerate(ok[:10], 1):
        print(f"   {rank:>2}. {r['model']:<46} {r['score']:>3}점  {r['sec']}초")
    best = ok[0]["model"]
    print(f"\n  👉 추천: {best}")
    print(f"     · 패널 설정 → AI 모델 칸에 붙여넣기, 또는")
    print(f"     · .env 에  CHZZK_NVIDIA_MODEL={best}")

    out = config.BASE_DIR / "model_probe_result.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  전체 결과 저장: {out}")
    print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
