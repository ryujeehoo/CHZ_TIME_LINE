"""
probe_thinking.py - 추론형 모델의 '사고'를 끄는 방법을 실제로 재봅니다.

왜 필요한가:
  16889956 실행에서 LLM 단계가 163분(전체의 83%)을 먹었습니다.
  호출당 54초, JSON 파싱 실패 163회. 모델이 매번 영어로 사고 과정을
  뱉다가 max_tokens 에서 잘린 탓입니다.

  "되는가"만 보고 고른 모델이 "얼마나 걸리는가"에서 발목을 잡은 전례가
  있어서, 이번엔 방법마다 실제 응답 시간과 JSON 성공 여부를 잽니다.

쓰는 법:
  .venv/Scripts/python.exe -I tools/probe_thinking.py
  .venv/Scripts/python.exe -I tools/probe_thinking.py --repeat 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

# 콘솔이 cp949 면 한글·특수문자에서 죽습니다. -I 로 띄우면
# PYTHONIOENCODING 이 무시되므로 여기서 직접 맞춥니다.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


import config
from modules.llm_prompt import SYSTEM_PROMPT, format_data_for_llm
from modules.utils import extract_json_object


def load_sample() -> str:
    """실제 구간 하나를 캐시에서 꺼내 진짜 프롬프트 크기로 만듭니다."""
    stt_files = sorted(Path("cache").glob("stt_*.json"))
    if not stt_files:
        raise SystemExit("cache/stt_*.json 이 없습니다. 먼저 한 편 돌려주세요.")

    stt = json.loads(stt_files[0].read_text(encoding="utf-8"))
    # 발화가 가장 많은 구간을 고릅니다 (가장 불리한 조건).
    best_key, dialogue = max(stt.items(), key=lambda kv: len(kv[1]))
    peak_sec = int(float(best_key))

    vid = stt_files[0].stem.split("_")[1]
    chat_path = Path(f"cache/chat_{vid}.json")
    chat = []
    if chat_path.exists():
        blob = json.loads(chat_path.read_text(encoding="utf-8"))
        allchat = blob.get("chat", blob) if isinstance(blob, dict) else blob
        lo, hi = peak_sec * 1000, (peak_sec + config.CHUNK_DURATION_SEC) * 1000
        chat = [c for c in allchat if lo <= c.get("offset_ms", -1) < hi]

    peak = {"start_sec": peak_sec, "duration_sec": config.CHUNK_DURATION_SEC,
            "peak_sec": peak_sec, "score": 1.0, "chat_count": len(chat)}
    body = format_data_for_llm(dialogue, chat, peak, None)
    print(f"[표본] {stt_files[0].name} {best_key}s · 발화 {len(dialogue)}개 · "
          f"채팅 {len(chat)}개 · 프롬프트 {len(body):,}자")
    return body


# 재볼 방법들. payload 를 어떻게 바꾸는지만 다릅니다.
VARIANTS: dict[str, dict] = {
    "그대로(기준선)": {},
    "system 앞 detailed thinking off": {"_system_prefix": "detailed thinking off\n"},
    "system 뒤 /no_think": {"_system_suffix": "\n/no_think"},
    "chat_template_kwargs thinking=false": {
        "chat_template_kwargs": {"thinking": False}},
    "reasoning_effort=none": {"reasoning_effort": "none"},
    "max_tokens 4000 (사고 허용)": {"max_tokens": 4000},
}


def run_one(url: str, key: str, model: str, body: str, tweak: dict) -> dict:
    system = SYSTEM_PROMPT
    payload_extra = {}
    for k, v in tweak.items():
        if k == "_system_prefix":
            system = v + system
        elif k == "_system_suffix":
            system = system + v
        else:
            payload_extra[k] = v

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": body}],
        "temperature": config.LLM_TEMPERATURE,
        "max_tokens": config.LLM_MAX_TOKENS,
        "stream": False,
    }
    payload.update(payload_extra)

    started = time.time()
    try:
        resp = requests.post(url, headers={"Authorization": f"Bearer {key}",
                                          "Accept": "application/json"},
                             json=payload, timeout=180)
    except Exception as exc:
        return {"ok": False, "sec": time.time() - started, "note": f"요청 실패: {exc}"}
    took = time.time() - started

    if resp.status_code != 200:
        return {"ok": False, "sec": took,
                "note": f"HTTP {resp.status_code} {resp.text[:120]}"}

    data = resp.json()
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    finish = str(choice.get("finish_reason") or "")
    usage = data.get("usage") or {}
    parsed = extract_json_object(text or reasoning)

    return {
        "ok": parsed is not None,
        "sec": took,
        "finish": finish,
        "out_tokens": usage.get("completion_tokens", 0),
        "reasoning_chars": len(reasoning),
        "head": (text or reasoning)[:60].replace("\n", " "),
        "note": "",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2, help="방법마다 몇 번 재볼지")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    cfg = config.provider_config("nvidia")
    model = args.model or cfg["model"]
    key = (config._env_str("NVIDIA_API_KEY", "")
           or config._env_str("NVIDIA_API_KEY_2", ""))
    if not key:
        raise SystemExit("NVIDIA_API_KEY 가 없습니다.")

    print(f"[모델] {model}")
    print(f"[한도] max_tokens={config.LLM_MAX_TOKENS}\n")
    body = load_sample()
    print()

    rows = []
    for name, tweak in VARIANTS.items():
        secs, oks, tokens, reasoning, notes, heads = [], 0, [], [], [], []
        for _ in range(args.repeat):
            r = run_one(cfg["url"], key, model, body, tweak)
            secs.append(r["sec"])
            oks += 1 if r["ok"] else 0
            tokens.append(r.get("out_tokens", 0))
            reasoning.append(r.get("reasoning_chars", 0))
            if r.get("note"):
                notes.append(r["note"])
            if r.get("head"):
                heads.append(r["head"])
            time.sleep(0.5)
        avg = sum(secs) / len(secs)
        rows.append((name, avg, oks, args.repeat,
                     sum(tokens) // len(tokens), sum(reasoning) // len(reasoning),
                     notes[0] if notes else "", heads[0] if heads else ""))
        print(f"  {name:38s} {avg:6.1f}초  JSON {oks}/{args.repeat}  "
              f"출력 {sum(tokens)//len(tokens):5d}토큰"
              + (f"  · {notes[0]}" if notes else ""))
        if heads:
            print(f"  {'':38s} -> {heads[0]}")

    print("\n" + "=" * 78)
    print(f"{'방법':38s} {'평균초':>7} {'JSON':>7} {'출력토큰':>8}")
    print("-" * 78)
    for name, avg, oks, n, tok, _rsn, note, _head in sorted(rows, key=lambda r: r[1]):
        mark = "OK " if oks == n else ("부분" if oks else "실패")
        print(f"{name:38s} {avg:7.1f} {mark:>5}{oks}/{n} {tok:8d}"
              + (f"  {note[:30]}" if note else ""))
    print("=" * 78)

    base = next((r[1] for r in rows if r[0].startswith("그대로")), None)
    best = min((r for r in rows if r[2] == r[3]), key=lambda r: r[1], default=None)
    if base and best and best[1] < base * 0.8:
        saved = (1 - best[1] / base) * 100
        print(f"\n=> '{best[0]}' 가 기준선보다 {saved:.0f}% 빠르고 JSON 도 전부 성공했습니다.")
        print(f"  198구간 · 동시 {config.LLM_CONCURRENCY} 기준: "
              f"{base * 198 / config.LLM_CONCURRENCY / 60:.0f}분 => "
              f"{best[1] * 198 / config.LLM_CONCURRENCY / 60:.0f}분")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
