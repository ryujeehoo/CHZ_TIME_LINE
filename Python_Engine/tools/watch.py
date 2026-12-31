"""
watch.py - 그 시각의 화면을 봅니다.

왜 필요한가:
  정답 제목 371개를 뜯어보니 채팅에도 음성에도 근거가 없는 게 19.9% 였습니다.
  그건 전부 화면입니다. 주인장이 "고기 푸짐한거 진짜 맛있어보인다" 말고
  "밥 사진" 정도면 된다고 했는데, 2:43:11 화면을 뽑아보니 오른쪽 위에 실제로
  고기 덮밥과 비빔밥 사진이 떠 있었습니다. 화면을 보면 바로 나오는 제목입니다.

싸다는 것:
  치지직 VOD 는 DASH 매니페스트의 BaseURL 하나가 통짜 파일이라, ffmpeg 가
  HTTP Range 로 그 지점 몇 MB 만 읽습니다. 영상을 통째로 받을 필요가 없습니다.
  실측 720p 한 장에 0.88초. 피크 139개 × 3장이면 6분입니다.

  해상도는 1080 / 720 / 144 만 있습니다(480 없음). 144 는 글자를 못 읽으니
  720 을 씁니다.

쓰는 법:
  .venv/Scripts/python.exe -I tools/watch.py 16937979 --at 2:43:11
  .venv/Scripts/python.exe -I tools/watch.py 16937979 --peaks 5 --ask

  --ask 는 Ollama 비전 모델에게 "이 화면에 뭐가 보이나" 를 묻습니다.
  Ollama 가 꺼져 있으면 그림만 저장하고 알려줍니다 (GPU 를 깨우지 않습니다).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import requests

import config
from modules import chat_crawler
from modules.downloader import build_headers, _MPD_NS
from modules.utils import sec_to_hms

OLLAMA = "http://localhost:11434"
NVIDIA_VL_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
SHOT_DIR = config.BASE_DIR / "temp_audio" / "shots"

ASK_PROMPT = (
    "이 방송 화면에 무엇이 보이는지 한국어로 아주 짧게 적어. "
    "게임이면 게임 이름, 사진이나 영상이 떠 있으면 그게 뭔지, "
    "글자가 크게 보이면 그 글자. 없으면 '사람만'. 한 줄로."
)


def parse_at(text: str) -> int:
    text = str(text).strip()
    if ":" not in text:
        return int(text)
    parts = [int(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def video_url(video_no: str, height: str = "720") -> str:
    """DASH 매니페스트에서 원하는 높이의 비디오 BaseURL 을 찾습니다."""
    h = build_headers()
    meta = requests.get(f"{config.CHZZK_API_BASE}/service/v3/videos/{video_no}",
                        headers=h, timeout=15)
    meta.raise_for_status()
    content = (meta.json() or {}).get("content") or {}
    if content.get("vodStatus") != "ABR_HLS":
        raise SystemExit(f"ABR_HLS 가 아닙니다: {content.get('vodStatus')}")

    play = requests.get(
        f"https://apis.naver.com/neonplayer/vodplay/v1/playback/{content['videoId']}",
        headers={**h, "Accept": "application/dash+xml, text/xml, */*"},
        params={"key": content["inKey"], "env": "real",
                "lc": "en_US", "cpl": "en_US"}, timeout=20)
    play.raise_for_status()

    root = ET.fromstring(play.text)
    fallback = None
    for aset in root.findall(".//m:AdaptationSet", _MPD_NS):
        if not aset.get("mimeType", "").startswith("video"):
            continue
        for rep in aset.findall("m:Representation", _MPD_NS):
            base = rep.find("m:BaseURL", _MPD_NS)
            if base is None or not base.text:
                continue
            if rep.get("height") == height:
                return base.text
            fallback = fallback or base.text
    if not fallback:
        raise SystemExit("비디오 트랙을 찾지 못했습니다.")
    print(f"[화면] {height}p 가 없어 다른 화질로 갑니다.")
    return fallback


def grab(url: str, sec: int, out: Path) -> bool:
    """그 시각의 한 장을 뽑습니다. ffmpeg 가 Range 로 필요한 부분만 읽습니다."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error",
           "-ss", str(sec), "-i", url, "-frames:v", "1", "-y", str(out)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        return out.exists() and out.stat().st_size > 0
    except Exception as exc:
        print(f"  {sec_to_hms(sec)} 실패: {exc}")
        return False


def to_jpeg_b64(image: Path, width: int = 960, quality: int = 80) -> str:
    """
    보내기 전에 줄입니다. 720p PNG 는 764KB 라 base64 로 1MB 가 넘습니다.
    실측: 960px JPEG q80 -> 101KB, base64 135KB.
    """
    from PIL import Image

    im = Image.open(image).convert("RGB")
    if im.width > width:
        im = im.resize((width, int(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def ask_ollama(image: Path, model: str) -> str | None:
    """집에 있는 Ollama 에게 묻습니다. 꺼져 있으면 None (GPU 를 깨우지 않음)."""
    try:
        payload = {
            "model": model,
            "prompt": ASK_PROMPT,
            "images": [base64.b64encode(image.read_bytes()).decode()],
            "stream": False,
        }
        r = requests.post(f"{OLLAMA}/api/generate", json=payload, timeout=300)
        r.raise_for_status()
        return str((r.json() or {}).get("response") or "").strip()
    except requests.exceptions.ConnectionError:
        return None
    except Exception as exc:
        print(f"  물어보기 실패: {exc}")
        return None


def ask_nvidia(image: Path, model: str) -> str | None:
    """
    클라우드 비전 모델에게 묻습니다. GPU 도 설치도 필요 없습니다.

    ⚠️ 2027-01-01 현재 이미지 경로가 503 입니다
       ("content safety screening is temporarily unavailable").
       텍스트 호출은 멀쩡하니 서버 쪽 문제입니다. 복구되면 그대로 돕니다.
    """
    key = (config._env_str("NVIDIA_API_KEY", "")
           or config._env_str("NVIDIA_API_KEY_2", ""))
    if not key:
        print("  NVIDIA_API_KEY 가 없습니다.")
        return None
    b64 = to_jpeg_b64(image)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": ASK_PROMPT},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}],
        "max_tokens": 300, "temperature": 0.2, "stream": False,
        # 추론 모델의 사고를 끕니다 (worklog/20 - 82초 -> 1.4초)
        "reasoning_effort": "none",
        "chat_template_kwargs": {"thinking": False},
    }
    try:
        r = requests.post("https://integrate.api.nvidia.com/v1/chat/completions",
                          headers={"Authorization": f"Bearer {key}",
                                   "Content-Type": "application/json"},
                          json=payload, timeout=180)
        if r.status_code != 200:
            print(f"  HTTP {r.status_code}: {r.text[:120]}")
            return None
        return str(r.json()["choices"][0]["message"]["content"]).strip()
    except Exception as exc:
        print(f"  물어보기 실패: {exc}")
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video_no")
    ap.add_argument("--at", default=None, help="한 시각만 (2:43:11 또는 9791)")
    ap.add_argument("--peaks", type=int, default=0,
                    help="채팅 캐시의 피크를 고르게 N개 뽑아서")
    ap.add_argument("--height", default="720")
    ap.add_argument("--ask", action="store_true", help="비전 모델에게 화면 내용 묻기")
    ap.add_argument("--where", default="ollama", choices=("ollama", "nvidia"),
                    help="ollama = 집 GPU(무료·게임 중엔 피하기) / nvidia = 클라우드")
    ap.add_argument("--model", default=None, help="비전 모델 이름")
    args = ap.parse_args()

    if args.at:
        times = [parse_at(args.at)]
    elif args.peaks:
        cache = Path(f"cache/chat_{args.video_no}.json")
        if not cache.exists():
            raise SystemExit(f"채팅 캐시가 없습니다: {cache}")
        blob = json.loads(cache.read_text(encoding="utf-8"))
        chat = blob.get("chat", blob) if isinstance(blob, dict) else blob
        peaks = chat_crawler.analyze_chat_peaks(chat, sensitivity=3.0, max_peaks=600)
        stride = max(1, len(peaks) // args.peaks)
        times = [int(p["peak_sec"]) for p in peaks[::stride][:args.peaks]]
        print(f"[피크] {len(peaks)}개 중 {len(times)}개를 고르게 뽑음")
    else:
        raise SystemExit("--at 이나 --peaks 중 하나는 주세요.")

    url = video_url(args.video_no, args.height)
    print(f"[화면] {args.height}p · {len(times)}장\n")

    t0 = time.time()
    shots: list[tuple[int, Path]] = []
    for sec in times:
        out = SHOT_DIR / f"{args.video_no}_{sec}.png"
        if grab(url, sec, out):
            kb = out.stat().st_size // 1024
            print(f"  {sec_to_hms(sec)}  {out.name}  {kb}KB")
            shots.append((sec, out))
    print(f"\n{len(shots)}장 · {time.time() - t0:.1f}초 "
          f"(장당 {(time.time() - t0) / max(1, len(shots)):.2f}초)")

    if not args.ask:
        print(f"\n저장 위치: {SHOT_DIR}")
        print("화면 내용까지 보려면 --ask 를 붙이세요 (Ollama 가 켜져 있어야 합니다).")
        return 0

    model = args.model or (NVIDIA_VL_MODEL if args.where == "nvidia" else "llava")
    print(f"\n[묻기] {args.where} · {model}")
    for sec, path in shots:
        answer = (ask_nvidia(path, model) if args.where == "nvidia"
                  else ask_ollama(path, model))
        if answer is None:
            if args.where == "ollama":
                print("\nOllama 가 꺼져 있습니다. 그림은 저장해 뒀습니다.")
                print(f"  켜는 법: ollama serve  (그리고 ollama pull {model})")
            print(f"  저장 위치: {SHOT_DIR}")
            return 1
        print(f"  {sec_to_hms(sec)}  {answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
