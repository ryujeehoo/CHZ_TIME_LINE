"""
make_icons.py - 확장 프로그램 아이콘 생성기

치지직 시그니처 그린(#00FFA3) 번개를 다크 라운드 스퀘어 위에 그립니다.
아이콘 디자인을 바꾸고 싶으면 이 파일만 수정하고 다시 실행하세요.

    pip install pillow
    python make_icons.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

BG = (20, 21, 23, 255)        # #141517 치지직 다크
ACCENT = (0, 255, 163, 255)   # #00FFA3 시그니처 그린
SIZES = (16, 48, 128)
SS = 8                        # 슈퍼샘플링 배율 (계단현상 제거)

# 512x512 기준 번개 좌표
BOLT = [
    (300, 40), (150, 285), (240, 285), (205, 470), (365, 215), (272, 215),
]


def rounded_mask(size: int, radius_ratio: float = 0.22) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, size - 1, size - 1), radius=int(size * radius_ratio), fill=255
    )
    return mask


def make(size: int) -> Image.Image:
    big = size * SS
    canvas = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    draw.rounded_rectangle((0, 0, big - 1, big - 1),
                           radius=int(big * 0.22), fill=BG)

    scale = big / 512
    draw.polygon([(x * scale, y * scale) for x, y in BOLT], fill=ACCENT)

    canvas.putalpha(rounded_mask(big))
    return canvas.resize((size, size), Image.LANCZOS)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    for size in SIZES:
        path = out_dir / f"icon{size}.png"
        make(size).save(path, "PNG", optimize=True)
        print(f"생성: {path.name} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
