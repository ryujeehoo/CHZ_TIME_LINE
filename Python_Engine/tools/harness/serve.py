"""
확장 프리뷰 하니스 - 크롬에 확장을 설치하지 않고 패널을 띄웁니다.

    python tools/harness/serve.py
    → http://127.0.0.1:8080/video/15045180   (번호는 아무 VOD 나)

content.js 는 location.pathname 에서 /video/<번호> 를 읽어 동작하므로
그 경로로 들어오면 index.html 을 줍니다. index.html 이 chrome.runtime /
chrome.storage 를 흉내 내고 background.js 대신 엔진 API 를 직접 부릅니다.
content.js 와 styles.css 는 Extension/ 폴더에서 그대로 서빙하니
확장 코드를 고치면 새로고침만 하면 됩니다. (복사본 없음)

엔진(main.py)이 127.0.0.1:8000 에 떠 있어야 합니다.

⚠️ index.html 의 응답 형식은 background.js 의 request() 와 같아야 합니다.
   {ok, status, data} 로 감싸지 않으면 content.js 가 response.data 를
   못 읽어 폴링이 조용히 멈춥니다. (실측 - 처음 만들 때 이걸로 30분 헤맴)
"""
from __future__ import annotations

import http.server
import os
import re
import socketserver
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTENSION = HERE.parents[2] / "Extension"
PORT = int(os.environ.get("CHZZK_HARNESS_PORT", "8080"))
_VIDEO = re.compile(r"^/video/\d+")


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if _VIDEO.match(path) or path in ("/", "/index.html"):
            return self._send(HERE / "index.html", "text/html; charset=utf-8")
        name = path.lstrip("/")
        if name in ("content.js", "styles.css"):
            mime = "text/javascript" if name.endswith(".js") else "text/css"
            return self._send(EXTENSION / name, f"{mime}; charset=utf-8")
        self.send_error(404)

    def _send(self, file: Path, content_type: str) -> None:
        if not file.exists():
            return self.send_error(404, str(file))
        body = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:
        pass


if __name__ == "__main__":
    if not (EXTENSION / "content.js").exists():
        raise SystemExit(f"Extension 폴더를 못 찾았습니다: {EXTENSION}")
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", PORT), Handler) as server:
        print(f"확장 프리뷰: http://127.0.0.1:{PORT}/video/15045180", flush=True)
        print("(엔진 main.py 가 8000 번에 떠 있어야 합니다)", flush=True)
        server.serve_forever()
