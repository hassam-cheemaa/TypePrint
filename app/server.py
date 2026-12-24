"""Serve the built React UI and live inference on loopback."""
import argparse
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from app.live import LiveStore, InputError, SAMPLE_COUNT
from app.live_models import ROOT, load_model

DIST = Path(__file__).resolve().parent / "frontend" / "dist"


def create_handler(live):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=200):
            self.respond(json.dumps(value, allow_nan=False).encode(), "application/json", status)

        def do_POST(self):
            path = urlsplit(self.path).path
            handlers = {"/api/live/enroll": live.enroll, "/api/live/verify": live.verify}
            if path not in handlers:
                self.send_json({"error": "Endpoint not found."}, 404)
                return
            if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
                self.send_json({"error": "Expected a JSON request."}, 415)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32_768:
                    raise InputError("Request size is invalid.")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise InputError("Request must be a JSON object.")
                result = handlers[path](body)
            except (InputError, ValueError, UnicodeError) as error:
                self.send_json({"error": str(error)}, 400)
                return
            self.send_json(result, 201 if path.endswith("/enroll") else 200)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/live/profiles":
                self.send_json({"profiles": live.profiles(), "samples_required": SAMPLE_COUNT})
                return
            history = re.fullmatch(r"/api/live/history/([0-9]{1,18})", path)
            if history:
                self.send_json({"attempts": live.history(int(history.group(1)))})
                return
            if path.startswith("/api/"):
                self.send_json({"error":"Endpoint not found."}, 404)
                return
            if path == "/":
                file = DIST / "index.html"
            elif re.fullmatch(r"/assets/[a-zA-Z0-9_-]+\.(js|css)", path):
                file = DIST / path.lstrip("/")
            else:
                self.send_error(404)
                return
            if not file.is_file():
                self.send_error(404)
                return
            self.respond(file.read_bytes(), mimetypes.guess_type(file)[0] or "application/octet-stream")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "local" / "typeprint.sqlite3")
    args = parser.parse_args()
    if not (DIST / "index.html").is_file():
        parser.error("The frontend build is missing. Run npm ci and npm run build inside app/frontend.")
    load_model()
    server = HTTPServer(("127.0.0.1", args.port), create_handler(LiveStore(args.db)))
    print(f"TypePrint is ready at http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
