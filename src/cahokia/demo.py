"""Loopback-only interface for sequential runs from one local model export."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from cahokia.campaign import compute_session
from cahokia.config import DEPTHS

MAX_REQUEST_BYTES = 128 * 1024
ASSETS = {
    "/": ("demo.html", "text/html; charset=utf-8"),
    "/demo.js": ("demo.js", "text/javascript; charset=utf-8"),
}


def options(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    prompt = payload.get("prompt")
    depths = payload.get("depths")
    tokens = payload.get("max_new_tokens")
    tool = payload.get("tool")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Enter a prompt.")
    if (not isinstance(depths, list) or not 1 <= len(depths) <= len(DEPTHS)
            or any(type(depth) is not int or depth not in DEPTHS for depth in depths)
            or len(set(depths)) != len(depths)):
        raise ValueError("Choose distinct supported depths.")
    if type(tokens) is not int or not 1 <= tokens <= 256:
        raise ValueError("Choose an answer budget between 1 and 256 tokens.")
    if type(tool) is not bool:
        raise ValueError("Choose whether to enable exact computation.")
    return prompt, depths, tokens, tool


def compare(bundle, prompt, depths, tokens, tool):
    with compute_session("local-demo"):
        from cahokia.compute import Arithmetic
        from cahokia.model.bundle import load_bundle
        from cahokia.model.inference import generate

        model, tokenizer, manifest = load_bundle(bundle)
        arithmetic = Arithmetic() if tool else None
        rows = [generate(model, tokenizer, prompt, depth=depth, max_new_tokens=tokens,
                         arithmetic=arithmetic) for depth in depths]
    return {"update": manifest["source_update"], "format": manifest["format"],
            "observed_training_depths": manifest["observed_training_depths"], "answers": rows}


def serve(bundle, port):
    bundle = bundle.resolve(strict=True)
    if not (bundle / "manifest.json").is_file():
        raise ValueError("Select a local Cahokia bundle directory.")

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def origin(self):
            return f"http://127.0.0.1:{self.server.server_port}"

        def reply(self, code, mime, body):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; "
                             "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def json_reply(self, code, body):
            self.reply(code, "application/json; charset=utf-8", json.dumps(body).encode())

        def do_GET(self):
            if self.headers.get("Host") != urlsplit(self.origin()).netloc:
                self.json_reply(403, {"error": "Open the loopback URL printed by Cahokia."})
                return
            asset = ASSETS.get(self.path)
            if asset is None:
                self.json_reply(404, {"error": "Page not found."})
                return
            name, mime = asset
            self.reply(200, mime, Path(__file__).with_name(name).read_bytes())

        def do_POST(self):
            if (self.headers.get("Origin") != self.origin()
                    or self.headers.get("Host") != urlsplit(self.origin()).netloc):
                self.json_reply(403, {"error": "Request must come from the local demo."})
                return
            if self.path != "/compare":
                self.json_reply(404, {"error": "Page not found."})
                return
            if self.headers.get_content_type() != "application/json":
                self.json_reply(415, {"error": "Expected a JSON request."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    self.json_reply(413, {"error": "Prompt is too large for the local demo."})
                    return
                request = options(json.loads(self.rfile.read(length)))
            except (UnicodeError, ValueError) as exc:
                self.json_reply(400, {"error": str(exc)})
                return
            try:
                result = compare(bundle, *request)
            except ValueError as exc:
                self.json_reply(400, {"error": str(exc)})
            except (OSError, RuntimeError) as exc:
                self.json_reply(503, {"error": str(exc)})
            else:
                self.json_reply(200, result)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
