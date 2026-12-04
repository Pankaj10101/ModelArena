"""ModelArena Live: ask your own questions one by one, see every model's answer side by side,
rate them, and get the averages at the end.

Run:   python app.py
Then the browser opens by itself (http://127.0.0.1:8765).
Your API keys stay on your laptop: the browser talks only to this small local server.
"""
import csv
import json
import socket
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

from dotenv import load_dotenv

import arena

load_dotenv(arena.HERE / ".env")
SETTINGS = arena.load_settings()
RUN = SETTINGS["run"]
MODELS = {m["label"]: m for m in SETTINGS["models"]}
_clients, _lock = {}, threading.Lock()


def ollama_running():
    try:
        with urlopen("http://localhost:11434/api/tags", timeout=1.5):
            return True
    except Exception:
        return False


def model_status(m):
    p = m["provider"]
    if p not in arena.KEY_FOR:
        return False, f"Unknown provider '{p}' in settings.toml"
    if p == "ollama":
        return (True, "") if ollama_running() else (False, "Ollama is not running. Open the Ollama app.")
    if not arena.has_key(p):
        return False, f"Add {arena.KEY_FOR[p]} to your .env file"
    return True, ""


def client_for(provider):
    with _lock:
        if provider not in _clients:
            _clients[provider] = arena.make_client(provider, RUN["timeout_seconds"])
        return _clients[provider]


def read_text(name):
    p = arena.HERE / name
    return p.read_text(encoding="utf-8") if p.exists() else ""


def sample_questions():
    p = arena.HERE / RUN["questions_file"]
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig", newline="") as f:
        return [q["question"] for q in csv.DictReader(f)]


def api_setup():
    models = []
    for m in SETTINGS["models"]:
        ok, why = model_status(m)
        models.append({"label": m["label"], "provider": m["provider"], "model": m["model"],
                       "price_in": m.get("price_in", 0), "price_out": m.get("price_out", 0),
                       "ready": ok, "why": why})
    return {"models": models, "context": read_text(RUN["system_prompt_file"]),
            "samples": sample_questions(), "rate": float(RUN["usd_to_inr"])}


def api_ask(body):
    m = MODELS.get(body.get("label"))
    if not m:
        return {"error": "Unknown model"}
    question = (body.get("question") or "").strip()
    system = (body.get("system") or "").strip() or read_text(RUN["system_prompt_file"])
    t = time.perf_counter()
    try:
        text, tin, tout = arena.ask(client_for(m["provider"]), m, system, question)
        usd = arena.cost_usd(m, tin, tout)
        return {"answer": text, "latency": round(time.perf_counter() - t, 2), "tokens_in": tin,
                "tokens_out": tout, "cost_usd": usd, "cost_inr": usd * float(RUN["usd_to_inr"]), "error": ""}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:300]}", "latency": round(time.perf_counter() - t, 2)}


def api_save(body):
    out_dir = arena.HERE / RUN["results_folder"]
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"live_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=arena.RESULT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in body.get("rows", []):
            w.writerow(r)
    return {"saved": str(path.relative_to(arena.HERE))}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, data, ctype="application/json; charset=utf-8"):
        raw = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (arena.HERE / "app.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/setup":
            self._send(200, api_setup())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "bad JSON"})
        routes = {"/api/ask": api_ask, "/api/save": api_save}
        if self.path in routes:
            self._send(200, routes[self.path](body))
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, *args):
        pass  # keep the terminal clean


def free_port(start=8765):
    for port in range(start, start + 20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("No free port found between 8765 and 8784.")


def main():
    port = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"ModelArena Live is running at {url}")
    print("Keep this window open. Press Ctrl+C to stop.")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
