"""Share the dashboard's data, read-only, with the public page while the dashboard runs.

  1. A second small server offers one thing: the current data as JSON. No buttons, no files.
  2. cloudflared gives it a temporary public address.
  3. The address goes into live.json on the repository's "live" branch, where the page looks for it.

Every visitor gets the same stored copy, so visitors never cause extra requests to the NBA.
Used by: python src/dashboard.py --share
"""
import atexit
import base64
import json
import re
import secrets
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO, BRANCH = "TommyGhaly/nba_prediction_model", "live"
PAGE_ORIGIN = "https://tommyghaly.github.io"
PORT = 8770
PRIVATE = ("error", "live_error", "stage", "record", "scores", "auto", "changes")  # stays on this computer


def public_copy(state, key):
    """What visitors may see: the games, and when the numbers were made."""
    return {**{k: v for k, v in state.items() if k not in PRIVATE}, "key": key}


class Feed:
    def __init__(self, board):
        self.board, self.key = board, secrets.token_hex(16)
        self.body, self.asked, self.tunnel, self.server, self.closed = None, time.time(), None, None, False

    def refresh(self):
        """Keep the stored copy fresh: every few seconds with visitors, once a minute without."""
        made = 0.0
        while not self.closed:
            wanted = 4 if time.time() - self.asked < 90 else 60
            if time.time() - made >= wanted:
                try:
                    state = self.board.state()
                    if state["games"] and not (self.board.stage and self.board.context is None):
                        self.body = json.dumps(public_copy(state, self.key), allow_nan=False).encode()
                except Exception as e:
                    print(f"public feed not updated ({type(e).__name__})", flush=True)
                made = time.time()
            time.sleep(1)

    def start(self, tunnel=True):
        feed = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 10

            def answer(self, code, body=b""):
                self.send_response(code)
                for k, v in (("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(body))),
                             ("Access-Control-Allow-Origin", PAGE_ORIGIN), ("Cache-Control", "public, max-age=3"),
                             ("X-Content-Type-Options", "nosniff")):
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_GET(self):
                if self.path.split("?")[0] != "/state.json":
                    return self.answer(404)
                feed.asked = time.time()
                self.answer(200, feed.body) if feed.body else self.answer(503)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self.refresh, daemon=True).start()
        if tunnel:
            atexit.register(self.close)
            threading.Thread(target=self.open_tunnel, daemon=True).start()

    def open_tunnel(self):
        """Run cloudflared and publish its address. Start it again if it stops."""
        while not self.closed:
            try:
                self.tunnel = subprocess.Popen(
                    ["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            except FileNotFoundError:
                return print("Sharing is off: cloudflared is not installed (brew install cloudflared).", flush=True)
            url = None
            for line in self.tunnel.stderr:
                found = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                if found and not url:
                    url = found[0]
                elif url and "Registered tunnel connection" in line:
                    self.publish(url)
                    url = None
            self.tunnel.wait()
            if not self.closed:
                print("The public link dropped. Trying again in a minute.", flush=True)
                time.sleep(60)

    def publish(self, url):
        """Tell the public page where the feed is, or that it is off (url=None)."""
        until = datetime.now(timezone.utc) + timedelta(hours=14)
        content = {"url": url, "key": self.key if url else None, "until": until.strftime("%Y-%m-%dT%H:%M:%SZ") if url else None}
        try:
            write_file("live.json", json.dumps(content))
            print(f"Public page: {'live' if url else 'back to the demo'}", flush=True)
        except Exception as e:
            print(f"Could not update the public page ({type(e).__name__}).", flush=True)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.tunnel and self.tunnel.poll() is None:
            self.tunnel.terminate()
        self.publish(None)


def gh(*args, data=None):
    r = subprocess.run(["gh", "api", *args, *(["--input", "-"] if data else [])], input=json.dumps(data) if data else None,
                       capture_output=True, text=True, timeout=30)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[:200])
    return json.loads(r.stdout) if r.stdout.strip() else {}


def write_file(name, text):
    """Replace one file on the live branch, making the branch the first time."""
    base = f"repos/{REPO}"
    try:
        gh(f"{base}/git/ref/heads/{BRANCH}")
    except RuntimeError:
        blob = gh(f"{base}/git/trees", data={"tree": [{"path": name, "mode": "100644", "type": "blob", "content": text}]})
        commit = gh(f"{base}/git/commits", data={"message": "Live page address", "tree": blob["sha"], "parents": []})
        gh(f"{base}/git/refs", data={"ref": f"refs/heads/{BRANCH}", "sha": commit["sha"]})
        return
    old = gh(f"{base}/contents/{name}?ref={BRANCH}")
    gh("-X", "PUT", f"{base}/contents/{name}", data={"message": "Update live page address", "branch": BRANCH, "sha": old["sha"],
                                                    "content": base64.b64encode(text.encode()).decode()})
