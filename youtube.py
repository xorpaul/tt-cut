#!/usr/bin/env python3
"""Upload a finished video to YouTube as a private video.

    python youtube.py VIDEO --client client_secret.json --title "..." --description-file text.txt

Needs an OAuth client of type "Desktop app" from a Google Cloud project of
your own with the YouTube Data API v3 switched on (see README). The first
upload opens the browser for the login; the permission (upload only) is kept
in ~/.ttcut_youtube.json. Only the standard library is used.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

TOKEN_FILE = Path.home() / ".ttcut_youtube.json"
SCOPE = "https://www.googleapis.com/auth/youtube.upload"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"
CHUNK = 32 * 1024 * 1024        # must be a multiple of 256 KiB
CATEGORY_SPORTS = "17"
TAGS = ["table tennis", "tischtennis"]


class Cancelled(Exception):
    pass


def load_client(path: Path) -> dict:
    try:
        c = json.loads(Path(path).read_text(encoding="utf-8"))["installed"]
        return {k: c[k] for k in ("client_id", "client_secret", "auth_uri", "token_uri")}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise RuntimeError(f"{path} ist keine Zugangsdatei vom Typ „Desktop-App“ ({type(e).__name__})") from None


def _error_text(e: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(e.read().decode("utf-8", errors="replace"))
        err = body.get("error")
        text = err.get("message") if isinstance(err, dict) else body.get("error_description") or err
    except (ValueError, AttributeError):
        text = e.reason
    return f"{e.code}: {text}"


def _token_request(client: dict, **fields) -> dict:
    data = urllib.parse.urlencode({"client_id": client["client_id"], "client_secret": client["client_secret"],
                                   **fields}).encode()
    with urllib.request.urlopen(urllib.request.Request(client["token_uri"], data=data), timeout=30) as r:
        return json.loads(r.read())


def _save(client: dict, tok: dict) -> None:
    fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)      # readable for the user only
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"client_id": client["client_id"], "refresh_token": tok["refresh_token"]}, f)


def login(client: dict, open_browser=webbrowser.open, timeout: float = 300, cancelled=lambda: False) -> dict:
    """Ask for the permission in the browser; the answer comes to a port on this computer."""
    verifier, state = secrets.token_urlsafe(64), secrets.token_urlsafe(24)
    answer: dict = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            got = {k: x[0] for k, x in urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).items()}
            ok = secrets.compare_digest(got.get("state", "").encode(), state.encode())
            if ok:
                answer.update(got)
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write("<p>Fertig, dieses Fenster kann geschlossen werden.</p>".encode() if ok else b"")

        def log_message(self, *_):
            pass
    with http.server.HTTPServer(("127.0.0.1", 0), Handler) as srv:
        srv.timeout = 0.5
        redirect = f"http://127.0.0.1:{srv.server_port}"
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        open_browser(client["auth_uri"] + "?" + urllib.parse.urlencode({
            "client_id": client["client_id"], "redirect_uri": redirect, "response_type": "code", "scope": SCOPE,
            "state": state, "code_challenge": challenge, "code_challenge_method": "S256",
            "access_type": "offline", "prompt": "consent"}))
        end = time.monotonic() + timeout
        while not answer:
            if cancelled():
                raise Cancelled
            if time.monotonic() > end:
                raise RuntimeError("Anmeldung nicht abgeschlossen (Zeit abgelaufen)")
            srv.handle_request()
    if "code" not in answer:
        raise RuntimeError(f"Anmeldung abgelehnt: {answer.get('error', '?')}")
    tok = _token_request(client, code=answer["code"], code_verifier=verifier, redirect_uri=redirect,
                         grant_type="authorization_code")
    if "refresh_token" not in tok:
        raise RuntimeError("Google hat keine dauerhafte Erlaubnis geschickt")
    _save(client, tok)
    return tok


class Session:
    """A valid access token, renewed in time: large uploads take hours."""

    def __init__(self, client: dict, **login_args):
        self.client, self.login_args = client, login_args
        self.token, self.until, self.refresh = "", 0.0, ""
        try:
            saved = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
            if saved.get("client_id") == client["client_id"]:
                self.refresh = saved["refresh_token"]
        except (OSError, ValueError, KeyError):
            pass

    def access(self) -> str:
        if time.time() < self.until - 300:
            return self.token
        tok = None
        if self.refresh:
            try:
                tok = _token_request(self.client, refresh_token=self.refresh, grant_type="refresh_token")
            except urllib.error.HTTPError as e:
                if e.code not in (400, 401):            # expired or withdrawn: log in again
                    raise
        if tok is None:
            tok = login(self.client, **self.login_args)
            self.refresh = tok["refresh_token"]
        self.token, self.until = tok["access_token"], time.time() + tok.get("expires_in", 3600)
        return self.token


def _received(headers) -> int:
    """Bytes that arrived, from "Range: bytes=0-N"."""
    r = headers.get("Range", "")
    return int(r.rsplit("-", 1)[1]) + 1 if "-" in r else 0


def upload(video: Path, title: str, description: str, client: dict, on_progress=None,
           cancelled=lambda: False, privacy: str = "private", retry_wait: float = 5.0) -> str:
    """Resumable upload; returns the video id. on_progress(sent, total)."""
    title = title.strip()
    if not 0 < len(title) <= 100 or set("<>") & set(title + description):
        raise RuntimeError("Titel: 1 bis 100 Zeichen; < und > sind bei YouTube weder im Titel noch in der Beschreibung erlaubt")
    total = video.stat().st_size
    ses = Session(client, cancelled=cancelled)
    meta = json.dumps({"snippet": {"title": title, "description": description, "tags": TAGS,
                                   "categoryId": CATEGORY_SPORTS},
                       "status": {"privacyStatus": privacy}}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(UPLOAD_URL, data=meta, method="POST", headers={
                "Authorization": f"Bearer {ses.access()}", "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(total), "X-Upload-Content-Type": "video/*"}), timeout=60) as r:
            target = r.headers["Location"]
    except urllib.error.HTTPError as e:
        raise RuntimeError("YouTube nimmt das Video nicht an, " + _error_text(e)) from None

    def put(data: bytes, span: str):
        """(video id or None, bytes received so far)"""
        req = urllib.request.Request(target, data=data, method="PUT", headers={
            "Authorization": f"Bearer {ses.access()}", "Content-Type": "video/*", "Content-Range": f"bytes {span}/{total}"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())["id"], total
        except urllib.error.HTTPError as e:
            if e.code == 308:                            # more please
                return None, _received(e.headers)
            raise
    sent = fails = 0
    ask = False                                          # after an error: ask what has arrived
    with video.open("rb") as f:
        while True:
            if cancelled():
                raise Cancelled
            try:
                if ask:
                    vid, sent = put(b"", "*")
                else:
                    f.seek(sent)
                    data = f.read(CHUNK)
                    vid, now = put(data, f"{sent}-{sent + len(data) - 1}")
                    if now > sent:
                        fails = 0
                    sent = now
                ask = False
                if on_progress:
                    on_progress(sent, total)
                if vid:
                    return vid
            except (OSError, urllib.error.URLError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code < 500:
                    raise RuntimeError("Upload abgebrochen, " + _error_text(e)) from None
                fails += 1
                if fails > 8:
                    raise RuntimeError(f"Upload abgebrochen, Verbindung gestört: {e}") from None
                ask = True
                end = time.monotonic() + min(60.0, retry_wait * fails)
                while time.monotonic() < end and not cancelled():
                    time.sleep(0.2)


def studio_url(video_id: str) -> str:
    return f"https://studio.youtube.com/video/{video_id}/edit"


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload a video to YouTube as a private video")
    ap.add_argument("video", type=Path)
    ap.add_argument("--client", type=Path, required=True, help="client_secret.json of your Google Cloud project")
    ap.add_argument("--title", required=True)
    ap.add_argument("--description-file", type=Path)
    a = ap.parse_args()
    text = a.description_file.read_text(encoding="utf-8") if a.description_file else ""
    try:
        vid = upload(a.video, a.title, text, load_client(a.client),
                     lambda s, t: print(f"\r{s / t:6.1%} von {t / 1e9:.1f} GB", end="", file=sys.stderr))
    except RuntimeError as e:
        sys.exit(str(e))
    print("\n" + studio_url(vid))


if __name__ == "__main__":
    main()
