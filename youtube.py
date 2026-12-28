#!/usr/bin/env python3
"""Upload a finished video to YouTube as a private video.

    python youtube.py VIDEO --client client_secret.json --title "..." --description-file text.txt
    python youtube.py --set-thumbnail LINK --thumbnail picture.jpg --client client_secret.json    (a video that is there already)

Needs an OAuth client of type "Desktop app" from a Google Cloud project of
your own with the YouTube Data API v3 switched on (see README). The first
upload opens the browser for the login; the permission (upload only, or also
the playlists once they are used) is kept in ~/.ttcut_youtube.json. Only the standard library is used.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import json
import os
import re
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
SCOPE_PLAYLISTS = "https://www.googleapis.com/auth/youtube"         # there is no smaller one to add to a playlist
API = "https://www.googleapis.com/youtube/v3/"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"
THUMBNAIL_URL = "https://www.googleapis.com/upload/youtube/v3/thumbnails/set?uploadType=media&videoId="
CHUNK = 32 * 1024 * 1024        # must be a multiple of 256 KiB
PIECE = 16 * 1024               # handed to the connection at once, in between comes the speed limit
CATEGORY_SPORTS = "17"
TAGS = ["table tennis", "tischtennis"]


class Cancelled(Exception):
    pass


def parse_limit(text: str) -> float:
    """"2,5" or "2.5" MB/s as bytes per second; empty is 0, no limit."""
    text = text.strip().replace(",", ".")
    if not text:
        return 0.0
    if not re.fullmatch(r"\d*\.?\d+|\d+\.", text) or float(text) < 0.01:
        raise ValueError("Limit: eine Zahl in MB/s ab 0,01, z. B. 2,5, oder leer für unbegrenzt")
    return float(text) * 1e6


class Speed:
    """Bytes per second over the last seconds."""

    def __init__(self, window: float = 5.0):
        self.window, self.samples = window, []

    def add(self, count: int, at: float) -> None:
        """count: all bytes sent so far, also those that had to be sent again."""
        self.samples.append((at, count))
        while len(self.samples) > 2 and self.samples[1][0] <= at - self.window:
            self.samples.pop(0)

    def value(self, now: float) -> float:
        """0 when nothing was sent during the last seconds."""
        if len(self.samples) < 2 or now - self.samples[-1][0] > self.window:
            return 0.0
        (t0, n0), (t1, n1) = self.samples[0], self.samples[-1]
        return (n1 - n0) / (t1 - t0) if t1 > t0 else 0.0


class _Sender:
    """Hands out the data in pieces, not faster than limit() bytes per second (0: no limit)."""

    def __init__(self, limit, cancelled, report):
        self.limit, self.cancelled, self.report = limit, cancelled, report
        self.count = 0                      # all bytes handed out
        self.due = self.told = 0.0

    def pieces(self, data: bytes, start: int):
        view = memoryview(data)
        for i in range(0, len(view), PIECE):
            piece = view[i:i + PIECE]
            while True:                     # the limit may change while waiting
                if self.cancelled():
                    raise Cancelled
                now, limit = time.monotonic(), self.limit()
                # a little may be caught up, sleeping is not exact on Windows
                ready = max(self.due, now - 0.25) + len(piece) / limit if limit > 0 else now
                if ready <= now:
                    break
                time.sleep(min(0.1, ready - now))
            self.due = ready
            yield piece
            self.count += len(piece)
            now = time.monotonic()
            if now - self.told >= 0.5:
                self.told = now
                self.report(start + i + len(piece), self.count)


def load_client(path: Path) -> dict:
    try:
        c = json.loads(Path(path).read_text(encoding="utf-8"))["installed"]
        return {k: c[k] for k in ("client_id", "client_secret", "auth_uri", "token_uri")}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise RuntimeError(f"{path} ist keine Zugangsdatei vom Typ „Desktop-App“ ({type(e).__name__})") from None


class NoQuota(RuntimeError):
    """The Google Cloud project may not make this call (any more today). Google gives some projects 0 a day for
    everything but uploads, which have a quota of their own: then only YouTube Studio is left."""


def _error(e: urllib.error.HTTPError, before: str = "", hint: str = "") -> RuntimeError:
    """The answer of YouTube as an exception to raise; the hint is for errors other than a used up quota."""
    reason = ""
    try:
        body = json.loads(e.read().decode("utf-8", errors="replace"))
        err = body.get("error")
        text = err.get("message") if isinstance(err, dict) else body.get("error_description") or err
        if isinstance(err, dict):
            reason = " ".join(str(x.get("reason")) for x in err.get("errors") or [])
    except (ValueError, AttributeError):
        text = e.reason
    text = re.sub(r"<[^>]+>", "", str(text))                 # the quota message has a link in it
    if e.code in (403, 429) and ("quotaExceeded" in reason or "dailyLimitExceeded" in reason or "quota" in text.lower()):
        return NoQuota(f"{before}{e.code}: {text} (Tageskontingent des Google-Projekts aufgebraucht oder 0)")
    return RuntimeError(f"{before}{e.code}: {text}" + (f" ({hint})" if hint else ""))


def _token_request(client: dict, **fields) -> dict:
    data = urllib.parse.urlencode({"client_id": client["client_id"], "client_secret": client["client_secret"],
                                   **fields}).encode()
    with urllib.request.urlopen(urllib.request.Request(client["token_uri"], data=data), timeout=30) as r:
        return json.loads(r.read())


def _save(client: dict, tok: dict) -> None:
    fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)      # readable for the user only
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"client_id": client["client_id"], "refresh_token": tok["refresh_token"],
                   "scope": tok.get("scope") or SCOPE}, f)


def login(client: dict, open_browser=webbrowser.open, timeout: float = 300, cancelled=lambda: False,
          scope: str = SCOPE) -> dict:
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
            "client_id": client["client_id"], "redirect_uri": redirect, "response_type": "code", "scope": scope,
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
    if scope not in (tok.get("scope") or scope).split():      # the box was not ticked
        raise RuntimeError("Die Erlaubnis wurde bei der Anmeldung nicht erteilt")
    _save(client, tok)
    return tok


def _saved(client: dict) -> tuple[str, list[str]]:
    """The kept refresh token and what it allows."""
    try:
        saved = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
        if saved.get("client_id") == client["client_id"]:
            return saved["refresh_token"], saved.get("scope", SCOPE).split()
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    return "", []


def playlists_allowed(client: dict) -> bool:
    return SCOPE_PLAYLISTS in _saved(client)[1]


class Session:
    """A valid access token, renewed in time: large uploads take hours."""

    def __init__(self, client: dict, playlists: bool = False, may_login: bool = True, **login_args):
        self.client, self.login_args, self.may_login = client, login_args, may_login
        self.token, self.until = "", 0.0
        self.refresh, scopes = _saved(client)
        if playlists or SCOPE_PLAYLISTS in scopes:       # a new login must not lose the playlists
            login_args["scope"] = SCOPE_PLAYLISTS        # includes the upload
            if SCOPE_PLAYLISTS not in scopes:
                self.refresh = ""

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
            if not self.may_login:
                raise RuntimeError("Anmeldung abgelaufen, bitte „Laden“ klicken")
            tok = login(self.client, **self.login_args)
            self.refresh = tok["refresh_token"]
        self.token, self.until = tok["access_token"], time.time() + tok.get("expires_in", 3600)
        return self.token


def _received(headers) -> int:
    """Bytes that arrived, from "Range: bytes=0-N"."""
    r = headers.get("Range", "")
    return int(r.rsplit("-", 1)[1]) + 1 if "-" in r else 0


def upload(video: Path, title: str, description: str, client: dict, on_progress=None,
           cancelled=lambda: False, privacy: str = "private", retry_wait: float = 5.0,
           limit=lambda: 0.0) -> str:
    """Resumable upload; returns the video id. on_progress(sent, total, count) about twice a second, count
    includes what was sent again. limit(): bytes per second, 0 for no limit; may change during the upload."""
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
        raise _error(e, "YouTube nimmt das Video nicht an, ") from None

    def report(pos: int, count: int):
        if on_progress:
            on_progress(pos, total, count)
    sender = _Sender(limit, cancelled, report)

    def put(data: bytes, span: str, start: int = 0):
        """(video id or None, bytes received so far)"""
        req = urllib.request.Request(target, data=sender.pieces(data, start) if data else data, method="PUT", headers={
            "Authorization": f"Bearer {ses.access()}", "Content-Type": "video/*", "Content-Length": str(len(data)),
            "Content-Range": f"bytes {span}/{total}"})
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
                    vid, now = put(data, f"{sent}-{sent + len(data) - 1}", sent)
                    if now > sent:
                        fails = 0
                    sent = now
                ask = False
                report(sent, sender.count)
                if vid:
                    return vid
            except (OSError, urllib.error.URLError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code < 500:
                    raise _error(e, "Upload abgebrochen, ") from None
                fails += 1
                if fails > 8:
                    raise RuntimeError(f"Upload abgebrochen, Verbindung gestört: {e}") from None
                ask = True
                end = time.monotonic() + min(60.0, retry_wait * fails)
                while time.monotonic() < end and not cancelled():
                    time.sleep(0.2)


def video_id(text: str) -> str:
    """The id of a video from its address on YouTube or in YouTube Studio, or the id itself."""
    text = text.strip()
    found = re.search(r"(?:youtu\.be/|[?&]v=|/video/|/shorts/|/live/|/embed/)([\w-]{11})(?![\w-])", text) or re.fullmatch(r"([\w-]{11})", text)
    if not found:
        raise RuntimeError("Das ist kein Link zu einem YouTube-Video")
    return found.group(1)


THUMBNAIL_HELP = {401: "die Anmeldung gilt nicht mehr, bitte noch einmal versuchen",
                  403: "YouTube erlaubt eigene Vorschaubilder nur bestätigten Kanälen (youtube.com/verify), und das Video muss zum "
                       "angemeldeten Kanal gehören",
                  404: "YouTube kennt das Video (noch) nicht",
                  429: "zu viele Vorschaubilder in kurzer Zeit, bitte später noch einmal versuchen"}


def set_thumbnail(video_id: str, picture: bytes, client: dict, cancelled=lambda: False, waits=(5, 15, 40)) -> None:
    """Set a JPEG or PNG as thumbnail of an uploaded video. YouTube allows it
    only for confirmed channels. Right after the upload the video may not be
    known everywhere yet: what may be better a little later is tried again."""
    kind = "image/png" if picture.startswith(b"\x89PNG") else "image/jpeg"
    ses = Session(client, cancelled=cancelled)
    for wait in (*waits, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    THUMBNAIL_URL + urllib.parse.quote(video_id), data=picture, method="POST",
                    headers={"Authorization": f"Bearer {ses.access()}", "Content-Type": kind}), timeout=120) as r:
                answer = json.loads(r.read() or b"{}")
            if answer.get("items"):
                return
            error = "YouTube hat das Bild nicht bestätigt"
        except urllib.error.HTTPError as e:
            failed = _error(e, hint=THUMBNAIL_HELP.get(e.code, ""))
            if e.code != 404 and e.code < 500:           # will not get better by waiting
                raise failed from None
            error = str(failed)
        except (OSError, ValueError) as e:
            error = f"Verbindung gestört: {e}"
        if wait is None:
            raise RuntimeError(error)
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if cancelled():
                raise Cancelled
            time.sleep(0.2)


def _api(ses: Session, path: str, body: dict | None = None) -> dict:
    try:
        with urllib.request.urlopen(urllib.request.Request(
                API + path, data=json.dumps(body).encode() if body else None,
                headers={"Authorization": f"Bearer {ses.access()}", "Content-Type": "application/json"}), timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise _error(e) from None


def playlists(client: dict, cancelled=lambda: False, may_login: bool = True) -> list[tuple[str, str]]:
    """(id, title) of all playlists of the channel; asks for the permission the first time."""
    ses, out, page = Session(client, playlists=True, may_login=may_login, cancelled=cancelled), [], ""
    while True:
        d = _api(ses, "playlists?part=snippet&mine=true&maxResults=50" + (f"&pageToken={urllib.parse.quote(page)}" if page else ""))
        out += [(x["id"], x["snippet"]["title"]) for x in d.get("items", [])]
        page = d.get("nextPageToken", "")
        if not page:
            return out


def add_to_playlist(video_id: str, playlist_id: str, client: dict, cancelled=lambda: False) -> None:
    _api(Session(client, playlists=True, cancelled=cancelled), "playlistItems?part=snippet", {
        "snippet": {"playlistId": playlist_id, "resourceId": {"kind": "youtube#video", "videoId": video_id}}})


def studio_url(video_id: str) -> str:
    return f"https://studio.youtube.com/video/{video_id}/edit"


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload a video to YouTube as a private video")
    ap.add_argument("video", type=Path, nargs="?")
    ap.add_argument("--client", type=Path, required=True, help="client_secret.json of your Google Cloud project")
    ap.add_argument("--title")
    ap.add_argument("--description-file", type=Path)
    ap.add_argument("--thumbnail", type=Path, help="JPEG or PNG, 1280x720")
    ap.add_argument("--limit", default="", metavar="MB/s", help="upload not faster than this, e.g. 2.5")
    ap.add_argument("--set-thumbnail", metavar="LINK", help="only set --thumbnail for this video on YouTube (its address or id)")
    a = ap.parse_args()
    if a.set_thumbnail and not a.thumbnail:
        ap.error("--set-thumbnail needs --thumbnail")
    if not a.set_thumbnail and not (a.video and a.title):
        ap.error("VIDEO and --title are needed for an upload")
    if a.thumbnail and not a.thumbnail.is_file():
        sys.exit(f"{a.thumbnail} not found")
    if a.set_thumbnail:
        try:
            vid = video_id(a.set_thumbnail)
            set_thumbnail(vid, a.thumbnail.read_bytes(), load_client(a.client))
        except (RuntimeError, OSError) as e:
            sys.exit(f"Vorschaubild nicht gesetzt: {e}")
        print("Vorschaubild gesetzt: " + studio_url(vid))
        return
    try:
        limit = parse_limit(a.limit)
    except ValueError as e:
        ap.error(str(e))
    text = a.description_file.read_text(encoding="utf-8") if a.description_file else ""
    speed = Speed()

    def progress(sent, total, count):
        now = time.monotonic()
        speed.add(count, now)
        print(f"\r{sent / total:6.1%} von {total / 1e9:.1f} GB, {speed.value(now) / 1e6:.1f} MB/s   ", end="", file=sys.stderr)
    try:
        vid = upload(a.video, a.title, text, load_client(a.client), progress, limit=lambda: limit)
    except RuntimeError as e:
        sys.exit(str(e))
    if a.thumbnail:
        try:
            set_thumbnail(vid, a.thumbnail.read_bytes(), load_client(a.client))
            print("\nVorschaubild gesetzt", file=sys.stderr)
        except (RuntimeError, OSError) as e:             # the video is there all the same
            print(f"\nVorschaubild nicht gesetzt: {e}", file=sys.stderr)
    print("\n" + studio_url(vid))


if __name__ == "__main__":
    main()
