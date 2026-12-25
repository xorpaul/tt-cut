#!/usr/bin/env python3
"""Local web page to correct the detected rallies ("Schnitt pruefen").

Used by `ttcut.py review`. Serves one page on 127.0.0.1 with a small copy of
each video (browsers cannot play or seek 4K camera files smoothly), a timeline
with the detected rallies and keys to correct them. Only the standard library
and ffmpeg are needed; nothing leaves the computer. Every request needs the
random token from the start address.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW


def proxy_path(video: Path) -> Path:
    return video.with_suffix(".ttcut.proxy1080.mp4")


class Proxies:
    """Makes the small copies one after the other in the background, the
    video being looked at first."""

    def __init__(self, items: list[dict], hwaccel: list[str]):
        self.items, self.hwaccel = items, hwaccel
        self.progress = [1.0 if proxy_path(it["path"]).exists() else 0.0 for it in items]
        self.errors = [""] * len(items)
        self.wanted = 0
        self.proc: subprocess.Popen | None = None
        self.stopped = False
        threading.Thread(target=self.work, daemon=True).start()

    def work(self) -> None:
        while not self.stopped:
            todo = [i for i in range(len(self.items)) if self.progress[i] < 1 and not self.errors[i]]
            if not todo:
                return
            i = self.wanted if self.wanted in todo else todo[0]
            err = self.encode(i, self.hwaccel)
            if err and self.hwaccel and not self.stopped:
                err = self.encode(i, [])             # hardware decoding failed: use the CPU
            if err and not self.stopped:
                self.errors[i] = err
                print(f"{self.items[i]['name']}: small copy failed: {err}", file=sys.stderr)

    def encode(self, i: int, hwaccel: list[str]) -> str:
        video, dur = self.items[i]["path"], self.items[i]["duration"]
        out = proxy_path(video)
        part = out.with_name(out.name + ".part")
        print(f"kleine Kopie von {video.name} …", file=sys.stderr)
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-progress", "pipe:1", *hwaccel, "-i", str(video),
               "-map", "0:v:0", "-map", "0:a:0?", "-vf", "scale='min(1920,iw)':-2,format=yuv420p", "-fpsmax", "60",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "25", "-g", "30", "-c:a", "aac", "-b:a", "96k",
               "-ac", "2", "-movflags", "+faststart", "-f", "mp4", str(part)]
        tail: list[str] = []
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         errors="replace", **NO_WINDOW)
            for line in self.proc.stdout:
                m = re.match(r"out_time_us=(\d+)", line)
                if m:
                    self.progress[i] = min(0.99, int(m.group(1)) / 1e6 / max(dur, 0.1))
                elif not re.match(r"\w+=", line):
                    tail = [*tail[-3:], line.strip()]
            rc = self.proc.wait()
        except OSError as e:
            rc, tail = 1, [str(e)]
        if rc == 0:
            os.replace(part, out)
            video.with_suffix(".ttcut.proxy.mp4").unlink(missing_ok=True)   # 540p copy of older versions
            self.progress[i] = 1.0
            return ""
        part.unlink(missing_ok=True)
        self.progress[i] = 0.0
        return " ".join(tail) or f"ffmpeg code {rc}"

    def stop(self) -> None:
        self.stopped = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()


def clean_rallies(raw, duration: float) -> list[tuple[float, float, bool]]:
    """Sorted, inside the video, not overlapping; raises ValueError on nonsense."""
    out: list[tuple[float, float, bool]] = []
    for a, b, let in sorted((float(r[0]), float(r[1]), len(r) > 2 and bool(r[2])) for r in raw):
        if not (a == a and b == b):
            raise ValueError("not a number")
        a, b = max(0.0, a, out[-1][1] if out else 0.0), min(duration, b)
        if b - a >= 0.1:
            out.append((round(a, 2), round(b, 2), let))
    return out


def serve(items: list[dict], save, hwaccel: list[str], open_browser: bool = True, port: int = 0) -> str:
    """Run the page until the user is finished; returns 'cut' or 'close'.
    save(index, rallies, done) stores the corrections of one video."""
    token = secrets.token_urlsafe(16)
    proxies = Proxies(items, hwaccel)
    result = {"action": "close"}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def allowed(self, url) -> bool:
            ok = secrets.compare_digest(parse_qs(url.query).get("k", [""])[0].encode(), token.encode())
            if not ok:
                self.reply(403, b"forbidden", "text/plain")
            return ok

        def reply(self, code: int, body: bytes, ctype: str = "application/json", headers=()) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def json(self, data, code: int = 200) -> None:
            self.reply(code, json.dumps(data, ensure_ascii=False).encode())

        def do_GET(self):
            url = urlparse(self.path)
            if not self.allowed(url):
                return
            if url.path == "/":
                self.reply(200, PAGE.encode(), "text/html; charset=utf-8")
            elif url.path == "/state":
                self.json([{k: v for k, v in it.items() if k != "path"} for it in items])
            elif url.path == "/progress":
                want = parse_qs(url.query).get("want", ["0"])[0]
                if want.isdigit() and int(want) < len(items):
                    proxies.wanted = int(want)
                self.json({"progress": proxies.progress, "errors": proxies.errors})
            elif m := re.fullmatch(r"/video/(\d+)", url.path):
                i = int(m.group(1))
                if i < len(items) and proxy_path(items[i]["path"]).exists():
                    self.video(proxy_path(items[i]["path"]))
                else:
                    self.reply(404, b"", "text/plain")
            else:
                self.reply(404, b"", "text/plain")

        def video(self, path: Path) -> None:
            size = path.stat().st_size
            start, end, code = 0, size - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m and (m.group(1) or m.group(2)):
                code = 206
                if m.group(1):
                    start = int(m.group(1))
                    end = min(size - 1, int(m.group(2))) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
                if start > end:
                    self.reply(416, b"", "text/plain", [("Content-Range", f"bytes */{size}")])
                    return
            self.send_response(code)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0 and (buf := f.read(min(1 << 18, left))):
                        self.wfile.write(buf)
                        left -= len(buf)
            except (ConnectionError, TimeoutError):
                self.close_connection = True          # the player jumped somewhere else

        def do_POST(self):
            url = urlparse(self.path)
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not self.allowed(url):
                return
            try:
                data = json.loads(body)
                if url.path == "/save":
                    i = int(data["video"])
                    if not 0 <= i < len(items):
                        raise ValueError("no such video")
                    rallies = clean_rallies(data["rallies"], items[i]["duration"])
                    with lock:
                        save(i, rallies, bool(data["done"]))
                        items[i].update(rallies=rallies, done=bool(data["done"]))
                    self.json({"ok": True})
                elif url.path == "/finish":
                    result["action"] = "cut" if data.get("cut") else "close"
                    self.json({"ok": True})
                    threading.Thread(target=server.shutdown, daemon=True).start()
                else:
                    self.reply(404, b"", "text/plain")
            except (ValueError, KeyError, TypeError, IndexError) as e:
                self.json({"error": f"ungültige Daten: {e}"}, 400)
            except OSError as e:
                self.json({"error": str(e)}, 500)

    class Server(ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            if not isinstance(sys.exc_info()[1], ConnectionError):   # the browser hanging up is normal
                super().handle_error(request, client_address)

    server = Server(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    address = f"http://127.0.0.1:{server.server_port}/?k={token}"
    print(f"Schnitt prüfen: {address}", flush=True)
    if open_browser:
        webbrowser.open(address)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        proxies.stop()
        server.server_close()
    return result["action"]


PAGE = r"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8"><title>Schnitt prüfen</title>
<style>
:root{--bg:#17191c;--panel:#22252a;--line:#3a3f47;--fg:#e8e8e6;--mut:#a2a8b0;--ral:#3f9b6c;--sel:#e0a93b;--head:#f2f2f2;--warn:#e07a5f;--let:#7d8fb3}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 "Segoe UI",system-ui,sans-serif;height:100vh;display:flex;flex-direction:column}
button{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:5px 10px;font:inherit;cursor:pointer}
button:hover{border-color:var(--mut)} button:focus-visible{outline:2px solid var(--sel)}
button.main{background:#2c6b4a;border-color:var(--ral)}
kbd{background:#0e0f11;border:1px solid var(--line);border-radius:3px;padding:0 5px;font:12px Consolas,monospace;margin-right:3px}
header,.bar{display:flex;gap:8px;align-items:center;padding:8px 12px;flex-wrap:wrap}
#tabs{display:flex;gap:6px;flex:1;flex-wrap:wrap} #tabs button.on{border-color:var(--sel)}
main{flex:1;min-height:0;display:flex;gap:12px;padding:0 12px}
#stage{flex:1;min-width:0;position:relative;background:#000;display:flex;align-items:center;justify-content:center}
video{width:100%;height:100%;object-fit:contain}
#wait{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:#000c;text-align:center;padding:20px}
aside{width:270px;overflow:auto;background:var(--panel);padding:10px 12px;border-radius:5px}
aside h2{font-size:13px;margin:10px 0 4px;color:var(--mut);font-weight:600} aside h2:first-child{margin-top:0}
.keys div{display:flex;justify-content:space-between;gap:8px;margin:3px 0}
#spots button{display:block;width:100%;text-align:left;margin:3px 0;padding:3px 8px;font-size:13px}
canvas{display:block;width:100%;background:var(--panel);border-radius:4px;touch-action:none}
#lines{padding:8px 12px 0} #zoom{height:96px;margin-top:6px} #all{height:34px;cursor:pointer}
#count.off{color:var(--warn)} #msg{color:var(--mut)} #msg.err{color:var(--warn);font-weight:600}
#time{font:15px Consolas,monospace;min-width:110px} .grow{flex:1}
</style></head><body>
<header><div id="tabs"></div>
<button id="close">Schließen ohne Schneiden</button><button id="cut" class="main">Fertig, Video schneiden</button></header>
<main><div id="stage"><video id="v" preload="auto"></video><div id="wait"></div></div>
<aside><h2>Tasten</h2><div class="keys">
<div><span>Abspielen / Pause</span><span><kbd>Leer</kbd></span></div>
<div><span>1 s zurück / vor</span><span><kbd>←</kbd><kbd>→</kbd></span></div>
<div><span>Fein (0,1 s)</span><span><kbd>Umschalt</kbd>+<kbd>←</kbd><kbd>→</kbd></span></div>
<div><span>Voriger / nächster Schnitt</span><span><kbd>P</kbd><kbd>N</kbd></span></div>
<div><span>Ballwechsel beginnt hier</span><span><kbd>A</kbd></span></div>
<div><span>Ballwechsel geht bis hier</span><span><kbd>E</kbd></span></div>
<div><span>Neuer Ballwechsel ab hier</span><span><kbd>I</kbd></span></div>
<div><span>Hier teilen</span><span><kbd>T</kbd></span></div>
<div><span>Netzangabe (nicht schneiden)</span><span><kbd>L</kbd></span></div>
<div><span>Markierten löschen</span><span><kbd>Entf</kbd></span></div>
<div><span>Rückgängig</span><span><kbd>Strg</kbd>+<kbd>Z</kbd></span></div>
<div><span>Pausen überspringen</span><span><kbd>V</kbd></span></div>
<div><span>Tempo 1× / 1,5× / 2×</span><span><kbd>S</kbd></span></div></div>
<h2>Stellen zum Anschauen</h2><div id="spots"></div></aside></main>
<div id="lines"><canvas id="all"></canvas><canvas id="zoom"></canvas></div>
<div class="bar"><span id="time"></span><button id="play">Abspielen</button><button id="skip">Pausen überspringen: aus</button>
<button id="rate">1×</button><span id="count"></span><span class="grow"></span><span id="msg"></span>
<button id="reset">Auf Erkennung zurücksetzen</button>
<label><input type="checkbox" id="done"> Video ist geprüft (zum Lernen verwenden)</label></div>
<script>
"use strict";
const $=id=>document.getElementById(id), K=new URLSearchParams(location.search).get("k"), v=$("v");
const api=(p,q="")=>p+"?k="+encodeURIComponent(K)+q;
let vids=[],n=-1,sel=-1,ready=[],skip=false,drag=null,timer=null,pending=new Map(),closed=false;
const W=()=>vids[n], R=()=>W().rallies, SPAN=30;
const fmt=t=>Math.floor(t/60)+":"+(t%60).toFixed(1).padStart(4,"0");
function say(t,err){$("msg").textContent=t;$("msg").className=err?"err":""}
function clamp(x,a,b){return Math.max(a,Math.min(b,x))}
function at(t){return R().findIndex(r=>r[0]<=t&&t<=r[1])}
function remember(){W().undo.push(JSON.stringify(R()));if(W().undo.length>200)W().undo.shift()}
function changed(){const r=R()[sel];R().sort((a,b)=>a[0]-b[0]);sel=R().indexOf(r);queueSave();info()}
function queueSave(){pending.set(n,true);clearTimeout(timer);timer=setTimeout(()=>flush(),400);say("speichert …")}
let chain=Promise.resolve();
function flush(){clearTimeout(timer);const todo=[...pending.keys()];pending.clear();
  chain=chain.then(async()=>{let ok=true;for(const i of todo){try{
    const a=await fetch(api("/save"),{method:"POST",body:JSON.stringify({video:i,rallies:vids[i].rallies,done:vids[i].done})});
    if(!a.ok)throw new Error((await a.json()).error||a.status)}
    catch(e){ok=false;pending.set(i,true);say("Nicht gespeichert: "+e.message,true)}}
    if(ok&&todo.length&&!pending.size)say("gespeichert");return ok&&!pending.size});return chain}
const num=w=>w.rallies.filter(r=>!r[2]).length;
function info(){const c=num(W()),p=W().points,l=R().length-c;$("count").textContent=c+" Ballwechsel"+(p==null?"":" / "+p+" Punkte")+(l?" + "+l+(l>1?" Netzangaben":" Netzangabe"):"");
  $("count").className=p!=null&&c!==p?"off":"";$("done").checked=W().done;tabs()}
function tabs(){$("tabs").replaceChildren(...vids.map((w,i)=>{const b=document.createElement("button");
  b.textContent=(w.done?"✓ ":"")+w.name+(w.points!=null&&w.points!==num(w)?"  ("+num(w)+"/"+w.points+")":"");
  b.className=i===n?"on":"";b.onclick=()=>open_(i);return b}))}
function open_(i){n=i;sel=-1;v.pause();v.removeAttribute("src");v.load();v.dataset.i="";
  $("spots").replaceChildren(...W().doubtful.map(d=>{const b=document.createElement("button");
    b.textContent=fmt(d.t)+"  "+d.why;b.onclick=()=>{seek(d.t-1.5);v.play()};return b}));
  if(!W().doubtful.length)$("spots").textContent="keine";
  info();progress()}
async function progress(){if(closed)return;try{const a=await(await fetch(api("/progress","&want="+n))).json();ready=a.progress;
  const w=$("wait");
  if(ready[n]>=1){w.style.display="none";if(v.dataset.i!==String(n)){v.dataset.i=n;v.src=api("/video/"+n)}}
  else{w.style.display="flex";w.textContent=a.errors[n]?"Kleine Kopie fehlgeschlagen: "+a.errors[n]:
    "Kleine Kopie zum Ansehen wird erstellt: "+Math.round(ready[n]*100)+" % (nur beim ersten Mal)"}
  }catch(e){say("Keine Verbindung zu ttcut. Läuft das Programm noch?",true)}}
setInterval(()=>{if(n>=0&&!(ready[n]>=1))progress()},1000);
function seek(t){v.currentTime=clamp(t,0,W().duration-0.05)}
function toggle(){v.paused?v.play().catch(()=>{}):v.pause()}
function jump(dir){const e=R().flatMap(r=>[r[0],r[1]]),t=v.currentTime+1.5;
  const x=dir>0?e.find(b=>b>t+0.3):e.filter(b=>b<t-0.8).pop();if(x!=null){seek(x-1.5);v.play().catch(()=>{})}}
function setStart(){const t=v.currentTime;let i=at(t);if(i<0)i=R().findIndex(r=>r[0]>t);if(i<0)return say("Hier folgt kein Ballwechsel. Mit I einfügen.");
  if(R()[i][1]-t<0.3)return say("Zu nah am Ende dieses Ballwechsels.");remember();sel=i;R()[i][0]=t;changed()}
function setEnd(){const t=v.currentTime;let i=-1;R().forEach((r,k)=>{if(r[0]<t)i=k});if(i<0)return say("Davor ist kein Ballwechsel. Mit I einfügen.");
  if(t-R()[i][0]<0.3)return;remember();sel=i;R()[i][1]=t;changed()}
function insert(){const t=v.currentTime;if(at(t)>=0)return say("Hier ist schon ein Ballwechsel. Mit T teilen.");
  const nx=R().find(r=>r[0]>t),e=Math.min(t+5,nx?nx[0]:W().duration);if(e-t<0.3)return;
  remember();const r=[t,e];R().push(r);sel=R().length-1;changed();say("Eingefügt. Weiterspielen und am Ende E drücken.")}
function split(){const t=v.currentTime,i=at(t);if(i<0||t-R()[i][0]<0.3||R()[i][1]-t<0.3)return;
  remember();const e=R()[i][1];R()[i][1]=t;R().splice(i+1,0,[t,e,R()[i][2]]);sel=i+1;changed();
  say("Geteilt. Zum Anfang des zweiten Ballwechsels gehen und A drücken.")}
function letServe(){const t=v.currentTime,i=sel>=0&&R()[sel][0]<=t&&t<=R()[sel][1]?sel:at(t)>=0?at(t):sel;
  if(i<0)return say("Hier ist kein Ballwechsel.");remember();sel=i;R()[i][2]=!R()[i][2];changed()}
function del(){const i=sel>=0?sel:at(v.currentTime);if(i<0)return;remember();R().splice(i,1);sel=-1;changed()}
function undo(){const u=W().undo.pop();if(u){W().rallies=JSON.parse(u);sel=-1;changed()}}
function setSkip(){skip=!skip;$("skip").textContent="Pausen überspringen: "+(skip?"an":"aus")}
function rate(){const s=[1,1.5,2];v.defaultPlaybackRate=v.playbackRate=s[(s.indexOf(v.playbackRate)+1)%3];$("rate").textContent=String(v.playbackRate).replace(".",",")+"×"}
document.addEventListener("keydown",e=>{if(n<0||closed)return;const k=e.key.toLowerCase();
  if((e.ctrlKey||e.metaKey)&&k==="z"){e.preventDefault();return undo()} if(e.ctrlKey||e.metaKey||e.altKey)return;
  const f={" ":toggle,arrowleft:()=>seek(v.currentTime-(e.shiftKey?.1:1)),arrowright:()=>seek(v.currentTime+(e.shiftKey?.1:1)),
    n:()=>jump(1),p:()=>jump(-1),a:setStart,e:setEnd,i:insert,t:split,l:letServe,delete:del,backspace:del,v:setSkip,s:rate}[k];
  if(f){e.preventDefault();if(document.activeElement)document.activeElement.blur();f()}});
$("play").onclick=toggle;$("skip").onclick=setSkip;$("rate").onclick=rate;v.onclick=toggle;
v.onplay=()=>$("play").textContent="Pause";v.onpause=()=>$("play").textContent="Abspielen";
$("done").onchange=()=>{W().done=$("done").checked;queueSave();tabs()};
$("reset").onclick=()=>{if(confirm("Alle Korrekturen in diesem Video verwerfen? (Mit Strg+Z rückgängig)")){remember();W().rallies=W().detected.map(r=>[...r]);sel=-1;changed()}};
async function finish(cut){if(cut){const open=vids.filter(w=>!w.done).length;
    if(open&&!confirm(open+" Video(s) sind nicht als geprüft markiert. Trotzdem schneiden?"))return}
  if(!await flush())return;
  try{await fetch(api("/finish"),{method:"POST",body:JSON.stringify({cut})})}catch(e){}
  closed=true;v.pause();const p=document.createElement("p");p.style.margin="40px";
  p.textContent=cut?"Gespeichert. ttcut schneidet jetzt das Video, dieses Fenster kann zu.":"Gespeichert. Dieses Fenster kann zu.";
  document.body.replaceChildren(p)}
$("cut").onclick=()=>finish(true);$("close").onclick=()=>finish(false);
addEventListener("beforeunload",e=>{if(pending.size&&!closed)e.preventDefault()});

const css=getComputedStyle(document.documentElement),C=x=>css.getPropertyValue(x).trim();
const col={ral:C("--ral"),sel:C("--sel"),head:C("--head"),mut:C("--mut"),line:C("--line"),warn:C("--warn"),let:C("--let")};
function fit(c){const r=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;if(c.width!==Math.round(w*r)||c.height!==Math.round(h*r)){c.width=Math.round(w*r);c.height=Math.round(h*r)}
  const g=c.getContext("2d");g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,w,h);return[g,w,h]}
let left=0;
function draw(){requestAnimationFrame(draw);if(n<0||closed)return;const t=v.currentTime,d=W().duration;
  if(skip&&!v.paused&&!v.seeking&&!R().some(r=>!r[2]&&r[0]<=t&&t<=r[1])){const nx=R().find(r=>!r[2]&&r[0]>t);if(nx)v.currentTime=nx[0]+.01;else v.pause()}
  $("time").textContent=fmt(t)+" / "+fmt(d);
  let[g,w,h]=fit($("all"));
  R().forEach((r,i)=>{g.fillStyle=i===sel?col.sel:r[2]?col.let:col.ral;g.fillRect(r[0]/d*w,6,Math.max(2,(r[1]-r[0])/d*w),h-12)});
  g.fillStyle=col.warn;W().doubtful.forEach(q=>g.fillRect(q.t/d*w-1,0,3,5));
  if(!drag)left=clamp(t-SPAN/2,0,Math.max(0,d-SPAN));
  g.strokeStyle=col.mut;g.strokeRect(left/d*w,1,SPAN/d*w,h-2);g.fillStyle=col.head;g.fillRect(t/d*w-1,0,2,h);
  [g,w,h]=fit($("zoom"));const X=s=>(s-left)/SPAN*w;
  g.font="11px Consolas,monospace";g.fillStyle=col.mut;
  for(let s=Math.ceil(left/5)*5;s<=left+SPAN;s+=5){g.fillStyle=col.line;g.fillRect(X(s),0,1,h);g.fillStyle=col.mut;g.fillText(fmt(s).split(".")[0],X(s)+4,h-5)}
  R().forEach((r,i)=>{if(r[1]<left||r[0]>left+SPAN)return;const x=X(r[0]),b=X(r[1]);
    g.fillStyle=i===sel?col.sel:r[2]?col.let:col.ral;g.globalAlpha=.55;g.fillRect(x,14,b-x,h-34);g.globalAlpha=1;
    g.fillRect(x,14,4,h-34);g.fillRect(b-4,14,4,h-34);g.fillStyle=col.head;g.fillText(i+1+"  "+(r[1]-r[0]).toFixed(1)+" s"+(r[2]?"  Netzangabe":""),x+9,28)});
  g.strokeStyle=col.mut;g.beginPath();let on=false;
  for(const[s,p]of W().scores)if(s>=left-1&&s<=left+SPAN+1){const y=h-22-p*(h-40);on?g.lineTo(X(s),y):g.moveTo(X(s),y);on=true}g.stroke();
  g.fillStyle=col.head;g.fillRect(X(t)-1,0,2,h)}
const zt=e=>left+(e.offsetX/$("zoom").clientWidth)*SPAN;
function edge(e){const px=$("zoom").clientWidth/SPAN,t=zt(e);let best=null;
  R().forEach((r,i)=>[0,1].forEach(k=>{const dist=Math.abs(r[k]-t)*px;if(dist<9&&(!best||dist<best.dist))best={i,k,dist}}));
  if(best){const o=R()[best.i+1];if(best.k===1&&o&&o[0]===R()[best.i][1]&&t>o[0])best={i:best.i+1,k:0}}return best}
$("zoom").onpointerdown=e=>{if(n<0)return;const b=edge(e),t=zt(e);$("zoom").setPointerCapture(e.pointerId);
  if(b){v.pause();remember();sel=b.i;drag={...b,moved:false}}else{sel=at(t);seek(t)}};
$("zoom").onpointermove=e=>{if(n<0)return;if(!drag){$("zoom").style.cursor=edge(e)?"ew-resize":"pointer";return}
  const r=R(),i=drag.i,t=zt(e);drag.moved=true;
  r[i][drag.k]=drag.k===0?clamp(t,i?r[i-1][1]:0,r[i][1]-.3):clamp(t,r[i][0]+.3,i+1<r.length?r[i+1][0]:W().duration);seek(r[i][drag.k])};
$("zoom").onpointerup=$("zoom").onpointercancel=()=>{if(!drag)return;const m=drag.moved;drag=null;m?changed():W().undo.pop()};
$("all").onpointerdown=e=>{if(n>=0)seek(e.offsetX/$("all").clientWidth*W().duration)};
fetch(api("/state")).then(a=>a.json()).then(d=>{vids=d;vids.forEach(w=>w.undo=[]);open_(0);draw()}).catch(e=>say("Laden fehlgeschlagen: "+e.message,true));
</script></body></html>
"""
