# -*- coding: utf-8 -*-
"""本地网页界面：只用标准库（http.server），不装任何第三方包。

启动：
    python -m afs.web.server          # 或者双击 启动.bat
然后浏览器打开 http://127.0.0.1:8765

接口（都返回 JSON）：
    GET  /api/meta                  动作、机位、样例、视频、Sapiens 是否可用
    GET  /api/health                活着没
    POST /api/analyze               跑一遍整条流水线，返回完整结论（file 必须是 samples/ 里的 npz）
    POST /api/extract               视频 -> npz，后台跑，立刻返回 job id
    GET  /api/job?id=xxx            查后台任务进度（帧数百分比 + 日志尾巴）
    POST /api/upload?name=xx.mp4    把视频原始字节存进 videos/（浏览器拖拽上传用）
    POST /api/export                把结论导出成 JSON 文件到 out/
"""
import json
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))      # D:\Assisted fitness system
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from afs import __version__, pipeline, registry, pose_runner        # noqa: E402

STATIC = os.path.join(HERE, "static")
SAMPLES = os.path.join(ROOT, "samples")
VIDEOS = os.path.join(ROOT, "videos")
OUT = os.path.join(ROOT, "out")
HOST, PORT = "127.0.0.1", 8765
ALLOWED_EXT = (".npz", ".json")

JOBS = {}                       # job_id -> {state, pct, msg, log, ...}
JOBS_LOCK = threading.Lock()


# ---------------------------------------------------------------- 辅助
def list_samples():
    if not os.path.isdir(SAMPLES):
        return []
    metas = {}
    mpath = os.path.join(SAMPLES, "meta.json")
    if os.path.isfile(mpath):
        try:
            with open(mpath, encoding="utf-8") as f:
                metas = json.load(f)
            if isinstance(metas.get("files"), dict):     # 兼容 {"files": {...}} 这种写法
                metas = metas["files"]
        except Exception:
            metas = {}
    items = []
    for fn in sorted(os.listdir(SAMPLES)):
        if not fn.lower().endswith(ALLOWED_EXT):
            continue
        if fn.lower() == "meta.json":       # 记录文件本身不是样本
            continue
        p = os.path.join(SAMPLES, fn)
        m = metas.get(fn, {})
        items.append({
            "file": fn,
            "size_kb": round(os.path.getsize(p) / 1024.0, 1),
            "action": m.get("action", ""),
            "camera": m.get("camera", ""),
            "note": m.get("note", ""),
            "order": m.get("order", 99),
            "video": m.get("source_video", ""),
            "kind": "npz",
        })
    items.sort(key=lambda x: (x["order"], x["file"]))
    return items


def list_videos():
    if not os.path.isdir(VIDEOS):
        return []
    items = []
    for fn in sorted(os.listdir(VIDEOS)):
        if not pose_runner.is_video(fn):
            continue
        p = os.path.join(VIDEOS, fn)
        stem = os.path.splitext(fn)[0]
        npz = os.path.join(SAMPLES, f"video_{stem}.npz")
        items.append({
            "file": fn,
            "size_mb": round(os.path.getsize(p) / 1048576.0, 2),
            "npz": os.path.basename(npz) if os.path.isfile(npz) else "",
            "kind": "video",
        })
    return items


def meta():
    ok, why = pose_runner.available()
    return {
        "version": __version__,
        "actions": [{"id": a["id"], "name": a["name"], "en": a.get("en", ""),
                     "focus": a.get("focus", ""), "key_joints": a.get("key_joints", []),
                     "driver_desc": a.get("driver_desc", ""),
                     "cameras": a.get("cameras", {}),
                     "shooting": a.get("shooting", [])}
                    for a in registry.actions()],
        "cameras": registry.cameras(),
        "samples": list_samples(),
        "videos": list_videos(),
        "ref_source": registry.ref_source(),
        "sapiens": {"ok": ok, "why": why},
    }


def safe_path(rel):
    """只允许 samples/ 下的文件，防止 ../ 乱跑。"""
    p = os.path.normpath(os.path.join(SAMPLES, os.path.basename(rel)))
    if not p.startswith(os.path.normpath(SAMPLES)) or not os.path.isfile(p):
        raise FileNotFoundError(rel)
    return p


def safe_video(rel):
    p = os.path.normpath(os.path.join(VIDEOS, os.path.basename(rel)))
    if not p.startswith(os.path.normpath(VIDEOS)) or not os.path.isfile(p):
        raise FileNotFoundError(rel)
    return p


def analyze(req):
    action = req.get("action") or "squat"
    camera = req.get("camera") or "正侧90"
    path = safe_path(req.get("file", ""))
    rep = pipeline.analyze_file(path, action, camera)
    rep["meta"]["file"] = os.path.basename(path)
    return rep


def export(rep, name=None):
    os.makedirs(OUT, exist_ok=True)
    base = name or "report"
    safe = "".join(ch for ch in base if ch not in '\\/:*?"<>|').strip() or "report"
    path = os.path.join(OUT, safe + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    return {"ok": True, "path": path}


# ---------------------------------------------------------------- 后台任务：视频 -> npz
def _run_job(job_id, video_abs, npz_abs, action, camera):
    t0 = time.time()

    def on_log(line):
        with JOBS_LOCK:
            j = JOBS.get(job_id)
            if not j:
                return
            j["log"].append(line)
            del j["log"][:-40]
            if line.startswith("PROGRESS"):
                try:
                    _, i, n = line.split()
                    j["pct"] = int(round(int(i) * 100.0 / max(int(n), 1)))
                    j["msg"] = f"识别中 {i}/{n} 帧"
                except Exception:
                    pass
            elif not line.startswith("  "):
                j["msg"] = line[:90]
            j["elapsed"] = round(time.time() - t0, 1)

    try:
        os.makedirs(SAMPLES, exist_ok=True)
        info = pose_runner.extract(video_abs, npz_abs, on_log=on_log)
        key = pose_runner.register(SAMPLES, npz_abs, os.path.basename(video_abs),
                                   action, camera, info)
        with JOBS_LOCK:
            JOBS[job_id].update(state="done", pct=100, npz=key, info=info,
                                msg=f"提取完成：{info['frames']} 帧，用时 {info['took']:.0f} 秒",
                                elapsed=round(time.time() - t0, 1))
    except Exception as e:
        tb = traceback.format_exc()
        with JOBS_LOCK:
            JOBS[job_id].update(state="error", error=f"{type(e).__name__}: {e}",
                                msg="提取失败", trace=tb[-1200:],
                                elapsed=round(time.time() - t0, 1))


def start_extract(req):
    fn = req.get("video") or ""
    video_abs = safe_video(fn)
    stem = os.path.splitext(os.path.basename(video_abs))[0]
    npz_abs = os.path.join(SAMPLES, f"video_{stem}.npz")
    action = req.get("action") or "squat"
    camera = req.get("camera") or "正侧90"
    ok, why = pose_runner.available()
    if not ok:
        return {"ok": False, "error": "这台机器现在跑不了视频推理：" + why}

    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        for old in [k for k, v in JOBS.items() if v.get("state") in ("done", "error")][:20]:
            JOBS.pop(old, None)
        JOBS[job_id] = {"state": "running", "pct": 0, "msg": "排队中……", "log": [],
                        "elapsed": 0, "video": os.path.basename(video_abs), "npz": ""}
    th = threading.Thread(target=_run_job, args=(job_id, video_abs, npz_abs, action, camera),
                          daemon=True)
    th.start()
    return {"ok": True, "job": job_id}


def job_status(q):
    job_id = (q.get("id") or [""])[0]
    with JOBS_LOCK:
        j = JOBS.get(job_id)
        if not j:
            return {"ok": False, "error": "没有这个任务（可能服务器重启了）"}
        out = dict(j)
        out["ok"] = True
    return out


def upload(q, raw):
    name = unquote((q.get("name") or [""])[0])
    name = os.path.basename(name).replace(" ", "_")
    if not pose_runner.is_video(name):
        return {"ok": False, "error": "只收视频文件（mp4/mov/avi/mkv/m4v）"}
    if not raw:
        return {"ok": False, "error": "没收到文件内容"}
    os.makedirs(VIDEOS, exist_ok=True)
    path = os.path.join(VIDEOS, name)
    with open(path, "wb") as f:
        f.write(raw)
    return {"ok": True, "file": name, "size_mb": round(len(raw) / 1048576.0, 2)}


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "AFS/" + __version__

    def log_message(self, fmt, *args):        # 安静一点，只在出错时喊
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                p = os.path.join(STATIC, "index.html")
                with open(p, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if u.path.startswith("/static/"):
                rel = u.path[len("/static/"):]
                p = os.path.normpath(os.path.join(STATIC, rel))
                if not p.startswith(os.path.normpath(STATIC)) or not os.path.isfile(p):
                    return self._send(404, "not found", "text/plain; charset=utf-8")
                ctype = {".js": "application/javascript; charset=utf-8",
                         ".css": "text/css; charset=utf-8",
                         ".png": "image/png", ".svg": "image/svg+xml",
                         ".woff2": "font/woff2"}.get(os.path.splitext(p)[1], "text/plain")
                with open(p, "rb") as f:
                    return self._send(200, f.read(), ctype)
            if u.path == "/api/meta":
                return self._json(meta())
            if u.path == "/api/health":
                return self._json({"ok": True, "version": __version__})
            if u.path == "/api/job":
                return self._json(job_status(q))
            return self._send(404, "not found", "text/plain; charset=utf-8")
        except Exception as e:
            traceback.print_exc()
            return self._json({"ok": False, "error": str(e)}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            if u.path == "/api/upload":
                return self._json(upload(q, raw))
            req = json.loads(raw.decode("utf-8") or "{}")
            if u.path == "/api/analyze":
                return self._json(analyze(req))
            if u.path == "/api/extract":
                return self._json(start_extract(req))
            if u.path == "/api/export":
                return self._json(export(req.get("report") or req, req.get("name")))
            return self._json({"ok": False, "error": "unknown api"}, 404)
        except FileNotFoundError as e:
            return self._json({"ok": False, "error": f"找不到文件：{e}"}, 400)
        except Exception as e:
            traceback.print_exc()
            return self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)


def serve(host=HOST, port=PORT, open_browser=True):
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"辅助健身动作评估系统 v{__version__}")
    print(f"界面：{url}    （Ctrl+C 停止）")
    print(f"样例目录：{SAMPLES}")
    print(f"视频目录：{VIDEOS}")
    ok, why = pose_runner.available()
    print(f"视频推理：{'可用，' + why if ok else '不可用（' + why + '），只能分析 samples 里的 npz'}")
    if open_browser:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    port = PORT
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    serve(port=port)
