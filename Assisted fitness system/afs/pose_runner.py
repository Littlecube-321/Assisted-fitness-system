# -*- coding: utf-8 -*-
"""视频 -> 骨骼序列的桥。

主程序这个 python 没有 torch/cv2，所以这里不 import 任何深度学习库：
只是把 `tools/sapiens_infer.py` 交给 Sapiens 那个 python 去跑，然后看它吐出来的 JSON。

找不到 Sapiens 环境时不报错崩掉，而是返回 available()=False，让上层提示「只能导 npz」。
"""
import json
import os
import shutil
import subprocess
import sys

from . import config as C

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INFER = os.path.join(ROOT, "tools", "sapiens_infer.py")


def is_video(path):
    return str(path).lower().endswith(VIDEO_EXT)


def _py():
    """Sapiens 那个 python：先看 config 里写死的，再退回已知路径。"""
    for p in (C.SAPIENS_PY, r"D:\sapiens2\python312\python.exe"):
        if p and os.path.isfile(p):
            return p
    return None


def available():
    """能不能真的跑视频推理。返回 (ok, 说明或原因)。"""
    py = _py()
    if not py:
        return False, "没找到带 torch 的 python（config.SAPIENS_PY）"
    try:
        r = subprocess.run(
            [py, "-c", "import torch,cv2,sys;print(torch.__version__, torch.cuda.is_available())"],
            capture_output=True, text=True, timeout=120,
            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if r.returncode != 0:
            return False, "Sapiens 的 python 里 torch/cv2 用不了：" + (r.stderr or "")[-300:]
        ver, cuda = (r.stdout.strip().split() + ["?"])[:2]
    except Exception as e:
        return False, f"调不动 Sapiens 的 python：{e}"
    if not os.path.isfile(os.path.join(C.SAPIENS_REPO, "sapiens", "pose", "tools", "vis", "vis_pose.py")):
        return False, f"Sapiens 仓库不完整：{C.SAPIENS_REPO}"
    weights = os.path.join(os.path.expanduser("~"), "sapiens2_host")
    if not os.path.isdir(weights):
        return False, f"权重目录不存在：{weights}"
    return True, f"torch {ver}（CUDA {'可用' if cuda == 'True' else '不可用'}）"


def extract(video_abs, npz_abs, fps=None, max_frames=None, on_log=None, timeout=None):
    """跑一次视频推理。成功返回 info dict，失败抛 RuntimeError（里面带 stderr 尾巴）。"""
    py = _py()
    if not py:
        raise RuntimeError("没找到带 torch 的 python，跑不了视频推理")
    fps = fps or C.VIDEO_EXTRACT_FPS
    max_frames = max_frames or C.VIDEO_MAX_FRAMES
    os.makedirs(os.path.dirname(os.path.abspath(npz_abs)) or ".", exist_ok=True)
    cmd = [py, INFER, "--video", video_abs, "--out", npz_abs,
           "--fps", str(fps), "--max-frames", str(max_frames)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", TF_CPP_MIN_LOG_LEVEL="2")

    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace", env=env,
                         bufsize=1)
    tail = []
    try:
        for line in iter(p.stderr.readline, ""):
            line = line.rstrip()
            if not line:
                continue
            tail.append(line)
            del tail[:-40]
            if on_log:
                on_log(line)
        out = p.stdout.read() or ""
        p.wait(timeout=timeout)
    finally:
        if p.poll() is None:
            p.kill()

    info = None
    for line in reversed([x for x in out.splitlines() if x.strip()]):
        line = line.strip()
        i = line.find("{")
        if i < 0:
            continue
        try:
            info = json.loads(line[i:])
            break
        except Exception:
            continue
    if not info:
        raise RuntimeError("推理脚本没有给出结果：" + " | ".join(tail[-3:]))
    if not info.get("ok"):
        raise RuntimeError(info.get("error") or "推理失败")
    if not os.path.isfile(npz_abs):
        raise RuntimeError("推理跑完了但没生成 npz")
    info["npz"] = npz_abs
    return info


def register(samples_dir, npz_abs, video_name, action, camera, info, note=""):
    """把新生成的 npz 登记进 samples/meta.json，界面上就能直接选到它。"""
    meta_path = os.path.join(samples_dir, "meta.json")
    meta = {}
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    files = meta.get("files") if isinstance(meta.get("files"), dict) else meta
    key = os.path.basename(npz_abs)
    files[key] = {
        "action": action, "camera": camera,
        "note": note or f"由视频 {video_name} 自动提取（{info.get('frames')} 帧，"
                        f"{info.get('fps_out')} fps，识别 {info.get('detected')} 帧）",
        "order": 90, "source_video": video_name,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return key
