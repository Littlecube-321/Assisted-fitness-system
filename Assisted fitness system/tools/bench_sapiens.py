# -*- coding: utf-8 -*-
"""量一下一段视频里「检测」和「姿态」各花多久，好决定怎么加速。只在 Sapiens 环境里跑。"""
import os
import sys
import time


def main():
    video = sys.argv[1] if len(sys.argv) > 1 else r"D:\Assisted fitness system\videos\test1.mp4"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    fps = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0

    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import DetrForObjectDetection, DetrImageProcessor

    sys.path.insert(0, r"D:\sapiens2\sapiens2")
    pose_dir = r"D:\sapiens2\sapiens2\sapiens\pose"
    os.chdir(pose_dir)
    from sapiens.pose.datasets import parse_pose_metainfo, UDPHeatmap
    from sapiens.pose.evaluators import nms
    from sapiens.pose.models import init_model

    host = os.path.join(os.path.expanduser("~"), "sapiens2_host")
    det_dir = os.path.join(host, "detector", "detr-resnet-101-dc5")
    ckpt = os.path.join(host, "pose", "sapiens2_0.4b_pose.safetensors")
    cfg = "configs/keypoints308/shutterstock_goliath_3po/sapiens2_0.4b_keypoints308_shutterstock_goliath_3po-1024x768.py"

    t0 = time.time()
    model = init_model(cfg, ckpt, device="cuda:0")
    model.pose_metainfo = parse_pose_metainfo(dict(from_file="configs/_base_/keypoints308.py"))
    cc = dict(model.cfg.codec)
    cc.pop("type")
    model.codec = UDPHeatmap(**cc)
    proc = DetrImageProcessor.from_pretrained(det_dir)
    detr = DetrForObjectDetection.from_pretrained(det_dir).eval().to("cuda:0")
    print(f"加载模型 {time.time() - t0:.1f} s")

    cap = cv2.VideoCapture(video)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps_in / fps)))
    frames = []
    i = 0
    while len(frames) < n:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(img)
        i += 1
    cap.release()
    print(f"取 {len(frames)} 帧，{frames[0].shape}")

    def det(img_bgr, max_side=None):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = 1.0
        if max_side and max(h, w) > max_side:
            scale = max_side / max(h, w)
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)))
        inp = proc(images=Image.fromarray(rgb), return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            out = detr(**inp)
        res = proc.post_process_object_detection(
            out, target_sizes=torch.tensor([rgb.shape[:2]], device="cuda:0"), threshold=0.3)[0]
        m = res["labels"] == 1
        b = res["boxes"][m].cpu().numpy() / scale
        return b

    def pose(img_bgr, bbox, flip=False, half=False):
        di = dict(img=img_bgr)
        di["bbox"] = bbox[None]
        di["bbox_score"] = np.ones(1, np.float32)
        d = model.data_preprocessor(model.pipeline(di))
        with torch.inference_mode():
            if half:
                with torch.autocast("cuda", dtype=torch.float16):
                    pred = model(d["inputs"])
                    if flip:
                        pred = (pred + model(d["inputs"].flip(-1)).flip(-1)) / 2.0
            else:
                pred = model(d["inputs"])
                if flip:
                    pred = (pred + model(d["inputs"].flip(-1)).flip(-1)) / 2.0
        kp, sc = model.codec.decode(pred.float()[0].cpu().numpy())
        return kp, sc

    # 预热
    b = det(frames[0])
    if len(b) == 0:
        h, w = frames[0].shape[:2]
        b = np.array([[0, 0, w - 1, h - 1]], np.float32)
    pose(frames[0], b[0])

    for label, max_side in (("原图", None), ("短边 960", 960)):
        t = time.time()
        for f in frames:
            det(f, max_side)
        dt = (time.time() - t) / len(frames)
        print(f"检测 {label}: {dt * 1000:.0f} ms/帧")

    t = time.time()
    for f in frames:
        pose(f, b[0], flip=True)
    print(f"姿态 单次+翻转: {(time.time() - t) / len(frames) * 1000:.0f} ms/帧")

    t = time.time()
    for f in frames:
        pose(f, b[0], flip=False)
    print(f"姿态 不翻转:  {(time.time() - t) / len(frames) * 1000:.0f} ms/帧")

    t = time.time()
    for f in frames:
        pose(f, b[0], flip=False, half=True)
    print(f"姿态 fp16:   {(time.time() - t) / len(frames) * 1000:.0f} ms/帧")
    print(f"显存 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
