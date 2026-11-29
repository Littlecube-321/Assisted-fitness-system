# -*- coding: utf-8 -*-
r"""视频 -> 骨骼序列 npz（在 Sapiens 那个 Python 里跑，不是主程序那个 python）。

    D:\sapiens2\python312\python.exe tools\sapiens_infer.py --video videos\x.mp4 --out samples\x.npz

做三件事：
  1. 用 cv2 把视频按目标帧率抽帧（默认 12 fps、最多 360 帧，够切周期，又不会跑半小时）；
  2. 每帧出 308 点，只保留画面里最大的那个人；检测器默认每 3 帧跑一次，中间帧沿用并逐步放宽框
     （人一直在动，框一直不更新会把身体切掉；每帧都跑检测又多花 200 ms，3 帧是最合的档）；
  3. 存成主程序认识的 npz：keypoints (T,308,2)、scores (T,308)、image_size、valid、fps。

速度（RTX 5060 Laptop 8GB 实测）：姿态 bf16 约 0.44 秒/帧、检测 0.20 秒/帧，合计约 0.5 秒/帧。
一条 26 秒的视频抽 300 帧 ≈ 2.5 分钟。用 fp32 会慢 3 倍（1.26 秒/帧），加 --flip 再翻一倍。

最后一行打印一个 JSON，主程序靠它判断成没成；进度打在 stderr 上（PROGRESS i/N）。
"""
import argparse
import json
import os
import sys
import time
import traceback

SAPIENS_REPO = r"D:\sapiens2\sapiens2"
POSE_DIR = os.path.join(SAPIENS_REPO, "sapiens", "pose")
HOST_DIR = os.path.join(os.path.expanduser("~"), "sapiens2_host")


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=12.0, help="抽帧后的目标帧率，0 表示不抽")
    ap.add_argument("--max-frames", type=int, default=360)
    ap.add_argument("--model", default="0.4b")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--det-every", type=int, default=3, help="每几帧跑一次人体检测")
    ap.add_argument("--flip", action="store_true", help="左右翻转增强（准一点，慢一倍）")
    ap.add_argument("--bbox-thr", type=float, default=0.30)
    ap.add_argument("--nms-thr", type=float, default=0.30)
    args = ap.parse_args()

    t_all = time.time()
    try:
        import cv2
        import numpy as np
        import torch
        from PIL import Image

        if not os.path.isdir(SAPIENS_REPO):
            raise RuntimeError(f"找不到 Sapiens 仓库：{SAPIENS_REPO}")
        sys.path.insert(0, SAPIENS_REPO)

        det_dir = os.path.join(HOST_DIR, "detector", "detr-resnet-101-dc5")
        ckpt = os.path.join(HOST_DIR, "pose", f"sapiens2_{args.model}_pose.safetensors")
        for p in (det_dir, ckpt):
            if not os.path.exists(p):
                raise RuntimeError(f"缺少权重：{p}")

        dataset = "shutterstock_goliath_3po"
        cfg_rel = f"configs/keypoints308/{dataset}/sapiens2_{args.model}_keypoints308_{dataset}-1024x768.py"

        # ---------- 抽帧 ----------
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError(f"打不开视频：{args.video}")
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_in = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps_in / max(args.fps, 1e-6)))) if args.fps else 1
        fps_out = fps_in / step

        frames, idx = [], 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if idx % step == 0:
                frames.append(img)
                if len(frames) >= args.max_frames:
                    break
            idx += 1
        cap.release()
        if not frames:
            raise RuntimeError("视频里读不出任何帧")
        h, w = frames[0].shape[:2]
        dur = n_in / max(fps_in, 1e-6)
        log(f"[抽帧] {n_in} 帧 @ {fps_in:.1f} fps（{dur:.1f} 秒）-> {len(frames)} 帧 @ {fps_out:.1f} fps，{w}x{h}")

        # ---------- 模型 ----------
        os.chdir(POSE_DIR)          # 配置里都是相对路径，必须在 pose 目录下
        from sapiens.pose.datasets import parse_pose_metainfo, UDPHeatmap
        from sapiens.pose.evaluators import nms
        from sapiens.pose.models import init_model
        from transformers import DetrForObjectDetection, DetrImageProcessor

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            args.precision = "fp32"
        log(f"[模型] sapiens2_{args.model} @ {device} / {args.precision}，加载中……")
        model = init_model(cfg_rel, ckpt, device=device)
        if model.cfg.num_keypoints == 308:
            model.pose_metainfo = parse_pose_metainfo(dict(from_file="configs/_base_/keypoints308.py"))
        codec_cfg = dict(model.cfg.codec)
        assert codec_cfg.pop("type") == "UDPHeatmap", "只支持 UDPHeatmap 解码"
        model.codec = UDPHeatmap(**codec_cfg)
        K = int(model.cfg.num_keypoints)

        proc = DetrImageProcessor.from_pretrained(det_dir)
        detr = DetrForObjectDetection.from_pretrained(det_dir).eval().to(device)
        if device != "cpu":
            torch.backends.cudnn.benchmark = True
        amp = (torch.autocast("cuda", dtype=torch.bfloat16) if args.precision == "bf16"
               else torch.autocast("cuda", enabled=False))

        def detect(img_bgr):
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            inp = proc(images=Image.fromarray(rgb), return_tensors="pt").to(device)
            with torch.inference_mode():
                out = detr(**inp)
            res = proc.post_process_object_detection(
                out, target_sizes=torch.tensor([rgb.shape[:2]], device=device),
                threshold=args.bbox_thr)[0]
            m = res["labels"] == 1
            boxes = res["boxes"][m].cpu().numpy()
            scores = res["scores"][m].cpu().numpy().reshape(-1, 1)
            if len(boxes):
                boxes = np.concatenate([boxes, scores], axis=1)
                boxes = boxes[nms(boxes, args.nms_thr), :4]
            return boxes

        log("[模型] 就绪，开始逐帧推理")

        t_inf = time.time()
        kps = np.full((len(frames), K, 2), -100.0, np.float32)
        scs = np.zeros((len(frames), K), np.float32)
        valid = np.zeros(len(frames), bool)
        n_det = n_fallback = 0
        bbox = None
        pad = 0.0

        for i, img_bgr in enumerate(frames):
            if bbox is None or i % max(args.det_every, 1) == 0:
                boxes = detect(img_bgr)
                if len(boxes):
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    bbox = boxes[int(np.argmax(areas))].astype(np.float32)
                    n_det += 1
                    pad = 0.0
                elif bbox is None:
                    bbox = np.array([0, 0, w - 1, h - 1], np.float32)   # 找不到人：先当整图，后面会判废
                    n_fallback += 1
            else:
                pad = min(pad + 0.04, 0.20)      # 检测之间框慢慢放宽，免得人蹲下去被切掉

            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
            bw2, bh2 = bw * (1 + pad), bh * (1 + pad)
            box = np.array([cx - bw2 / 2, cy - bh2 / 2, cx + bw2 / 2, cy + bh2 / 2], np.float32)

            data_info = dict(img=img_bgr)
            data_info["bbox"] = box[None]
            data_info["bbox_score"] = np.ones(1, np.float32)
            data = model.data_preprocessor(model.pipeline(data_info))
            inp = data["inputs"]
            with torch.inference_mode(), amp:
                pred = model(inp)
                if args.flip:
                    pf = model(inp.flip(-1)).flip(-1)
                    idx_f = model.pose_metainfo["flip_indices"]
                    pred = (pred + pf[:, idx_f]) / 2.0
            kp_i, sc_i = model.codec.decode(pred.float()[0].cpu().numpy())

            meta = data["data_samples"]["meta"]
            in_size = np.asarray(meta["input_size"]).reshape(1, 2)
            b_ctr = np.asarray(meta["bbox_center"]).reshape(1, 2)
            b_scale = np.asarray(meta["bbox_scale"]).reshape(1, 2)
            kp = kp_i / in_size * b_scale + b_ctr - 0.5 * b_scale

            kps[i] = kp[0][:K]
            scs[i] = sc_i[0][:K]
            valid[i] = True
            if i % 10 == 0 or i == len(frames) - 1:
                log(f"PROGRESS {i + 1} {len(frames)}")
                el = time.time() - t_inf
                if i and el > 5:
                    log(f"  已用 {el:.0f}s，预计还要 {el / (i + 1) * (len(frames) - i - 1):.0f}s")

        took = time.time() - t_inf
        log(f"[推理] {len(frames)} 帧用了 {took:.1f} 秒（{took / max(len(frames), 1):.2f} 秒/帧）")

        # ---------- 落盘 ----------
        CORE13 = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                  "left_wrist", "right_wrist", "left_hip", "right_hip",
                  "left_knee", "right_knee", "left_ankle", "right_ankle"]
        IDX = [0, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]
        core = np.stack([kps[:, j] for j in IDX], axis=1).astype(np.float32)
        core_s = np.stack([scs[:, j] for j in IDX], axis=1).astype(np.float32)

        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        np.savez_compressed(
            args.out,
            keypoints=kps, scores=scs,
            core13=core, core13_scores=core_s,
            image_size=np.array([w, h], np.float32),
            valid=valid,
            fps=np.float32(fps_out),
        )
        print(json.dumps({
            "ok": True, "npz": os.path.abspath(args.out),
            "frames": len(frames), "fps_in": round(fps_in, 2), "fps_out": round(fps_out, 2),
            "duration": round(dur, 2), "seconds": round(len(frames) / max(fps_out, 1e-6), 2),
            "size": [w, h], "kpt": K, "precision": args.precision,
            "detected": n_det, "fallback": n_fallback,
            "took": round(took, 1), "total": round(time.time() - t_all, 1),
        }, ensure_ascii=False))
        return 0

    except Exception as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}",
                          "trace": traceback.format_exc()[-1500:]}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
