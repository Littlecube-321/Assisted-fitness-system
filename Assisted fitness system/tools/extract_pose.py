# -*- coding: utf-8 -*-
r"""视频 -> 骨骼序列 npz（单独用的版本；网页和 cli.py 里已经内置这一步了）。

    python tools/extract_pose.py videos\squat.mp4 --action squat --camera 正侧90
    python tools/extract_pose.py videos\squat.mp4 --name my_squat --fps 12

它调的是同一个 tools/sapiens_infer.py（在 D:\\sapiens2\\python312 那个带 torch 的
python 里跑），所以不需要 ffmpeg，也不需要你手动切图。

产出的 npz 会写进 samples/，并在 samples/meta.json 里登记，网页上直接就能选到。
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
SAMPLES = os.path.join(ROOT, "samples")

from afs import pose_runner  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="视频 -> 骨骼序列 npz")
    ap.add_argument("video")
    ap.add_argument("--name", help="输出名（默认用视频文件名）")
    ap.add_argument("--action", default="squat")
    ap.add_argument("--camera", default="正侧90")
    ap.add_argument("--fps", type=float, default=None, help="抽帧目标帧率，默认 12")
    ap.add_argument("--max-frames", type=int, default=None, help="最多处理多少帧，默认 360")
    args = ap.parse_args(argv)

    video = os.path.abspath(args.video)
    if not os.path.isfile(video):
        print(f"找不到视频：{args.video}", file=sys.stderr)
        return 2

    ok, why = pose_runner.available()
    if not ok:
        print(f"这台机器跑不了视频推理：{why}", file=sys.stderr)
        print("提示：只装主程序（没有 Sapiens2）的机器上，只能导入别人给你的 npz。", file=sys.stderr)
        return 3

    stem = args.name or os.path.splitext(os.path.basename(video))[0]
    npz = os.path.join(SAMPLES, f"video_{stem}.npz")
    print(f"提取中：{os.path.basename(video)} -> {os.path.basename(npz)}", file=sys.stderr)
    info = pose_runner.extract(video, npz, fps=args.fps, max_frames=args.max_frames,
                               on_log=lambda s: print("  " + s, file=sys.stderr) if s.strip() else None)
    key = pose_runner.register(SAMPLES, npz, os.path.basename(video),
                               args.action, args.camera, info)
    print(f"完成：samples/{key}")
    print(f"  {info['frames']} 帧 / {info['fps_out']} fps / 识别到人 {info['detected']} 帧 / "
          f"推理 {info['took']} 秒")
    print(f"下一步：python cli.py samples/{key} -a {args.action} -c {args.camera}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
