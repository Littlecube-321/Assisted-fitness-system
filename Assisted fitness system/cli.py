# -*- coding: utf-8 -*-
"""命令行入口：不想开网页的时候，直接在终端出一份结论。

    python cli.py                            # 看看有哪些动作、机位、样例
    python cli.py samples/demo_squat_side.npz --action squat --camera 正侧90
    python cli.py samples/demo_squat_side.npz -a squat -c 正侧90 --json out/rep.json
    python cli.py videos/test1.mp4 -a squat -c 正侧90     # 直接给视频也行
"""
import argparse
import json
import os
import sys

from afs import pipeline, pose_runner, registry

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _fmt(x, n=2, dash="–"):
    if x is None:
        return dash
    if isinstance(x, str):
        return x
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return str(x)


def show_menu():
    print("动作：")
    for a in registry.actions():
        print(f"  {a['id']:<9} {a['name']}（{a.get('en','')}）  重点：{a.get('focus','')}")
    print("\n机位：")
    for c in registry.cameras():
        print(f"  {c['id'] if 'id' in c else c['name']}")
    print("\n样例（samples 目录）：")
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
    for fn in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if fn.lower().endswith((".npz", ".json")):
            print("  samples/" + fn)
    print("\n用法：python cli.py samples/demo_squat_side.npz -a squat -c 正侧90")


def human(rep):
    m, v = rep["meta"], rep["verdict"]
    print("=" * 68)
    print(f"文件 {m.get('file')}　动作 {m.get('action_name', m.get('action'))}　机位 {m.get('camera')}")
    print(f"帧 {m.get('frames')}　时长 {_fmt(m.get('seconds'),1)} s　耗时 {_fmt(m.get('elapsed_s'),2)} s")
    print("-" * 68)
    print(f"结论：{v['level']} —— {v['headline']}")

    if rep.get("errors"):
        print("\n最该改的：")
        for i, e in enumerate(rep["errors"], 1):
            print(f"  {i}. {e['name']}：{e.get('value_text') or _fmt(e.get('value'))}"
                  f"（{e.get('grade','')}）")
            if e.get("advice"):
                print(f"     怎么改：{e['advice']}")
            if e.get("reason") and e["reason"] != e.get("advice"):
                print(f"     依据：{e['reason']}")
    if rep.get("soft"):
        print("\n其他提示：")
        for s in rep["soft"]:
            print(f"  · {s['name']}：{s['note']}")

    print("\n逐条判据：")
    for c in rep["criteria"]:
        val = c.get("value_text") or (_fmt(c["value"]) + " " + (c.get("unit") or "")
                                      if c.get("value") is not None else "–")
        print(f"  [{c['status']:<4}] {c['name']:<12} {c['grade']:<2} {val}")
        if c["status"] != "已判定" and c.get("reason"):
            print(f"         └ {c['reason']}")

    if rep.get("retake"):
        print("\n拍不到的部分：")
        for r in rep["retake"]:
            cam = f"→ 换到「{r['camera']}」" if r.get("camera") else ""
            print(f"  · {r['name']} {cam}")
            print(f"    {r.get('tip') or r.get('reason','')}")

    cyc = rep["cycles"]
    print(f"\n周期：切出 {cyc['n_cycles']} 个，有效 {cyc['n_valid']} 个，CV {_fmt(cyc.get('cv'),3)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="辅助健身动作评估系统 · 命令行")
    ap.add_argument("file", nargs="?", help="samples 里的 .npz 或 .json 骨骼序列")
    ap.add_argument("-a", "--action", default="squat", help="动作 id（squat/deadlift/bench/pullup/press）")
    ap.add_argument("-c", "--camera", default="正侧90", help="机位名，例如 正侧90 / 正面0")
    ap.add_argument("--json", dest="json_out", help="把完整报告写到这个文件")
    ap.add_argument("--list", action="store_true", help="列出动作、机位与样例")
    args = ap.parse_args(argv)

    if args.list or not args.file:
        show_menu()
        return 0

    path = args.file
    if not os.path.isabs(path) and not os.path.exists(path):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", path)
        if os.path.exists(alt):
            path = alt
    if not os.path.exists(path):
        print(f"找不到文件：{args.file}", file=sys.stderr)
        return 2

    # 视频就直接先提取骨骼，再分析（跟网页里点「从视频提取骨骼」是同一套）
    if pose_runner.is_video(path):
        ok, why = pose_runner.available()
        if not ok:
            print(f"这台机器跑不了视频推理：{why}", file=sys.stderr)
            return 3
        stem = os.path.splitext(os.path.basename(path))[0]
        npz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", f"video_{stem}.npz")
        print(f"先从视频提取骨骼：{os.path.basename(path)}（约 0.5 秒/帧，请耐心等）", file=sys.stderr)
        info = pose_runner.extract(path, npz,
                                   on_log=lambda s: print("  " + s, file=sys.stderr) if s.strip() else None)
        pose_runner.register(os.path.dirname(npz), npz, os.path.basename(path),
                             args.action, args.camera, info)
        print(f"已生成 {os.path.relpath(npz, os.path.dirname(os.path.abspath(__file__)))}"
              f"（{info['frames']} 帧 / {info['fps_out']} fps / 识别 {info['detected']} 帧）", file=sys.stderr)
        path = npz

    rep = pipeline.analyze_file(path, args.action, args.camera)
    human(rep)
    if args.json_out:
        d = os.path.dirname(os.path.abspath(args.json_out))
        os.makedirs(d, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        print(f"\n完整报告已写入 {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
