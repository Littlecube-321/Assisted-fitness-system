# -*- coding: utf-8 -*-
"""自检：三件事各跑一遍，几十秒内告诉你这套东西在你机器上是不是好的。

    python tools/selftest.py
"""
import io
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from afs import pipeline, registry  # noqa: E402

CASES = [
    ("samples/demo_squat_side.npz", "squat", "正侧90", "部分可评估"),
    ("samples/demo_squat_front.npz", "squat", "正面0", "拒答"),
    ("samples/real_test1.npz", "squat", "正侧90", None),   # 只看它别崩
    ("samples/video_test1.npz", "deadlift", "正侧90", None),  # 真实视频转出来的（只有 1 次动作，预期拒答）
]


def main():
    os.chdir(ROOT)
    ok = True

    # 1) 资源能不能读
    try:
        acts = registry.actions()
        crits = registry.all_criteria()
        print(f"[资源] 动作 {len(acts)} 个、判据 {len(crits)} 条 —— OK")
        assert len(acts) >= 5 and len(crits) >= 11
    except Exception:
        ok = False
        print("[资源] 读不出来：")
        traceback.print_exc()

    # 2) 三段演示数据能不能跑通
    for path, action, camera, expect in CASES:
        if not os.path.isfile(path):
            print(f"[样例] 缺少 {path} —— 先跑 python tools/make_demo.py")
            ok = False
            continue
        try:
            rep = pipeline.analyze_file(path, action, camera)
            lv = rep["verdict"]["level"]
            n_ok = sum(1 for c in rep["criteria"] if c["status"] == "已判定")
            n_no = sum(1 for c in rep["criteria"] if c["status"] == "拒答")
            mark = "OK"
            if expect and lv != expect:
                mark = f"注意：预期 {expect}"
                ok = False
            print(f"[样例] {os.path.basename(path)} -> {lv}（判定 {n_ok} / 拒答 {n_no}，"
                  f"周期 {rep['cycles']['n_valid']}/{rep['cycles']['n_cycles']}） {mark}")
        except Exception:
            ok = False
            print(f"[样例] {path} 跑挂了：")
            traceback.print_exc()

    # 3) 视频能不能吃进来（有 Sapiens 就报可用，没有只提醒，不算失败）
    try:
        from afs import pose_runner
        vok, vwhy = pose_runner.available()
        vids = pose_runner.list_videos(ROOT) if hasattr(pose_runner, "list_videos") else []
        if vok:
            n_v = len([f for f in os.listdir(os.path.join(ROOT, "videos"))
                       if f.lower().endswith(pose_runner.VIDEO_EXT)]) if os.path.isdir(
                os.path.join(ROOT, "videos")) else 0
            print(f"[视频] Sapiens 可用（{vwhy}），videos\\ 里 {n_v} 个视频 —— OK")
        else:
            print(f"[视频] 暂不可用：{vwhy}（不影响用 npz 评估）")
    except Exception:
        print("[视频] 视频链路检查跳过：")
        traceback.print_exc()

    # 4) 网页服务能不能起来（只检查文件齐全与端口可绑定，不真的常驻）
    try:
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 8765))
        s.close()
        for f in ("afs/web/server.py", "afs/web/static/index.html",
                  "afs/web/static/app.js", "afs/web/static/style.css"):
            assert os.path.isfile(os.path.join(ROOT, f)), f
        print("[界面] 文件齐全，8765 端口空闲 —— OK（双击 启动.bat 即可）")
    except OSError:
        print("[界面] 8765 端口被占用：可能是已经开着一个了，先关掉再来。")
    except Exception:
        ok = False
        traceback.print_exc()

    print("\n结论：" + ("全部通过，可以直接用。" if ok else "有地方不对，看上面的报错。"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
