# -*- coding: utf-8 -*-
"""生成两个演示用的骨骼序列（合成数据，不依赖任何模型）。

为什么要合成：Sapiens2 的推理在另一个解释器（torch 版 Python）里，软件本身要能在
「只有 numpy」的环境里跑，所以先造两段「长得像真人拍的」关键点序列，用来把整条
流水线跑通、也用来当回归测试的固定输入。

  samples/demo_squat_side.npz   正侧 90°，6 次深蹲，蹲得不够深、躯干前倾过大，
                                左腕/左肘在其中几次的某些相位被随机挡住（可补）
  samples/demo_squat_front.npz  正面 0°，左右膝在最低点被系统性地挡住（每次都被挡，
                                补不回来 → 演示「拒答 + 换机位」）

几何怎么造：先搭一副三维骨架（x 向前、y 向上、z 向右），所有骨长都是常数；
再按机位做正交投影。这样「侧视时股骨看不出长短、正视时股骨被压缩」是真实的
投影结果，而不是我随手编的数字。

生成的数组布局与 Sapiens2 的 npz 完全一致：
  keypoints (T,308,2) float32、scores (T,308)、core13 (T,13,2)、
  core13_scores (T,13)、image_size (2,)、valid (T,)
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SAMPLES = os.path.join(ROOT, "samples")

FPS = 30
IMG = (1280, 720)

# 16 个评估关节在 308 点里的索引
KP = {
    "nose": 0, "neck": 69,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 62, "right_wrist": 41,
    "left_hip": 9, "right_hip": 10,
    "left_knee": 11, "right_knee": 12,
    "left_ankle": 13, "right_ankle": 14,
    "left_heel": 17, "right_heel": 20,
}
CORE13 = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip",
          "left_knee", "right_knee", "left_ankle", "right_ankle"]

# 人体比例（相对躯干长：肩中点到髋中点 = 1.0）
SHOULDER_W, HIP_W = 0.62, 0.46
FEMUR, TIBIA = 0.52, 0.50
UPPER_ARM, FOREARM = 0.40, 0.36
HEAD = 0.22
ANKLE_H = 0.09


def _u(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def rep_factor(t_in_rep, period):
    """一次重复里的下蹲系数 f：0=站直，1=最低点。"""
    p = t_in_rep / period
    if p < 0.36:
        return smooth(p / 0.36)
    if p < 0.78:
        return 1.0 - smooth((p - 0.36) / 0.42)
    return 0.0


def _ik2(H, A, a, b, pole):
    """两段骨逆解：已知髋/肩 (H)、踝/腕 (A)、两段长 a、b，膝/肘落在 pole 那一侧。"""
    H, A, pole = np.asarray(H, float), np.asarray(A, float), _u(pole)
    d = np.linalg.norm(A - H)
    d = float(np.clip(d, abs(a - b) + 1e-3, a + b - 1e-3))
    u = _u(A - H)
    cos_a = (a * a + d * d - b * b) / (2 * a * d)
    ang = np.arccos(np.clip(cos_a, -1.0, 1.0))
    w = pole - np.dot(pole, u) * u
    if np.linalg.norm(w) < 1e-6:
        w = np.cross(u, [0.0, 0.0, 1.0])
    w = _u(w)
    return H + a * (np.cos(ang) * u + np.sin(ang) * w)


def skeleton3d(f, lean_deg, fppa):
    """三维骨架，单位＝躯干长。f=0 站直，f=1 最低点。"""
    p = {}
    lean = np.radians(lean_deg)
    hip_y = (FEMUR + TIBIA) * 0.86 - 0.40 * f
    hip_x = -0.10 * f
    for side, sg in (("left", -1.0), ("right", 1.0)):
        ank = np.array([0.02, ANKLE_H, sg * 0.135])
        hip = np.array([hip_x, hip_y, sg * HIP_W / 2])
        # 膝内扣：膝往中线塌（左腿 z 为负，往正方向塌），前向分量给一点
        inward = -sg * fppa * 0.55
        pole = np.array([1.0, 0.0, inward])
        knee = _ik2(hip, ank, FEMUR, TIBIA, pole)
        p[f"{side}_ankle"], p[f"{side}_knee"], p[f"{side}_hip"] = ank, knee, hip
        p[f"{side}_heel"] = ank + np.array([-0.06, -0.045, 0.0])
    mid_hip = (p["left_hip"] + p["right_hip"]) / 2
    up = _u([np.sin(lean), np.cos(lean), 0.0])
    mid_sh = mid_hip + up
    for side, sg in (("left", -1.0), ("right", 1.0)):
        sh = mid_sh + np.array([0.0, 0.0, sg * SHOULDER_W / 2])
        # 手臂自然下垂，下蹲时略向前摆
        d1 = _u([0.10 + 0.30 * f, -1.0, -sg * 0.02])
        elb = sh + UPPER_ARM * d1
        d2 = _u([0.05 + 0.45 * f, -0.55 - 0.30 * f, 0.0])
        wri = elb + FOREARM * d2
        p[f"{side}_shoulder"], p[f"{side}_elbow"], p[f"{side}_wrist"] = sh, elb, wri
    p["neck"] = mid_sh + 0.06 * up
    p["nose"] = p["neck"] + HEAD * up
    return p


def project(p3, camera):
    """正交投影：正侧看 (x, y)，正面看 (z, y)。"""
    if camera == "front":
        return {k: np.array([v[2], v[1]]) for k, v in p3.items()}
    return {k: np.array([v[0], v[1]]) for k, v in p3.items()}


class Camera:
    """把身体坐标稳定地映射到像素：用站直那一帧定标尺，之后不再变。"""

    def __init__(self, camera, fill_h=0.56, foot_px=700.0, cx=640.0):
        p2 = project(skeleton3d(0.0, 3.0, 0.0), camera)
        v_floor = p2["left_ankle"][1]
        v_top = max(p2[k][1] for k in p2)
        u_mid = float(np.mean([p2[k][0] for k in p2]))
        self.scale = fill_h * IMG[1] / max(v_top - v_floor, 1e-6)
        self.v_floor = v_floor
        self.u_mid = u_mid
        self.foot_px = foot_px
        self.cx = cx

    def to_px(self, p2):
        return {k: np.array([self.cx + (v[0] - self.u_mid) * self.scale,
                             self.foot_px - (v[1] - self.v_floor) * self.scale])
                for k, v in p2.items()}


def build(camera="side", cycles=6, period=2.8, lead=5.0, lean_bottom=55.0,
          fppa=0.0, occl=None, seed=0):
    rng = np.random.default_rng(seed)
    t_total = lead + cycles * period
    n = int(round(t_total * FPS))
    cam = Camera(camera)
    kpts = np.zeros((n, 308, 2), np.float32)
    sc = np.full((n, 308), 0.92, np.float32)
    rest = [j for j in range(308) if j not in set(KP.values())]

    for i in range(n):
        t = i / FPS
        arms_up = False
        if t < lead:                       # 标定段：站立 3 秒 + 双手前平举 2 秒
            f, lean, ph, cyc = 0.0, 3.0, 0.0, -1
            arms_up = t >= 3.0
        else:
            tt = t - lead
            cyc = int(tt // period)
            ph = (tt - cyc * period) / period
            f = rep_factor(tt - cyc * period, period)
            lean = 3.0 + (lean_bottom - 3.0) * f
        p3 = skeleton3d(f, lean, fppa * f)
        p2 = project(p3, camera)
        if arms_up:                        # 前平举：方便量肩宽与上臂
            for side in ("left", "right"):
                sh = p3[f"{side}_shoulder"]
                p2[f"{side}_elbow"] = project({"_": sh + np.array([0.38, 0.0, 0.0])}, camera)["_"]
                p2[f"{side}_wrist"] = project({"_": sh + np.array([0.74, 0.0, 0.0])}, camera)["_"]
        px = cam.to_px(p2)
        for name, idx in KP.items():
            kpts[i, idx] = px[name] + rng.normal(0, 1.5, 2)
            sc[i, idx] = float(np.clip(rng.normal(0.92, 0.03), 0.5, 0.999))
        kpts[i, rest] = (-100.0, -100.0)
        sc[i, rest] = 0.0

        # 人为遮挡：occl = {关节: (相位下界, 相位上界, 只在这些周期)}，which=None 表示每次
        if occl and cyc >= 0:
            for name, (lo, hi, which) in occl.items():
                if which is not None and cyc not in which:
                    continue
                if lo <= ph <= hi:
                    j = KP[name]
                    sc[i, j] = float(rng.uniform(0.01, 0.05))
                    kpts[i, j] = kpts[i, j] + rng.normal(0, 45.0, 2)

    core13 = np.stack([kpts[:, KP[n]] for n in CORE13], axis=1)
    core13_scores = np.stack([sc[:, KP[n]] for n in CORE13], axis=1)
    return dict(keypoints=kpts, scores=sc, core13=core13.astype(np.float32),
                core13_scores=core13_scores.astype(np.float32),
                image_size=np.array(IMG, np.float32),
                valid=np.ones(n, np.float32))


def save(data, name):
    path = os.path.join(SAMPLES, name)
    np.savez_compressed(path, **data)
    print("wrote", path, os.path.getsize(path) // 1024, "KB  frames=", data["keypoints"].shape[0])


def main():
    os.makedirs(SAMPLES, exist_ok=True)
    # 1) 正侧 90°：蹲得不够深（-）、躯干前倾 55°（-）、左腕/左肘在其中几次被随机挡住
    side = build(camera="side", cycles=6, lean_bottom=55.0,
                 occl={"left_wrist": (0.10, 0.30, [1, 3, 5]),
                       "left_elbow": (0.55, 0.75, [0, 2, 4])}, seed=7)
    save(side, "demo_squat_side.npz")
    # 2) 正面 0°：每次最低点双膝被躯干挡住 —— 系统性缺失，补不回来
    front = build(camera="front", cycles=6, lean_bottom=30.0, fppa=0.55,
                  occl={"left_knee": (0.30, 0.62, None),
                        "right_knee": (0.30, 0.62, None),
                        "left_ankle": (0.30, 0.62, None)}, seed=11)
    save(front, "demo_squat_front.npz")
    meta = {
        "demo_squat_side.npz": {"action": "squat", "camera": "正侧90",
                                "note": "合成：6 次深蹲，蹲深不足 + 躯干前倾 55°，腕肘偶发随机遮挡"},
        "demo_squat_front.npz": {"action": "squat", "camera": "正面0",
                                 "note": "合成：正面机位，最低点双膝被系统性遮挡，演示「补不回来」与拒答"},
        "real_test1.npz": {"action": "squat", "camera": "未知",
                           "note": "真实拍摄的一段，未标注动作与机位，用于试跑"},
    }
    with open(os.path.join(SAMPLES, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
