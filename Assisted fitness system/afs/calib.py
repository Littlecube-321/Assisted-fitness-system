# -*- coding: utf-8 -*-
"""第 2 步：静止标定。

人站在那儿不动的 5 秒里，量出三件事：
  1) 这个人的骨长比例（股骨/躯干、胫骨/躯干……），全部除以躯干长，
     所以换了拍摄距离也不会变——这是单目相机唯一能稳定拿到的个体几何。
  2) 每根骨的标定质量 q ∈ [0,1]：这段里有多少帧真的看得见。
     有一根骨被挡了，就借左右对称的同一根骨，但 q 只能记 0.5（是假设出来的，不是量出来的）。
  3) 标定段本身是否「真的静止」（髋部几乎不动），否则说明用户没照做。

q 后面的用处：q 越低，骨长闸门放得越宽（宁可漏判也别误判），并且可见性评级更保守。
"""
import numpy as np

from . import config as C
from . import geom
from .poseio import BONES, BONES_OF, JOINTS, SYMMETRIC


def _endpoint_mask(seq, name, a, b):
    """这根骨的两端在这段里看得见吗（置信度过阈值）。"""
    if name == "torso":
        s = np.minimum(seq.midscore("left_shoulder", "right_shoulder"),
                       seq.midscore("left_hip", "right_hip"))
    else:
        s = np.minimum(seq.score(a), seq.score(b))
    return s >= C.TAU_S


def estimate(seq):
    T = seq.T
    n_seg = int(round(C.CALIB_SECONDS * seq.fps))
    n_seg = int(max(10, min(T, n_seg)))
    sl = slice(0, n_seg)

    torso_px = seq.torso_len()
    flags = []

    # --- 是否真的静止 ---
    hip = seq.mid("left_hip", "right_hip")[sl]
    speed = np.linalg.norm(np.diff(hip, axis=0), axis=-1) / max(torso_px, 1e-6)
    still = bool(speed.size and np.median(speed) < C.STILL_SPEED)
    if not still:
        flags.append("标定段（开头 5 秒）里身体在动，骨长可能量不准，误差会更大")

    # --- 逐骨量比例 ---
    ratios, qs, src = {}, {}, {}
    for name, a, b, _ in BONES:
        L = seq.bone(name)[sl]
        ok = _endpoint_mask(seq, name, a, b)[sl] & np.isfinite(L) & (L > 1)
        if ok.sum() >= 5:
            med = float(np.median(L[ok]))
            band = ok & (L > med * C.BONE_OK_RANGE[0]) & (L < med * C.BONE_OK_RANGE[1])
            q = float(band.sum()) / max(1, ok.sum())
            ratios[name] = med / max(torso_px, 1e-6)
            qs[name] = min(1.0, q)
            src[name] = "实测"
        else:
            ratios[name] = float("nan")
            qs[name] = 0.0
            src[name] = "未量到"

    # --- 量不到的骨：借左右对称 ---
    for name in list(ratios):
        if not np.isfinite(ratios[name]):
            mate = SYMMETRIC.get(name)
            if mate and np.isfinite(ratios.get(mate, float("nan"))):
                ratios[name] = ratios[mate]
                qs[name] = 0.5
                src[name] = "由左右对称假设"
                flags.append(f"{name} 在标定段看不见，按左右对称假设补齐（可信度记 0.5）")
            else:
                qs[name] = 0.0

    # --- 关节级 q：这个关节挂的骨里最差的那根 ---
    q_joint = {}
    for j in JOINTS:
        bones = [b for b in BONES_OF.get(j, []) if np.isfinite(ratios.get(b, float("nan")))]
        q_joint[j] = min((qs[b] for b in bones), default=1.0) if bones else 1.0

    good = [qs[b] for b in ratios if np.isfinite(ratios[b])]
    q_overall = float(np.mean(good)) if good else 0.0

    return {
        "seg": [0, int(n_seg)],
        "seconds": round(n_seg / max(seq.fps, 1e-6), 2),
        "still": still,
        "torso_px": torso_px,
        "ratios": {k: (round(float(v), 4) if np.isfinite(v) else None) for k, v in ratios.items()},
        "q": {k: round(float(v), 3) for k, v in qs.items()},
        "q_joint": {k: round(float(v), 3) for k, v in q_joint.items()},
        "q_overall": round(q_overall, 3),
        "source": src,
        "flags": flags,
        "too_small": torso_px < C.MIN_BODY_PIXELS,
    }


def tau_l_eff(cal, bone_name):
    """骨长闸门的有效阈值：标定越不可信，闸门放得越宽。"""
    q = float(cal["q"].get(bone_name, 1.0))
    return C.TAU_L * (1.0 + (1.0 - q))
