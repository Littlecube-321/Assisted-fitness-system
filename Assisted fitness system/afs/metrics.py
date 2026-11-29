# -*- coding: utf-8 -*-
"""判据计算：把骨架变成可以跟参考区间比的数。

三条硬规矩（每一条都是方案里定过的）：
  1) 只用与体型无关的归一化量：除以股骨长、大腿长、肩宽、躯干长，绝不比像素
  2) 一个判据只依赖 2–3 个关节，任意一组齐了就算（左右都行），凑不齐就拒答
  3) 补出来的点只有过了几何闸门才算数，而且照样带着 G1/G2 的等级走

每个 metric 都返回 (值, 依据说明, 用到的周期数)。
"""
import numpy as np

from . import geom
from .poseio import JOINTS
from .visibility import CLEAR


def build_positions(seq, fill):
    """原始坐标 + 通过闸门的补全坐标，拼成一张「可用骨架」表。"""
    X = np.stack([seq.xy(j) for j in JOINTS], axis=1).astype(float)
    for (t, j), item in (fill.get("filled") or {}).items():
        if item.get("gate"):
            X[t, JOINTS.index(j)] = item["xy"]
    return X


def usable(vis, fill, joints, T):
    """这几帧里，这些关节是不是都能用（自己看得见，或补得出来并通过闸门）。"""
    m = np.ones(T, bool)
    for j in joints:
        k = JOINTS.index(j)
        ok = vis[:, k] == CLEAR
        if fill.get("filled"):
            for (t, jj), item in fill["filled"].items():
                if jj == j and item.get("gate"):
                    ok[t] = True
        m &= ok
    return m


def _first_available(group, usable_joints):
    for g in group:
        if all(j in usable_joints for j in g):
            return g
    return None


def _cycle_values(cycles, fn):
    vals = []
    for c in cycles:
        if not c["valid"]:
            continue
        v = fn(c["t0"], c["t1"])
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    return vals


def _side_of(group):
    for j in group:
        if j.startswith("left_"):
            return "L"
        if j.startswith("right_"):
            return "R"
    return "L"


def compute(crit, seq, vis, cyc, fill, cal):
    """返回 dict(value, unit, n_cycles, note)。值算不出来时 value=None 并说明原因。"""
    metric = crit.get("metric")
    T = seq.T
    X = build_positions(seq, fill)
    I = {j: i for i, j in enumerate(JOINTS)}
    torso = cal["torso_px"] or seq.torso_len()
    ratio = cal["ratios"]
    cycles = cyc.get("cycles") or []
    empty = {"value": None, "unit": crit.get("unit"), "n_cycles": 0, "note": ""}

    if metric is None or not crit.get("computable", True):
        empty["note"] = "本判据不计算数值"
        return empty
    if not cycles:
        empty["note"] = "没有可用的重复周期"
        return empty

    # 每条判据允许的关节组里，挑一组「能用的关节最多」的
    avail = set()
    for k, j in enumerate(JOINTS):
        if (vis[:, k] == CLEAR).mean() > 0.5 or (fill["per_joint"].get(j, {}).get("gate_pass") or 0) > 0.5:
            avail.add(j)
    group = _first_available(crit["groups"], avail)
    if group is None:
        empty["note"] = "所需关节没有一组是完整的"
        return empty

    ok_frames = usable(vis, fill, group, T)
    side = _side_of(group)
    femur = float(ratio.get(f"femur_{side}") or 0.52) * torso
    thigh = femur
    sh_w = float(ratio.get("shoulder_w") or 0.62) * torso

    def mid_xy(t, a, b):
        return (X[t, I[a]] + X[t, I[b]]) / 2.0

    if metric == "squat_depth":
        fam = femur
        f = lambda t0, t1: max(
            (float(mid_xy(t, "left_hip", "right_hip")[1] - mid_xy(t, "left_knee", "right_knee")[1]) / fam
             for t in range(t0, t1) if ok_frames[t]), default=None)
        vals = _cycle_values(cycles, f)
        if not vals:
            empty["note"] = "髋、膝在同一个周期里没有同时可用的帧"
            return empty
        return {"value": round(float(np.median(vals)), 3), "unit": "×股骨长",
                "n_cycles": len(vals), "note": "最低点髋相对膝的高度，正值＝髋低于膝"}

    if metric == "fppa":
        def f(t0, t1):
            # 取最低的那一帧
            idx = [t for t in range(t0, t1) if ok_frames[t]]
            if not idx:
                return None
            t = max(idx, key=lambda t: float(mid_xy(t, "left_hip", "right_hip")[1]))
            hip = X[t, I[[j for j in group if "hip" in j][0]]]
            knee = X[t, I[[j for j in group if "knee" in j][0]]]
            ank = X[t, I[[j for j in group if "ankle" in j][0]]]
            off = float(geom.lateral_offset(knee, hip, ank))
            return abs(off) / max(thigh, 1e-6)
        vals = _cycle_values(cycles, f)
        if not vals:
            empty["note"] = "髋、膝、踝没有同时可用的帧"
            return empty
        return {"value": round(float(np.median(vals)), 3), "unit": "×大腿长",
                "n_cycles": len(vals), "note": "最低点膝相对髋—踝连线的横向偏移（取绝对值）"}

    if metric == "torso_incline":
        def f(t0, t1):
            idx = [t for t in range(t0, t1) if ok_frames[t]]
            if not idx:
                return None
            t = max(idx, key=lambda t: float(mid_xy(t, "left_hip", "right_hip")[1]))
            sh = X[t, I[[j for j in group if "shoulder" in j][0]]]
            hp = X[t, I[[j for j in group if "hip" in j][0]]]
            return float(geom.angle_to_vertical(sh - hp))
        vals = _cycle_values(cycles, f)
        if not vals:
            empty["note"] = "肩、髋没有同时可用的帧"
            return empty
        return {"value": round(float(np.median(vals)), 1), "unit": "°",
                "n_cycles": len(vals), "note": "最低点躯干与竖直方向的夹角"}

    if metric in ("hip_angle_min", "elbow_angle_min"):
        vert = "hip" if metric.startswith("hip") else "elbow"
        up = "shoulder"
        low = "knee" if vert == "hip" else "wrist"

        def f(t0, t1):
            vals = [float(geom.angle_deg(X[t, I[[j for j in group if up in j][0]]],
                                         X[t, I[[j for j in group if vert in j][0]]],
                                         X[t, I[[j for j in group if low in j][0]]]))
                    for t in range(t0, t1) if ok_frames[t]]
            return min(vals) if vals else None
        vals = _cycle_values(cycles, f)
        if not vals:
            empty["note"] = "三个关节没有同时可用的帧"
            return empty
        return {"value": round(float(np.median(vals)), 1), "unit": "°",
                "n_cycles": len(vals), "note": "整组里最小的关节角"}

    if metric == "shoulder_abduction":
        def f(t0, t1):
            idx = [t for t in range(t0, t1) if ok_frames[t]]
            if not idx:
                return None
            t = max(idx, key=lambda t: float(X[t, I[[j for j in group if "elbow" in j][0]]][1]))
            sh = X[t, I[[j for j in group if "shoulder" in j][0]]]
            el = X[t, I[[j for j in group if "elbow" in j][0]]]
            hp = X[t, I[[j for j in group if "hip" in j][0]]]
            return float(geom.angle_deg(hp, sh, el))
        vals = _cycle_values(cycles, f)
        if not vals:
            empty["note"] = "肩、肘、髋没有同时可用的帧"
            return empty
        return {"value": round(float(np.median(vals)), 1), "unit": "°",
                "n_cycles": len(vals), "note": "肩处上臂与躯干的夹角"}

    if metric == "shoulder_y_asym":
        a, b = "left_shoulder", "right_shoulder"
        vals = [abs(float(X[t, I[a]][1] - X[t, I[b]][1])) / max(sh_w, 1e-6)
                for t in range(T) if vis[t, I[a]] == CLEAR and vis[t, I[b]] == CLEAR]
        if not vals:
            empty["note"] = "双肩没有同时看得清的帧"
            return empty
        return {"value": round(float(np.median(vals)), 3), "unit": "×肩宽",
                "n_cycles": len(cycles), "note": "左右肩高度差（全段中位数）"}

    if metric == "torso_sway":
        def f(t0, t1):
            vals = [float(geom.angle_to_vertical(X[t, I[[j for j in group if "shoulder" in j][0]]]
                                                - X[t, I[[j for j in group if "hip" in j][0]]]))
                    for t in range(t0, t1) if ok_frames[t]]
            return (max(vals) - min(vals)) if len(vals) > 2 else None
        vals = _cycle_values(cycles, f)
        if not vals:
            empty["note"] = "躯干在两个周期里都没有足够可用帧"
            return empty
        return {"value": round(float(np.median(vals)), 1), "unit": "°",
                "n_cycles": len(vals), "note": "一次重复里躯干倾角的变化幅度"}

    if metric in ("torso_lean_back", "wrist_overhead"):
        def f(t0, t1):
            idx = [t for t in range(t0, t1) if ok_frames[t]]
            if not idx:
                return None
            if metric == "torso_lean_back":
                t = max(idx, key=lambda t: float(X[t, I[[j for j in group if "shoulder" in j][0]]][1] * -1))
                sh = X[t, I[[j for j in group if "shoulder" in j][0]]]
                hp = X[t, I[[j for j in group if "hip" in j][0]]]
                v = sh - hp
                return float(np.degrees(np.arctan2(abs(v[0]), max(abs(v[1]), 1e-6))))
            t = min(idx, key=lambda t: float(X[t, I[[j for j in group if "wrist" in j][0]]][1]))
            wr = X[t, I[[j for j in group if "wrist" in j][0]]]
            sh = X[t, I[[j for j in group if "shoulder" in j][0]]]
            return abs(float(wr[0] - sh[0])) / max(torso, 1e-6)
        vals = _cycle_values(cycles, f)
        if not vals:
            empty["note"] = "顶端那一帧所需关节不可用"
            return empty
        unit = "°" if metric == "torso_lean_back" else "×躯干长"
        note = "顶端躯干相对竖直的偏角" if metric == "torso_lean_back" else "顶端手腕相对肩的水平偏移"
        return {"value": round(float(np.median(vals)), 2), "unit": unit,
                "n_cycles": len(vals), "note": note}

    empty["note"] = f"未实现的判据算法：{metric}"
    return empty
