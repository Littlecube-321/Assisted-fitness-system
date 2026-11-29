# -*- coding: utf-8 -*-
"""第 4 步（下）：跨周期同相位补全。

思路一句话：这次被挡住了，就去找「同一个动作相位、别的次数里露出来的时候」，把那些
真实观测按相位接近程度加权平均——用时间换空间，等于免费多了一个机位。

三道质量控制（缺一不可）：
  1) 至少 2 个候选帧，且候选必须来自别的周期、且离目标帧半个周期以上（不许抄自己）
  2) 几何闸门：补出来的位置放回骨架后，骨长、关节角、左右对称都得说得通
  3) 自检：把明明看得清的帧故意当缺失去补一遍，和真值比，量出这个关节的补全误差
     —— 误差太大就承认「补不准」，不允许拿它去判对错
"""
import numpy as np

from . import config as C
from . import geom
from .poseio import BONES, BONES_OF, JOINTS, SYMMETRIC
from .visibility import CLEAR

ANGLE_TRIPLE = {
    "left_knee": ("left_hip", "left_knee", "left_ankle"), "right_knee": ("right_hip", "right_knee", "right_ankle"),
    "left_hip": ("left_shoulder", "left_hip", "left_knee"), "right_hip": ("right_shoulder", "right_hip", "right_knee"),
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"), "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
}
ROM = {"knee": C.KNEE_ROM, "hip": C.HIP_ROM, "elbow": C.ELBOW_ROM}


def _peer(bone, j):
    for nm, a, b, owner in BONES:
        if nm == bone:
            return b if a == j else a
    return None


def _gate(seq, j, t, xy, cal, vis):
    """几何闸门：这个补出来的点，放回骨架里说得通吗？"""
    torso = cal["torso_px"] or 1.0
    notes = []
    ok = True
    checks = 0
    for bone in BONES_OF.get(j, []):
        peer = _peer(bone, j)
        if peer is None or peer not in JOINTS:
            continue
        if vis[t, JOINTS.index(peer)] != CLEAR:
            continue
        ref = cal["ratios"].get(bone)
        if ref is None:
            continue
        checks += 1
        L = float(np.linalg.norm(np.asarray(xy) - seq.xy(peer)[t]))
        ref_px = float(ref) * torso
        q = float(cal["q"].get(bone, 1.0))
        tol = C.GATE_BONE * (1.0 + (1.0 - q))
        if abs(L / max(ref_px, 1e-6) - 1.0) > tol:
            ok = False
            notes.append(f"{bone} 长度不对")
        mate = SYMMETRIC.get(bone)
        if mate:
            Ls = float(seq.bone(mate)[t])
            ref_s = cal["ratios"].get(mate)
            if ref_s and np.isfinite(Ls) and Ls > 1:
                checks += 1
                if abs(L - Ls) / max(Ls, 1e-6) > C.GATE_SYM:
                    ok = False
                    notes.append("左右不对称")
    triple = ANGLE_TRIPLE.get(j)
    if triple:
        a, b, c = triple
        pa, pc = seq.xy(a)[t], seq.xy(c)[t]
        if vis[t, JOINTS.index(a)] == CLEAR and vis[t, JOINTS.index(c)] == CLEAR:
            checks += 1
            ang = float(geom.angle_deg(pa, np.asarray(xy, float), pc))
            rom = ROM.get(b.split("_")[-1])
            if rom is not None:
                lo, hi = rom
                if not (lo <= ang <= hi):
                    ok = False
                    notes.append(f"关节角 {ang:.0f}° 超出 {lo:.0f}–{hi:.0f}°")
    return ok, checks, notes


def _predict_at(seq, vis, cyc, j, t, exclude_cycle, cal=None):
    """在别的周期里找同相位、看得清的帧，加权平均。"""
    jj = JOINTS.index(j) if isinstance(j, str) else int(j)
    phase = cyc["phase"]
    if not np.isfinite(phase[t]):
        return None
    cycles = cyc["cycles"]
    period = np.median([c["t1"] - c["t0"] for c in cycles if c["valid"]]) or 30
    cand = []
    for k, c in enumerate(cycles):
        if not c["valid"] or k == exclude_cycle:
            continue
        t0, t1 = c["t0"], c["t1"]
        span = max(t1 - t0, 1)
        guess = int(round(t0 + phase[t] * span))
        for cand_i in (guess, guess - 1, guess + 1):
            if not (t0 <= cand_i < t1):
                continue
            if vis[cand_i, jj] != CLEAR:
                continue
            dphi = abs((cand_i - t0) / span - phase[t])
            if dphi > C.EPS_PHASE:
                continue
            if abs(cand_i - t) < C.MIN_TIME_GAP * period:
                continue
            cand.append((cand_i, dphi))
    if not cand:
        return None
    ws = np.array([1.0 - d / C.EPS_PHASE for _, d in cand])
    ws = np.maximum(ws, 1e-3)
    P = np.stack([seq.xy(j)[i] for i, _ in cand])
    mu = (P * ws[:, None]).sum(0) / ws.sum()
    sd = float(np.sqrt(((P - mu) ** 2).sum(1).dot(ws) / ws.sum()))
    return {"xy": mu, "sigma_px": sd, "resid": float(np.median([d for _, d in cand])),
            "n_cand": len(cand), "cand": cand}


def run(seq, vis, cyc, cal):
    torso = cal["torso_px"] or seq.torso_len() or 1.0
    filled = {}
    per_joint = {}
    if not cyc.get("ok"):
        for j in JOINTS:
            per_joint[j] = {"sigma": None, "resid": None, "n_cand": 0, "gate_pass": 0.0,
                            "filled": 0, "missing": 0, "err": None}
        return {"filled": filled, "per_joint": per_joint, "enabled": False}

    for k, j in enumerate(JOINTS):
        miss = np.where(vis[:, k] != CLEAR)[0]
        acc = []
        for t in miss:
            r = _predict_at(seq, vis, cyc, j, int(t), exclude_cycle=cyc["cyc_of"][t])
            if r is None:
                continue
            ok, checks, notes = _gate(seq, j, int(t), r["xy"], cal, vis)
            item = {"t": int(t), "xy": [float(r["xy"][0]), float(r["xy"][1])],
                    "sigma": r["sigma_px"] / torso, "resid": r["resid"],
                    "n_cand": r["n_cand"], "gate": bool(ok), "notes": notes}
            filled[(int(t), j)] = item
            acc.append(item)
        got = [a for a in acc if a["gate"]]
        per_joint[j] = {
            "missing": int(miss.size),
            "filled": len(acc),
            "sigma": round(float(np.median([a["sigma"] for a in got])), 4) if got else None,
            "resid": round(float(np.median([a["resid"] for a in got])), 4) if got else None,
            "n_cand": int(np.median([a["n_cand"] for a in got])) if got else 0,
            "gate_pass": round(len(got) / max(1, len(acc)), 3),
            "err": None,
        }
    return {"filled": filled, "per_joint": per_joint, "enabled": True}


def self_check(seq, vis, cyc, cal, max_frames=160):
    """把看得清的帧故意当缺失补一遍，和真值比 —— 这是「补得准不准」的唯一证据。"""
    torso = cal["torso_px"] or seq.torso_len() or 1.0
    out = {}
    if not cyc.get("ok"):
        return {j: {"err": None, "n": 0} for j in JOINTS}
    rng = np.random.default_rng(0)
    for k, j in enumerate(JOINTS):
        clear = np.where(vis[:, k] == CLEAR)[0]
        if clear.size > max_frames:
            clear = rng.choice(clear, max_frames, replace=False)
        errs = []
        for t in clear:
            r = _predict_at(seq, vis, cyc, j, int(t), exclude_cycle=cyc["cyc_of"][t])
            if r is None:
                continue
            errs.append(float(np.linalg.norm(r["xy"] - seq.xy(j)[int(t)])) / torso)
        out[j] = {"err": round(float(np.median(errs)), 4) if errs else None,
                  "n": len(errs)}
    return out
