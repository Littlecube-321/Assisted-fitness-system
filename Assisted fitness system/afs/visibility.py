# -*- coding: utf-8 -*-
"""第 3 步：逐帧逐关节的三态可见性。

三路证据各投一票，两票成立就判「缺失」，只有一票成立判「部分遮挡」：
  e1 置信度：这个点的 score 掉到 0.30 以下
  e2 骨长：  它挂的骨（股骨/胫骨/上臂/前臂）长度偏离标定值太多 —— 说明位置错了
  e3 跳变：  相邻两帧位移超过 0.35 倍躯干长 —— 说明这一帧是被猜出来的

为什么不是「score 一低就算看不见」：实测里 score 低但位置对的点很多（大面积同色背景、
侧影边缘），只看 score 会把好点误杀。反过来只看骨长，会把真的在屈膝的点判成错。
所以三票投票，并且按「位置对优先」的思路——e2/e3 是主证据，e1 只做辅助。

occ(j,t)：遮挡率。有分割掩码就直接算；没有就退化成「邻域置信度反推」的近似值，
并明确标注 occ_source，不让下游把它当真值用。
"""
import numpy as np

from . import config as C
from . import geom
from .calib import tau_l_eff
from .poseio import BONES, BONES_OF, JOINTS

CLEAR, PARTIAL, MISSING = 2, 1, 0
VIS_NAME = {2: "清晰", 1: "部分遮挡", 0: "缺失"}


def _e1(seq):
    S = np.stack([seq.score(j) for j in JOINTS], axis=1)      # (T,J)
    return (S < C.TAU_S), S


def _rollmed(x, win):
    """滑动中位数：只跟「这一小段前后」比，不跟全程比。"""
    n = x.size
    if n < 3:
        return x.astype(float).copy()
    win = max(3, int(win) | 1)
    pad = win // 2
    xp = np.pad(x.astype(float), pad, mode="edge")
    out = np.empty(n)
    for i in range(n):
        out[i] = np.median(xp[i:i + win])
    return out


def _e2(seq, cal):
    """骨长一致性：跟自己前后 1 秒的中位数比，而不是跟一个固定常数比。

    为什么：正视深蹲时股骨被投影压短 30% 是正常现象，用固定参考值会把正常动作
    判成「点错了」；但检测错误造成的是「突然」变长变短，滑动中位数能抓这种。
    """
    T = seq.T
    win = max(5, int(round(seq.fps * 1.0)) | 1)
    bad = np.zeros((T, len(JOINTS)), bool)
    dev_max = np.zeros((T, len(JOINTS)))
    for k, j in enumerate(JOINTS):
        for bone in BONES_OF.get(j, []):
            ref = cal["ratios"].get(bone)
            if ref is None:
                continue
            L = seq.bone(bone).astype(float)
            med = np.nanmedian(L) if np.isfinite(L).any() else 0.0
            L = np.nan_to_num(L, nan=med, posinf=med, neginf=med)
            base = np.maximum(_rollmed(L, win), 1e-6)
            dev = np.abs(L / base - 1.0)
            bad[:, k] |= dev > tau_l_eff(cal, bone)
            dev_max[:, k] = np.maximum(dev_max[:, k], dev)
    return bad, dev_max


def _e3(seq, torso):
    """帧间跳变：跟这个关节自己平时的速度比，快关节不许被误杀。"""
    T = seq.T
    X = np.stack([seq.xy(j) for j in JOINTS], axis=1)          # (T,J,2)
    d = np.zeros((T, len(JOINTS)))
    d[1:] = np.linalg.norm(np.diff(X, axis=0), axis=-1) / max(torso, 1e-6)
    d[1:] = np.maximum(d[1:], d[:-1])                          # 前向、后向都算一次
    win = max(5, int(round(seq.fps * 0.8)) | 1)
    typ = np.stack([_rollmed(d[:, k], win) for k in range(d.shape[1])], axis=1)
    thr = np.maximum(C.TAU_V, 4.0 * np.maximum(typ, 0.02))
    return d > thr, d


def _occ_proxy(seq, vis):
    """没有分割掩码时：用邻域置信度反推一个「大概被挡了多少」。"""
    S = np.stack([seq.score(j) for j in JOINTS], axis=1)
    nb = np.empty_like(S)
    for k in range(S.shape[1]):
        lo, hi = max(0, k - 1), min(S.shape[1], k + 2)
        nb[:, k] = geom.smooth(S[:, lo:hi].mean(axis=1), 5)
    occ = np.zeros_like(S)
    for k in range(S.shape[1]):
        clear_vals = nb[vis[:, k] == CLEAR, k]
        base = np.median(clear_vals) if clear_vals.size > 3 else np.median(nb[:, k])
        base = max(base, 1e-3)
        occ[:, k] = np.clip(1.0 - nb[:, k] / base, 0.0, 1.0)
    return occ, "邻域置信度反推（未提供分割掩码）"


def classify(seq, cal):
    T = seq.T
    torso = cal["torso_px"] or seq.torso_len()
    b1, Sc = _e1(seq)
    b2, dev = _e2(seq, cal)
    b3, jump = _e3(seq, torso)
    votes = b1.astype(np.int8) + b2.astype(np.int8) + b3.astype(np.int8)

    vis = np.full((T, len(JOINTS)), CLEAR, np.int8)
    vis[votes >= 1] = PARTIAL
    vis[votes >= C.VOTE_DOWN] = MISSING
    for k in range(len(JOINTS)):
        vis[:, k] = geom.majority(vis[:, k], C.SMOOTH_WIN)

    occ, occ_src = _occ_proxy(seq, vis)
    return {
        "vis": vis,
        "occ": occ,
        "occ_source": occ_src,
        "votes": votes,
        "dev": dev,
        "jump": jump,
        "score": Sc,
        "legend": {"2": "清晰", "1": "部分遮挡", "0": "缺失"},
        "ratios": {
            j: {"clear": round(float((vis[:, k] == CLEAR).mean()), 3),
                "partial": round(float((vis[:, k] == PARTIAL).mean()), 3),
                "missing": round(float((vis[:, k] == MISSING).mean()), 3),
                "occ_mean": round(float(occ[:, k].mean()), 3)}
            for k, j in enumerate(JOINTS)
        },
    }
