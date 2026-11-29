# -*- coding: utf-8 -*-
"""几何小工具：只依赖 numpy，全部是纯函数，方便单独测试。"""
import numpy as np


def dist(p, q):
    """两点距离。p/q 可以是 (...,2)。"""
    return np.linalg.norm(np.asarray(p, float) - np.asarray(q, float), axis=-1)


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def angle_deg(a, b, c):
    """b 为顶点，返回 ∠abc（度）。支持 (...,2) 批量。"""
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    v1, v2 = a - b, c - b
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    cos = np.sum(v1 * v2, axis=-1) / np.maximum(n1 * n2, 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def angle_to_vertical(v):
    """向量与竖直方向（向下为 0°）的夹角，返回 0–180 度。"""
    v = np.asarray(v, float)
    horiz = v[..., 0]
    vert = v[..., 1]                       # 图像坐标里 y 向下
    return np.degrees(np.arctan2(np.abs(horiz), np.abs(vert)))


def lateral_offset(p, a, b):
    """点 p 相对直线 ab 的带符号横向偏移（用垂直方向的叉积，返回像素）。"""
    p, a, b = (np.asarray(x, float) for x in (p, a, b))
    ab = b - a
    ap = p - a
    cross = ab[..., 0] * ap[..., 1] - ab[..., 1] * ap[..., 0]
    return cross / np.maximum(np.linalg.norm(ab, axis=-1), 1e-9)


def smooth(x, win=5):
    """滑动平均，两端用边缘值填充。"""
    x = np.asarray(x, float)
    if win <= 1 or x.size == 0:
        return x.copy()
    k = np.ones(win) / win
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, k, mode="valid")[: x.size]


def majority(x, win=3):
    """对整数序列做多数滤波（三态标签用）。"""
    x = np.asarray(x)
    if win <= 1 or x.size == 0:
        return x.copy()
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    out = np.empty_like(x)
    for i in range(x.size):
        seg = xp[i: i + win]
        vals, counts = np.unique(seg, return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out


def nanmedian(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def robust_std(x):
    """用 MAD 估标准差，抗少量离群点。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return 0.0
    mad = np.median(np.abs(x - np.median(x)))
    return float(1.4826 * mad)


def interp_nan(y):
    """线性插值补掉序列里的 nan（只在展示端用，不参与判据计算）。"""
    y = np.asarray(y, float).copy()
    idx = np.arange(y.size)
    good = np.isfinite(y)
    if good.sum() < 2:
        return y
    y[~good] = np.interp(idx[~good], idx[good], y[good])
    return y
