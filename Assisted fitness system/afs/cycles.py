# -*- coding: utf-8 -*-
"""第 4 步（上）：周期切分、相位，以及「补不补得回来」的分水岭 n(φ)。

为什么这一步是整个系统的分水岭：
    视频里「有时看得清」有两种，它们长得一样，命运完全不同。
      A 随机遮挡：这次被挡，下次同一个姿势就露出来了  -> 跨周期补全有效
      B 系统性遮挡：器械/自己身体每次都挡在同一个位置    -> 补全毫无收益，只能换机位
    判别方法就是把相位切成 20 个格子，数每个格子在 K 个周期里看得清几次：
      n(φ) = 0            系统性缺失，补不回来（换机位）
      0 < n(φ) < K        随机缺失，可补
      n(φ) = K            这个相位根本不用补

帧率假设：npz 不存帧率，默认按 30fps，可在调用时覆盖。
"""
import numpy as np

from . import config as C
from . import geom
from .poseio import JOINTS
from .visibility import CLEAR

BOUNDARY_NAMES = {"hip_y": "髋部高度", "wrist_y": "手腕高度", "shoulder_y": "肩部高度"}


def driver_series(seq, action):
    key = action.get("driver", "hip_y")
    if key == "hip_y":
        y = seq.mid("left_hip", "right_hip")[:, 1]
    elif key == "wrist_y":
        y = (seq.xy("left_wrist")[:, 1] + seq.xy("right_wrist")[:, 1]) / 2.0
    elif key == "shoulder_y":
        y = seq.mid("left_shoulder", "right_shoulder")[:, 1]
    else:
        y = seq.mid("left_hip", "right_hip")[:, 1]
    return geom.interp_nan(y), BOUNDARY_NAMES.get(key, key)


def _find_boundaries(y, fps, start=0):
    """找「站直/回到起点」的那些时刻：以驱动量的局部最小值为准。

    这里不用「prominence」判峰，因为一次重复的峰在 ±0.25 秒的窗口里根本露不出来；
    改成「贴底 + 局部最小」：先取全程最低点往上的 20% 作为「起点带」，
    再在带内找局部最小，最后把挨得太近的合并成一个。
    """
    smooth = geom.smooth(y, max(3, int(round(fps * 0.12)) | 1))
    n = smooth.size
    if n < 8:
        return np.array([], int), None
    lo, hi = float(np.nanmin(smooth)), float(np.nanmax(smooth))
    amp = hi - lo
    if amp <= 1e-6:
        return np.array([], int), amp
    band = lo + 0.20 * amp
    w = max(3, int(round(fps * 0.25)))
    cand = []
    for i in range(max(1, start), n - 1):
        lo_i, hi_i = max(0, i - w), min(n, i + w + 1)
        seg = smooth[lo_i:hi_i]
        if smooth[i] <= band and smooth[i] <= seg.min() + 1e-9:
            cand.append(i)
    if not cand:
        return np.array([], int), amp
    gap = max(3, int(round(fps * 0.8)))     # 最短周期 1 秒，比这更近的一定是同一个起点
    clusters, cur = [], [cand[0]]
    for i in cand[1:]:
        if i - cur[-1] < gap:
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    clusters.append(cur)
    # 一个「起点」往往是一小段平台，取这段平台的中位帧当边界，比取最低点更稳
    merged = [int(np.median(np.array(cl))) for cl in clusters]
    # 视频常常在「站直」时结束：最后一帧还贴着底带，就把它也算一个起点
    if merged and (n - 1 - merged[-1]) > gap and smooth[-1] <= band + 0.05 * amp:
        merged.append(n - 1)
    return np.array(merged, int), amp


def split(seq, action, vis, start_frame=None):
    if isinstance(vis, dict):          # 也可以直接把 visibility.classify 的结果丢进来
        vis = vis["vis"]
    y, dname = driver_series(seq, action)
    fps = seq.fps
    if start_frame is None:
        start_frame = int(round(C.CALIB_SECONDS * fps))   # 标定段不参与重复切分
    start_frame = int(max(0, min(seq.T - 2, start_frame)))
    b, amp = _find_boundaries(y, fps, start=start_frame)

    cycles = []
    for k in range(len(b) - 1):
        t0, t1 = int(b[k]), int(b[k + 1])
        seg = y[t0:t1 + 1]
        dur = (t1 - t0) / fps
        a = float(np.nanmax(seg) - np.nanmin(seg)) if seg.size else 0.0
        cycles.append({"t0": t0, "t1": t1, "dur": round(dur, 3), "amp": round(a, 2),
                       "valid": False, "reason": ""})

    if not cycles:
        return _empty(seq, dname, "没有检测到任何完整的重复，可能是动作没做完或驱动量太平")

    med_amp = float(np.median([c["amp"] for c in cycles])) or 1.0
    for c in cycles:
        if not (C.PERIOD_RANGE[0] <= c["dur"] <= C.PERIOD_RANGE[1]):
            c["reason"] = f"单次时长 {c['dur']}s 不在合理区间"
        elif c["amp"] < C.AMP_RATIO * med_amp:
            c["reason"] = "幅度只有其余的一半左右，像半程或失败，整段丢弃"
        else:
            c["valid"] = True

    valid = [c for c in cycles if c["valid"]]
    durs = np.array([c["dur"] for c in valid]) if valid else np.array([])
    cv = float(durs.std() / durs.mean()) if durs.size > 1 else 0.0

    phase = np.full(seq.T, np.nan)
    cyc_of = np.full(seq.T, -1, int)
    for idx, c in enumerate(cycles):
        if not c["valid"]:
            continue
        t0, t1 = c["t0"], c["t1"]
        span = max(t1 - t0, 1)
        phase[t0:t1] = (np.arange(t0, t1) - t0) / span
        cyc_of[t0:t1] = idx

    if len(valid) < C.MIN_CYCLES:
        return _empty(seq, dname, f"只找到 {len(valid)} 个有效周期，至少需要 {C.MIN_CYCLES} 个才给结论",
                      cycles=cycles, valid=valid, cv=cv, phase=phase, cyc_of=cyc_of, amp=amp)

    grid = phase_grid(seq, vis, phase, cyc_of, cycles)
    return {
        "ok": True,
        "driver": dname,
        "reason": "",
        "boundaries": [int(x) for x in b],
        "cycles": cycles,
        "n_cycles": len(cycles),
        "n_valid": len(valid),
        "cv": round(cv, 3),
        "stable": cv <= 0.15,
        "amp": round(float(amp), 2) if amp else None,
        "phase": phase,
        "cyc_of": cyc_of,
        "grid": grid,
    }


def _empty(seq, dname, reason, cycles=None, valid=None, cv=0.0, phase=None, cyc_of=None, amp=None):
    J = len(JOINTS)
    return {
        "ok": False, "driver": dname, "reason": reason,
        "boundaries": [], "cycles": cycles or [], "n_cycles": len(cycles or []),
        "n_valid": len(valid or []), "cv": round(cv, 3), "stable": False,
        "amp": amp, "phase": np.full(seq.T, np.nan), "cyc_of": np.full(seq.T, -1, int),
        "grid": {"n": np.zeros((C.M_BINS, J), int), "present": np.zeros((C.M_BINS, J), int),
                 "D": np.zeros(J), "bins": [i / C.M_BINS for i in range(C.M_BINS)]},
    }


def phase_grid(seq, vis, phase, cyc_of, cycles):
    """相位格子 × 关节 的「看得清次数」表。"""
    M, J = C.M_BINS, len(JOINTS)
    n = np.zeros((M, J), int)
    present = np.zeros((M, J), int)
    valid_idx = [i for i, c in enumerate(cycles) if c["valid"]]

    for m in range(M):
        lo, hi = m / M, (m + 1) / M
        for k in valid_idx:
            c = cycles[k]
            t0, t1 = c["t0"], c["t1"]
            span = max(t1 - t0, 1)
            idx = np.arange(t0, t1)
            ph = (idx - t0) / span
            sel = idx[(ph >= lo) & (ph < hi)]
            if sel.size == 0:
                continue
            present[m, :] += 1
            for j in range(J):
                if (vis[sel, j] == CLEAR).mean() >= 0.5:
                    n[m, j] += 1

    # 系统性缺失占比 D_j：这个格子「本周期该有、但一次都没看清」
    D = np.zeros(J)
    for j in range(J):
        stuck = (n[:, j] == 0) & (present[:, j] > 0)
        D[j] = float(stuck.sum()) / max(1, (present[:, j] > 0).sum())
    return {"n": n, "present": present, "D": D,
            "bins": [round((m + 0.5) / M, 3) for m in range(M)]}
