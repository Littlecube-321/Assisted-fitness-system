# -*- coding: utf-8 -*-
"""第 6 步：把前面所有证据组装成人能看懂的一份结论。

输出严格遵守方案里定的「四种形态」：
    观测    这个关节自己看得见 -> 直接报数值
    推断G2  补得准 -> 可以报数值
    推断G1  补得将就 -> 只说方向，不报数值
    拒答    补不回来 / 不可信 -> 给原因 + 告诉你换什么机位
以及「一次最多报 3 条错误」和「只给方向性建议、不给数值处方」。
"""
import numpy as np

from . import config as C
from . import compare, grade, registry
from .poseio import JOINTS, LABEL


def _rd(x, n=3):
    if x is None:
        return None
    try:
        return round(float(x), n)
    except (TypeError, ValueError):
        return x


def _part_hint(c):
    """把判据依赖的关节说成人话，用在「换角度」的提示里。"""
    js = [LABEL.get(j, j) for j in (c.get("joints") or [])]
    if not js:
        return "相关关节"
    return "、".join(js[:2])


def build(seq, act, camera, cal, vres, cyc, fres, states, crit_items):
    # ---------- 总体结论 ----------
    allowed = [c for c in crit_items if c["status"] in ("已判定", "只给方向")]
    refused = [c for c in crit_items if c["status"] == "拒答"]
    if cal.get("too_small"):
        level, headline = "拒答", "这段视频没法评：人在画面里太小，关键点本身就不可信"
    elif not cyc.get("ok"):
        level, headline = "拒答", f"这段视频没法评：{cyc.get('reason')}"
    elif not allowed:
        level, headline = "拒答", "这个机位下没有一条判据能给出可信结论"
    elif refused:
        level, headline = "部分可评估", f"{len(allowed)} 条判据能评，{len(refused)} 条只能拒答"
    else:
        level, headline = "可评估", "所有判据都能给出可信结论"

    # ---------- 错误（最多 3 条，按严重程度排） ----------
    bad = [c for c in allowed if c.get("ok") is False]
    bad.sort(key=lambda c: (-(c.get("z") or 0), -c.get("severity", 1)))
    errors = []
    for c in bad[: C.MAX_ERRORS]:
        errors.append({
            "criterion": c["id"], "name": c["name"], "value": c["value_text"],
            "deviation": c.get("deviation", ""), "z": c.get("z"),
            "advice": c.get("advice_text", ""), "grade": c["grade"],
            "form": "观测" if c["grade"] == grade.G2 else "推断G1",
        })
    soft = []
    for c in allowed:
        if c.get("ok") is False and c not in bad[: C.MAX_ERRORS]:
            soft.append({"name": c["name"], "note": "还有一条不合格，但先改上面这几条更划算"})
    # 其余判据一律折叠，不铺开（避免信息过载）
    hidden = len(bad) - len(errors)
    if hidden > 0:
        soft.append({"name": f"另有 {hidden} 条判据不合格", "note": "按严重程度排序后未展开"})

    # ---------- 拒答原因 + 该换什么机位 ----------
    retake = []
    if not cyc.get("ok"):
        # 周期都没切出来，换机位没用，要先把动作做完整
        retake.append({
            "criterion": "", "name": "整段视频", "reason": cyc.get("reason", ""),
            "camera": "",
            "tip": ("这段视频里没有切出完整的重复动作：要么动作没做完，要么幅度太平、"
                    "要么中间停顿太久。请从头到尾完整做 5 次以上，每次到底部停半秒，"
                    "中间不要长时间静止，再把整段（含开头 5 秒站直）一起传上来。"),
        })
        refused = []
    for c in refused:
        need = c.get("need_camera", "")
        if need and need == camera:
            # 已经站在最佳机位上了，问题不是机位而是「这个位置就是被挡住」
            need = ""
            tip = (f"当前已经是这条判据的最佳机位，问题在于该关节每次到了同一处就被挡住，"
                   f"跨周期补不回来。请把机位抬高一点或偏开 15°–30°，让{_part_hint(c)}在最底部也露出来。")
        else:
            tip = (f"换到「{need}」再拍一次；这是这条判据唯一能看清的平面。"
                   if need else c["reason"])
        retake.append({"criterion": c["id"], "name": c["name"], "reason": c["reason"],
                       "camera": need, "tip": tip})
    cam_tip = {}
    for r in retake:
        if r["camera"]:
            cam_tip.setdefault(r["camera"], []).append(r["name"])
    retake_tip = [{"camera": k, "why": "、".join(v)} for k, v in cam_tip.items()]

    # ---------- 关节表 ----------
    joints = []
    for j in JOINTS:
        s = states[j]
        joints.append({
            "joint": j, "label": LABEL[j], "class": s["class"], "grade": s["grade"],
            "clear_ratio": s["clear_ratio"], "D": s["D"], "q": s["q"],
            "form": "观测" if s["class"] == grade.CLEAR else ("推断" if s["class"] == grade.FILLABLE else "拒答"),
            "reason": s["reason"],
            "fill": {k: _rd(v, 4) for k, v in s["fill"].items()},
            "score": s["score"],
        })

    # ---------- 相位 × 关节 的可见次数图 ----------
    grid = cyc["grid"]
    heat = {
        "bins": [round((m + 0.5) / C.M_BINS, 3) for m in range(C.M_BINS)],
        "n": [[int(v) for v in row] for row in np.asarray(grid["n"]).T],       # 行=关节
        "present": [[int(v) for v in row] for row in np.asarray(grid["present"]).T],
        "D": [round(float(v), 3) for v in np.asarray(grid["D"])],
        "joints": [LABEL[j] for j in JOINTS],
        "n_cycles": cyc.get("n_valid", 0),
    }

    # ---------- 周期信息 ----------
    cyc_info = {
        "ok": bool(cyc.get("ok")), "driver": cyc.get("driver"),
        "n_cycles": cyc.get("n_cycles", 0), "n_valid": cyc.get("n_valid", 0),
        "cv": cyc.get("cv"), "stable": cyc.get("stable"),
        "reason": cyc.get("reason", ""),
        "durations": [c["dur"] for c in (cyc.get("cycles") or [])],
        "valid": [bool(c["valid"]) for c in (cyc.get("cycles") or [])],
    }

    # ---------- 技术细节 ----------
    tech = {
        "calibration": {k: cal[k] for k in ("still", "q_overall", "seconds", "torso_px", "flags", "source", "ratios", "q")},
        "visibility": {"occ_source": vres["occ_source"], "ratios": vres["ratios"]},
        "fill_enabled": fres.get("enabled"),
        "thresholds": {
            "tau_s": C.TAU_S, "tau_l": C.TAU_L, "tau_v": C.TAU_V,
            "m_bins": C.M_BINS, "eps_phase": C.EPS_PHASE,
            "tau_g2": C.TAU_G2, "tau_g1": C.TAU_G1, "min_cycles": C.MIN_CYCLES,
        },
        "ref_source": registry.ref_source(),
    }

    return {
        "ok": True,
        "meta": {
            "file": seq.name, "action": act["name"], "action_id": act["id"],
            "camera": camera, "frames": int(seq.T),
            "seconds": round(seq.duration(), 2), "fps": seq.fps,
            "image_size": list(seq.image_size),
        },
        "verdict": {"level": level, "headline": headline,
                    "allowed": len(allowed), "refused": len(refused),
                    "errors": len(errors)},
        "errors": errors,
        "soft": soft,
        "retake": retake,
        "retake_tip": retake_tip,
        "joints": joints,
        "criteria": crit_items,
        "heat": heat,
        "cycles": cyc_info,
        "tech": tech,
    }
