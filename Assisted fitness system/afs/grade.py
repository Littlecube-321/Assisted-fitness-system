# -*- coding: utf-8 -*-
"""第 5 步：逐关节评级，以及「判据能不能放行」。

两个层次必须分开（这是方案里最容易讲混的地方）：
    关节级：这个关节在视频里到底可不可用 —— 四类之一
    判据级：一条判据要用 2–3 个关节，取里面最弱的那个 —— 放行 / 只给方向 / 拒答

四类：
    清晰            大部分帧自己就看得到，不用补
    缺失但可补      有缺的相位，但别的周期补得回来，且补得准
    缺失且补不回    某些相位在每一次重复里都被挡（系统性缺失），换机位才行
    质量差不可信    标定不可信、或补出来的位置过不了几何闸门

等级（只对「补出来的数」有意义）：
    G2 可以给数值   G1 只能给方向   G0 拒答
"""
import numpy as np

from . import config as C
from .poseio import JOINTS, LABEL

CLEAR, FILLABLE, UNFILLABLE, UNRELIABLE = "清晰", "缺失但可补", "缺失且补不回", "质量差不可信"
G2, G1, G0 = "G2", "G1", "G0"


def _score(fj, sigma_scale=C.SCALE_SIGMA, resid_scale=C.SCALE_RESID):
    """四量等权合成：离散度、相位残差、闸门不通过率、候选太少。"""
    if fj.get("sigma") is None:
        return None, None
    a = float(np.clip(fj["sigma"] / sigma_scale, 0, 1))
    b = float(np.clip((fj.get("resid") or 0) / resid_scale, 0, 1))
    c = float(np.clip(1.0 - fj.get("gate_pass", 0), 0, 1))
    d = float(np.clip(1.0 / max(fj.get("n_cand", 1), 1), 0, 1))
    s = C.W_EQUAL * (a + b + c + d)
    return round(s, 4), {"sigma": a, "resid": b, "gate": c, "ncand": d}


def joint_states(seq, vis, cyc, fill, errs, cal):
    out = {}
    for k, j in enumerate(JOINTS):
        clear = float((vis[:, k] == 2).mean())
        D = float(cyc["grid"]["D"][k]) if cyc.get("ok") else None
        fj = dict(fill["per_joint"].get(j, {}))
        err = (errs or {}).get(j, {}).get("err")
        fj["err"] = err
        q = float(cal["q_joint"].get(j, 1.0))
        reason = ""
        cyc_ok = bool(cyc.get("ok"))
        if cal.get("too_small"):
            cls, G = UNRELIABLE, G0
            reason = "人体在画面里太小（躯干不足 120 像素），关键点本身不可信"
        elif q < 0.5:
            cls, G = UNRELIABLE, G0
            reason = f"标定段里这个关节没量准（q={q:.2f}），骨长闸门不可用"
        elif clear >= C.CLEAR_RATIO and (D is None or D <= 0.02 or not cyc_ok):
            cls, G = CLEAR, G2
            reason = (f"{clear*100:.0f}% 的帧直接看得见" if cyc_ok
                      else f"{clear*100:.0f}% 的帧直接看得见（这段没切出周期，但用看得见的帧就够）")
        elif clear >= C.PARTIAL_RATIO and (D is None or D <= 0.02 or not cyc_ok):
            # 缺的那部分不集中在某个相位，用看得见的帧取值就够，只是说话要软一点
            cls = CLEAR
            G = G1 if clear < C.CLEAR_RATIO else G2
            reason = (f"{clear*100:.0f}% 的帧直接看得见，缺的是零星帧"
                      f"（系统性缺失 {D*100:.0f}%），按观测帧取值" if cyc_ok
                      else f"{clear*100:.0f}% 的帧直接看得见，缺的是零星帧，按观测帧取值")
        elif not cyc_ok:
            # 周期都没切出来，D 只是个占位值，不能拿它说「每次都挡住」
            cls, G = UNRELIABLE, G0
            reason = "这段视频没切出完整重复，判断不了缺失的相位能不能被补回来"
        elif (D or 0.0) > C.SYSTEMATIC_D:
            cls, G = UNFILLABLE, G0
            reason = f"{D*100:.0f}% 的相位在每次重复里都被挡住，跨周期补不回来"
        elif (fj.get("n_cand") or 0) >= C.MIN_CANDIDATES and fj.get("gate_pass", 0) >= 0.6 \
                and (err is None or err <= C.FILL_ERR_OK):
            s, parts = _score(fj)
            if s is None:
                cls, G = UNRELIABLE, G0
                reason = "有缺失但补全统计不完整"
            else:
                cls = FILLABLE
                G = G2 if s <= C.TAU_G2 else (G1 if s <= C.TAU_G1 else G0)
                reason = (f"缺 {(1-clear)*100:.0f}% 的帧，但有 {fj['n_cand']} 个同相位候选，"
                          f"闸门通过率 {fj['gate_pass']*100:.0f}%，自检误差 {err if err is not None else float('nan'):.3f} 躯干长")
        else:
            cls, G = UNRELIABLE, G0
            bad = []
            if (fj.get("n_cand") or 0) < C.MIN_CANDIDATES:
                bad.append("同相位候选不足")
            if fj.get("gate_pass", 0) < 0.6:
                bad.append("几何闸门通过率低")
            if err is not None and err > C.FILL_ERR_OK:
                bad.append(f"自检误差 {err:.3f} 太大")
            reason = "补出来的数不可信：" + ("、".join(bad) if bad else "证据不足")

        s, parts = (0.0, None) if cls == CLEAR else (_score(fj) if cls == FILLABLE else (None, None))
        out[j] = {
            "joint": j, "label": LABEL[j], "class": cls, "grade": G,
            "clear_ratio": round(clear, 3), "D": (round(D, 3) if D is not None else None),
            "q": round(q, 3), "fill": {kk: fj.get(kk) for kk in ("sigma", "resid", "n_cand", "gate_pass", "err")},
            "score": s, "parts": parts, "reason": reason,
        }
    return out


def criterion_gate(crit, states, camera):
    """一条判据：需要的那 2–3 个关节，任意一组齐了就能算。"""
    if not crit.get("computable", True):
        return {"allowed": False, "joints": [], "grade": G0,
                "reason": "本判据需要检测器械本身，仅靠人体关键点算不出来（白名单不收）"}
    cam = crit.get("cameras", {}).get(camera, "○")
    if cam == "○":
        return {"allowed": False, "joints": [], "grade": G0,
                "reason": f"当前机位（{camera}）看不到这个平面，需要 {best_camera(crit)}"}

    best = None
    for group in crit["groups"]:
        js = [states[j] for j in group]
        worst = min(js, key=lambda s: (s["grade"] != G2, s["grade"] == G0))
        if all(s["class"] in (CLEAR, FILLABLE) and s["grade"] == G2 for s in js):
            best = {"group": group, "grade": G2}
            break
        if all(s["class"] == CLEAR or (s["class"] == FILLABLE and s["grade"] == G1) for s in js) and best is None:
            best = {"group": group, "grade": G1}
    if best is None:
        # 找一个最接近可用的小组，用来解释为什么不行
        group = min(crit["groups"], key=lambda g: sum(1 for j in g if states[j]["class"] in (CLEAR, FILLABLE)))
        blockers = [states[j] for j in group if states[j]["class"] not in (CLEAR, FILLABLE)]
        if blockers:
            b = blockers[0]
            why = f"{b['label']}：{b['reason']}"
        else:
            why = "所需关节只能给方向级结论"
        return {"allowed": False, "joints": group, "grade": G0, "reason": why}
    cap = G1 if cam == "◐" else G2
    grade = G2 if (best["grade"] == G2 and cap == G2) else G1
    return {"allowed": True, "joints": best["group"], "grade": grade,
            "reason": ("机位只是斜看，只能给方向" if cap == G1 else "")}


def best_camera(crit):
    order = ["●", "◐"]
    for want in order:
        for c, v in crit.get("cameras", {}).items():
            if v == want:
                return c
    return "正侧90"
