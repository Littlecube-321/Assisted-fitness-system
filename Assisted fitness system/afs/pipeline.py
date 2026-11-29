# -*- coding: utf-8 -*-
"""把七个模块串成一条流水线。这里不写任何算法，只负责顺序与传参。

    seq  ->  calib  ->  visibility  ->  cycles  ->  fill(+self_check)
         ->  grade(关节)  ->  metrics+compare(判据)  ->  report

想单独调试某一步，就直接调用那一个模块，不需要跑整条链。
"""
import time

from . import calib, compare, cycles, fill, grade, metrics, registry, report, visibility
from .poseio import PoseSeq


def _crit_item(crit, gate, m=None, jd=None, cam_note=""):
    item = {
        "id": crit["id"], "name": crit["name"], "plane": crit.get("plane", ""),
        "unit": crit.get("unit", ""), "role": crit.get("role", "主判据"),
        "columns": crit.get("columns", {}), "severity": crit.get("severity", 1),
        "cameras": crit.get("cameras", {}), "ref": crit.get("ref"),
        "joints": [j for j in (gate.get("joints") or [])],
        "grade": gate.get("grade"), "status": "拒答", "reason": gate.get("reason", ""),
        "value": None, "value_text": "", "ok": None, "z": None,
        "deviation": "", "advice_text": "", "note": "", "n_cycles": 0,
        "need_camera": grade.best_camera(crit) if not gate.get("allowed") else "",
        "computable": bool(crit.get("computable", True)),
    }
    if m is not None:
        item["value"] = m["value"]
        item["unit"] = m["unit"] or item["unit"]
        item["n_cycles"] = m.get("n_cycles", 0)
        item["note"] = m.get("note", "")
    if jd is not None:
        item["ok"] = jd["ok"]
        item["z"] = jd["z"]
        item["value_text"] = jd["text"]
        item["deviation"] = compare.deviates(m["value"], crit["ref"]) if m else ""
    if crit.get("advice"):
        item["advice_text"] = registry.advice(crit["advice"])
    item["cam_note"] = cam_note
    return item


def analyze(seq, action_id, camera, verbose=False):
    t0 = time.time()
    act = registry.action(action_id)

    cal = calib.estimate(seq)
    if verbose:
        print(f"[calib] q={cal['q_overall']} still={cal['still']}")

    vres = visibility.classify(seq, cal)
    vis = vres["vis"]

    cyc = cycles.split(seq, act, vis)
    if verbose:
        print(f"[cycles] valid={cyc['n_valid']}/{cyc['n_cycles']} ok={cyc['ok']}")

    fres = fill.run(seq, vis, cyc, cal)
    errs = fill.self_check(seq, vis, cyc, cal)
    for j, d in errs.items():
        fres["per_joint"].setdefault(j, {})["err"] = d["err"]

    states = grade.joint_states(seq, vis, cyc, fres, errs, cal)

    crit_items = []
    for crit in registry.criteria_of(action_id):
        gate = grade.criterion_gate(crit, states, camera)
        if gate["allowed"]:
            m = metrics.compute(crit, seq, vis, cyc, fres, cal)
            jd = compare.judge(m["value"], crit["ref"], crit["unit"])
            item = _crit_item(crit, gate, m, jd)
            if m["value"] is None:
                item["status"] = "拒答"
                item["grade"] = grade.G0        # 算不出数的判据，等级必须是 G0（不能挂 G2 又写拒答）
                item["reason"] = m.get("note") or "数值算不出来"
            else:
                item["status"] = "已判定" if gate["grade"] == grade.G2 else "只给方向"
                item["reason"] = gate.get("reason", "") or m.get("note", "")
        else:
            item = _crit_item(crit, gate)
        crit_items.append(item)

    rep = report.build(seq, act, camera, cal, vres, cyc, fres, states, crit_items)
    rep["meta"]["elapsed_s"] = round(time.time() - t0, 2)
    return rep


def analyze_file(path, action_id, camera, fps=None):
    if str(path).lower().endswith(".json"):
        seq = PoseSeq.from_json(path, fps=fps or 30.0)
    else:
        seq = PoseSeq.from_npz(path, fps=fps)      # fps=None 时用 npz 自带的帧率（视频抽帧后不是 30）
    return analyze(seq, action_id, camera)
