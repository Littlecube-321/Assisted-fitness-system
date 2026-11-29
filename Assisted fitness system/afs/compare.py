# -*- coding: utf-8 -*-
"""和第 6 步的「参考区间」比：合不合格、差多少、有多严重。

严重程度怎么排（这是方案里定过的）：
    把「超出参考边界的量」按边界的 15% 归一化，得到 z 值，z 越大越严重；
    z 相同的时候，用判据的损伤风险权重（severity）破平。
这样「蹲深差一点」和「膝内扣超标」不会因为单位不同而排错顺序。
"""
from . import config as C


def _scale(ref):
    a = abs(ref.get("low") or 0)
    b = abs(ref.get("high") or 0)
    return max(a, b, 1.0) * C.Z_SOFT


def judge(value, ref, unit=""):
    if value is None:
        return {"ok": None, "z": None, "text": "没算出数值", "ref_text": _ref_text(ref, unit)}
    d = ref.get("dir", "range")
    low, high = ref.get("low"), ref.get("high")
    s = _scale(ref)
    if d == "min":
        ok = value >= low
        z = 0.0 if ok else (low - value) / s
        text = f"{value:g}{unit}（合格线 ≥ {low:g}{unit}）"
    elif d == "max":
        ok = value <= high
        z = 0.0 if ok else (value - high) / s
        text = f"{value:g}{unit}（合格线 ≤ {high:g}{unit}）"
    else:
        ok = low <= value <= high
        band = max(high - low, 1e-6)
        z = 0.0 if ok else max(low - value, value - high) / band
        text = f"{value:g}{unit}（参考区间 {low:g}–{high:g}{unit}）"
    return {"ok": bool(ok), "z": round(float(z), 2), "text": text,
            "ref_text": _ref_text(ref, unit)}


def _ref_text(ref, unit):
    d = ref.get("dir")
    if d == "min":
        return f"≥ {ref.get('low')}{unit}"
    if d == "max":
        return f"≤ {ref.get('high')}{unit}"
    return f"{ref.get('low')}–{ref.get('high')}{unit}"


def deviates(value, ref):
    """偏差方向的人话解释（给用户看）。"""
    d = ref.get("dir")
    if value is None:
        return ""
    if d == "min":
        return "偏低" if value < ref["low"] else ""
    if d == "max":
        return "偏高" if value > ref["high"] else ""
    if value < ref["low"]:
        return "偏低"
    if value > ref["high"]:
        return "偏高"
    return ""
