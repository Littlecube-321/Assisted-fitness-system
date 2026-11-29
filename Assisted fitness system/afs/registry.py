# -*- coding: utf-8 -*-
"""第 0 步：动作—判据—机位 注册表。

所有「哪个动作要看哪几条判据、每条判据在什么机位能看见」都写在 resources/*.json 里，
代码只负责读。要加一个动作（比如弓步），只改 json，不用动任何 py 文件。
"""
import json
import os

from . import config as C

_cache = {}


def _load(name):
    if name not in _cache:
        with open(os.path.join(C.RESOURCES, name), "r", encoding="utf-8") as f:
            _cache[name] = json.load(f)
    return _cache[name]


def actions():
    return _load("actions.json")["actions"]


def cameras():
    return _load("actions.json")["cameras"]


def action(action_id):
    for a in actions():
        if a["id"] == action_id:
            return a
    raise KeyError(f"没有这个动作：{action_id}")


def all_criteria():
    return _load("criteria.json")["criteria"]


def criteria_of(action_id):
    return [c for c in all_criteria() if c["action"] == action_id]


def advice(key, default=""):
    return _load("advice.json").get(key, default)


def ref_source():
    return _load("criteria.json").get("ref_source", "")
