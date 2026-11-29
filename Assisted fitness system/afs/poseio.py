# -*- coding: utf-8 -*-
"""第 0 步的底层：Sapiens2 308 点布局 → 16 个评估关节。

308 点的排列（实测自 sapiens 的 keypoints308 配置）：
    0–20   身体 21 点
    21–40  右手 20 点
    41–61  左手 20 点
    62–68  腕 / 肘尖 / 肘窝 / 肩峰
    69     颈
    70–307 面部 238 点（健身用不到）

我们只用 16 个关节：Sapiens 的 13 个核心点 + 颈 + 左右脚跟。
"""
import json
import os

import numpy as np

# 关节名 -> 308 点里的索引
KP = {
    "nose": 0, "neck": 69,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 62, "right_wrist": 41,
    "left_hip": 9, "right_hip": 10,
    "left_knee": 11, "right_knee": 12,
    "left_ankle": 13, "right_ankle": 14,
    "left_heel": 17, "right_heel": 20,
}

JOINTS = ["nose", "neck",
          "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip",
          "left_knee", "right_knee", "left_ankle", "right_ankle",
          "left_heel", "right_heel"]

# npz 里 core13 的顺序（只用来读老数据，内部一律用 JOINTS）
CORE13 = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip",
          "left_knee", "right_knee", "left_ankle", "right_ankle"]

LABEL = {
    "nose": "头", "neck": "颈",
    "left_shoulder": "左肩", "right_shoulder": "右肩",
    "left_elbow": "左肘", "right_elbow": "右肘",
    "left_wrist": "左腕", "right_wrist": "右腕",
    "left_hip": "左髋", "right_hip": "右髋",
    "left_knee": "左膝", "right_knee": "右膝",
    "left_ankle": "左踝", "right_ankle": "右踝",
    "left_heel": "左脚跟", "right_heel": "右脚跟",
}

# 一根骨 = (名字, 上端关节, 下端关节, 属于哪个关节)
BONES = [
    ("torso", "neck", "left_hip", None),          # 躯干用颈到髋中点，见 PoseSeq.bone_len
    ("shoulder_w", "left_shoulder", "right_shoulder", None),
    ("hip_w", "left_hip", "right_hip", None),
    ("femur_L", "left_hip", "left_knee", "left_knee"),
    ("femur_R", "right_hip", "right_knee", "right_knee"),
    ("tibia_L", "left_knee", "left_ankle", "left_ankle"),
    ("tibia_R", "right_knee", "right_ankle", "right_ankle"),
    ("upperarm_L", "left_shoulder", "left_elbow", "left_elbow"),
    ("upperarm_R", "right_shoulder", "right_elbow", "right_elbow"),
    ("forearm_L", "left_elbow", "left_wrist", "left_wrist"),
    ("forearm_R", "right_elbow", "right_wrist", "right_wrist"),
    ("foot_L", "left_ankle", "left_heel", "left_heel"),
    ("foot_R", "right_ankle", "right_heel", "right_heel"),
]

# 每个关节挂在哪几根骨上（骨长突变就说明这个关节的位置错了）
BONES_OF = {j: sorted({b[0] for b in BONES if b[3] == j}) for j in JOINTS}
SYMMETRIC = {"femur_L": "femur_R", "femur_R": "femur_L",
             "tibia_L": "tibia_R", "tibia_R": "tibia_L",
             "upperarm_L": "upperarm_R", "upperarm_R": "upperarm_L",
             "forearm_L": "forearm_R", "forearm_R": "forearm_L"}


class PoseSeq:
    """一段骨骼序列。对外只暴露「按关节名取坐标/置信度」，内部怎么存随你换。"""

    def __init__(self, keypoints, scores, image_size=(0, 0), fps=30.0, name=""):
        self.raw = np.asarray(keypoints, np.float32)     # (T,308,2)
        self.scores_raw = np.asarray(scores, np.float32)  # (T,308)
        self.image_size = tuple(np.asarray(image_size, float).tolist()) if image_size is not None else (0, 0)
        self.fps = float(fps)
        self.name = name
        self.T = self.raw.shape[0]

    # ---------- 读取 ----------
    @classmethod
    def from_npz(cls, path, fps=None, name=None):
        d = np.load(path)
        kp = d["keypoints"]
        sc = d["scores"] if "scores" in d.files else np.ones(kp.shape[:2], np.float32)
        img = d["image_size"] if "image_size" in d.files else (0, 0)
        if fps is None:                      # npz 里自带帧率就用它（视频抽帧后帧率不是 30）
            fps = float(d["fps"]) if "fps" in d.files else 30.0
        return cls(kp, sc, img, fps=fps, name=name or os.path.basename(path))

    @classmethod
    def from_json(cls, path, fps=30.0, name=None):
        """Sapiens2 输出的 json（每帧一个 dict，含 keypoints 与 scores）。"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        frames = data if isinstance(data, list) else data.get("frames", [])
        kp = np.array([f["keypoints"] for f in frames], np.float32)
        sc = np.array([f.get("scores", np.ones(len(f["keypoints"]))) for f in frames], np.float32)
        img = data.get("image_size", (0, 0)) if isinstance(data, dict) else (0, 0)
        return cls(kp, sc, img, fps=fps, name=name or os.path.basename(path))

    # ---------- 取数 ----------
    def xy(self, joint):
        return self.raw[:, KP[joint], :].astype(np.float32)

    def score(self, joint):
        return self.scores_raw[:, KP[joint]].astype(np.float32)

    def mid(self, a, b):
        return (self.xy(a) + self.xy(b)) / 2.0

    def midscore(self, a, b):
        return np.minimum(self.score(a), self.score(b))

    def bone_len(self, name, a, b):
        if name == "torso":
            return np.linalg.norm(self.mid("left_shoulder", "right_shoulder")
                                  - self.mid("left_hip", "right_hip"), axis=-1)
        return np.linalg.norm(self.xy(a) - self.xy(b), axis=-1)

    def bone(self, name):
        for nm, a, b, _ in BONES:
            if nm == name:
                return self.bone_len(nm, a, b)
        raise KeyError(name)

    def torso_len(self):
        """整段的躯干长度（像素），取中位数，抗离群。"""
        t = self.bone("torso")
        t = t[np.isfinite(t) & (t > 1)]
        return float(np.median(t)) if t.size else 0.0

    def duration(self):
        return self.T / max(self.fps, 1e-6)

    def summary(self):
        return {
            "name": self.name, "frames": int(self.T), "fps": self.fps,
            "seconds": round(self.duration(), 2),
            "torso_px": round(self.torso_len(), 1),
            "image_size": self.image_size,
        }
