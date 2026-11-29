# -*- coding: utf-8 -*-
"""afs —— 遮挡感知健身动作可评估性系统（Assisted Fitness System）

模块划分（每一步都可以单独跑、单独替换）：

    poseio      读骨骼序列（Sapiens2 的 npz / json），提供关节访问
    calib       第 2 步：静止标定，量出这个人的骨长比例与标定质量 q
    visibility  第 3 步：逐关节三态可见性（清晰 / 部分遮挡 / 缺失）+ 近似遮挡率
    cycles      第 4 步：周期切分、相位、可补性 n(φ)、周期稳定性
    fill        第 4 步：跨周期同相位补全 + 几何闸门 + 自检误差
    grade       第 5 步：四量评分 → 逐关节评级与四类判定
    metrics     判据的几何计算（11 条主判据 + 弓步示例）
    compare     与参考区间比，算偏差、判合格、排严重程度
    report      组装成人能看的结论（四种形态、最多 3 条错误、补拍建议）
    pipeline    把上面这些串起来
    web         本地网页界面（只用标准库 http.server）
"""

__version__ = "0.2.0"
__all__ = ["config"]
