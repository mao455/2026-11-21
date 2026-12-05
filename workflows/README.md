# 当天工作脚本

这里保留 2026-12-04 至 2026-12-05 的录制与跨手型研究工作流。根目录是最新主程序；这里的冻结源码版本用于追溯当时的实际运行。

| 目录 | 内容 |
| --- | --- |
| `cross_generalization_20261204/` | 数值回放、检查、固定场景调度与相关配置 |
| `cross_generalization_20261204/matrix_repair_20261205/` | 当天矩阵评估、资源调度、修复回放与各版源码 |
| `cross_embodiment_recording_20261204/` | 录制队列、相机选择、录制 runtime 准备与状态检查 |
| `wuji_threefinger_videos_20261205/` | Wuji / 三指手录制、相机预检、采集、筛选与姿态/接触验证 |
| `wuji_threefinger_videos_20261205/anatomical_corrected/` | 当前 `collect_live.py`、`snapshot_live.py`、`verify_anatomy.py`、`verify_contacts.py`、`select_videos.py` 及冻结源码 |

脚本按原始内容归档，并保留对应配置与轻量记录，因此部分脚本仍引用原机器绝对路径、外部三指手 URDF、物体资产及原始回放数据。迁移时需要修改这些路径并提供对应资源；不要直接把历史状态文件中的 PID 当作当前机器的进程。根目录的基本盒体运行入口及 XHand/Wuji 资源独立提供。

视频、逐帧 RGB、运行缓存、重复网格和大型历史诊断数据未打包。脚本中的回放入口依赖相应原始数据；本次归档不声称完整恢复全部历史实验环境。冻结版本中的 README/结果如有保留，仅适用于其原版本。
