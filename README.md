# FingerEye / XHand 两阶段抓取

Linux、NVIDIA RTX GPU、Isaac Sim **5.1**、Isaac Lab **2.3**、Python **3.11**。在 Isaac Lab 环境内安装 `pip install -r requirements.txt`，保留其 torch；系统安装 `bubblewrap`（Ubuntu：`sudo apt install bubblewrap`）。无需旧 outputs、原机路径或其他仓库。

```bash
python run_grasp.py --robot-urdf robots/xhand/hand.urdf
python run_grasp.py --robot-urdf robots/xhand/hand.urdf --case-file examples/protrusion/case.json --objects examples/protrusion/objects.json
```

第一条使用默认 24 × 28 × 30 mm 盒体。输出为忽略的 `outputs/<时间戳>/`；`--output` 指定尚不存在的目录。换手可用 `--robot-urdf robots/wuji/hand.urdf` 或自有 URDF 和相邻网格，本轮物理验收使用 XHand。支持树状 fixed/revolute/continuous/prismatic 关节与相对/package 网格路径；不支持闭链和 mimic 耦合。已有虚拟浮动掌链会规范化，否则自动添加。

实现来自 **two_stage_blind_v11_six_camera_budget**，归档实际 strategy 的 SHA256 前缀为 `3f3864a2ac96`。发布运行代码快照为公开仓 `6c5f4d2`；后续结果提交只改 README。整理时删除不可达旧控制分支、抽取逐指 IK、修复结束记录路径，并保留无 thumb/index 命名 URDF 的相机选择入口；抓取数值参数未调。

沿唯一入口读这些核心文件：

- `run_grasp.py`：资源准备、正常 reset、worker 和原评分入口。
- `rgb_local.py`、`rgb_surface.py`、`observed_surface.py`：原分辨率 RGB 局部对应、三角化、多视角验证和 HSV 局部占据回退。HSV 圈定区域，保留内部明暗。既有成功盒体实际使用 HSV 回退，未有可靠成对 RGB 侧壁面进入 IK。
- `strategy.py`：共享建模、候选落点、掌姿、IK 与完整路径检查；额外观察准入保留 IK 预算。
- `two_stage.py`、`digit_motion.py`：冻结世界坐标模型；逐指本体受阻判断、有界闭合/预载、试抬、保持与完整退出后的重抓。
- `hand_runtime.py`、`hand_description.py`：URDF/FK、静态指面、镜头挂载和换手接口。`host.py`/`worker.py`/`sandbox.py` 隔离策略输入；`sim_backend.py`、`sim_env/`、`evaluator.py`、`geometry.py` 保留仿真、独立记录和原评分/几何检查。

冻结前只用一帧初始俯视 RGB、拇/食六路 FingerEye RGB、实测 q/qvel、已发命令、URDF 和静态标定。接近末段冻结模型后，worker 只交付 step/time/q/qvel；新图像、重建和 LK 缓存不再进入策略。记录器独立继续录像。受阻来自预计侧壁附近持续向内命令、实际进给/速度下降与目标残差；真实力和物体状态仅供评估。

逐指 **4.5 mm** 名义目标偏置总额度连续扣账，推定接触不重置；额外预载上限 **3 mm**，一侧受阻时保持目标、另一侧继续。最多三抓，完整放回退开后才重新启用视觉。额外观察准入上限 150 worker CPU 秒及 2400 refinement 物理步，已准入动作可完成后再退出。原预算保持 24000 物理步、600 worker CPU 秒、2300 墙钟秒，共用双槽队列。物理 120 Hz、本体/出令 20 Hz、相机 30 fps；不保证墙钟实时，CPU 门槛也使同初态复跑不保证逐命令相同。

原 `lift30_no_drop_v1`：命令抬升至少 29.5 mm，末连续两秒物体**根原点**相对 reset 升高至少 28 mm、桌面净距至少 5 mm，全过程几何合法。转动稳定性是诊断项。箱体翻转时根原点与中心升高不同；发布版盒体末两秒几何中心最低升高 26.851 mm，根原点为 49.192 mm。这是原评分通过，不声称中心也达到 28 mm。

| 版本／条件 | 首抓 / 整回合 | 重抓次数 | 几何 | 末两秒最低根升高 mm |
| --- | --- | --- | --- | --- |
| 历史 v10：凸起原例/平移/转角 | 2/3 / 2/3 | 0/1/0 | 通过 | 28.942 / −0.100 / 29.444 |
| 历史冻结 v11：盒体原例/平移/转角 | 3/3 / 3/3 | 0/0/0 | 通过 | 29.628 / 44.570 / 29.773 |
| 发布版：凸起原例 | 0/1 / 0/1 | 2 | 通过 | 9.752 |
| 发布版：凸起平移 | 1/1 / 1/1 | 0 | 通过 | 28.795 |
| 发布版：凸起转角 | 0/1 / 1/1 | 1 | 通过 | 29.735 |
| 发布版：普通盒体原例 | 1/1 / 1/1 | 0 | 通过 | 49.192 |

历史两行不并入发布版成绩。发布版行使用同一代码从 reset 正常运行，打包调试中断不计入。发布版凸起首抓 1/3、整回合 2/3，盒体首抓及整回合 1/1；未与历史成绩合并。原例第三抓达到原 24000 步上限，原评分 actual_lift 不足；三抓均计入，未延长预算。转角第二抓通过。四回合几何均合法，均确认六路限制；所有完整盲段读图和图像加载尝试为 0。原例第三抓因预算退出没有最终 audit，接口仍强制只给 q/qvel/time。所有回合记录及评分正常落盘，无缺帧或结束回报错误。打包修复前的调试/中断不计正式回归，也不把中间版本的原例通过替代本表失败。

凸起初态在 `examples/protrusion/`：`case.json`、`translation.json`、`yaw.json`，对应种子 16111/16112/16113；命令只需替换 case 文件名。盒体三条件在 `examples/box/`，种子 21070/21071/21072，沿用默认 `examples/objects.json`。相对原例的平移为 (+0.5, −0.5) mm，转角为 +0.05 rad；质量 7 g、摩擦 0.82、RGB 噪声 0。资源与初态仅供仿真，不直接提供给策略。

`robots/`、`calibration/`、`config/`、`examples/`、`xhand_collision.*` 和 `selfcollisions.json` 是运行资源。修改 URDF 后，碰撞缓存仅在精确源匹配时复用，否则重建。标定为共享仿真名义配置，不冒充硬件实测。保留 FingerEyeLab/XHand 上游提交署名及 Wuji 原有 `robots/wuji/LICENSE`；第三方资源不追加授权。
