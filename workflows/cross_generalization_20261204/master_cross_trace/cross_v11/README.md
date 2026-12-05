# FingerEye shared grasp — minimal handoff

在已安装 Isaac Sim 5.1 / Isaac Lab 2.3 的 Linux Python 环境中运行。使用该环境的 Python，保留其 torch；安装 `pip install -r requirements.txt`，系统安装 `bubblewrap`（Ubuntu: `sudo apt install bubblewrap`）。需要支持 RTX 的 NVIDIA 驱动/GPU。无需原机器路径或旧输出。

进入本目录，只用一个入口：

```bash
python run_grasp.py --robot-urdf robots/wuji/hand.urdf
```

也可传 `/path/to/hand.urdf`。默认提供 28 mm 盒体、初态及质量/摩擦，输出自动写入 `outputs/<时间戳>/`。`--output` 指定一个尚不存在的目录；`--case-file` / `--objects` 可替换场景和物体清单。本目录包含运行源码和配置。

URDF 与资源约定：

- 支持树状 URDF、fixed/revolute/continuous/prismatic 关节、collision mesh 或 box/sphere/cylinder；网格使用米和 URDF scale，可用相对路径或本地可解析的 `package://`。URDF 配套网格必须可读。已有六轴、无几何的浮动掌链映射为公共掌接口；没有则自动添加一次。闭链、mimic/耦合传动不在本版支持范围。
- 包含 Wuji 左手（原 `wuji_left_w_fingereye_6dof_floating_joint.urdf` 的等价相对资源版本）和 XHand。原三指手也可传供应方 URDF 与全部相邻网格；其单文件超过 GitHub 100 MB 限制，未重复打包。无需登记新手哈希、修改代码或选择策略。
- 固定 `*_fingereye_link` 是虚拟 FingerEye 壳体挂点。每处按 `calibration/shared_simulation_modules_v1.json` 装 front1/front2/back；未知装配默认 finger 图表，URDF link 可用 `fingereye_module="thumb"` 表达另一种机械图表。已有装配按固定零件集合复用镜头静态配置，**不匹配整份 URDF 哈希**。其他相机可提供显式固定 optical frame（`*_optical_link`）与 profile 后缀，使用 OpenGL -Z 光轴、+Y 向上；可选同名 `.fingereye.json` 表达不同镜头静态参数，不是策略登记。
- `calibration/` 是共享仿真名义配置，不冒充硬件实测标定。渲染与策略使用同一运行 URDF 光学 link、同一镜头内参，安装位姿经曝光时实测 q 的 FK 计算。修改 joint origin、关节限位、网格尺度/指节长度会传入 FK、候选、IK 和仿真转换；修改相机挂点同时影响两边。可选 authored collider 缓存仅精确输入复用，修改后自动重建，不需补哈希。

策略只读初始俯视 RGB、手上 RGB、实测 q/qvel 和静态手模型；真值与原生接触只供私有评分/诊断。保持 120 Hz 物理、20 Hz 控制、30 Hz 相机、上方抓取、最多三次实际闭合、抓间保留现场、原 evaluator 与两秒保持。逐指闭合反馈、有限预载、两三指选择沿用 D111。

新增例子：把 OBJ/STL 放在 `examples/`（或自己的资源目录），在 `examples/objects.json` 增加 `object_id`、相对 asset、可选 sha256，在 `examples/box.json` 复制并修改 object_id、dx/dy/yaw 和物理参数。运行 `python run_grasp.py --robot-urdf robots/wuji/hand.urdf --case-file examples/my_case.json`。几何/初态只进入仿真，策略仍从 RGB 估计。

运行文件：

| 文件 | 用途 |
| --- | --- |
| `run_grasp.py` | 唯一用户入口、默认例子、自动输出 |
| `strategy.py` | 唯一共享策略：观测、规划、执行、闭合、预载、试抬与恢复 |
| `hand_runtime.py`, `hand_description.py` | URDF 规范化、运动链/FK、静态表面、相机装配和仿真驱动 |
| `contact_regions.py`, `contact_intent.py`, `kinematic_candidates.py`, `surface_repair.py`, `joint_path.py` | 有限接触面、候选、可达性、同面修正及整手路径 |
| `motor_feedback.py`, `grasp_mechanics.py` | 逐指跟踪亏差、力学评分与两三指比较 |
| `host.py`, `sandbox.py`, `worker.py`, `resources.py` | 子进程协议、观测隔离、源码复制、运行资源租约 |
| `sim_backend.py`, `simulator.py`, `sim_env/*.py` | 固定物理循环、Isaac 适配和场景/相机环境，无源码动态拼接 |
| `observation_guard.py`, `visual_observation.py`, `initial_rgb_geometry.py`, `initial_image.py` | RGB/编码器边界、初始观测 |
| `objects.py`, `lighting.py`, `fingereye_camera_cfg.py` | 私有物体清单、光照、共享镜头参数 |
| `evaluator.py`, `geometry.py`, `convex_geometry.py`, `object_geometry.py`, `nonconvex_object_audit.py`, `geometry_acceleration.py`, `gravity.py`, `diagnostics.py`, `contact_diagnostics.py`, `self_contacts.py`, `recording.py` | 原评分器、严格几何、重力和隔离的物理记录 |
| `config/`, `calibration/`, `robots/`, `examples/`, `xhand_collision.*`, `selfcollisions.json` | 配置、可复用静态描述、必要资源、默认例子 |

D111 的 8/10 是历史成绩，不是本次发布的十例成绩。本版只报告 `validation/acceptance.json` 中这次轻量检查和单盒体冒烟。停止楔体攻关与十例复跑；成功率后续由接手者调。

旧发布单例：Wuji box_28 正常完成，2 指、1 次闭合；末尾实际抬升至少 30.11 mm、保持 2 s，但第 6312 步闭合时 `left_finger3_link4` 侵入物体，原 evaluator 判失败（`invalid_episode_geometry`）。不将抬升算合法成功，也未继续调参复跑。静态镜头核验最大位置差 2.79e-8 m、角差 2.15e-7 rad。

2026-12-04 本地修复：凹形网格同时使用 RGB 单手分支 origin/master 的 convexDecomposition 物理路径和基于作者三角形的 CPU winding-number 审计，避免单凸包填平孔洞；凸物体仍走原物理和加速审计路径。输入必须为单连通、闭合、法向一致的正体积实心网格，缺少有效内部见证点时拒绝。评分仍保留 0.5 mm 容差及原桌面/抬升/保持条件。闭合的初始路径和每次增量都检查未参与抓取的手指是否进入 RGB 物体包络；只有参与接触的手指保留闭合接触豁免。新增 CPU 回归可运行 `python -m unittest test_object_geometry test_nonconvex_object_audit test_closure_idle_collision test_strategy_support test_rgb_registration`。完整仿真结果另行记录，单元测试不代表抓取成功率。

RGB 配准保留观察到的占用点和边界，不再用跨越凹槽的凸包三角形充当真实表面。首次闭合前、整手始终与公共 RGB 包络保持至少 3 mm 距离时可融合新视角；高度不足时检查所有作者碰撞网格与包络的实际距离。任何手部几何可能进入这一缓冲范围后永久停止静态融合。明确的可见像素矛盾不能回退成遮挡并沿用旧位置。三次不同曝光、已静止且像素与相机姿态不变的失败会提前结束重复配准，但不会变为有效观测。凹形物体逐物理步完成私有审计，避免结束时 60 秒超时丢失评分；凸物体仍延后审计。

首次俯视图只用于颜色和搜索位置，不再裁剪后续手上相机重建。物体在重力下倾斜落稳后，旧轮廓可能截掉实际物体；56856 回放发现最远遗漏约 7.8 mm。当前重建使用当前曝光的多视角支持/背景证据和有界搜索区域，截断仍拒绝。

初始重建增加最多两次通过整手路径检查的高位横向观察，避免同一手姿下多个镜头的共线视角造成薄物体高度过估计；仍需当前曝光、无遮挡支持和非截断体积。

接近路径先验证与高位关节路线无关的下降/接近段，不可行时不消耗 RRT 搜索预算；耦合下降中的闲置手指回到已验证的最终姿态，不再永久覆盖终点关节。整段路径、速度、桌面与碰撞检查仍完整执行。回归命令另加 `test_approach_preflight`。

参考版本已分开核对：本地 `master`（3cbb5062452）的数据集流程使用物体原始网格、已有关节种子以及物体姿态/尺度优化；RGB 单手控制器位于 `origin/master`（8a222451b744）。两者与本共享 RGB/编码器策略的输入条件不同，不能直接把离线轨迹成功率算作在线泛化成功率。本次修复的完整结果记录在 `validation/cross_generalization_20261204.json`；CPU 回归通过不代表 56856/15836 抓取已恢复。

圆柱对照暴露了过早冻结外包络的回归：低位闲置手指即使在物体侧面且没有接触，也会触发旧的纯高度判断。新增公共包络距离检查允许已确认尚未接触的近场视角继续修正形状；曾接近到 3 mm 内、已经闭合或使用归档固定几何的情况仍禁止融合。圆柱与 56856 的已记录公共 RGB/编码器回放通过原配准门限；完整物理复测单独记录。

闭合搜索恢复 RGB 单手控制器的有限范围：首次最多 5.5 mm，重试每次增加 1 mm，总上限 7.5 mm，最多 28 轮。原先 4.5 mm 上限在圆柱实跑中用尽时，手指仍正常跟随且没有阻滞，随后 RGB 确认空抓。逐指阻滞/运动停止条件、每个增量的整手几何检查和私有物理评分保持有效；较大上限不等于强制闭合到该数值。

局部 RGB 修正直接构建并审计“上一命令→实测关节→修正后的接近点”，仍经过相同的整段速度/几何检查和闭合、抬升预览。旧实现先生成完整高位 RRT 路径再丢弃，56856 公共观测重放中早期修复耗时约 249 CPU 秒；最终版保留原候选的张开距离、抬掌高度及完整耦合下降，在相同公共观测回放中约 19.5 秒；早期仅走直线的 3.9 秒方案已弃用，因为它可能在近场观测前过早进入接触缓冲区。空路径拒绝，局部路线不可行时仍回到完整重规划。新增 `test_local_rgb_repair`。

扩展候选的预排序与 IK 共享每组预算。原实现给五指手某组三指组合总计 9 秒，却允许排序用 90 秒，导致该组未执行一次 IK 就用完预算；排序现最多使用该组一半时间，并受总截止时间约束。此项只修正预算分配，不放宽接触或碰撞门限；新增 `test_region_search_budget`。

最终物理复测：v10 的原始 56856 在近场 RGB 更新约 3.53 mm 后无法验证新的接近路径，最后触发规划 CPU 预留停止；v9 的原始 15836 有 64 个候选未通过接触位置约束。两项均未执行抓取，完整几何审计通过但任务评分失败。v10 对 v9 的最后改动只在局部 RGB 修复，15836 的该次运行没有进入这一分支；不声称另跑过 v10 的 15836。v7 圆柱成功抬升至少 29.63 mm 并保持 2 秒；中间版 v8 圆柱试验提前结束，不计成绩。50 项 CPU 回归中 49 项通过、1 项因可选原始资产缺失跳过。本补丁修复已确认的逻辑问题，尚未恢复上述两个原始物体的泛化成功。
