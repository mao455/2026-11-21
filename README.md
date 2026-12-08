# FingerEye 跨手抓取：D6 核心代码（2026-12-08）

## 代码与实验报告公开（2026-12-08）

当前在线核心仍是已公开的冻结 D6，策略 SHA256 为 `bc96d5b92a03b4e4b9e90741c47814498e2f0b77ca62738955d49bfdc5b0ea59`。本次同步实验报告、对照汇总表和结果图；后续目标区间、掌姿消歧等假设仍属于离线研究，未部署为新在线策略。

- [D6 完整研究报告](validation/research_20261208/urdf_functional_contact_20261207/final_report.txt)、[原预抓端点对照](validation/research_20261208/pregrasp_endpoint_20261207/final_report.txt)和[近场 RGB 对照](validation/research_20261208/near_rgb_4320_20261207/final_report.txt)。
- [版本配对汇总表](validation/research_20261208/urdf_functional_contact_20261207/paired_results.csv)、[离线接触区域对照表](validation/research_20261208/urdf_functional_contact_20261207/offline_comparison.csv)、[D6 结果图](validation/research_20261208/urdf_functional_contact_20261207/d6_paired_results.pdf)和[后续实验摘要](validation/research_20261208/followup_summary.json)。
- [报告文件清单与 SHA256](validation/research_20261208/PUBLICATION_INDEX.json)、[发布范围说明](validation/research_20261208/publication_status.txt)和[公开检出测试摘要](validation/research_20261208/publication_tests.json)。

本次仅公开代码与报告，不公开原始实验数据。RGB 数组、逐步轨迹、原始运行日志、私有评分/接触诊断、数值回放载荷和完整实验归档均保留在本地；没有原始数据 Release。报告中原有文件名、绝对路径和证据引用是实验溯源说明，不表示相应原始记录已上传。

新增三次独立重置的 Wuji / abc_15836 基线：主评分 0/3、严格评分 0/3、几何 3/3、控制器完整返回 3/3，三次源码清单均无漂移。同输入离线四组实验中，原 D6 无候选通过；仅固定向下掌姿有 2 个候选通过规划但闭合覆盖均不足；目标区间及组合各有 1 个覆盖通过的候选，但鲁棒承重余量为零且尚无对应 PhysX 验证。不把离线候选通过记作物理成功。

唯一维护入口是根目录 `run_grasp.py`，唯一在线共享策略是根目录 `strategy.py`。`host.py` 将策略逐字节复制到运行目录，再由隔离 worker 加载。所有手型使用相同源码。当前工作树保留本轮开始前的有效修改与已有删除，没有为匹配旧提交重置工作树。本节记录当前核心代码对应的研究结果与验证边界。

## 本轮修改与依据

本轮从真实 URDF、末节及 fixed 后代碰撞网格自动生成功能接触区域，先筛选屈曲内侧，再在原 48 区域名额内压缩。默认区域优先选择支持圆盘较大的工作面，再比较远端伸出；压缩尺度由点集半径计算，避免坐标轴旋转改变排序。支持圆盘来自有限射线几何采样，不是实测软垫面积或承重保证。

`calibration/assembly_1.json`、`assembly_3.json` 删除历史 pads/task_frame；`assembly_2.json` 删除 task_frame。其余相机光学、安装、驱动及物理配置逐键不变，接触区域生成不再读取镜头标定中的抓取点。XHand 被当作无历史抓取先验的新手进行验证。

同时保留并完善原 RGB 状态修复：在原观察预算内等待稳定曝光，在进入原静态融合缓冲区前观察；按公共占用体积的重力力矩臂安排已有候选；检查上一指令到实测起点路线的连接；原闭合失败时允许闲置指协同避让；RGB 更新及局部修复后重算闭合覆盖和条件承重质量。完整路径、原物理、驱动、评分、几何门限、600 CPU 秒和 24000 物理步预算不变。

| 文件 | 当前执行 SHA256 |
| --- | --- |
| `strategy.py` | `bc96d5b92a03b4e4b9e90741c47814498e2f0b77ca62738955d49bfdc5b0ea59` |
| `contact_intent.py` | `ffee83670b1cd9ef5d32a2cfbff9a0c6230f4a4a45aa31769170488c2c54bfdc` |

## 验证范围与退化

八项同输入离线完整预览：历史标定片 8/8、旧 URDF 默认片 0/8、旧最远端片 4/8、新通用区域 8/8。这证明原规划能力的一部分得到恢复，不能替代真实闭环抓取证据。

冻结 D6 的三手四物体 PhysX 矩阵（每例一次，主评分 / 严格评分）：

| 手型 | abc_15836 | abc_56856 | 圆柱 | 盒体 | 合计 |
| --- | --- | --- | --- | --- | --- |
| XHand | 通过 / 通过 | 通过 / 失败 | 通过 / 通过 | 通过 / 失败 | 4/4 / 2/4 |
| Wuji | 失败 / 失败 | 失败 / 失败 | 失败 / 失败 | 失败 / 失败 | 0/4 / 0/4 |
| 三指 | 通过 / 通过 | 通过 / 失败 | 通过 / 通过 | 通过 / 失败 | 4/4 / 2/4 |

D5 同十二例为主 6/12、严格 3/12、几何 9/12；D6 为主 8/12、严格 4/12、几何 12/12。独立重置的公共 RGB 在新分支前已有差异，D6 新增覆盖丢失分支在十二例中均未触发，不能把两个新增通过唯一归因于该分支。Wuji 盒体控制器未完整返回，最后记录 CPU 598.108 秒、退出 137，仍记失败。

公开 B（用户指定策略 SHA256 `f95cdb0…`）只有最低四例可配对：主 3/4、严格 1/4；D6 对应主 3/4、严格 2/4。XHand 严格改善、三指 15836 从未闭合恢复为双通过、三指 56856 主通过保留；Wuji 15836 从双通过退化为双失败。没有等价 B 全十二例，不能用缺失基线宣称总体提升。

修正原点的重复形状六例为主 1/6、严格 1/6、几何 2/6。XHand 六棱柱双通过；三指六棱柱相对 D5 退化，原实测关节速度保护正确中止；Wuji 六棱柱预载时发生几何侵入；三手椭球均在第 92 步发生几何违规，不作为抓取区域能力的有效初态证据。失败原始裁决全部保留。

冻结后预登记的新形状六例（八边形截锥/偏心四边形截锥，平移±2mm、朝向+.31/-.27rad）已完成：主 1/6、严格 1/6、几何 4/6。三手使用同一冻结算法、原物理和预算，输入哈希不变；这是新形状验证，不是前后源码配对。 xhand：主1/2、严格1/2。 wuji：主0/2、严格0/2。 threefinger：主0/2、严格0/2。

这些是固定案例单次通过比例，不是经独立重复估计的成功率；主协议与严格协议的抬升要求不同，不是简单包含关系。256 项本地测试：255 通过、1 跳过、0 失败/错误。公开发布检出独立运行同一测试集：254 通过、2 跳过、0 失败/错误；跳过项分别需要未打包的实验回放集合和原始 DAgger 网格，未从维护目录借用模块。测试验证实现契约，不代表物理泛化成功。

真正历史高通过 XHand 参照是 `3e52b63d140` 的 Stage17 HS v2：历史主 6/6、严格 3/6，范围为两个物体×三种照明。`c559413` 是直接祖先，已有历史公共回放命令等价证据；尚未获得新的同宿主成功 A 物理基线。D111 的 8/10 混合三手，不能作为 XHand 单手成绩。

Wuji 目标可达性、受载接触/预载、预算瓶颈、三指形状退化、多初态重复验证仍未解决。URDF 无法确定真实摩擦、柔顺性和驱动动态；现有力学参数仍是共享假设。离线目标区间和驱动辨识研究未部署。

50 个运行模块见 [RUNTIME_FILES.json](RUNTIME_FILES.json)，本次同步的 162 个核心文件清单与 SHA256 见 [RELEASE_MANIFEST.json](RELEASE_MANIFEST.json)。完整报告、配对汇总表、历史与机制审查和结果图见本页顶部的报告索引；逐例原始裁决、观测、轨迹及其他实验原始记录仅保存在本地，原实验机目录保持不变。本次核心代码更新基于公开仓库 `main` 的 `0147db5ca06b9f572518130b28529b85a2c01993`，保留已有公开历史内容；没有新增源码文件、平行策略或入口。

## 安装与运行

使用 Linux 上已安装 Isaac Sim 5.1 / Isaac Lab 2.3 的 Python 环境，保留其 torch/CUDA；需要兼容 RTX 的 NVIDIA GPU/驱动和系统 `bubblewrap`。Isaac/Omniverse、torch、gymnasium 由仿真环境提供。其余运行依赖见 `requirements.txt`；shapely 是 trimesh 相关几何依赖，本次检查为 2.1.2，gymnasium 为 1.2.1。完整测试还会导入现有离线回放模块，需要 `requirements-replay.txt` 中的依赖；回放不参与在线策略。不要用安装这些文件的过程替换 Isaac 的 torch。

```bash
python -m pip install -r requirements.txt -r requirements-replay.txt
python run_grasp.py --robot-urdf robots/wuji/hand.urdf
python run_grasp.py --robot-urdf robots/xhand/hand.urdf --output /path/to/new_output
```

默认场景、盒体网格与物体清单位于 `examples/`。`--output` 必须为尚不存在的目录，默认写入 `outputs/<时间戳>/`。自备物体使用 `--objects /path/to/objects.json --case-file /path/to/case.json`；物体清单沿用 `object_id`、相对 `asset` 和可选 `sha256` 字段，场景格式参照 `examples/box.json`。物体真值仅进入宿主仿真和评分，在线策略仍只读公共 RGB、编码器和静态手描述。

运行流程：`run_grasp.py → host.py → sandbox.py/worker.py → strategy.py`；宿主 `sim_backend.py → simulator.py → sim_env/` 负责物理与相机，`evaluator.py` 和几何模块负责原双评分。手描述、相机适配、重建、候选、IK、执行、录制与现有测试均在根目录或原 `sim_env/` 路径，完整文件映射见两个清单。`grasp_replay.py`、`trace_native_preservation.py`、`trace_probe_coverage.py` 是既有离线诊断工具，不是替代物理入口。

未打包的外部依赖及本地提供方式：

- Isaac Sim / Isaac Lab、对应 GPU 驱动、torch 和系统 bubblewrap：在本地按供应方方式安装，在该 Python 环境运行。
- 三指手供应方 URDF 与配套网格：自行放置完整资源目录，通过 `--robot-urdf /path/to/hand.urdf` 传入；不以其他手或空模型代替。Wuji、XHand 的现有公开 URDF/网格、Wuji 许可、相机名义标定和 authored collider 配置已包含。
- 原始 abc 实验物体和可选 DAgger 测试网格：取得合法本地资产后用物体清单/场景传入。可选测试仍使用原工作区祖先目录下的 `FingerEyeLab/assets/objects/manifest_native_obj/abc_268985_native.obj`；缺失时明确跳过。
- 实验回放集合和轨迹：本地提供 `validation/viser_replay/combined_collection.json` 及其中引用的原记录，或给现有 `grasp_replay.py --manifest /path/to/collection.json`。这些数据不是在线运行依赖；仅使用可信本地 pickle。原始观测、轨迹与实验回放集合不在本次公开范围。

`selfcollisions.json` 和 `xhand_collision.json` 中的旧绝对路径是已公开资产的来源记录；运行配置 `config/authored_collision.json` 使用仓库内相对资源。精确 URDF 不匹配缓存时沿用现有 URDF 转换路径，不需要原实验目录。

## 持续维护约定

只修改已有文件；禁止新增开发、测试、验证、录制、启动或临时脚本，禁止 `strategy_vN`、`source_vN`、平行入口、手型/物体专用实现及同名函数末尾覆盖。测试加到既有测试文件，临时检查直接用命令行。重复逻辑合入现有职责最接近的函数，证实废弃后直接删除，不以改名、搬移或整块注释代替。结果进入新的数据输出目录；冻结归档、原始输入/哈希/录像及用户已有工作保留。运行期间不得修改 host 完整性覆盖文件，包括 validation JSON；不从 `program/controller.py` 或 `harness_snapshot` 开发，不按旧 HEAD 重置工作树。

## 历史说明（按各自版本解读）

以下保留此前公开说明，仅代表各段注明的旧版本和当时实验。旧工作流、源码快照和未完成队列描述不构成本次发布的运行依赖或新成功率；当前入口、文件范围、哈希及测试以本文上半部分和当前清单为准。历史链接沿用公开仓库原内容。

---

# 2026-12-05 代码与脚本快照

本次同步截至 **2026-12-05 13:35（北京时间）** 的跨手型抓取工作区，包含当时尚未提交的源码修改。运行入口仍为根目录 `run_grasp.py`；`recording.py` 与 `sim_env/camera_recorder.py` 保留录制接口。

当天的录制、调度、相机检查、视频筛选、数值回放和矩阵评估脚本放在 [`workflows/`](workflows/README.md)，并保留相关配置、小型实验记录和源码版本。按本次要求不上传视频和逐帧原始观测。原工作区仍在继续运行，本仓是上述时刻的固定快照。

源码逐文件来源和 SHA256 见 [`validation/public_snapshot_20261205.json`](validation/public_snapshot_20261205.json)，发布文件校验见 `RELEASE_MANIFEST.json`。单元测试结果见 `validation/publication_checks_20261205.txt`；这些检查不代表未完成物理实验已经成功。以下历史实验结论仍以各自注明的版本为准。

---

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

单手对照现按 cross 的实际代码继承关系定位：`c559413a0e0` 的 `mainline/strategy.py` 是首次 cross 重构 `ac44cacc7e8` 前的单手版本；其历史回放保存了与 Stage17 HS v2 的数值和命令等价证据。先前仅按本地 `master` / `origin/master` 分支名选择的入口不足以回答能力保持问题。受控求解器回放、逐阶段执行与同宿主物理对照见 `validation/native_preservation_20261204.txt` 和同名 JSON；大体积逐次残差及原始观测位于其中列出的证据目录。

圆柱对照暴露了过早冻结外包络的回归：低位闲置手指即使在物体侧面且没有接触，也会触发旧的纯高度判断。新增公共包络距离检查允许已确认尚未接触的近场视角继续修正形状；曾接近到 3 mm 内、已经闭合或使用归档固定几何的情况仍禁止融合。圆柱与 56856 的已记录公共 RGB/编码器回放通过原配准门限；完整物理复测单独记录。

闭合搜索恢复 RGB 单手控制器的有限范围：首次最多 5.5 mm，重试每次增加 1 mm，总上限 7.5 mm，最多 28 轮。原先 4.5 mm 上限在圆柱实跑中用尽时，手指仍正常跟随且没有阻滞，随后 RGB 确认空抓。逐指阻滞/运动停止条件、每个增量的整手几何检查和私有物理评分保持有效；较大上限不等于强制闭合到该数值。

局部 RGB 修正直接构建并审计“上一命令→合法控制起点→修正后的接近点”，另外检查实测状态到合法控制起点的连接，仍经过相同的整段速度/几何检查和闭合、抬升预览。旧实现先生成完整高位 RRT 路径再丢弃，56856 公共观测重放中早期修复耗时约 249 CPU 秒；最终版保留原候选的张开距离、抬掌高度及完整耦合下降，在相同公共观测回放中约 19.5 秒；早期仅走直线的 3.9 秒方案已弃用，因为它可能在近场观测前过早进入接触缓冲区。空路径拒绝，局部路线不可行时仍回到完整重规划。新增 `test_local_rgb_repair`。

扩展候选的预排序与 IK 共享每组预算。原实现给五指手某组三指组合总计 9 秒，却允许排序用 90 秒，导致该组未执行一次 IK 就用完预算；排序现最多使用该组一半时间，并受总截止时间约束。此项只修正预算分配，不放宽接触或碰撞门限；新增 `test_region_search_budget`。

前一轮物理复测（v9/v10，保留原裁决）：v10 的原始 56856 在近场 RGB 更新约 3.53 mm 后无法验证新的接近路径，最后触发规划 CPU 预留停止；v9 的原始 15836 有 64 个候选未通过接触位置约束。两项均未执行抓取，完整几何审计通过但任务评分失败。v10 对 v9 的最后改动只在局部 RGB 修复，15836 的该次运行没有进入这一分支；不声称另跑过 v10 的 15836。v7 圆柱成功抬升至少 29.63 mm 并保持 2 秒；中间版 v8 圆柱试验提前结束，不计成绩。50 项 CPU 回归中 49 项通过、1 项因可选原始资产缺失跳过。该轮补丁修复了已确认的逻辑问题，但当时尚未恢复上述两个原始物体的泛化成功；后续 v11/v12 的结果见能力保持审计。

本次能力保持修复恢复通用的两指包络外接近任务，与原有表面/三指候选共存。凸包 facet 法向不再强制替代该接近方向；所有手型仍使用自身 URDF/FK 生成种子，所有端点、整段路径、闭合和抬升门限保留。近场 RGB 修复复用已有的合法起点投影与连接检查，避免把微小实测越界作为指令发出；原始实测值仍用于视觉和反馈。

CPU 回归：`python -m unittest discover -p 'test_*.py'`。公共观测数值对照：`python trace_native_preservation.py --reference /path/to/single_before_cross/strategy.py --episode /path/to/episode --output /new/trace`；加 `--ablate` 可固定目标或种子分离两者影响。该工具只用于离线诊断，不在策略运行模块列表中。物理回归使用原始网格和原评分器，结果必须以审计文件中的具体快照为准。

最终 v12 固定场景回归：XHand 原始 15836、56856 以及圆柱均通过原物理评分；最终两秒最低实际抬升分别为 29.60、29.57、29.66 mm，全程几何合法。各一例，不代表整体成功率。冻结单手祖先在同宿主的两原始物体对照均空抓，未复现预期的单手成功基线。完整数值、源码哈希、失败中间版本和验证范围见能力保持审计。

2026-12-04 其他两只手补测（v13）：Wuji15836 实跑发现后备搜索仍用旧缓存键，v13 仅补齐 `surface` 类型键；直接候选全部拒绝后的后备分支已有回归测试。CPU 测试 57 项：56 通过、1 跳过。所有补测使用同一冻结策略，仅更换 URDF，未加入手型或物体 ID 特例，也未使用录像命令回放。

| 手型 | 15836 | 56856 | 圆柱 |
| --- | --- | --- | --- |
| Wuji | 失败：近场更新后重规划失败 | 失败：空抓后重试失败 | 成功：最低抬升 32.08 mm，保持 2 s |
| 三指手 | 失败：未找到可执行候选 | 超时未完成，尚未闭合 | 失败：三次实际尝试后仍未通过抬升评分 |

每格仅一个固定初态，不代表成功率。三指手56856 的 2400 秒墙钟预算包含约 524 秒排队，单独标为未完成；六例所有已执行物理步均完成原几何评分。此前 XHand 三项成功仍属于 v12，未冒充另跑过 v13；本次一行修复对应的后备分支未出现在那些成功轨迹中。跨手能力仍有明显缺口，详见 `validation/other_hands_20261204.txt` 与同名 JSON。


2026-12-05 URDF 泛化审查修复（v17，共享策略）：闭合 IK 返回值现在必须经实际 FK 目标误差检查，预览和候选排序使用实际可达行程；在线闭合也拒绝未达到目标的解。闭合反馈改用当前掌坐标系下的指端米制误差、位移与速度，保留原关节诊断，不把跟踪误差宣称为接触力。一次瞬时未静止不再永久冻结整次闭合；只有新鲜且跟踪到位的观测才能授权下一小步。

探测轮数由物理搜索距离与接触片半径推导，并受剩余24000步总预算和2400步证明/恢复预留约束；原标准接触片仍为28轮，微小接触片不再被28轮隐式截短搜索。固定目标IK的桌面软罚改用全手最差间隙，避免无碰撞网格顶点数量稀释罚项；硬几何门限不变。最终stop_supported与stop_unknown采用相同的既有最多一次+2mm抬升验证，仍受35mm上界和路径检查约束。这确实增加支持分支的命令位移，不代表接触力或抗滑能力提高；评分门限没有修改。

这些更改没有手名/物体ID分支。普通URDF仍不包含完整相机、摩擦、柔顺性和驱动响应标定；当前runner的浮动基座坐标约定、两/三接触候选以及45度掌姿搜索域也仍是接口边界。独立预载恢复仍关闭，实际使用的是闭合内的有限探测/预压。


最终v17同源码物理验证（2026-12-05）：

| 手型 / 物体 | 原评分结果 | 最终保持最低实际抬升 |
| --- | --- | --- |
| XHand / 56856 | 成功 | 28.77 mm |
| 三指手 / 圆柱 | 成功 | 31.79 mm |
| Wuji / 56856 | 成功 | 29.39 mm |
| Wuji / 15836 | 失败：闭合目标不可达，恢复后接近耗尽24000步 | 未抬起 |

所有已执行物理步均完成原几何评分且合法。前三项连续保持2秒；每项仅一个固定初态，不是成功率估计。Wuji56856首次启动等待全局仿真锁超时、执行0步，单列基础设施失败；表中成绩来自同源码同场景补跑。并发总量保持2，另一个会话占用名额时等待，未停止其任务。

CPU回归72项：71通过、1项因可选资产缺失跳过。XHand支持分支额外执行既有2mm验证动作的变化已单独记录。仍有非对称闭合可达性、重试路径预算、极小接触片阻滞登记门限及任意URDF接口泛化缺口；不宣称全部解决。详细数学/代码原因、原始失败、中间版本、源码哈希与验证范围见 `validation/urdf_generalization_20261205.txt` 和同名JSON。

2026-12-05 持续数学/数值核对（v28-v31）：闭合目标检查、有限增量回退及行程覆盖计算移入 `closure_task.py`，预览与在线执行共用。候选余量改为 `(已验证行程－到视觉占用区的距离)/原位置不确定性`；三指手圆柱原优选只有约17%余量，另两个约64%，XHand圆柱和15836对照的排序保持不变。新工具 `python trace_probe_coverage.py --episode /path/to/episode --output /path/to/report.json` 可重放全部候选计划，只读取公共记录，旧体素编码必须完整验证。

Wuji15836另有受载切向漂移：试抬前编码器显示指端偏离指令接触高度，而XHand较小。共享控制器现将切向跟踪与法向靠拢分开：只有固定指令下已稳定、超过既有0.3mm跟踪带的切向误差才产生有限修正；总量受原接触不确定性限制，最多4轮，仍检查完整路径、最新实测连接及恢复预算。公共记录精确回放中，Wuji的0.293/0.230mm修正通过原IK和路径门限；XHand对照无需修正。数值回放不是物理成功，原单手求解器的额外index_spread限位也已在对照中单独标明，避免跨可行域误比。

最新完整物理矩阵仍是v27：重点12例成功7例，XHand4/4、Wuji2/4、三指手1/4。v28 Wuji15836在抬升时丢失接触；Wuji圆柱虽抬起，但发生非法侵入，仍判失败。v31的三手12例复测使用冻结源码和最多两个全局仿真实例，未完成前不声明泛化修复成功。数学定义、逐例数值、测试范围与证据路径见 `validation/matrix_repair_20261205.txt`。

切向闭环最终冻结为v32：误差始终相对原始接触目标计算，防止补偿指令变化后重复积分同一受载偏差。恒定偏移闭环测试验证收敛；共148项CPU测试，147通过、1跳过。v31在首次闭合前已明确中断，不计物理成绩；当前三手12例验证使用v32。

继续修复至v33：局部RGB修正现在先选择同一腕姿的合法Euler表示，再重建并检查完整局部路径；拒绝时回退原坐标路线。公共视图回放重建25422个体素，原路径越过45度姿态锥，等价表示的完整局部修复与闭合/抬升预览通过。150项CPU测试中149通过、1跳过。v32三指圆柱虽保持抬升31.56mm，但第9953步发生侵入，仍失败；Wuji15836也未成功。v33全12例物理队列尚待结果，不将数值验证或抬起但碰撞计为成功。
