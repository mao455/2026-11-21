# FingerEyeLab 正式主线交付回执

正式入口为 [`strategy.py::main(ctx)`](strategy.py)，正常运行使用 `run_stage17.py`，默认与 `--controller mainline/strategy.py` 加载同一维护源。策略 SHA256：`20016ea28e2d164bddbf957c5ce49d4a6a6b08785f5d6849aa345e5df81a8edd`。每回合 `episode/program/controller.py` 只是字节相同的自动冻结副本，不作为第二份维护源。

|核验项|实际结果|
|---|---|
|同记录提取前后|A/B 共 2104 条动作精确相同，target_q 最大误差 0；10307 个已记录语义事件及 270 条非计时 note 相同，包括端点/路径门槛与重抓裁决。排除计时及剩余墙钟预算数值；不外推未执行分支。|
|新入口 A 首抓|显式 `--controller mainline/strategy.py`；原正式评分成功、完整性通过；1 次实际闭合，34.7 s 物理时间，100.449732 s 墙钟时间。|
|新入口 B 重抓|省略 `--controller`，确认默认入口；首抓失败、第二抓原正式评分成功、完整性通过；2 次实际闭合，78.3 s 物理时间，227.217500 s 墙钟时间。|
|在线与离线边界|A/B 在线最终均为 `stop_unknown`；成功结论来自原正式离线评分。B 新渲染初始 RGB 与历史有最多 1 灰阶差异，历史 70.5 s 与本轮 78.3 s 不能用于提取版速度结论。|
|检查|103 项测试、13 个子测试通过；评分源码未改。|
|实际清理|删除 501 个跟踪文件、16,521,604 字节；私有资产、唯一原始记录与必要基础设施保留。原用户工作树未提交内容保持原样。|

两个远端已推送，并由全新远端取回核验。固定交付内容为：

|版本用途|固定提交|
|---|---|
|私有完整维护分支 `fingereye-clean-mainline` 的内容提交|[`fb561aae0d74bca478f3d955352f6a1c7f33bf22`](https://github.com/ztr583/grasp_small_obj/commit/fb561aae0d74bca478f3d955352f6a1c7f33bf22)|
|公开 `main` 的算法、完整报告与最小证据|[`acf176266127d5b9e298429722240e2f8835e12e`](https://github.com/mao455/2026-11-21/tree/acf176266127d5b9e298429722240e2f8835e12e/studies/fingereye_clean_mainline_20261123)|
|物理执行时的源码提交|[`cb875498f8142ffb6fc97d1d75c68f61098cc888`](https://github.com/ztr583/grasp_small_obj/commit/cb875498f8142ffb6fc97d1d75c68f61098cc888)|

物理执行提交与内容交付提交的正式策略、评分、入口和全部存活顶层 Python 基础设施字节相同，见 [final_source_check.json](evidence/final_source_check.json)。执行之后继续删除的是已确认未使用的旧用例、配置和重复文档。本回执及双远端读回记录作为后续私有提交追加，不改上述公开内容或算法字节。

远端读回证明见 [release_readback.json](evidence/release_readback.json)，发布执行回执见 [publish_receipt.json](evidence/publish_receipt.json)。私有取回 tree 为 `213d7f2e635a9d9999d5f509cdd9be2b08e49b22`，与本地内容提交完整一致；501 项删除在远端均确认不存在。公开 74 个选定文件与源文件、manifest 的 SHA256 全部一致，全部公开 Python 可编译，直接导入公开正式策略得到同一 SHA256。公开选集连同 manifest 共 75 文件、1,735,850 字节；旧 Stage17 当前目录仅保留归档指针，其他 studies 保留，旧 Stage16 报告 SHA256 未变。私有资产、RGB、录像和大日志未公开。

实际删除的每一项、原 SHA、字节数、理由及归档位置见 [deletions.json](evidence/deletions.json)。范围包括旧 builder/重复策略源、冻结控制器、过期三指/噪声/数值消融脚本、专用测试、旧用例/配置、重复报告、`versions/`、中间 `publication/` 和缓存。全部跟踪删除可由私有固定提交 `9ce1883ce509757bbc3a2ea072dfe33e378be08b` 恢复；旧公开研究固定在 [Stage17 历史提交](https://github.com/mao455/2026-11-21/tree/1a0c46bb3115cd785d0c83194970a5257aa02db6/studies/stage17_20261123)。清理收益是维护入口明确，不声称算法提速或总体成功率提高。

完整链路文件表、函数、输入输出、调用关系与 B 实际轨迹在 [REPORT.md](REPORT.md)，按“RGB 与关节状态 → 分割 → 几何配准 → 抓点与 IK → 路径检查 → 闭合、试抬和重抓 → 正式判分”列出。算法继续使用 H/S v2、固定两指、最多三次实际闭合、恢复预载关闭和原正式评分；输入限定为俯视与近手 RGB、实测关节状态和静态标定。120 Hz 物理、20 Hz 控制和 30 fps RGB 不变。仿真真值与原生接触仅用于离线复核。

已验证命令、必要算法依赖和现有环境/数据库说明见 [README.md](README.md)。从实验目录运行：

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
/home/CNS2025331827/miniconda3/envs/isaaclab/bin/python run_stage17.py \
  --controller mainline/strategy.py \
  --asset-root /home/CNS2025331827/docs/fingereye_stage16/FingerEyeLab \
  --case-file stage17_evidence/cases/A.json \
  --session ../../outputs/clean_mainline/first_A \
  --mode minimal --light-multiplier 1 --evaluation-mode deferred
```

重抓已运行的命令省略 `--controller`，用 `B.json` 和新会话 `../../outputs/clean_mainline/recovery_B`。复跑需改为尚不存在的会话目录。原件留在上述实验室会话，读数与哈希见 [physical/readout.json](evidence/physical/readout.json)，抓次及事件见 [trace_A.json](evidence/trace_A.json)、[trace_B.json](evidence/trace_B.json)。

20_safe 按**三指接触抓取成功**交付。第三处正载荷为中指靠指根的掌侧 component1 相机壳面，实际点见 [中指三视图](../stage17_evidence/figures/middle_three_views.png)。中指壳面在末窗 40/40 样本有正载荷，指定 component3 指垫为 0/40；三指定指垫承载未通过，不据此推断第三指承担的竖直重量或不可替代性。

D 保持**已有正式失败**。首个卡点是 authored 评分网格与 PhysX cooked 碰撞形状裁决不同；同刻原生接触为分离、0 N，原始网格复算一致。该分歧和无遮挡侧视缺失仍未解决，未据此改门槛或评分。证据与具体步号、实测数值见完整报告；本轮完成主线交付，不继续扩展单例研究。

本轮入口提取、同记录对照、两个新入口闭环、实际清理、测试、双远端发布及读回均**实际通过**。光照沿用既有 H/S v2 档位证据，不将两次正常光复跑计作新的光照泛化套件。
