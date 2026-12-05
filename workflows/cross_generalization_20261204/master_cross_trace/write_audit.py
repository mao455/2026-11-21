from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
report=json.loads((ROOT/'flow_comparison.json').read_text())
compact={k:v for k,v in report.items() if k not in ('flow_and_physics','frozen_sources','local_repair')}
compact['evidence_root']=str(ROOT)
compact['flow_report']=str(ROOT/'flow_comparison.json')
compact['source_manifest']=str(ROOT/'source_manifest.json')
compact['strategy_sha256']=hashlib.sha256((SOURCE/'strategy.py').read_bytes()).hexdigest()
compact['live']={label:dict(result=flow.get('result'),phases=flow['phases'],trace_sha256=flow['trace_sha256']) for label,flow in report['flow_and_physics'].items()}
compact['repair_replay']={label:[dict(checkpoint=r['checkpoint'],step=r['actual_step'],passed=r['passed'],cpu_s=r['cpu_s'],first_rejection=r['repair'].get('first_rejection'),checked_nodes=(r['repair'].get('path') or {}).get('checked_nodes')) for r in rows] for label,rows in report['local_repair'].items()}
(SOURCE/'validation/native_preservation_20261204.json').write_text(json.dumps(compact,indent=2,ensure_ascii=False))
lines=['单手能力保持：代码谱系、受控数值回放与原始物体实跑',
'',
'对照来自实际 cross 重构的直接祖先：c559413a0e0 的 mainline/strategy.py，随后 ac44cacc7e8 引入 cross-hand 改造。历史 evidence/replay_comparison.json 保存该提取版本与 Stage17 HS v2 在历史 A/B 的命令和数值等价证据。单手源文件 SHA256 为 20016ea28e2d164bddbf957c5ce49d4a6a6b08785f5d6849aa345e5df81a8edd。',
'先前只按本地 master/origin/master 分支名找入口的对照不足，现按实际继承关系更正。单手对照使用原代码；适配器仅映射六路相机名字和 URDF 路径。当前物理后端、原始物体网格、初态、质量、摩擦、噪声和评分器与 cross 相同。',
'',
'完整流程并不相同：单手从初始俯视估计直接规划并抬手，cross 先执行 24 步手部初始化和独立多视角观察，再规划。两者第一条命令即已不同，不能把后续任意轨迹差异直接归因于 IK。flow_comparison.json 分别保存各阶段步数、墙钟时间、候选、RGB 更新、控制绑定、闭合反馈和物理结果；原始 agent_trace/public_responses 保存每条命令和实测状态。',
'',
'受控回放固定公共 RGB 地图和 URDF：两个物体的初始 center/half/axes/top_z 差均为 0，47 个公共 link 的 FK 最大差为 0，pad 点与法向差为 0，两边均有 10962 个桌面检查顶点。',
'每个物体均比较四组原接近目标：原求解器 4/4 端点过门；cross 使用相同目标和历史种子 4/4；cross 使用相同目标但自己的几何种子仍 4/4，每组约 1.5–1.7 CPU 秒。历史种子只在诊断对照使用，没有进入部署代码。',
'把目标换成 cross 的凸包 facet 点/法向，即使给原种子，15836 仍为 0/4，法向误差为 0.801、0.793、0.666、1.039 rad，超过 0.5 rad 门限；56856 为 3/4，一项 0.521 rad 超限。恢复原任务并使用 cross 自己种子后，最大位置误差分别约 0.045–0.069 mm 和 0.048–0.094 mm。',
'',
'确认的任务语义回归：单手要求先到包络外的两侧接近位姿；cross 将其替换为同时落到凸包表面并匹配 facet 法向。凹槽、薄物体的凸包 facet 不能作为已观察到的真实接触法向。修复增加通用 precontact_opposition 候选，与现有表面/三指候选共存；适用于任何两指组合，不按手名或物体 ID 分支。由当前 RGB 包络和手部 FK 生成目标、种子，近场 RGB 更新保持同一种任务语义。',
'位置 0.8 mm、法向 0.5 rad、桌面 0.65 mm、整段速度/碰撞、闭合和试抬检查保留。接近方向不声称是已观察到的物理接触法向，承重评分仍使用当前公共几何假设。',
'',
'第二处回归在两物体实跑均出现：近场修复把实测关节角直接写进指令路径。15836 的 index_spread 为 -0.17400003730271155，严格下限 -0.174；仅 3.73e-8 rad 的编码器误差导致第 1 个同步节点被 joint_limits 拒绝。原 STAGE5_SOURCE_AUDIT.txt 第 72 行已描述过同类问题。',
'修复复用现有 s13_legal_start：仅允许最多 1e-5 的数值投影，检查实测到合法起点的连接，并审计上一命令到合法起点再到新接近位姿的完整路线。原实测 q 仍用于 FK/RGB/反馈，未被修改。超过容差或连接碰撞仍拒绝。',
'精确回放固定 step 8100 和 8448 的原始观测与命令：修复前近场在相同数值、相同节点拒绝；修复后 64 个路径节点全部通过，耗时约 1.43 CPU 秒。单测覆盖微小越界、明显越界和投影连接碰撞。',
'',
'另一个能力域差异仍保留：cross 使用 45 度掌向下姿态锥，原单手没有这个共享姿态锥。历史单手种子倾角约 53.89 度，已被该域排除；本次原接近目标可由其他合法姿态求解，但不能据此证明所有单手可行姿态都已保留。该门限未在本次修复中放松。',
'优化项也逐项记录：位置权重同为 1500；法向 4→12（平方惩罚 9 倍）；目标 IK 桌面残差由逐顶点和变为均值（同一 XHand 平方系数 1/10962）；关节正则由活动指扩展到全部指并按数量归一化；腕姿由 Euler 差变为相对 SO(3) 向量。共同目标的四组都可过门，因此没有将这些变化全部判为失败原因或盲目退回。每次 least_squares 残差、参数与上下界保存在 paired/ablation 的 NPZ，包括数值差分求值。',
'',
'物理评分仍为实际抬升至少 28 mm、命令抬升至少 29.5 mm、离桌至少 5 mm、连续保持 2 秒且全程几何合法。以下为单场景回归，不能当作跨物体成功率：']
for label,flow in report['flow_and_physics'].items():
 d=flow.get('result')
 if d is None:lines.append(label+': 尚在运行，未评分');continue
 p=d['physics'];lines.append(f"{label}: success={d['success']}, geometry={p['geometry_passed']}, lift_min={p['hold_min_lift_m']*1000:.4f} mm, elapsed={d['elapsed_s']:.2f} s, steps={p['steps']}, hold={p.get('hold_duration_s')} s")
lines+=['','同宿主单手祖先在两原始物体也空抓：这没有复现用户预期的单手成功基线，不能声称逐例保持已经全部证明。单手 15836 的离线私有诊断显示闭合时 pad 高约 9.3 mm，而物体厚约 6.35 mm，最近实际表面仍距约 12.7–12.9 mm；这些私有量未送入策略。','CPU 回归 56 项：55 通过、1 项因可选原始资产缺失跳过。GPU 实例总数由全局两把 admission/simulator 锁限制为最多两个；每个策略 CPU BLAS/OMP/MKL 线程均为 1。','证据目录：'+str(ROOT),'修复工作树：'+str(SOURCE),'原用户 checkout 保留；本次修改未覆盖其未提交源码。']
(SOURCE/'validation/native_preservation_20261204.txt').write_text('\n'.join(lines)+'\n')
print('audit updated',len(lines),'paragraphs')
