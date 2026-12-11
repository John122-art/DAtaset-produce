# 第一阶段接地标签修正

第一阶段原来的接地标签由 `build_grounding.py` 生成，存在三个问题（见数据检查报告）：

1. 文本提到某个类别时，会选中该视角里这个类别的**全部** GT 框。文本平均只提到 2.2 个物体，却选了 4.8 个框。
2. 近处的大框可能覆盖大半张图，例如挖掘机一例覆盖了 80% 的 patch。
3. barrier 的标注很不完整。

修正规则与第二阶段完全相同，相关函数直接从 `stage2_focus/build_focus_grounding.py` 导入，没有改动：

| 修正 | 规则 |
|---|---|
| 最近 n 个框 | 某个视角的文本中，某类出现 n 次，就选该视角中投影可见、离自车最近的 n 个该类 GT 框 |
| 覆盖上限 | 选中框覆盖的 patch 超过 3936 的 40% 时，该视角设为 valid=False，不参与监督 |
| 去掉 barrier | 只监督 vehicle、pedestrian、bicycle、traffic_cone |

文本、相机顺序、投影几何（`geometry.py`）和 NPZ 格式都不变。原始的阶段 1 输出目录**不会被修改**，新标签写到单独的目录。

## 运行

本脚本只用 CPU，需要 drivorpython 环境（shapely、nuplan-devkit）。在数据仓库根目录下运行：

```bash
cd /mnt/zhaozc_workspace/project/LQH/Driv-calude_data/DrivoR-main
# 试跑 200 个场景，输出到单独的目录
LIMIT=200 OUTPUT=outputs/stage1_grounding_fix_trial bash scripts/data_generation/stage1_fix/run_stage1_grounding_fix.sh
# 全量
bash scripts/data_generation/stage1_fix/run_stage1_grounding_fix.sh        # 输出 outputs/stage1_grounding_fix_v1
# 中断后续跑
RESUME=1 bash scripts/data_generation/stage1_fix/run_stage1_grounding_fix.sh
```

输出：
- `masks/<token>.npz`：新的接地标签。每个文件写出后都会立即检查：有效行和为 1；覆盖不超过 40%；没有选中 barrier；每类选中的框数不超过文本中的提及次数。
- `scenes/<token>.json`：每个视角选中或拒绝的框，以及修正前后的统计。
- `summary.json`：按相机统计修正前后的有效视角数、失效原因，以及每个有效视角平均选中的框数。
- `COMPLETE.json`：全部完成后才写出。

## 在阶段 1 训练中使用

```bash
GROUNDING_OVERRIDE=/mnt/zhaozc_workspace/project/LQH/Driv-calude_data/DrivoR-main/outputs/stage1_grounding_fix_v1/masks \
  bash scripts/training/run_steer_stage1_8gpu_dlc.sh ...
```

如果之前已经按旧标签生成过 `exp/steer_stage1/stage1_samples.jsonl`，要先删掉它，脚本才会按新标签重新生成样本列表。
