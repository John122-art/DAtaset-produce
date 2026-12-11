# 第二阶段 focus 文本生成（当前版本 stage2_focus_v2）

目标：结合当前导航指令，让 Qwen-Drive 对每个相机只输出"执行该导航需要关注、且能在图中定位"的短语，作为该相机送入 ViT CA 的文本；楼房、墙体、广告牌、植被、标牌文字等一律排除。

## 为什么放在新目录

`generate_captions.py`（第一阶段）把 `scripts/data_generation/*.py` 的哈希写进缓存版本，`stage2/generate.py` 同样哈希 `stage2/*.py`。修改其中任何文件，正在运行的任务续跑时都会报"版本变化"。因此本次**不修改任何现有文件**，全部新增在：

| 文件 | 作用 | 来源 |
|---|---|---|
| `prompts/stage2_focus_v1.txt` | 导航 + 相机的 focus prompt | 参考 `scene_navigation_v2.txt` 与 `stage1_grounding_v1.txt` 的写法 |
| `stage2_focus/focus_policy.py` | 宽松解析、类别同义词、中心名词校正、排除词、条数/词数/token 上限、context 清洗、同图重写、最近 n 框与覆盖率规则 | 安全正则直接导入 `text_processing.py`；重写问句改编自 `caption_repair.py` |
| `stage2_focus/generate.py` | 每相机一次生成（JSON 失败重试一次）+ 重写 | 改编自 `stage2/generate.py`，加载器、`encode_batch`、`VQA_DECODE_DEFAULTS` 不变 |
| `stage2_focus/build_focus_grounding.py` | 接地标签 | 复用 `geometry.project_box`、`patch_distribution` 和 `build_grounding.pack_grounding_arrays` |
| `stage2_focus/worker.py`、`merge.py`、`validate.py` | 分片、合并、校验 | 改编自 `stage2/` 同名文件，`prepare_navsim.py` 原样复用 |
| `run_stage2_focus_8gpu_dlc.sh` | 启动脚本 | 改编自 `run_stage2_data_8gpu_dlc.sh` |
| `stage2_focus/test_focus_policy.py` | 单元测试（不需要 torch） | 新增 |

## 输出格式

- `captions/scenes/<token>.json`：`scene_text`（每相机 `text`、`categories`，与原有缓存契约一致）、`scene_context`（每相机一句场景类型，暂不送入模型）、`audit`（原始输出、清洗、类别修正、重写记录）。
- 类别：vehicle、pedestrian、bicycle、traffic_cone、barrier、traffic_light、traffic_sign、crosswalk、stop_line、lane_boundary。
- 每相机最多 5 条、60 词、128 个 RoBERTa token，按模型给出的重要程度保留。
- 接地监督只用 vehicle、pedestrian、bicycle、traffic_cone：某类被提到 n 次就取最近的 n 个投影框；覆盖超过 40% patch 的视角 `valid=False`。barrier 保留在文本里但不监督。
- 任何场景都不丢弃；生成失败的相机为空文本，并记录在 `review_queue.json`。

## 运行

先试跑（每个 rank 1 个场景，三个划分）：

```bash
SCENES_PER_RANK=1 OUTPUT_DIR=<新目录> bash scripts/data_generation/run_stage2_focus_8gpu_dlc.sh
```

确认无误后全量：`SCENES_PER_RANK=0`，并换一个新的 `OUTPUT_DIR`。train、val、test 必须用同一份 prompt 和代码，`merge.py` 会检查。

## 试跑后先检查

1. `captions/summary.json`：`removed_reasons` 和 `normalizations` 的分布；`unknown_category` 中反复出现的词，补进 `focus_policy.py` 的同义词表（会改变缓存版本，需在全量开始前完成）。
2. 按相机统计空文本比例和"空文本但 30 m 内有车/人"的漏看比例。
3. 按导航指令统计类别分布，确认左转、直行、右转的关注重点确实不同。
4. 抽 50 个视角，人工核对文本、图像和投影框（可用现有 `render_2d_boxes.py`）。

## 尚未验证的部分

本机没有 torch、transformers、shapely 和 nuPlan devkit，因此只运行了 `focus_policy` 的单元测试和 `generate.process_scene` 的模拟测试；`build_focus_grounding.py`、`validate.py`、`merge.py` 只做了语法检查。请先用试跑模式在服务器上跑通。

## v2 改动（根据 160+160 场景试跑）

| 问题（试跑统计） | 改动 |
|---|---|
| 673 次重写只成功 419 次，失败的大多是模型原样照抄 "walking / parked / driving" | 先做确定性本地删词（改编自 `stage2/text_policy.STATIC_ACTION`，补充 behind、across 等介词）："a pedestrian walking on the sidewalk" → "a pedestrian on the sidewalk"；处理不了的才调用模型重写 |
| 模型照抄 prompt 中的 "junction or road branch"，并把路口标成 lane_boundary 或 crosswalk | prompt 去掉这一说法，并要求不要把道路、车道、路口本身列为条目；junction、intersection、road、street、lane 等作为"道路区域词"：模型类别是物体类时保留模型类别，否则排除 |
| 转向箭头、导流线因含 "road surface" 被误删 | arrow、turn arrow、chevron、hatched markings、box junction 等归入 lane_boundary |
| "traveling" 没被拦住 | 补充 traveling、travelling、heading |
| "a grey convertible in the right lane" 被误删 | 补充 convertible、limousine、motorhome 等车辆词 |

在试跑的原始输出上离线重放（不调用模型）：重写前保留的条目由 3468 条增加到 4008 条（车辆 +383、行人 +228）；需要调用模型重写的条目由 775 条降到 152 条；重写前为空的视角由 376 个降到 248 个。人行横道和交通标志的减少全部来自被误标为这两类的"路口"条目。

v2 的 prompt 是 `prompts/stage2_focus_v2.txt`，启动脚本已默认使用它。缓存版本已变化，必须使用新的 `OUTPUT_DIR`。

### v2 补充：看图检查后的 prompt 调整

人工核对 11 个场景（44 个视角）没有发现明显的幻觉，位置描述基本正确；主要问题是**漏掉近处行人**。用 GT 统计：20 m 内、投影大于 48 像素的行人，在模型原始输出中只被提到 73%（cam_b0）、77%（cam_f0）、91%（cam_r0）、100%（cam_l0）。车辆的召回率为 91–99%。因此 prompt v2 增加一句：无论导航指令如何，都要列出画面前景和中景中所有清晰可见的行人和骑行者。

## 提高 GPU 利用率：PROCS_PER_GPU

逐 token 生成在 batch=1 时填不满 GPU。`PROCS_PER_GPU=k` 会在每张卡上启动 k 个相互独立的进程（总进程数 = NPROC_PER_NODE × k），每个进程的逻辑和试跑完全相同，只是数据被切成更多分片。默认值 1 与原来的行为一致。

- 先用 1 个进程观察单进程占用的显存，再按"单进程显存 × k ≤ 显存的 80%"来选 k，通常取 2–3。
- 分片数随 k 改变，所以 k 必须在全量开始前确定；之后每次续跑都要使用相同的 NPROC_PER_NODE、PROCS_PER_GPU 和 DEEP_SCENES。
