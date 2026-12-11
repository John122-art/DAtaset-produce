# 阶段 3 数据：规划相关物体的短句与实例级接地标签（试点）

目标：每个相机最多 3 句短句，每句只描述一个对自车接下来几秒行驶有影响的元素，并且只对应它自己的图像区域。

- 训练数据和"上限"测试文本由真值选择元素。
- "真实"测试文本（由 Qwen-Drive 感知头的预测框来选元素）在试点通过后再做。

## 流程（每个 rank）

| 步骤 | 脚本 | 环境 | 做什么 | 复用的源代码 |
|---|---|---|---|---|
| 1 | `prepare_navsim.py` | DrivoR | 场景列表、图像、真值框、相机参数 | 原脚本，未改动 |
| 2 | `stage3_instance/extract_context.py` | DrivoR | 自车坐标系下的路线中心线、本车道车道线、前方人行横道和停止线、红绿灯状态、目标速度 | `SceneLoader`、`Scene._build_ego_status/_build_annotations/_build_map_api`、`MetricCacheLoader`（PDM-Closed 中心线和路线车道）、`PDMPath.interpolate/substring`、`DrivoRTargetBuilder._geometry_local_coords` |
| 3 | `stage3_instance/plan_items.py` | DrivoR | 按规划相关性选元素、分配到相机、计算图像区域和 48×82 标签、裁出车辆和行人的小图 | `geometry.project_box`；`region_distribution` 与 `patch_distribution` 的算法逐行相同（有单元测试核对）；覆盖率上限沿用 `focus_policy.coverage_exceeded` |
| 4 | `stage3_instance/describe.py` | Qwen | Qwen-Drive 只回答每个小图里物体的颜色和类型（固定词表的 JSON） | 加载、编码、解码与 `stage2_focus/generate.py` 完全相同 |
| 5 | `stage3_instance/build_dataset.py` | DrivoR | 生成模板短句、处理重名、写标签和审查图 | — |
| 6 | `stage3_instance/merge.py` | DrivoR | 合并成 `<split>/dataset_index.jsonl` | 每行的字段与 `stage2_focus/merge.py` 相同 |

## 选哪些元素（只用当前帧；路线来自 metric cache 的 PDM 中心线）

| 元素 | 条件 | 优先级 | 例句 |
|---|---|---|---|
| 前车 | 本车道、同向、前方 50 m 内最近的一辆 | 0 | the white SUV in the center, in our lane |
| 行人、骑车人 | 前方 30 m 内；在走动的离路线横向 ≤ 5.25 m，站着不动的 ≤ 3.5 m。在人行横道上（地图）写 on the crosswalk | 1 | the pedestrian in black on the left, near our lane |
| 横穿车辆 | 运动中、与路线方向夹角 45°～135°、前方 30 m 内 | 1 | the red car on the right, crossing from the right |
| 红灯 | 路线前方第一个有灯的车道连接段 | 1 | the traffic light for our lane is red（只加文本） |
| 相邻车道车辆 | 左右相邻车道，纵向 −10～30 m | 2 | the gray van on the left, in the next lane |
| 紧挨自车的车辆 | 前后 10 m 内，离路线横向 ≤ 7.5 m，但不在相邻车道 | 2 | the orange SUV on the right, beside us |
| 对向车辆 | 运动中、反向、前方 30 m 内、离路线横向 ≤ 5.25 m | 2 | the black bus on the left, oncoming |
| 后车 | 本车道后方 20 m 内 | 2 | the silver car in the center, following us |
| 锥桶 | 本车道附近、前方 30 m 内 | 2 | the traffic cone in the center, in our lane |
| 车道线 | 路线上各车道的左右边线，按 0.3 m 宽的地面带投影 | 2 | the lane lines of our lane |
| 停止线、人行横道 | 路线前方 45 m 内第一个 | 2 | the stop line in front of us / the crosswalk in front of us |
| 非红灯 | 同红灯 | 2 | the traffic light for our lane is not red（只加文本） |
| 本车道其他车辆 | — | 3 | the gray car in the center, in our lane |
| 其他附近的道路使用者 | 30 m 内看得见的其他车辆、行人、骑车人，只用来填补空余名额。车辆：in our lane / in the next lane；更远的，中心在地图车道上写 in another lane，否则写 by the road。行人和骑车人不说车道：在人行横道上写 on the crosswalk，在车道上写 on the road，否则横向 ≤ 5.25 m 写 near our lane、更远写 by the road | 4 | the white car on the left, by the road |

**方位词以图像中点为参照，不以自车为参照：**
- **on the left / in the center / on the right**：按该物体投影框中心落在所在相机图像的左、中、右三等分来判断。后视相机也是看图像本身的左右。
- **横穿方向（crossing from the left/right）**：把框中心现在的位置和 1 秒后的位置（按真值速度）投影到图像，看它在图像里往哪边移动。向右移动即"从左边来"。移动小于 2 px 时写 crossing our path。
- **规划含义**（in our lane、in the next lane、oncoming、following us、near our lane）只表示与本车道的关系，不含左右。
- **方位全部由代码根据真值几何计算**，Qwen-Drive 只回答颜色和类型，提示词不变。

**补充规则：**
- 同一优先级内按距离排序；每个相机先选 5 个备用，最后保留 3 个。
- 车辆和行人只分配给投影面积最大的那个相机。投影宽或高小于 12 px、投影框在图像内的部分不到一半（图像边缘只露出一条，或框伸到相机后方）、被更近的真值框遮住 60% 以上的，都不选。车辆和行人不受 40% 覆盖率上限的限制（近处的大车是有效标签）。
- Qwen 回答"看不见"的，丢弃。
- 车道线、人行横道、停止线的区域会扣掉该相机里所有真值框（停在人行横道上的车、压在车道线上的前车）。扣完后剩下不到一半的，不用。人行横道和停止线在图像内的部分不到整个投影的 30%（例如就在车头下面）的，也不用。
- 类型与真值类别不符时，句子里用类别通用词（vehicle、pedestrian、cyclist）。
- 同一相机里出现完全相同的句子时，改成 nearer / farther；第三句相同的直接丢弃。
- 路线中心线离自车超过 3 m 时，这一场景不用路线：车辆关系改为按自车坐标系判断，不生成地图元素。

## 输出

**`<split>/dataset_index.jsonl`**：每行的字段与阶段 2 相同。另外：
- `scene_text[cam].text` 是第一句（优先级最高）；
- `scene_text[cam].items` 是全部句子及其类别、角色、是否有接地标签。

**`grounding_npz`**：
- `item_mask (4,3,3936)`、`item_valid (4,3)`、`item_count (4,)`：每一句各自的标签；
- `soft_mask`、`valid`：第一句的标签。现有的 `SteerTextDataset` 可以不改代码直接读取。

**审查**：`shards/rank_*/instances/audit/<token>.jpg`，4 个相机拼成 2×2，每句话的区域用不同颜色画出，句子写在图的底部。

## 运行

```
python scripts/data_generation/stage3_instance/test_instance_policy.py               # DrivoR 环境，含几何测试
NPROC_PER_NODE=1 SCENES_PER_RANK=3 DATA_SPLITS=train OUTPUT_DIR=outputs/stage3_smoke \
    bash scripts/data_generation/run_stage3_instance_8gpu_dlc.sh                     # 单卡冒烟测试
bash scripts/data_generation/run_stage3_instance_8gpu_dlc.sh                         # 8 卡试点：train + test 各 120 个场景，每个 log 一个
```

**试点要检查的：**
1. 审查图上，车道线、人行横道、停止线是否与图像对齐（这能验证地面高度和投影是否正确）；
2. 车辆和行人的框是否对；
3. 颜色和类型是否正确；
4. 选出的元素是否确实对行驶有影响；
5. `plan/summary.json` 和 `attributes/summary.json` 里，各类元素的数量、Qwen 的失败数和"看不见"的数量。
