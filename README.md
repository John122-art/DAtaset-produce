# DAtaset-produce

完整的数据生成工程源文件，以及 Drivor-Steervit `MODEL=lang_inst` 使用的全量 Stage-3 实例文本和逐句定位标签。

## 源代码完整性

`DrivoR-main/` 来自 `/mnt/workspace/project/LQH/Driv-calude_data/DrivoR-main/`。保留原项目所有非 `outputs/` 文件：1821 个普通文件、1 个软链接，包括 nuplan-devkit、隐藏配置、原 README、报告和附带 ZIP。未按原 `.gitignore` 删减文件。每个文件的原路径、大小与 SHA-256 见 `metadata/source_manifest.json`；原代码未改写。

```bash
python scripts/verify_source.py
```

## 全量训练用 Stage-3 数据

| 划分 | 场景 / NPZ 数 | 文件 |
| --- | ---: | --- |
| train | 85109 | `data/stage3_train.tar.gz` |
| val | 18179 | `data/stage3_val.tar.gz` |
| test | 12146 | `data/stage3_test.tar.gz` |

三个包包含全部场景的最终文本索引及其引用的全部原始 `.npz` 标签，不是抽样。标签字节保持原样；为便于迁移，包内索引路径使用相对路径。`data/stage3_original_indices.tar.gz` 额外保留未改写路径的原始 JSONL、COMPLETE.json、summary.json 与 pilot_report.json。校验与来源分别见 `metadata/data_manifest.json`、`metadata/stage3_archive_validation.json` 和 `metadata/original_indices_manifest.json`。

大文件使用 Git LFS：

```bash
git lfs install
git clone https://github.com/John122-art/DAtaset-produce.git
cd DAtaset-produce
git lfs pull
sha256sum -c SHA256SUMS
python scripts/verify_source.py
python scripts/unpack_dataset.py --navsim-root /path/to/navsim/dataset
```

解包后数据位于 `data/stage3_instance_full/`。在训练时将 `STAGE3_BUNDLE` 指向此目录。

## 生成入口

```text
DrivoR-main/scripts/data_generation/run_stage3_instance_8gpu_dlc.sh
DrivoR-main/scripts/data_generation/stage3_instance/
```

其中 `plan_items.py` 用 GT/地图与相机标定确定物体、位置和定位标签，`describe.py` 用 Qwen-Drive 识别裁剪图的颜色和类型，`instance_policy.py` 组装短句，`build_dataset.py` 和 `merge.py` 写出最终数据。原项目说明见 `DrivoR-main/docs/stage3_instance.md`。

## 当前打包范围

本包的数据是完整 Stage-3 最终训练数据。原始 NAVSIM 图片、日志、地图、Qwen/DINOv2/RoBERTa 模型权重，以及源工程其他 outputs 中的中间缓存、裁剪图、审查图和 launcher 日志不在上述四个压缩包中；这些内容的全量上传范围尚待单独确认。来源路径保留在清单中，不把机器路径或 LFS 指针当作已上传的原始数据。

GitHub 私钥与其他凭据保存在仓库目录之外，不随代码提交。
