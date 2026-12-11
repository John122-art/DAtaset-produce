# DAtaset-produce

完整的数据生成工程源文件、工程内全部 outputs 生成结果，以及 Drivor-Steervit `MODEL=lang_inst` 使用的全量 Stage-3 实例文本和逐句定位标签。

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

## 工程内完整生成结果（含中间结果）

`data/generated_outputs/` 保存原项目 `outputs/` 的完整分片，包含 Stage-1、Stage-2、Stage-3 全量及试运行结果。包括原始文本索引、场景上下文、GT 准备结果、裁剪图、计划、定位掩码、Qwen 回答、实例审查图、配置和日志；原文件内容和路径不改写。

约 35 GiB 的 `outputs/stage3_instance_full/` 目录已纳入此范围。35 GiB 是原目录的磁盘占用；准确文件数、逻辑字节数及分片校验值见 `metadata/generated_outputs_manifest.json`，逐文件校验清单见 `metadata/output_files/`。每个分片最多包含约 512 MiB 原始文件内容或 20000 个目录项，便于逐片校验、断点重传及部分恢复。

完整恢复到原项目结构：

```bash
python scripts/unpack_generated_outputs.py
# 恢复位置：DrivoR-main/outputs/
```

仅校验而不解压：

```bash
python scripts/unpack_generated_outputs.py --verify-only
```

可用 `--destination /path/to/export` 指定恢复根目录，用 `--unit UNIT_NAME` 选择清单中某个单元。最终训练数据还单独提供上述三个便于迁移的 train/val/test 包；它们与完整生成结果中的最终数据有所重复，以便直接用于训练。

## 排除范围和凭据

按要求不上传工程外的 NAVSIM 原始图片、原始日志、地图等数据集文件，也不上传工程外引用的预训练模型权重。打包不跟随软链接读取外部数据；清单保留软链接本身及目标路径。

GitHub 私钥与其他凭据保存在仓库目录之外，不随代码提交。
