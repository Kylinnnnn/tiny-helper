# Tiny-Helper

**本文由AI生成，旨在记录项目结构，指导本人远端训练微调模型流程**

Tiny-Helper 是一个个人基于Minimind2语言模型增量训练微调以达到调用本地TTS服务的项目，覆盖以下完整链路：

- 数据集清洗与统一（多源数据流式处理）
- 模型训练（有 torch 的神经网络训练 + 无 torch 的 fallback 可训练检索模型）
- LoRA 参数高效微调（基座冻结，仅训练低秩适配器）
- 推理与结构化输出
- 本地 TTS 最小闭环（pyttsx3）
- Docker/远端计算资源训练启动流程
- 全流程进度监控

## 当前状态

已完成并可用：

1. 数据处理脚本化全处理：生成 `dataset/processed/*.jsonl`
2. 训练脚本：支持日志、检查点、断点续训参数、进度监控
3. LoRA 微调：支持基座加载、适配器训练、适配器推理加载
4. 推理脚本：支持 torch 基座/LoRA 适配器推理与 fallback 检索推理
5. 本地 TTS：支持结构化 JSON 到语音播报
6. 冒烟测试：端到端最小闭环验证（含 LoRA 环节）
7. Docker 运行脚本：支持容器重名冲突处理

## 目录结构

```text
tiny-helper/
  dataset/    #未上传仓库
    raw/
      migration_manifest.json
    processed/
      pretrain.jsonl
      sft.jsonl
      dpo.jsonl
      lora.jsonl
      intent.jsonl
      tts_structured.jsonl
      summary.json
  scripts/
    prepare_datasets.py
    tiny_char_lm.py
    train_tiny_helper.py
    infer_and_tts.py
    smoke_test.py
  checkpoints/   #未上传仓库
  logs/    #未上传仓库
  Dockerfile
  requirements.txt
  run_docker_win.bat
  run_docker_linux.sh
```

## 数据处理（清洗与统一）

脚本：`scripts/prepare_datasets.py`

处理目标：

- 统一输出到 `dataset/processed/`
- 统一字段为 `input`/`output`（DPO 保留 `chosen`/`rejected`）
- 支持流式处理大文件，避免内存爆炸
- 支持全流程进度监控

### 全量处理

```bash
python scripts/prepare_datasets.py
```

### 带进度监控

```bash
python scripts/prepare_datasets.py --progress-every 5000
```

### 调试快速处理

```bash
python scripts/prepare_datasets.py \
  --max-pretrain-hq-lines 2000 \
  --max-clue-lines 2000 \
  --max-belle-lines 2000 \
  --max-intent-lines 100 \
  --progress-every 500
```

参数说明：

- `--max-pretrain-hq-lines`: 限制 pretrain_hq 采样条数，`-1` 表示全量
- `--max-clue-lines`: 限制 CLUE 文本条数，`-1` 表示全量
- `--max-belle-lines`: 限制 BELLE 条数，`-1` 表示全量
- `--max-intent-lines`: 限制每类 intent 条数，`-1` 表示全量
- `--progress-every`: 每 N 条打印一次进度
- `--processed-dir`: 输出目录，推荐冒烟测试使用 `dataset/processed_smoke`
- `--max-lora-lines`: 限制 LoRA 数据条数
- `--max-lora-bootstrap-lines`: 无专用 LoRA 文件时，从现有 SFT 数据引导构建 LoRA 集
- `--tts-target-size`: TTS structured 输出条数（默认 84）

防覆盖保护：

- 当你使用 `--max-*` 限制采样且输出目录仍是默认 `dataset/processed` 时，脚本会报错阻止覆盖。
- 若你明确要覆盖，追加 `--allow-limited-overwrite`。

## 模型训练

脚本：`scripts/train_tiny_helper.py`

推荐三阶段训练方案：

1. `pretrain.jsonl` 做基座继续预训练
2. `sft + intent` 混合做指令微调
3. `tts_structured` 使用 LoRA 做 JSON 结构化输出微调

### 训练能力

1. torch 可用：训练字符级 GRU 语言模型，产出 `.pt` 检查点
2. torch 可用且启用 LoRA：冻结基座，仅训练低秩适配器，产出 `lora-adapter-*.pt`
3. torch 不可用：自动切到 fallback 训练，产出可检索推理索引

两种模式都会输出：

- `logs/train_log.csv`
- `checkpoints/checkpoint-*`

### 训练命令

```bash
python scripts/train_tiny_helper.py \
  --data dataset/processed/sft.jsonl \
  --max-rows 2000 \
  --epochs 1 \
  --batch-size 16 \
  --seq-len 128 \
  --save-every-steps 200 \
  --log-every-steps 10
```

参数补充：

- `--resume`: 从 checkpoint 续训
- `--log-every-steps`: 每 N batch 打印训练进度

### LoRA 微调命令（推荐）

先训练/准备一个基座 checkpoint（例如 `checkpoints/checkpoint-latest.pt`），再执行：

```bash
python scripts/train_tiny_helper.py \
  --use-lora \
  --lora-base-checkpoint checkpoints/checkpoint-latest.pt \
  --data dataset/processed/lora.jsonl \
  --max-rows 5000 \
  --epochs 1 \
  --batch-size 16 \
  --seq-len 128 \
  --lora-r 8 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --lora-target-modules head
```

LoRA 输出：

- `checkpoints/lora-adapter-latest.pt`

## 三阶段全链路训练（与你当前设想一致）

脚本：`scripts/train_staged_pipeline.py`

该脚本会自动执行：

1. Stage1: `pretrain.jsonl` -> `checkpoints/stage1_pretrain/checkpoint-latest.pt`
2. Stage2: 生成 `sft_intent_mix.jsonl` 后继续训练 -> `checkpoints/stage2_sft_intent/checkpoint-latest.pt`
3. Stage3: `tts_structured.jsonl` LoRA 微调 -> `checkpoints/stage3_tts_lora/lora-adapter-latest.pt`

执行示例：

```bash
python scripts/train_staged_pipeline.py \
  --max-pretrain-rows 200000 \
  --max-sft-rows 100000 \
  --max-intent-rows 3000 \
  --intent-upsample 3 \
  --max-tts-rows 500 \
  --epochs-pretrain 1 \
  --epochs-sft-intent 1 \
  --epochs-lora 1
```

低资源快速验证：

```bash
python scripts/train_staged_pipeline.py \
  --max-pretrain-rows 5000 \
  --max-sft-rows 3000 \
  --max-intent-rows 1000 \
  --max-tts-rows 120 \
  --epochs-pretrain 1 \
  --epochs-sft-intent 1 \
  --epochs-lora 1
```

仅检查命令不执行：

```bash
python scripts/train_staged_pipeline.py --dry-run
```

## 进度可视化与性能量化（报告用）

脚本：`scripts/generate_report_artifacts.py`

作用：

1. 汇总三阶段最终训练指标（loss/acc/lr/time/gpu_mem）
2. 量化参数规模（Stage2 基座参数量、Stage3 LoRA 参数量、LoRA 占比）
3. 统计数据规模（pretrain/sft/intent/sft_intent_mix/tts_structured）
4. 生成训练曲线图（Train Loss / Val Loss / Accuracy）
5. 统计 `tts_structured` 的 JSON 质量（可解析率、字段完整率）

执行命令：

```bash
python scripts/generate_report_artifacts.py \
  --processed-dir dataset/processed \
  --checkpoint-root checkpoints \
  --log-root logs \
  --output-dir logs/report \
  --tts-eval-samples 100
```

产物：

- `logs/report/metrics_summary.json`
- `logs/report/metrics_summary.md`
- `logs/report/training_curves.png`

说明：

- `scripts/train_staged_pipeline.py` 默认会在训练结束后自动调用该脚本。
- 若不希望自动生成，可加 `--skip-report`。

## 推理与本地 TTS 最小闭环

脚本：`scripts/infer_and_tts.py`

### 推理逻辑

1. 若存在 torch checkpoint：走模型推理
2. 否则若存在 fallback 索引：走检索推理
3. 否则：走规则 TTS 解析

### 推理命令

```bash
python scripts/infer_and_tts.py --text "请用女声正常语速朗读：tiny-helper 流程验证完成" --verbose
```

### 基座 + LoRA 适配器推理

```bash
python scripts/infer_and_tts.py \
  --checkpoint checkpoints/checkpoint-latest.pt \
  --lora-adapter checkpoints/lora-adapter-latest.pt \
  --text "请用女声正常语速朗读：LoRA 微调验证完成" \
  --verbose
```

### 推理 + 朗读

```bash
python scripts/infer_and_tts.py --text "请用女声朗读：你好" --verbose --speak
```

输出示例：

```json
{"action":"tts","text":"...","voice":"female","rate":"normal","volume":"normal","language":"zh-CN"}
```

## 一键最小闭环验证

脚本：`scripts/smoke_test.py`

```bash
python scripts/smoke_test.py
```

产物：

- `logs/smoke_test_report.json`
- `dataset/processed_smoke/*`（用于冒烟测试的小样本输出，不会覆盖 `dataset/processed/*` 全量数据）

## 进度监控说明

已在以下环节内置进度输出：

1. 数据处理：阶段开始/结束 + 周期性吞吐（processed/elapsed/rate）
2. 训练：epoch/batch 进度、平均 loss、step、耗时
3. 推理：阶段切换日志（torch/fallback/rule-based/TTS）

## Docker 本地启动

镜像构建：

```bash
docker build -t tiny-helper .
```

运行并挂载数据集：

```bash
docker run -it --name tiny-helper -v d:/CodeWA/vscode-py/tiny-helper/dataset:/app/dataset tiny-helper /bin/bash
```

也可使用脚本：

- Windows: `run_docker_win.bat`
- Linux: `run_docker_linux.sh`

## 远端计算资源训练流程（GPU）

### 1. 上传项目

推荐使用 `rsync` 或 `scp` 将仓库上传到远端目录，例如 `/workspace/tiny-helper`。

### 2. 构建镜像

```bash
cd /workspace/tiny-helper
docker build -t tiny-helper:latest .
```

### 3. 启动 GPU 容器

```bash
docker run --gpus all -it --name tiny-helper-gpu \
  -v /workspace/tiny-helper/dataset:/app/dataset \
  -v /workspace/tiny-helper/checkpoints:/app/checkpoints \
  -v /workspace/tiny-helper/logs:/app/logs \
  tiny-helper:latest /bin/bash
```

### 4. 容器内安装/确认 torch

```bash
python -m pip install -U pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

按远端 CUDA 版本调整索引地址。

### 5. 执行全量数据处理

```bash
python scripts/prepare_datasets.py --progress-every 100000
```

### 6. 启动训练

```bash
python scripts/train_tiny_helper.py \
  --data dataset/processed/sft.jsonl \
  --max-rows -1 \
  --epochs 3 \
  --batch-size 32 \
  --seq-len 256 \
  --save-every-steps 1000 \
  --log-every-steps 50
```

### 6.1 可选：执行 LoRA 微调

```bash
python scripts/train_tiny_helper.py \
  --use-lora \
  --lora-base-checkpoint checkpoints/checkpoint-latest.pt \
  --data dataset/processed/lora.jsonl \
  --max-rows -1 \
  --epochs 1 \
  --batch-size 32 \
  --seq-len 256 \
  --lora-r 8 \
  --lora-alpha 16
```

### 7. 推理与TTS验证（可选）

```bash
python scripts/infer_and_tts.py --text "请播报：远端训练完成" --verbose
python scripts/infer_and_tts.py --lora-adapter checkpoints/lora-adapter-latest.pt --text "请播报：LoRA 微调完成" --verbose
```

## 常见问题

1. `No module named torch`

训练会自动切 fallback 模式，不会中断流程；如需神经网络训练，请安装 torch。

2. 构建 Docker 时 pip 超时

Dockerfile 已使用清华镜像源；必要时可加 `--default-timeout`。

3. 容器重名冲突

启动脚本已增加重建选项，可自动删除旧容器后重建。

## 推荐下一步

1. 在远端 GPU 环境安装 torch 后执行真实训练（`.pt` checkpoint）
2. 基于 `dataset/processed/lora.jsonl` 执行 LoRA 微调，优先提升任务一致性与收敛速度
3. 逐步扩大 `max-rows/epochs/seq-len`，观察 `logs/train_log.csv`