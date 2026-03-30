# tiny-helper (stage1 direct LoRA)

当前仓库已收敛为一条最小流程：

1. 从现有数据构建统一 JSON 输出样本（tts 2000 + chat 2000）
2. 在 stage1 基座上直接训练 LoRA
3. 用单适配器进行交互推理（可本地播报）

## 保留模块

- scripts/data_prep.py: 生成 stage1 直连 LoRA 样本
- scripts/train_stage1_lora.py: stage1 基座直连 LoRA 训练入口
- scripts/train_legacy.py: 兼容 legacy checkpoint 的严格训练器
- scripts/train_core.py: 通用训练核心
- scripts/infer_strict.py: 严格推理核心
- scripts/chat_tts.py: 简化交互入口，输出归一为 {action,text}
- scripts/infer_and_tts.py: TTS 播报与工具函数
- scripts/tiny_char_lm.py: 模型定义

## 已清理内容

以下旧流程文件已移除：

- scripts/train_pipeline.py
- scripts/generate_report_artifacts.py
- run_train_pipeline.bat
- run_train_route_only.bat

## 1) 构建 LoRA 样本（4000 条）

默认来源：

- tts 样本来源: dataset/processed/tts_structured.jsonl
- chat 样本来源: dataset/processed/sft.jsonl

执行：

```bash
python scripts/data_prep.py --tts-count 2000 --chat-count 2000 --chat-action chat --shuffle --output dataset/processed/lora_stage1_action.jsonl
```

也可直接用 bat：

```bat
run_prepare_lora_data.bat
```

输出 schema（每行 JSONL 的 output 字段）：

```json
{"action":"tts","text":"从提问中提取的要播报信息"}
```

```json
{"action":"chat","text":"采样提问对应的回答"}
```

SFT 的 2000 条 chat 样本采用随机采样（reservoir sampling）。如果你要改成全 tts，可传：

```bash
python scripts/data_prep.py --chat-action tts
```

## 2) stage1 基座直连 LoRA 训练

执行：

```bash
python scripts/train_stage1_lora.py --base-checkpoint checkpoints/stage1_pretrain/checkpoint-latest.pt --data dataset/processed/lora_stage1_action.jsonl --max-rows 4000 --epochs 3 --batch-size 16 --seq-len 256 --checkpoint-dir checkpoints/stage1_lora_action --log-csv logs/train_stage1_lora_action.csv
```

或直接：

```bat
run_train_stage1_lora.bat
```

## 3) 交互推理

执行：

```bat
run_chat_tts.bat
```

等价命令：

```bash
python scripts/chat_tts.py --interactive --show-json --speak --default-action chat --checkpoint checkpoints/stage1_pretrain/checkpoint-latest.pt --lora-adapter checkpoints/stage1_lora_action/lora-adapter-latest.pt --max-new-tokens 128 --temperature 0.4
```

## 关键产物

- 样本: dataset/processed/lora_stage1_action.jsonl
- 样本摘要: dataset/processed/lora_stage1_action.summary.json
- LoRA 适配器: checkpoints/stage1_lora_action/lora-adapter-latest.pt
- 训练日志: logs/train_stage1_lora_action.csv
