import argparse
import json
import time
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
PROCESSED_DIR = DATASET_DIR / "processed"
RAW_DIR = DATASET_DIR / "raw"


def ensure_dirs():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)


def resolve_output_dir(path_like: str) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p
    return ROOT / p


def iter_json_lines(path: Path) -> Iterable[dict]:
    encodings = ["utf-8", "utf-8-sig", "gb18030"]
    for enc in encodings:
        try:
            with path.open("r", encoding=enc) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
            return
        except UnicodeDecodeError:
            continue


def write_jsonl(path: Path, rows: Iterable[dict]):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class JsonlWriter:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")
        self.count = 0

    def write(self, row: dict):
        self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.count += 1

    def close(self):
        self._f.close()


def monitor(stage: str, count: int, started: float, every: int):
    if every <= 0:
        return
    if count == 0 or count % every != 0:
        return
    elapsed = max(time.time() - started, 1e-6)
    rate = count / elapsed
    print(f"[{stage}] processed={count} elapsed={elapsed:.1f}s rate={rate:.1f}/s")


def clean_text(x: str) -> str:
    return " ".join(str(x).strip().split())


def build_pretrain(
    max_clue_lines: int = -1,
    max_pretrain_hq_lines: int = -1,
    progress_every: int = 100000,
):
    stage_start = time.time()
    writer = JsonlWriter(PROCESSED_DIR / "pretrain.jsonl")

    pretrain_hq = DATASET_DIR / "pretrain_hq.jsonl"
    if pretrain_hq.exists():
        n_hq = 0
        for item in iter_json_lines(pretrain_hq):
            text = item.get("text") or item.get("output") or item.get("input")
            if text:
                writer.write(
                    {"input": "", "output": clean_text(text), "source": "pretrain_hq"}
                )
                monitor("pretrain", writer.count, stage_start, progress_every)
                n_hq += 1
                if max_pretrain_hq_lines > 0 and n_hq >= max_pretrain_hq_lines:
                    break

    clue_roots = [
        DATASET_DIR / "CLUE" / "news2016zh_corpus",
        DATASET_DIR / "CLUE" / "webText2019zh_corpus",
        DATASET_DIR / "CLUE" / "wiki2019zh_corpus",
    ]
    consumed = 0
    for root in clue_roots:
        if not root.exists():
            continue
        for fp in root.rglob("*.txt"):
            try:
                with fp.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        text = clean_text(line)
                        if len(text) < 10:
                            continue
                        writer.write(
                            {
                                "input": "",
                                "output": text,
                                "source": str(fp.relative_to(DATASET_DIR)),
                            }
                        )
                        monitor("pretrain", writer.count, stage_start, progress_every)
                        consumed += 1
                        if max_clue_lines > 0 and consumed >= max_clue_lines:
                            break
            except OSError:
                continue
            if max_clue_lines > 0 and consumed >= max_clue_lines:
                break
        if max_clue_lines > 0 and consumed >= max_clue_lines:
            break

    writer.close()
    return writer.count


def build_sft(max_belle_lines: int = -1, progress_every: int = 50000):
    stage_start = time.time()
    writer = JsonlWriter(PROCESSED_DIR / "sft.jsonl")

    sft_candidates = [
        DATASET_DIR / "sft_512.jsonl",
        DATASET_DIR / "sft_1024.jsonl",
        DATASET_DIR / "sft_2048.jsonl",
        DATASET_DIR / "sft_mini_512.jsonl",
    ]
    for fp in sft_candidates:
        if not fp.exists():
            continue
        for item in iter_json_lines(fp):
            if "conversations" in item:
                conv = item.get("conversations", [])
                if len(conv) >= 2:
                    inp = clean_text(conv[0].get("content", ""))
                    out = clean_text(conv[1].get("content", ""))
                    if inp and out:
                        writer.write({"input": inp, "output": out, "source": fp.name})
                        monitor("sft", writer.count, stage_start, progress_every)
            else:
                inp = clean_text(item.get("input", ""))
                out = clean_text(item.get("output", ""))
                if inp and out:
                    writer.write({"input": inp, "output": out, "source": fp.name})
                    monitor("sft", writer.count, stage_start, progress_every)

    belle = DATASET_DIR / "BELLE_train_1M_CN" / "train_1M_CN.jsonl"
    if belle.exists():
        n = 0
        for item in iter_json_lines(belle):
            instruction = clean_text(item.get("instruction", ""))
            user_input = clean_text(item.get("input", ""))
            output = clean_text(item.get("output", ""))
            if not output:
                continue
            if user_input:
                prompt = f"{instruction}\n{user_input}" if instruction else user_input
            else:
                prompt = instruction
            if prompt:
                writer.write({"input": prompt, "output": output, "source": "belle"})
                monitor("sft", writer.count, stage_start, progress_every)
                n += 1
                if max_belle_lines > 0 and n >= max_belle_lines:
                    break

    writer.close()
    return writer.count


def build_dpo(progress_every: int = 20000):
    stage_start = time.time()
    src = DATASET_DIR / "dpo.jsonl"
    dst = PROCESSED_DIR / "dpo.jsonl"
    writer = JsonlWriter(dst)
    if src.exists():
        for item in iter_json_lines(src):
            chosen = item.get("chosen")
            rejected = item.get("rejected")
            if chosen and rejected:
                writer.write({"chosen": chosen, "rejected": rejected, "source": "dpo"})
                monitor("dpo", writer.count, stage_start, progress_every)
    writer.close()
    return writer.count


def build_lora(
    max_lines: int = -1,
    max_bootstrap_lines: int = 2000,
    progress_every: int = 10000,
):
    stage_start = time.time()
    writer = JsonlWriter(PROCESSED_DIR / "lora.jsonl")

    seen = set()

    def write_pair(inp: str, out: str, source: str):
        key = (inp, out)
        if key in seen:
            return False
        seen.add(key)
        writer.write({"input": inp, "output": out, "source": source})
        monitor("lora", writer.count, stage_start, progress_every)
        return True

    for name in ["lora_identity.jsonl", "lora_medical.jsonl"]:
        fp = DATASET_DIR / name
        if not fp.exists():
            continue
        for item in iter_json_lines(fp):
            inp = clean_text(item.get("input", ""))
            out = clean_text(item.get("output", ""))
            if inp and out:
                write_pair(inp, out, name)
                if max_lines > 0 and writer.count >= max_lines:
                    break
        if max_lines > 0 and writer.count >= max_lines:
            break

    # If dedicated LoRA files are absent/empty, bootstrap from existing SFT corpora.
    if writer.count == 0:
        sft_candidates = [
            DATASET_DIR / "sft_512.jsonl",
            DATASET_DIR / "sft_1024.jsonl",
            DATASET_DIR / "sft_2048.jsonl",
            DATASET_DIR / "sft_mini_512.jsonl",
            DATASET_DIR / "BELLE_train_1M_CN" / "train_1M_CN.jsonl",
        ]
        boot_count = 0
        for fp in sft_candidates:
            if not fp.exists():
                continue
            for item in iter_json_lines(fp):
                if "conversations" in item:
                    conv = item.get("conversations", [])
                    if len(conv) >= 2:
                        inp = clean_text(conv[0].get("content", ""))
                        out = clean_text(conv[1].get("content", ""))
                    else:
                        inp, out = "", ""
                else:
                    instruction = clean_text(item.get("instruction", ""))
                    user_input = clean_text(item.get("input", ""))
                    out = clean_text(item.get("output", ""))
                    if instruction or user_input:
                        inp = (
                            f"{instruction}\\n{user_input}"
                            if instruction and user_input
                            else (instruction or user_input)
                        )
                    else:
                        inp = ""
                if inp and out:
                    if write_pair(inp, out, f"bootstrap:{fp.name}"):
                        boot_count += 1
                if max_lines > 0 and writer.count >= max_lines:
                    break
                if max_bootstrap_lines > 0 and boot_count >= max_bootstrap_lines:
                    break
            if max_lines > 0 and writer.count >= max_lines:
                break
            if max_bootstrap_lines > 0 and boot_count >= max_bootstrap_lines:
                break

    writer.close()
    return writer.count


def build_intent(max_lines_per_label: int = -1, progress_every: int = 5000):
    stage_start = time.time()
    writer = JsonlWriter(PROCESSED_DIR / "intent.jsonl")
    task1 = DATASET_DIR / "SMP2017_LREC" / "ReleasedData" / "Task1data"
    if task1.exists():
        for split in ["develop", "train"]:
            split_dir = task1 / split
            if not split_dir.exists():
                continue
            for fp in split_dir.glob("*.txt"):
                label = fp.stem.replace(f"{split}_", "")
                count = 0
                with fp.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        text = clean_text(line)
                        if not text:
                            continue
                        writer.write(
                            {
                                "input": text,
                                "output": label,
                                "source": f"SMP2017_Task1/{split}",
                            }
                        )
                        monitor("intent", writer.count, stage_start, progress_every)
                        count += 1
                        if max_lines_per_label > 0 and count >= max_lines_per_label:
                            break

    writer.close()
    return writer.count


def build_tts_structured(target_size: int = 84):
    target_size = max(20, target_size)
    tts_count = max(1, int(target_size * 0.85))
    none_count = max(1, target_size - tts_count)

    tts_texts = [
        "欢迎使用 tiny-helper",
        "训练任务已完成",
        "数据清洗流程已经结束",
        "现在开始播报任务状态",
        "请检查最新推理结果",
        "系统健康检查全部正常",
        "推理服务正在稳定运行",
        "请保存当前检查点",
        "本次实验参数已记录",
        "正在同步远端训练进度",
        "容器环境准备完成",
        "依赖安装已经完成",
        "请确认下一步操作",
        "端到端测试全部通过",
        "请注意数据路径配置",
        "现在开始语音播报",
    ]
    none_inputs = [
        "这不是语音任务，帮我查天气",
        "请直接返回文本答案，不要朗读",
        "帮我生成训练命令，不需要播报",
        "帮我分析 loss 曲线",
        "请输出 JSON 结果，不要语音",
        "给我做一份数据分布统计",
        "帮我排查容器启动失败原因",
        "写一个 Docker 启动脚本",
    ]
    voices = ["female", "male"]
    rates = ["slow", "normal", "fast"]
    volumes = ["soft", "normal", "loud"]

    samples = []
    for i in range(tts_count):
        text = tts_texts[i % len(tts_texts)]
        voice = voices[i % len(voices)]
        rate = rates[i % len(rates)]
        volume = volumes[i % len(volumes)]
        voice_zh = "女声" if voice == "female" else "男声"
        rate_zh = (
            "慢速" if rate == "slow" else ("快速" if rate == "fast" else "正常语速")
        )
        volume_zh = (
            "小声" if volume == "soft" else ("大声" if volume == "loud" else "正常音量")
        )
        samples.append(
            {
                "input": f"请用{voice_zh}{rate_zh}{volume_zh}朗读：{text}",
                "output": json.dumps(
                    {
                        "action": "tts",
                        "text": text,
                        "voice": voice,
                        "rate": rate,
                        "volume": volume,
                        "language": "zh-CN",
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "source": "seed_generated",
            }
        )

    for i in range(none_count):
        samples.append(
            {
                "input": none_inputs[i % len(none_inputs)],
                "output": '{"action":"none"}',
                "source": "seed_generated",
            }
        )

    write_jsonl(PROCESSED_DIR / "tts_structured.jsonl", samples)
    return len(samples)


def write_migration_notes():
    note = {
        "message": "Large source datasets remain in-place under dataset/* and are referenced by processing scripts.",
        "raw_root": str(RAW_DIR),
        "current_sources": [
            "dataset/BELLE_train_1M_CN",
            "dataset/CLUE",
            "dataset/SMP2017_LREC",
            "dataset/pretrain_hq.jsonl",
            "dataset/sft_*.jsonl",
            "dataset/dpo.jsonl",
            "dataset/lora_*.jsonl",
        ],
    }
    with (RAW_DIR / "migration_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(note, f, ensure_ascii=False, indent=2)


def write_summary(summary_path: Path, summary: dict):
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main():
    global PROCESSED_DIR
    parser = argparse.ArgumentParser(
        description="Prepare tiny-helper processed datasets."
    )
    parser.add_argument("--max-clue-lines", type=int, default=-1)
    parser.add_argument("--max-pretrain-hq-lines", type=int, default=-1)
    parser.add_argument("--max-belle-lines", type=int, default=-1)
    parser.add_argument("--max-intent-lines", type=int, default=-1)
    parser.add_argument("--max-lora-lines", type=int, default=-1)
    parser.add_argument("--max-lora-bootstrap-lines", type=int, default=2000)
    parser.add_argument("--progress-every", type=int, default=100000)
    parser.add_argument("--processed-dir", type=str, default="dataset/processed")
    parser.add_argument("--tts-target-size", type=int, default=84)
    parser.add_argument("--allow-limited-overwrite", action="store_true")
    args = parser.parse_args()

    PROCESSED_DIR = resolve_output_dir(args.processed_dir)

    is_default_processed = (
        PROCESSED_DIR.resolve() == (DATASET_DIR / "processed").resolve()
    )
    has_limit_flags = any(
        x > 0
        for x in [
            args.max_clue_lines,
            args.max_pretrain_hq_lines,
            args.max_belle_lines,
            args.max_intent_lines,
            args.max_lora_lines,
        ]
    )
    if is_default_processed and has_limit_flags and (not args.allow_limited_overwrite):
        raise RuntimeError(
            "Detected limited sampling flags with default processed dir. "
            "To avoid overwriting full data, use --processed-dir dataset/processed_smoke "
            "or pass --allow-limited-overwrite explicitly."
        )

    ensure_dirs()
    write_migration_notes()

    summary = {}
    summary_path = PROCESSED_DIR / "summary.json"

    t0 = time.time()
    print("[stage] pretrain start")
    summary["pretrain"] = build_pretrain(
        max_clue_lines=args.max_clue_lines,
        max_pretrain_hq_lines=args.max_pretrain_hq_lines,
        progress_every=args.progress_every,
    )
    write_summary(summary_path, summary)
    print(
        f"[stage] pretrain done count={summary['pretrain']} elapsed={time.time() - t0:.1f}s"
    )

    t0 = time.time()
    print("[stage] sft start")
    summary["sft"] = build_sft(
        max_belle_lines=args.max_belle_lines,
        progress_every=max(1, args.progress_every // 2),
    )
    write_summary(summary_path, summary)
    print(f"[stage] sft done count={summary['sft']} elapsed={time.time() - t0:.1f}s")

    t0 = time.time()
    print("[stage] dpo start")
    summary["dpo"] = build_dpo(progress_every=max(1, args.progress_every // 5))
    write_summary(summary_path, summary)
    print(f"[stage] dpo done count={summary['dpo']} elapsed={time.time() - t0:.1f}s")

    t0 = time.time()
    print("[stage] lora start")
    summary["lora"] = build_lora(
        max_lines=args.max_lora_lines,
        max_bootstrap_lines=args.max_lora_bootstrap_lines,
        progress_every=max(1, args.progress_every // 10),
    )
    write_summary(summary_path, summary)
    print(f"[stage] lora done count={summary['lora']} elapsed={time.time() - t0:.1f}s")

    t0 = time.time()
    print("[stage] intent start")
    summary["intent"] = build_intent(
        max_lines_per_label=args.max_intent_lines,
        progress_every=max(1, args.progress_every // 20),
    )
    write_summary(summary_path, summary)
    print(
        f"[stage] intent done count={summary['intent']} elapsed={time.time() - t0:.1f}s"
    )

    t0 = time.time()
    print("[stage] tts_structured start")
    summary["tts_structured"] = build_tts_structured(target_size=args.tts_target_size)
    write_summary(summary_path, summary)
    print(
        f"[stage] tts_structured done count={summary['tts_structured']} elapsed={time.time() - t0:.1f}s"
    )

    print("Dataset preparation finished:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
