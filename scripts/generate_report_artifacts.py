import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def _safe_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def load_train_log(path: Path):
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "epoch": int(_safe_float(r.get("Epoch", 0), 0)),
                    "step": int(_safe_float(r.get("Step", 0), 0)),
                    "train_loss": _safe_float(r.get("Train Loss", 0.0), 0.0),
                    "val_loss": _safe_float(r.get("Val Loss", 0.0), 0.0),
                    "acc": _safe_float(r.get("Accuracy", 0.0), 0.0),
                    "lr": _safe_float(r.get("LR", 0.0), 0.0),
                    "time": _safe_float(r.get("Time", 0.0), 0.0),
                    "gpu_mem": _safe_float(r.get("GPU Mem", 0.0), 0.0),
                }
            )
    return rows


def last_metrics(rows):
    if not rows:
        return None
    x = rows[-1]
    return {
        "epoch": x["epoch"],
        "step": x["step"],
        "train_loss": x["train_loss"],
        "val_loss": x["val_loss"],
        "accuracy": x["acc"],
        "lr": x["lr"],
        "time": x["time"],
        "gpu_mem": x["gpu_mem"],
    }


def line_count(path: Path):
    if not path.exists():
        return 0
    n = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def read_json_if_exists(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def count_base_params(checkpoint_path: Path):
    payload = read_json_if_exists(checkpoint_path)
    if payload is not None:
        return None

    try:
        import torch

        ckpt = torch.load(checkpoint_path, map_location="cpu")
        model_state = ckpt.get("model_state", {})
        total = 0
        for _, tensor in model_state.items():
            if hasattr(tensor, "numel"):
                total += int(tensor.numel())
        return total
    except Exception:
        return None


def count_lora_params(adapter_path: Path):
    if not adapter_path.exists():
        return None
    try:
        import torch

        ad = torch.load(adapter_path, map_location="cpu")
        if ad.get("format") != "lora-adapter-v1":
            return None
        lora_state = ad.get("lora_state", {})
        total = 0
        for _, item in lora_state.items():
            a = item.get("lora_A")
            b = item.get("lora_B")
            if hasattr(a, "numel"):
                total += int(a.numel())
            if hasattr(b, "numel"):
                total += int(b.numel())
        return total
    except Exception:
        return None


def plot_training_curves(log_map, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    has_any = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    names = ["stage1_pretrain", "stage2_sft_intent", "stage3_tts_lora"]
    colors = {
        "stage1_pretrain": "tab:blue",
        "stage2_sft_intent": "tab:orange",
        "stage3_tts_lora": "tab:green",
    }

    for name in names:
        rows = log_map.get(name, [])
        if not rows:
            continue
        has_any = True
        steps = [x["step"] for x in rows]
        axes[0].plot(
            steps, [x["train_loss"] for x in rows], label=name, color=colors[name]
        )
        axes[1].plot(
            steps, [x["val_loss"] for x in rows], label=name, color=colors[name]
        )
        axes[2].plot(steps, [x["acc"] for x in rows], label=name, color=colors[name])

    axes[0].set_title("Train Loss vs Step")
    axes[1].set_title("Val Loss vs Step")
    axes[2].set_title("Accuracy vs Step")
    for ax in axes:
        ax.set_xlabel("Step")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Loss")
    axes[2].set_ylabel("Accuracy")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = out_dir / "training_curves.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return out_path if has_any else None


def evaluate_tts_samples(processed_dir: Path, n: int):
    tts_path = processed_dir / "tts_structured.jsonl"
    if not tts_path.exists():
        return None

    total = 0
    valid = 0
    tts_action = 0
    none_action = 0
    required_ok = 0

    with tts_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if n > 0 and total >= n:
                break
            total += 1
            try:
                obj = json.loads(line)
                out = json.loads(obj.get("output", "{}"))
                valid += 1
            except Exception:
                continue

            action = out.get("action")
            if action == "tts":
                tts_action += 1
                fields = ["text", "voice", "rate", "volume", "language"]
                if all(k in out and str(out.get(k, "")).strip() for k in fields):
                    required_ok += 1
            elif action == "none":
                none_action += 1

    if total == 0:
        return None

    return {
        "sampled": total,
        "json_valid_rate": round(valid / max(total, 1), 4),
        "tts_action": tts_action,
        "none_action": none_action,
        "tts_required_fields_ok": required_ok,
        "tts_required_fields_ok_rate": round(required_ok / max(tts_action, 1), 4)
        if tts_action > 0
        else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate report artifacts: metrics summary + plots + parameter quantization."
    )
    parser.add_argument(
        "--processed-dir", type=Path, default=ROOT / "dataset" / "processed"
    )
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--log-root", type=Path, default=ROOT / "logs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs" / "report")
    parser.add_argument("--tts-eval-samples", type=int, default=100)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    logs = {
        "stage1_pretrain": load_train_log(args.log_root / "train_stage1_pretrain.csv"),
        "stage2_sft_intent": load_train_log(
            args.log_root / "train_stage2_sft_intent.csv"
        ),
        "stage3_tts_lora": load_train_log(args.log_root / "train_stage3_tts_lora.csv"),
    }

    if (not logs["stage1_pretrain"]) and (args.log_root / "train_log.csv").exists():
        logs["stage1_pretrain"] = load_train_log(args.log_root / "train_log.csv")

    log_summary = {k: last_metrics(v) for k, v in logs.items()}

    stage1_ckpt = args.checkpoint_root / "stage1_pretrain" / "checkpoint-latest.pt"
    stage2_ckpt = args.checkpoint_root / "stage2_sft_intent" / "checkpoint-latest.pt"
    stage3_adapter = args.checkpoint_root / "stage3_tts_lora" / "lora-adapter-latest.pt"

    base_params_stage2 = (
        count_base_params(stage2_ckpt) if stage2_ckpt.exists() else None
    )
    lora_params = count_lora_params(stage3_adapter)

    param_summary = {
        "stage1_base_params": count_base_params(stage1_ckpt)
        if stage1_ckpt.exists()
        else None,
        "stage2_base_params": base_params_stage2,
        "stage3_lora_params": lora_params,
        "lora_to_stage2_ratio": round(lora_params / base_params_stage2, 6)
        if (lora_params is not None and base_params_stage2 not in (None, 0))
        else None,
    }

    data_summary = {
        "pretrain_rows": line_count(args.processed_dir / "pretrain.jsonl"),
        "sft_rows": line_count(args.processed_dir / "sft.jsonl"),
        "intent_rows": line_count(args.processed_dir / "intent.jsonl"),
        "sft_intent_mix_rows": line_count(args.processed_dir / "sft_intent_mix.jsonl"),
        "tts_structured_rows": line_count(args.processed_dir / "tts_structured.jsonl"),
        "summary_json": read_json_if_exists(args.processed_dir / "summary.json"),
    }

    tts_eval = evaluate_tts_samples(args.processed_dir, args.tts_eval_samples)

    plot_path = plot_training_curves(logs, args.output_dir)

    final_report = {
        "generated_at": __import__("datetime").datetime.now().isoformat(),
        "paths": {
            "processed_dir": str(args.processed_dir),
            "checkpoint_root": str(args.checkpoint_root),
            "log_root": str(args.log_root),
            "output_dir": str(args.output_dir),
            "training_plot": str(plot_path) if plot_path is not None else None,
        },
        "data_summary": data_summary,
        "train_log_summary": log_summary,
        "parameter_quantization": param_summary,
        "tts_json_quality": tts_eval,
    }

    out_json = args.output_dir / "metrics_summary.json"
    out_json.write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Tiny-Helper Report Metrics",
        "",
        "## Data Summary",
        f"- pretrain_rows: {data_summary['pretrain_rows']}",
        f"- sft_rows: {data_summary['sft_rows']}",
        f"- intent_rows: {data_summary['intent_rows']}",
        f"- sft_intent_mix_rows: {data_summary['sft_intent_mix_rows']}",
        f"- tts_structured_rows: {data_summary['tts_structured_rows']}",
        "",
        "## Parameter Quantization",
        f"- stage2_base_params: {param_summary['stage2_base_params']}",
        f"- stage3_lora_params: {param_summary['stage3_lora_params']}",
        f"- lora_to_stage2_ratio: {param_summary['lora_to_stage2_ratio']}",
        "",
        "## Stage Final Metrics",
    ]

    for k in ["stage1_pretrain", "stage2_sft_intent", "stage3_tts_lora"]:
        md_lines.append(f"- {k}: {log_summary.get(k)}")

    md_lines.append("")
    md_lines.append("## TTS JSON Quality")
    md_lines.append(f"- {tts_eval}")

    if plot_path is not None:
        md_lines.append("")
        md_lines.append("## Training Curves")
        md_lines.append(f"- Figure: {plot_path}")

    out_md = args.output_dir / "metrics_summary.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Metrics JSON: {out_json}")
    print(f"Metrics Markdown: {out_md}")
    if plot_path is not None:
        print(f"Training Plot: {plot_path}")


if __name__ == "__main__":
    main()
