import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd, dry_run: bool):
    print("[RUN]", " ".join(str(x) for x in cmd))
    if dry_run:
        return
    done = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    print(done.stdout)
    if done.returncode != 0:
        print(done.stderr)
        raise RuntimeError(f"Command failed: {' '.join(str(x) for x in cmd)}")


def iter_rows(path: Path, max_rows: int):
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield line
            n += 1
            if max_rows > 0 and n >= max_rows:
                break


def build_sft_intent_mix(
    sft_path: Path,
    intent_path: Path,
    out_path: Path,
    max_sft_rows: int,
    max_intent_rows: int,
    intent_upsample: int,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sft_rows = list(iter_rows(sft_path, max_sft_rows))
    intent_rows = list(iter_rows(intent_path, max_intent_rows))
    if not sft_rows:
        raise RuntimeError(f"No rows found in {sft_path}")
    if not intent_rows:
        raise RuntimeError(f"No rows found in {intent_path}")

    mixed = []
    mixed.extend(sft_rows)
    for _ in range(max(1, intent_upsample)):
        mixed.extend(intent_rows)

    with out_path.open("w", encoding="utf-8") as f:
        for line in mixed:
            f.write(line + "\n")

    return {
        "sft_rows": len(sft_rows),
        "intent_rows": len(intent_rows),
        "intent_upsample": max(1, intent_upsample),
        "mixed_rows": len(mixed),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Three-stage pipeline: pretrain -> sft+intent -> LoRA(tts_structured)."
    )
    parser.add_argument(
        "--processed-dir", type=Path, default=ROOT / "dataset" / "processed"
    )
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--log-root", type=Path, default=ROOT / "logs")

    parser.add_argument("--max-pretrain-rows", type=int, default=200000)
    parser.add_argument("--max-sft-rows", type=int, default=100000)
    parser.add_argument("--max-intent-rows", type=int, default=3000)
    parser.add_argument("--intent-upsample", type=int, default=3)
    parser.add_argument("--max-tts-rows", type=int, default=500)

    parser.add_argument("--epochs-pretrain", type=int, default=1)
    parser.add_argument("--epochs-sft-intent", type=int, default=1)
    parser.add_argument("--epochs-lora", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--log-every-steps", type=int, default=20)
    parser.add_argument("--save-every-steps", type=int, default=200)

    parser.add_argument("--skip-lora", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    processed_dir = args.processed_dir
    pretrain = processed_dir / "pretrain.jsonl"
    sft = processed_dir / "sft.jsonl"
    intent = processed_dir / "intent.jsonl"
    tts = processed_dir / "tts_structured.jsonl"

    for p in [pretrain, sft, intent, tts]:
        if not p.exists():
            raise RuntimeError(f"Missing dataset file: {p}")

    stage2_mix = processed_dir / "sft_intent_mix.jsonl"
    mix_meta = build_sft_intent_mix(
        sft_path=sft,
        intent_path=intent,
        out_path=stage2_mix,
        max_sft_rows=args.max_sft_rows,
        max_intent_rows=args.max_intent_rows,
        intent_upsample=args.intent_upsample,
    )
    print("[MIX]", json.dumps(mix_meta, ensure_ascii=False))

    stage1_ckpt_dir = args.checkpoint_root / "stage1_pretrain"
    stage2_ckpt_dir = args.checkpoint_root / "stage2_sft_intent"
    stage3_ckpt_dir = args.checkpoint_root / "stage3_tts_lora"

    stage1_log = args.log_root / "train_stage1_pretrain.csv"
    stage2_log = args.log_root / "train_stage2_sft_intent.csv"
    stage3_log = args.log_root / "train_stage3_tts_lora.csv"

    run(
        [
            PY,
            "scripts/train_tiny_helper.py",
            "--data",
            str(pretrain),
            "--max-rows",
            str(args.max_pretrain_rows),
            "--epochs",
            str(args.epochs_pretrain),
            "--batch-size",
            str(args.batch_size),
            "--seq-len",
            str(args.seq_len),
            "--save-every-steps",
            str(args.save_every_steps),
            "--log-every-steps",
            str(args.log_every_steps),
            "--checkpoint-dir",
            str(stage1_ckpt_dir),
            "--log-csv",
            str(stage1_log),
        ],
        dry_run=args.dry_run,
    )

    stage1_latest = stage1_ckpt_dir / "checkpoint-latest.pt"

    run(
        [
            PY,
            "scripts/train_tiny_helper.py",
            "--data",
            str(stage2_mix),
            "--max-rows",
            "-1",
            "--epochs",
            str(args.epochs_sft_intent),
            "--batch-size",
            str(args.batch_size),
            "--seq-len",
            str(args.seq_len),
            "--save-every-steps",
            str(args.save_every_steps),
            "--log-every-steps",
            str(args.log_every_steps),
            "--base-checkpoint",
            str(stage1_latest),
            "--checkpoint-dir",
            str(stage2_ckpt_dir),
            "--log-csv",
            str(stage2_log),
        ],
        dry_run=args.dry_run,
    )

    if not args.skip_lora:
        stage2_latest = stage2_ckpt_dir / "checkpoint-latest.pt"
        run(
            [
                PY,
                "scripts/train_tiny_helper.py",
                "--use-lora",
                "--lora-base-checkpoint",
                str(stage2_latest),
                "--data",
                str(tts),
                "--max-rows",
                str(args.max_tts_rows),
                "--epochs",
                str(args.epochs_lora),
                "--batch-size",
                str(args.batch_size),
                "--seq-len",
                str(args.seq_len),
                "--save-every-steps",
                str(args.save_every_steps),
                "--log-every-steps",
                str(args.log_every_steps),
                "--checkpoint-dir",
                str(stage3_ckpt_dir),
                "--log-csv",
                str(stage3_log),
            ],
            dry_run=args.dry_run,
        )

    if not args.skip_report:
        run(
            [
                PY,
                "scripts/generate_report_artifacts.py",
                "--processed-dir",
                str(processed_dir),
                "--checkpoint-root",
                str(args.checkpoint_root),
                "--log-root",
                str(args.log_root),
                "--output-dir",
                str(args.log_root / "report"),
            ],
            dry_run=args.dry_run,
        )

    print("Pipeline done.")
    print("- Stage1 checkpoint:", stage1_ckpt_dir / "checkpoint-latest.pt")
    print("- Stage2 checkpoint:", stage2_ckpt_dir / "checkpoint-latest.pt")
    if not args.skip_lora:
        print("- Stage3 LoRA adapter:", stage3_ckpt_dir / "lora-adapter-latest.pt")
    if not args.skip_report:
        print("- Report artifacts:", args.log_root / "report")


if __name__ == "__main__":
    main()
