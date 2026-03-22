import json
import subprocess
import sys
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SMOKE_PROCESSED_DIR = "dataset/processed_smoke"


def run(cmd):
    print("[RUN]", " ".join(str(x) for x in cmd))
    completed = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    print(completed.stdout)
    if completed.returncode != 0:
        print(completed.stderr)
        raise RuntimeError(f"Command failed: {' '.join(str(x) for x in cmd)}")


def main():
    run(
        [
            PY,
            "scripts/prepare_datasets.py",
            "--processed-dir",
            SMOKE_PROCESSED_DIR,
            "--max-clue-lines",
            "50",
            "--max-pretrain-hq-lines",
            "200",
            "--max-belle-lines",
            "100",
            "--max-intent-lines",
            "10",
            "--tts-target-size",
            "60",
        ]
    )

    run(
        [
            PY,
            "scripts/train_tiny_helper.py",
            "--data",
            f"{SMOKE_PROCESSED_DIR}/sft.jsonl",
            "--max-rows",
            "200",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--save-every-steps",
            "20",
            "--seq-len",
            "128",
        ]
    )

    lora_status = "skipped"
    if importlib.util.find_spec("torch") is not None:
        run(
            [
                PY,
                "scripts/train_tiny_helper.py",
                "--use-lora",
                "--lora-base-checkpoint",
                "checkpoints/checkpoint-latest.pt",
                "--data",
                f"{SMOKE_PROCESSED_DIR}/lora.jsonl",
                "--max-rows",
                "200",
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--seq-len",
                "128",
                "--log-every-steps",
                "10",
            ]
        )
        lora_status = "ok"

    infer_cmd = [
        PY,
        "scripts/infer_and_tts.py",
        "--text",
        "请用女声朗读 今天训练完成",
    ]
    if lora_status == "ok":
        infer_cmd.extend(["--lora-adapter", "checkpoints/lora-adapter-latest.pt"])
    completed = subprocess.run(infer_cmd, cwd=ROOT, text=True, capture_output=True)
    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr)
        raise RuntimeError("Inference test failed")

    print(completed.stdout)
    report = {
        "prepare": "ok",
        "train": "ok",
        "lora": lora_status,
        "infer": completed.stdout.strip(),
        "processed_dir": SMOKE_PROCESSED_DIR,
    }

    report_path = ROOT / "logs" / "smoke_test_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Smoke test report: {report_path}")


if __name__ == "__main__":
    main()
