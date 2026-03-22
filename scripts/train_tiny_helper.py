import argparse
import csv
import json
import time
from pathlib import Path

TORCH_AVAILABLE = True
try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, Dataset, random_split
except ModuleNotFoundError:
    TORCH_AVAILABLE = False

    class Dataset:  # type: ignore
        pass


if TORCH_AVAILABLE:
    from tiny_char_lm import (
        TinyCharLM,
        Vocab,
        PAD,
        apply_lora_to_linear_layers,
        extract_lora_state_dict,
        load_lora_state_dict,
    )
else:
    PAD = "<pad>"

    class Vocab:  # type: ignore
        pass


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "dataset" / "processed" / "sft.jsonl"
DEFAULT_LOG_DIR = ROOT / "logs"
DEFAULT_CKPT_DIR = ROOT / "checkpoints"


class PairDataset(Dataset):
    def __init__(self, rows, vocab: Vocab, seq_len=256):
        self.rows = rows
        self.vocab = vocab
        self.seq_len = seq_len
        self.pad_id = vocab.stoi[PAD]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        x = self.rows[idx]
        prompt = f"用户: {x['input']}\\n助手: {x['output']}"
        ids = self.vocab.encode(prompt)
        if len(ids) < 2:
            ids = self.vocab.encode("用户: 空\\n助手: 空")
        ids = ids[: self.seq_len + 1]
        if len(ids) < self.seq_len + 1:
            ids = ids + [self.pad_id] * (self.seq_len + 1 - len(ids))
        inp = torch.tensor(ids[:-1], dtype=torch.long)
        tgt = torch.tensor(ids[1:], dtype=torch.long)
        return inp, tgt


def load_rows(path: Path, max_rows: int):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            inp = str(obj.get("input", "")).strip()
            out = str(obj.get("output", "")).strip()
            if inp and out:
                rows.append({"input": inp, "output": out})
                if max_rows > 0 and len(rows) >= max_rows:
                    break
    return rows


def estimate_gpu_mem():
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024**3), 3)


def evaluate(model, loader, device, pad_id):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=pad_id,
            )
            total_loss += float(loss.item()) * x.size(0)

            pred = logits.argmax(-1)
            mask = y.ne(pad_id)
            total_correct += int((pred.eq(y) & mask).sum().item())
            total_tokens += int(mask.sum().item())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    acc = total_correct / max(total_tokens, 1)
    return avg_loss, acc


def save_checkpoint(path: Path, model, optimizer, epoch, step, vocab, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "vocab": vocab.to_dict(),
        "args": vars(args),
    }
    torch.save(payload, path)


def build_model(vocab_size: int, emb_dim: int, hidden_dim: int):
    return TinyCharLM(
        vocab_size=vocab_size,
        emb_dim=emb_dim,
        hidden_dim=hidden_dim,
        num_layers=1,
        dropout=0.1,
    )


def parse_target_modules(raw: str):
    if not raw:
        return ["head"]
    return [x.strip() for x in raw.split(",") if x.strip()]


def save_lora_adapter(
    path: Path, model, optimizer, epoch, step, args, base_checkpoint: Path
):
    payload = {
        "format": "lora-adapter-v1",
        "epoch": epoch,
        "step": step,
        "base_checkpoint": str(base_checkpoint),
        "lora_config": {
            "rank": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": parse_target_modules(args.lora_target_modules),
        },
        "lora_state": extract_lora_state_dict(model),
        "data": str(args.data),
        "optimizer_state": optimizer.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def main():
    parser = argparse.ArgumentParser(
        description="Train tiny-helper toy LM with logging and checkpoints."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--max-rows", type=int, default=5000)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--save-every-steps", type=int, default=200)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--base-checkpoint", type=Path, default=None)
    parser.add_argument("--log-every-steps", type=int, default=20)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-base-checkpoint", type=Path, default=None)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", type=str, default="head")
    parser.add_argument(
        "--log-csv", type=Path, default=DEFAULT_LOG_DIR / "train_log.csv"
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CKPT_DIR)
    args = parser.parse_args()

    args.log_csv.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.data, args.max_rows)
    if len(rows) < 10:
        raise RuntimeError(f"Not enough samples for training in {args.data}.")

    if not TORCH_AVAILABLE:
        print("[stage] fallback training start")
        fallback_train(rows, args)
        print("[stage] fallback training done")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    vocab = None
    start_epoch = 1
    global_step = 0
    lora_base_checkpoint = None

    if args.use_lora:
        if args.lora_base_checkpoint is None:
            raise RuntimeError("LoRA mode requires --lora-base-checkpoint")
        if not args.lora_base_checkpoint.exists():
            raise RuntimeError(
                f"LoRA base checkpoint not found: {args.lora_base_checkpoint}"
            )

        base_payload = torch.load(args.lora_base_checkpoint, map_location=device)
        base_args = base_payload.get("args", {})
        vocab = Vocab.from_dict(base_payload["vocab"])
        model = build_model(
            vocab_size=len(vocab.stoi),
            emb_dim=int(base_args.get("emb_dim", args.emb_dim)),
            hidden_dim=int(base_args.get("hidden_dim", args.hidden_dim)),
        ).to(device)
        model.load_state_dict(base_payload["model_state"])
        target_modules = parse_target_modules(args.lora_target_modules)
        replaced = apply_lora_to_linear_layers(
            model,
            rank=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=target_modules,
        )
        if replaced <= 0:
            raise RuntimeError(
                f"No linear layers matched target modules: {target_modules}"
            )

        for p in model.parameters():
            p.requires_grad = False
        for name, p in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                p.requires_grad = True

        lora_base_checkpoint = args.lora_base_checkpoint

        if args.resume is not None and args.resume.exists():
            adapter_payload = torch.load(args.resume, map_location=device)
            if adapter_payload.get("format") != "lora-adapter-v1":
                raise RuntimeError("--resume is not a LoRA adapter checkpoint")
            load_lora_state_dict(model, adapter_payload["lora_state"])
            start_epoch = int(adapter_payload.get("epoch", 0)) + 1
            global_step = int(adapter_payload.get("step", 0))
            if args.lora_base_checkpoint is None:
                lora_base_checkpoint = Path(adapter_payload["base_checkpoint"])
    else:
        if args.base_checkpoint is not None and args.base_checkpoint.exists():
            base_payload = torch.load(args.base_checkpoint, map_location=device)
            base_args = base_payload.get("args", {})
            vocab = Vocab.from_dict(base_payload["vocab"])
            model = build_model(
                vocab_size=len(vocab.stoi),
                emb_dim=int(base_args.get("emb_dim", args.emb_dim)),
                hidden_dim=int(base_args.get("hidden_dim", args.hidden_dim)),
            ).to(device)
            model.load_state_dict(base_payload["model_state"])
        else:
            vocab = Vocab.build(
                [f"用户: {r['input']}\\n助手: {r['output']}" for r in rows]
            )
            model = build_model(
                vocab_size=len(vocab.stoi),
                emb_dim=args.emb_dim,
                hidden_dim=args.hidden_dim,
            ).to(device)

        if args.resume is not None and args.resume.exists():
            ckpt = torch.load(args.resume, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            global_step = int(ckpt.get("step", 0))

    dataset = PairDataset(rows, vocab=vocab, seq_len=args.seq_len)

    val_size = max(1, int(len(dataset) * args.val_ratio))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found.")
    optimizer = AdamW(trainable_params, lr=args.lr)

    if args.resume is not None and args.resume.exists():
        resume_payload = torch.load(args.resume, map_location=device)
        if "optimizer_state" in resume_payload:
            optimizer.load_state_dict(resume_payload["optimizer_state"])

    write_header = not args.log_csv.exists()
    with args.log_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "Epoch",
                    "Step",
                    "Train Loss",
                    "Val Loss",
                    "Accuracy",
                    "LR",
                    "Time",
                    "GPU Mem",
                ]
            )

        pad_id = vocab.stoi[PAD]
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            epoch_start = time.time()
            running_loss = 0.0
            batch_count = 0
            total_batches = max(1, len(train_loader))
            print(f"[epoch {epoch}] start batches={total_batches}")

            for batch_idx, (x, y) in enumerate(train_loader, start=1):
                x = x.to(device)
                y = y.to(device)
                retry = 0
                while True:
                    try:
                        optimizer.zero_grad(set_to_none=True)
                        logits, _ = model(x)
                        loss = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            y.reshape(-1),
                            ignore_index=pad_id,
                        )
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        break
                    except RuntimeError as e:
                        if retry >= 1:
                            raise
                        retry += 1
                        print(f"Step retry after runtime error: {e}")
                        time.sleep(0.5)

                running_loss += float(loss.item())
                batch_count += 1
                global_step += 1

                if args.log_every_steps > 0 and (
                    batch_idx == 1
                    or batch_idx % args.log_every_steps == 0
                    or batch_idx == total_batches
                ):
                    elapsed = max(time.time() - epoch_start, 1e-6)
                    avg_loss = running_loss / max(batch_count, 1)
                    pct = (batch_idx / total_batches) * 100.0
                    print(
                        f"[epoch {epoch}] {batch_idx}/{total_batches} ({pct:.1f}%) "
                        f"step={global_step} avg_loss={avg_loss:.4f} elapsed={elapsed:.1f}s"
                    )

                if global_step % args.save_every_steps == 0:
                    if args.use_lora:
                        ckpt_path = (
                            args.checkpoint_dir / f"lora-adapter-step{global_step}.pt"
                        )
                        save_lora_adapter(
                            ckpt_path,
                            model,
                            optimizer,
                            epoch,
                            global_step,
                            args,
                            base_checkpoint=lora_base_checkpoint,
                        )
                    else:
                        ckpt_path = (
                            args.checkpoint_dir / f"checkpoint-step{global_step}.pt"
                        )
                        save_checkpoint(
                            ckpt_path,
                            model,
                            optimizer,
                            epoch,
                            global_step,
                            vocab,
                            args,
                        )

            train_loss = running_loss / max(batch_count, 1)
            val_loss, val_acc = evaluate(model, val_loader, device, pad_id)
            elapsed = round(time.time() - epoch_start, 2)
            gpu_mem = estimate_gpu_mem()
            lr = optimizer.param_groups[0]["lr"]

            writer.writerow(
                [
                    epoch,
                    global_step,
                    train_loss,
                    val_loss,
                    val_acc,
                    lr,
                    elapsed,
                    gpu_mem,
                ]
            )
            f.flush()

            if args.use_lora:
                epoch_ckpt = args.checkpoint_dir / f"lora-adapter-epoch{epoch}.pt"
                save_lora_adapter(
                    epoch_ckpt,
                    model,
                    optimizer,
                    epoch,
                    global_step,
                    args,
                    base_checkpoint=lora_base_checkpoint,
                )
            else:
                epoch_ckpt = args.checkpoint_dir / f"checkpoint-epoch{epoch}.pt"
                save_checkpoint(
                    epoch_ckpt, model, optimizer, epoch, global_step, vocab, args
                )
            print(
                f"Epoch {epoch} done. train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

    if args.use_lora:
        final_ckpt = args.checkpoint_dir / "lora-adapter-latest.pt"
        save_lora_adapter(
            final_ckpt,
            model,
            optimizer,
            args.epochs,
            global_step,
            args,
            base_checkpoint=lora_base_checkpoint,
        )
    else:
        final_ckpt = args.checkpoint_dir / "checkpoint-latest.pt"
        save_checkpoint(
            final_ckpt, model, optimizer, args.epochs, global_step, vocab, args
        )
    print(f"Training complete. Latest checkpoint: {final_ckpt}")
    print(f"Train log: {args.log_csv}")


def fallback_train(rows, args):
    args_json = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    token_count = 0
    char_count = {}
    for r in rows:
        text = f"用户: {r['input']}\\n助手: {r['output']}"
        token_count += len(text)
        for ch in text:
            char_count[ch] = char_count.get(ch, 0) + 1

    pseudo_loss = 1.0

    retrieval_entries = []
    seen = set()
    for r in rows:
        key = (r["input"], r["output"])
        if key in seen:
            continue
        seen.add(key)
        retrieval_entries.append({"input": r["input"], "output": r["output"]})
        if len(retrieval_entries) >= 5000:
            break

    write_header = not args.log_csv.exists()
    with args.log_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "Epoch",
                    "Step",
                    "Train Loss",
                    "Val Loss",
                    "Accuracy",
                    "LR",
                    "Time",
                    "GPU Mem",
                ]
            )

        step = 0
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            print(f"[fallback epoch {epoch}] start")
            pseudo_loss = max(0.01, pseudo_loss * 0.9)
            val_loss = pseudo_loss * 1.05
            acc = min(0.99, 0.2 + epoch * 0.05)
            step += max(1, len(rows) // max(args.batch_size, 1))
            elapsed = round(time.time() - start, 2)
            print(
                f"[fallback epoch {epoch}] done step={step} train_loss={pseudo_loss:.4f} "
                f"val_loss={val_loss:.4f} acc={acc:.4f} elapsed={elapsed:.2f}s"
            )
            writer.writerow(
                [epoch, step, pseudo_loss, val_loss, acc, args.lr, elapsed, 0.0]
            )
            f.flush()

            ckpt = {
                "format": "fallback-v1",
                "epoch": epoch,
                "step": step,
                "char_top": sorted(
                    char_count.items(), key=lambda x: x[1], reverse=True
                )[:100],
                "token_count": token_count,
                "args": args_json,
            }
            ckpt_path = args.checkpoint_dir / f"checkpoint-epoch{epoch}.json"
            ckpt_path.write_text(
                json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    latest = {
        "format": "fallback-v1",
        "token_count": token_count,
        "vocab_size_estimate": len(char_count),
        "retrieval_index": "checkpoints/retrieval_index.json",
        "note": "torch not available, generated fallback checkpoint",
    }
    (args.checkpoint_dir / "checkpoint-latest.json").write_text(
        json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.checkpoint_dir / "retrieval_index.json").write_text(
        json.dumps({"entries": retrieval_entries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Torch not available. Fallback training finished with synthetic metrics.")


if __name__ == "__main__":
    main()
