import argparse
import json
import re
from pathlib import Path

TORCH_AVAILABLE = True
try:
    import torch
except ModuleNotFoundError:
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    from tiny_char_lm import (
        TinyCharLM,
        Vocab,
        generate_text,
        apply_lora_to_linear_layers,
        load_lora_state_dict,
    )


def char_overlap_score(a: str, b: str) -> float:
    sa = set(a)
    sb = set(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / max(union, 1)


def retrieve_answer(index_path: Path, user_text: str):
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    entries = payload.get("entries", [])
    best = None
    best_score = 0.0
    for item in entries:
        inp = str(item.get("input", ""))
        out = str(item.get("output", ""))
        if not inp or not out:
            continue
        score = char_overlap_score(user_text, inp)
        if score > best_score:
            best_score = score
            best = out
    if best is None:
        return None
    return {"action": "text", "text": best, "score": round(best_score, 4)}


def rule_based_tts(user_text: str):
    text = user_text.strip()
    if not text:
        return {"action": "none"}

    tts_keywords = ["朗读", "播报", "读一下", "语音", "念一下"]
    if not any(k in text for k in tts_keywords):
        return {"action": "none"}

    voice = "female"
    if any(k in text for k in ["男声", "男性"]):
        voice = "male"
    elif any(k in text for k in ["童声", "小孩"]):
        voice = "child"

    rate = "normal"
    if any(k in text for k in ["快速", "快一点"]):
        rate = "fast"
    elif any(k in text for k in ["慢速", "慢一点"]):
        rate = "slow"

    volume = "normal"
    if any(k in text for k in ["大声", "响一点"]):
        volume = "loud"
    elif any(k in text for k in ["小声", "轻一点"]):
        volume = "soft"

    extract = re.sub(r"^(请|帮我|麻烦你)", "", text)
    extract = extract.replace("请", "").replace("帮我", "")
    extract = extract.replace("朗读", "").replace("播报", "")
    extract = extract.replace("一下", "").strip(" ：:，,")
    if not extract:
        extract = text

    return {
        "action": "tts",
        "text": extract,
        "voice": voice,
        "rate": rate,
        "volume": volume,
        "language": "zh-CN",
    }


def maybe_speak(result):
    if result.get("action") != "tts":
        return
    try:
        import pyttsx3

        engine = pyttsx3.init()
        rate = result.get("rate", "normal")
        if rate == "fast":
            engine.setProperty("rate", 220)
        elif rate == "slow":
            engine.setProperty("rate", 140)
        else:
            engine.setProperty("rate", 180)

        volume = result.get("volume", "normal")
        if volume == "loud":
            engine.setProperty("volume", 1.0)
        elif volume == "soft":
            engine.setProperty("volume", 0.4)
        else:
            engine.setProperty("volume", 0.7)

        engine.say(result.get("text", ""))
        engine.runAndWait()
    except Exception as e:
        print(f"TTS skipped: {e}")


def infer_with_checkpoint(
    checkpoint: Path,
    user_text: str,
    verbose: bool = False,
    lora_adapter: Path = None,
):
    if not TORCH_AVAILABLE:
        return rule_based_tts(user_text)
    if verbose:
        print(f"[infer] load checkpoint from {checkpoint}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint, map_location=device)
    vocab = Vocab.from_dict(payload["vocab"])
    args = payload.get("args", {})

    model = TinyCharLM(
        vocab_size=len(vocab.stoi),
        emb_dim=int(args.get("emb_dim", 128)),
        hidden_dim=int(args.get("hidden_dim", 256)),
        num_layers=1,
        dropout=0.1,
    ).to(device)
    model.load_state_dict(payload["model_state"])

    if lora_adapter is not None and lora_adapter.exists():
        if verbose:
            print(f"[infer] load lora adapter from {lora_adapter}")
        adapter = torch.load(lora_adapter, map_location=device)
        if adapter.get("format") != "lora-adapter-v1":
            raise RuntimeError("invalid LoRA adapter format")
        cfg = adapter.get("lora_config", {})
        apply_lora_to_linear_layers(
            model,
            rank=int(cfg.get("rank", 8)),
            alpha=float(cfg.get("alpha", 16.0)),
            dropout=float(cfg.get("dropout", 0.0)),
            target_modules=cfg.get("target_modules", ["head"]),
        )
        load_lora_state_dict(model, adapter["lora_state"])

    if verbose:
        print("[infer] model loaded, start generation")

    prompt = f"用户: {user_text}\\n助手:"
    generated = generate_text(
        model, vocab, prompt, device, max_new_tokens=200, temperature=0.8
    )
    if verbose:
        print("[infer] generation finished")

    if "{" in generated and "}" in generated:
        start = generated.find("{")
        end = generated.rfind("}")
        candidate = generated[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return rule_based_tts(user_text)


def main():
    parser = argparse.ArgumentParser(
        description="Infer TTS structured JSON and optionally speak it."
    )
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/checkpoint-latest.pt")
    )
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if TORCH_AVAILABLE and (args.checkpoint.exists() or args.lora_adapter is not None):
        checkpoint = args.checkpoint
        if (not checkpoint.exists()) and args.lora_adapter is not None:
            adapter_payload = torch.load(args.lora_adapter, map_location="cpu")
            base_checkpoint = adapter_payload.get("base_checkpoint")
            if base_checkpoint is None:
                raise RuntimeError("LoRA adapter does not include base checkpoint")
            checkpoint = Path(base_checkpoint)
            if args.verbose:
                print(f"[infer] use base checkpoint from adapter: {checkpoint}")

        if not checkpoint.exists():
            raise RuntimeError(f"Checkpoint not found: {checkpoint}")

        if args.verbose:
            print("[stage] torch checkpoint infer")
        result = infer_with_checkpoint(
            checkpoint,
            args.text,
            verbose=args.verbose,
            lora_adapter=args.lora_adapter,
        )
    else:
        fallback_ckpt = Path("checkpoints/checkpoint-latest.json")
        fallback_index = Path("checkpoints/retrieval_index.json")
        if fallback_ckpt.exists() and fallback_index.exists():
            if args.verbose:
                print("[stage] fallback retrieval infer")
            candidate = retrieve_answer(fallback_index, args.text)
            if candidate is not None:
                result = candidate
            else:
                if args.verbose:
                    print("[infer] retrieval miss, switch to rule-based tts parser")
                result = rule_based_tts(args.text)
        else:
            if args.verbose:
                print("[stage] pure rule-based tts parser")
            result = rule_based_tts(args.text)

    print(json.dumps(result, ensure_ascii=False))

    if args.speak:
        if args.verbose:
            print("[stage] local tts speak")
        maybe_speak(result)


if __name__ == "__main__":
    main()
