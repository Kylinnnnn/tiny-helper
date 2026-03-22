import torch
import torch.nn as nn
import torch.nn.functional as F


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"


class Vocab:
    def __init__(self, stoi):
        self.stoi = stoi
        self.itos = {v: k for k, v in stoi.items()}

    @classmethod
    def build(cls, texts, min_freq=1):
        freq = {}
        for text in texts:
            for ch in text:
                freq[ch] = freq.get(ch, 0) + 1
        chars = [ch for ch, c in freq.items() if c >= min_freq]
        chars.sort()
        tokens = [PAD, BOS, EOS] + chars
        stoi = {t: i for i, t in enumerate(tokens)}
        return cls(stoi)

    def encode(self, text):
        bos_id = self.stoi[BOS]
        eos_id = self.stoi[EOS]
        ids = [bos_id]
        for ch in text:
            if ch in self.stoi:
                ids.append(self.stoi[ch])
        ids.append(eos_id)
        return ids

    def decode(self, ids, stop_at_eos=True):
        out = []
        eos_id = self.stoi[EOS]
        bos_id = self.stoi[BOS]
        pad_id = self.stoi[PAD]
        for idx in ids:
            if idx in (bos_id, pad_id):
                continue
            if stop_at_eos and idx == eos_id:
                break
            out.append(self.itos.get(int(idx), ""))
        return "".join(out)

    def to_dict(self):
        return {"stoi": self.stoi}

    @classmethod
    def from_dict(cls, d):
        return cls(d["stoi"])


class TinyCharLM(nn.Module):
    def __init__(
        self, vocab_size, emb_dim=128, hidden_dim=256, num_layers=1, dropout=0.1
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim)
        self.rnn = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, h0=None):
        x = self.embed(x)
        y, hn = self.rnn(x, h0)
        y = self.dropout(y)
        logits = self.head(y)
        return logits, hn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be > 0 for LoRA")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()

        # A/B are the trainable low-rank adapters; base weights stay frozen.
        self.lora_A = nn.Parameter(torch.zeros(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_B)

        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

    def forward(self, x):
        base_out = self.base(x)
        lora_x = self.dropout(x)
        lora_update = (lora_x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + lora_update


def _module_matches(name: str, target_modules):
    if target_modules is None:
        return True
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    for token in target_modules:
        if token and token in name:
            return True
    return False


def apply_lora_to_linear_layers(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_modules=None,
):
    replaced = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not _module_matches(name, target_modules):
            continue
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent = model
            child_name = name
        setattr(
            parent,
            child_name,
            LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout),
        )
        replaced += 1
    return replaced


def extract_lora_state_dict(model: nn.Module):
    state = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            state[name] = {
                "lora_A": module.lora_A.detach().cpu(),
                "lora_B": module.lora_B.detach().cpu(),
                "rank": module.rank,
                "alpha": module.alpha,
            }
    return state


def load_lora_state_dict(model: nn.Module, lora_state: dict):
    for name, payload in lora_state.items():
        module = model.get_submodule(name)
        if not isinstance(module, LoRALinear):
            raise ValueError(f"Target module {name} is not LoRALinear")
        module.lora_A.data.copy_(payload["lora_A"].to(module.lora_A.device))
        module.lora_B.data.copy_(payload["lora_B"].to(module.lora_B.device))


def generate_text(model, vocab, prompt, device, max_new_tokens=128, temperature=0.8):
    model.eval()
    ids = vocab.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    h = None
    eos_id = vocab.stoi[EOS]
    for _ in range(max_new_tokens):
        logits, h = model(x, h)
        next_logits = logits[:, -1, :] / max(temperature, 1e-6)
        probs = torch.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        x = next_id
        ids.append(int(next_id.item()))
        if int(next_id.item()) == eos_id:
            break
    return vocab.decode(ids)
