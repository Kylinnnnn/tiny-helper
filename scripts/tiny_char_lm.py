import torch
import torch.nn as nn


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
