"""Small independent autoregressive draft over frequent development tokens."""
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F


class TinyDraft(nn.Module):
    def __init__(self, vocabulary, width=64, context=32, device="cpu"):
        super().__init__()
        if len(set(vocabulary)) < 2:
            raise ValueError("Need at least two mapped draft tokens")
        self.vocab = tuple(vocabulary)
        self.index = {token: i for i, token in enumerate(self.vocab)}
        if len(self.index) != len(self.vocab):
            raise ValueError("Duplicate draft token")
        self.context = context
        self.embedding = nn.Embedding(len(self.vocab) + 1, width, device=device)
        self.recurrent = nn.GRU(width, width, batch_first=True, device=device)
        self.output = nn.Linear(width, len(self.vocab), device=device)

    @property
    def device(self):
        return self.embedding.weight.device

    def ids(self, values):
        unknown = len(self.vocab)
        return torch.tensor([self.index.get(token, unknown) for token in values],
                            dtype=torch.long, device=self.device)

    def forward(self, ids):
        hidden, _ = self.recurrent(self.embedding(ids))
        return self.output(hidden)

    @torch.no_grad()
    def propose(self, frame, history, count, eos):
        result = []
        context = history[-self.context:]
        for _ in range(count):
            predicted = int(self(self.ids(context)[None])[0, -1].argmax().item())
            token = self.vocab[predicted]
            result.append(token)
            if token in eos:
                break
            context = [*context, token][-self.context:]
        return result

    def inventory(self):
        extra_map_bytes = 4 * len(self.vocab)
        return {"draft_parameters": sum(x.numel() for x in self.parameters()),
                "draft_parameter_bytes": sum(x.nbytes for x in self.parameters()),
                "draft_vocabulary_size": len(self.vocab),
                "serialized_token_map_bytes": extra_map_bytes,
                "context_tokens": self.context, "placement": str(self.device)}


def train_tiny(train, validation, *, seed=2202, updates=32, device="cpu"):
    if not train or not validation or min(map(len, [*train, *validation])) < 2:
        raise ValueError("Draft training requires nonempty sources with at least two tokens")
    counts = Counter(token for seq in train for token in seq)
    vocab = sorted(token for token, _ in counts.most_common(1024))
    torch.manual_seed(seed)
    draft = TinyDraft(vocab, device=device)
    optimizer = torch.optim.AdamW(draft.parameters(), lr=3e-4)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    train_ids = [draft.ids(seq) for seq in train]
    validation_ids = [draft.ids(seq) for seq in validation]
    unknown = len(vocab)
    checkpoints = []
    best = None
    best_step, best_loss = 0, float("inf")

    def loss(encoded):
        targets = encoded[1:].masked_fill(encoded[1:] == unknown, -100)
        predictions = draft(encoded[:-1][None])[0]
        return F.cross_entropy(predictions, targets, reduction="sum", ignore_index=-100) / (
            targets.ne(-100).sum().clamp_min(1)
        )

    for step in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        i = int(torch.randint(len(train_ids), (), generator=generator))
        loss(train_ids[i]).backward()
        optimizer.step()
        if step == updates or step == updates // 2:
            with torch.no_grad():
                score = sum(float(loss(seq)) for seq in validation_ids) / len(validation_ids)
            checkpoints.append({"step": step, "validation_known_token_ce": score})
            if score < best_loss:
                best_step, best_loss = step, score
                best = {k: v.detach().clone() for k, v in draft.state_dict().items()}

    if best is None:
        raise RuntimeError("No valid independent draft checkpoint")
    draft.load_state_dict(best)
    coverage = sum(int(seq[1:].ne(unknown).sum()) for seq in validation_ids) / sum(
        len(seq) - 1 for seq in validation_ids
    )
    return draft.eval().requires_grad_(False), {
        "selected_step": best_step, "updates": updates,
        "validation_token_coverage": coverage, "checkpoints": checkpoints,
    }
