"""Adapter for the established J30 text forward and full mutable cache."""
from copy import deepcopy
from unittest.mock import patch
import torch
from mosaic22.draft.verify import Frame


class J30Target:
    def __init__(self, model, head, bench, prefill_chunk=256):
        self.model = model
        self.head = head
        self.bench = bench
        self.prefill_chunk = prefill_chunk
        self.device = model.embed_tokens.data.device
        self.single_attention = bench.hf.eager_attention_forward

    def sync(self):
        torch.cuda.synchronize(self.device)

    def fork(self, state):
        # Includes recurrent state, QSA compression tails and PLE conv history.
        # Avoid crop-only rollback for Qwen4's hybrid cache.
        return deepcopy(state)

    def ids(self, logits):
        return logits.argmax(dim=-1).tolist()

    def attention(self, module, query, *args, **kwargs):
        impl = self.single_attention if query.shape[2] == 1 else self.bench.head_sliced
        return impl(module, query, *args, **kwargs)

    def hidden(self, ids, state=None, use_cache=True):
        tensor = torch.as_tensor(ids, dtype=torch.long, device=self.device).reshape(1, -1)
        with patch.object(self.bench.hf, "eager_attention_forward", self.attention):
            output = self.model(input_ids=tensor, cache=state, use_cache=use_cache)
        return output.cache, output.last_hidden_state[0]

    def forward(self, ids, state):
        cache, hidden = self.hidden(ids, state)
        return Frame(cache, hidden, self.head(hidden).float())

    def prefill(self, prompt):
        state = None
        for start in range(0, len(prompt), self.prefill_chunk):
            state, hidden = self.hidden(prompt[start:start + self.prefill_chunk], state)
        return Frame(state, hidden[-1:], self.head(hidden[-1:]).float())
