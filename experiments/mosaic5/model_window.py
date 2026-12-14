"""Diagnostics and deterministic finalization of a moving ST port map."""
import torch


class RouteWindow:
    """Observe the inclusive [start, stop] step window, with 1-based update indices.

    Call after optimizer.step(). 'observe' continues unchanged. 'last' freezes
    the final map in the window; 'modal' keeps the most frequent hard ID per
    slot, resolving ties in favor of the most recently selected tied option.
    """
    def __init__(self, model, mode="observe", start=81, stop=120):
        if mode not in ("observe", "last", "modal") or not 1 <= start < stop:
            raise ValueError("bad route observation window")
        if not model.frozen or model.tasks != 1 or not model.routes.requires_grad:
            raise ValueError("expected an adaptive, single-task transferred model")
        self.mode, self.start, self.stop = mode, start, stop
        self.choices = len(model.expansion)
        self.history = torch.empty((stop - start + 1, *model.routes.shape[:-1]), dtype=torch.long,
                                   device=model.routes.device)
        self.recorded = 0
        self.modal = None

    @torch.no_grad()
    def after(self, m, step):
        if not self.start <= step <= self.stop:
            return
        if step - self.start != self.recorded or len(m.expansion) != self.choices:
            raise ValueError("window steps must be consecutive on the same bank")
        self.history[self.recorded].copy_(m.routes[..., :self.choices].argmax(-1))
        self.recorded += 1
        if step == self.stop:
            # Compare visits with each observed candidate without CUDA atomics.
            # Count by a broadcast against the small fixed catalogue.
            labels = torch.arange(self.choices, device=self.history.device)
            counts = (self.history[..., None] == labels).sum(0)
            last_first = self.history.flip(0)
            visit_counts = counts.gather(-1, last_first.movedim(0, -1))
            index = visit_counts.argmax(-1, keepdim=True)
            self.modal = last_first.movedim(0, -1).gather(-1, index).squeeze(-1)
            if self.mode != "observe":
                # AdamW skips a parameter only when its grad is None. Merely
                # zeroing the gradient would leave momentum and decay active.
                m.routes.grad = None
                m.routes.requires_grad_(False)
                selected = self.modal if self.mode == "modal" else self.history[-1]
                m.routes.zero_().scatter_(-1, selected.unsqueeze(-1), 1.)

    def report(self, m):
        if self.modal is None:
            raise ValueError("window not fully observed")
        end = m.routes[..., :self.choices].detach().argmax(-1)
        if self.mode != "observe":
            selected = self.modal if self.mode == "modal" else self.history[-1]
            assert torch.equal(end, selected)
        change = self.history[1:] != self.history[:-1]
        return dict(mode=self.mode, start=self.start, stop=self.stop,
                    transition_by_level=change.float().mean((0, 2, 3)).tolist(),
                    unstable_by_level=change.any(0).float().mean((1, 2)).tolist(),
                    modal_disagreement=(self.modal != self.history[-1]).float().mean().item(),
                    end_disagreement=(self.history[-1] != end).float().mean().item(),
                    agreement=(self.history == self.modal).float().mean().item())
