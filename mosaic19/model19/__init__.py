"""Read pinned Qwen4-MoE FP8 checkpoint, expanding only selected matrices."""
from contextlib import ExitStack
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open

BASE = "model.language_model."


class Store(ExitStack):
    def __init__(self, root):
        super().__init__()
        self.root = Path(root)
        self.index = json.loads((self.root/"model.safetensors.index.json").read_bytes())["weight_map"]
        self.files = {}

    def get(self, key):
        name = self.index[key]
        if Path(name).name != name or not name.startswith("model-") or not name.endswith(".safetensors"):
            raise ValueError(name)
        if name not in self.files:
            self.files[name] = self.enter_context(safe_open(str(self.root/name), framework="pt"))
        return self.files[name].get_tensor(key)


def dequant(w, scale):
    m, n = w.shape
    if (w.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32
            or m % 128 or n % 128 or scale.shape != (m//128, n//128)):
        raise ValueError((w.dtype, scale.dtype, w.shape, scale.shape))
    return (w.reshape(m//128,128,n//128,128).float()
            * scale[:, None, :, None]).reshape(m,n).bfloat16()


@torch.no_grad()
def load_experts(model_dir, layer, device="cuda"):
    """Gate, up, down. Gate and up are views of a contiguous fused allocation."""
    prefix = f"{BASE}layers.{layer}.mlp.experts."
    gu = torch.empty((256,1024,2048), device=device, dtype=torch.bfloat16)
    down = torch.empty((256,2048,512), device=device, dtype=torch.bfloat16)
    g, u = gu.chunk(2, dim=1)
    with Store(model_dir) as st:
        for kind, dst in (("gate",g),("up",u),("down",down)):
            for i in range(256):
                key = f"{prefix}{i}.{kind}_proj.weight"
                w = st.get(key).to(device)
                scale = st.get(key+"_scale_inv").to(device)
                if w.shape != dst[i].shape:
                    raise ValueError(key)
                dst[i].copy_(dequant(w,scale))
    if not (torch.isfinite(gu).all() and torch.isfinite(down).all()):
        raise ValueError("Nonfinite dequantized expert")
    return g,u,down


def expert(x, g, u, d):
    return F.linear(F.silu(F.linear(x,g))*F.linear(x,u),d)
