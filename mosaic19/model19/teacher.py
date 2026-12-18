"""Text only, no KV cache. Instantiate installed Transformers modules one layer at a time."""
import torch
from torch import nn
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from . import Store, BASE, load_experts


class Teacher:
    def __init__(self, model_dir="model", device="cuda", ple_factory=None):
        self.root = model_dir
        self.device = device
        self.ple_factory = ple_factory
        self.config = hf.Qwen4MoeTextConfig.from_pretrained(model_dir, local_files_only=True)
        self.config._attn_implementation = "eager"
        self.config._experts_implementation = "eager"
        self.rotary = hf.Qwen4MoeTextRotaryEmbedding(config=self.config).to(device)
        self.embedding = None

    def embed(self, ids):
        if self.embedding is None:
            with Store(self.root) as st:
                self.embedding = st.get(BASE+"embed_tokens.weight")
        return self.embedding[ids.cpu()].to(self.device).repeat(1,1,self.config.hc_count)

    def _fill(self, mod, prefix, state):
        with Store(self.root) as st:
            for key in mod.state_dict():
                if key not in state:
                    state[key] = st.get(prefix+key).to(self.device)
        mod.load_state_dict(state, strict=True, assign=True)
        return mod.eval().requires_grad_(False)

    def layer(self, i):
        with torch.device("meta"):
            mod = hf.Qwen4MoeTextDecoderLayer(self.config, i)
        if mod.ple is not None:
            mod.ple.ple_embedding.ngram_embedding = nn.Identity()
        g, u, d = load_experts(self.root,i,self.device)
        gu = g.as_strided((256,1024,2048),g.stride())
        self._fill(mod,f"{BASE}layers.{i}.",{"mlp.experts.gate_up_proj":gu,
                                            "mlp.experts.down_proj":d})
        if mod.ple is not None:
            if self.ple_factory is None:
                from mosaic19.ple import PLETable
                self.ple_factory = PLETable
            mod.ple.ple_embedding.ngram_embedding = self.ple_factory(self.root)
        return mod

    def step(self, layer, h, ids):
        ids = ids.to(self.device)
        pos = torch.arange(ids.size(1), device=ids.device)[None,None,:].expand(3,len(ids),-1)
        emb = h[:,:,:self.config.hidden_size]
        mask = None
        if layer.layer_type != "linear_attention":
            mask = hf.create_compression_mask(config=self.config, inputs_embeds=emb,
                                              attention_mask=None, cache=None)
        return layer(h, position_embeddings=self.rotary(emb,pos),
                     attention_mask=mask, ple_input_ids=ids)

    def mixer(self):
        with torch.device("meta"):
            mod = hf.Qwen4MoeTextGatedResidual(self.config,use_combine=False)
        return self._fill(mod,BASE+"hyper_connection_mixer.",{})

    def head(self):
        with torch.device("meta"):
            mod = nn.Linear(self.config.hidden_size,self.config.vocab_size,bias=False)
        return self._fill(mod,"lm_head.",{})
