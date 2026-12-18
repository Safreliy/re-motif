"""Inspect installed classes and index without materialising weights."""
import hashlib
import inspect
import json
from pathlib import Path
import torch
import transformers
from . import BASE, Store
from .teacher import Teacher, hf


def main():
    t = Teacher()
    report = dict(torch=torch.__version__,transformers=transformers.__version__,
                  modeling_sha256=hashlib.sha256(Path(inspect.getfile(hf)).read_bytes()).hexdigest(),
                  config_sha256=hashlib.sha256(Path("model/config.json").read_bytes()).hexdigest(),
                  topk=t.config.num_experts_per_tok,norm=t.config.norm_topk_prob)
    expected = {BASE+"embed_tokens.weight","lm_head.weight"}
    with torch.device("meta"):
        mixer = hf.Qwen4MoeTextGatedResidual(t.config,use_combine=False)
        expected.update(BASE+"hyper_connection_mixer."+k for k in mixer.state_dict())
        for i in range(t.config.num_hidden_layers):
            layer = hf.Qwen4MoeTextDecoderLayer(t.config,i)
            prefix = f"{BASE}layers.{i}."
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = torch.nn.Identity()
                ple = prefix+"ple.ple_embedding.ngram_embedding."
                expected.update(ple+f"shard_{j}.weight" for j in range(128))
                expected.add(ple+"weight_scale")
            expected.update(prefix+k for k in layer.state_dict() if not k.startswith("mlp.experts."))
            expected.update(prefix+f"mlp.experts.{j}.{kind}_proj.weight{s}"
                            for j in range(256) for kind in ("gate","up","down")
                            for s in ("","_scale_inv"))
    with Store(t.root) as st:
        actual = {key for key in st.index if key.startswith(BASE) or key=="lm_head.weight"}
    report.update(expected=len(expected),actual=len(actual),missing=sorted(expected-actual)[:20],
                  extra=sorted(actual-expected)[:20])
    print(report,flush=True)
    Path("summaries/preflight.json").write_text(json.dumps(report,indent=2))
    assert expected==actual


if __name__=="__main__":
    main()
