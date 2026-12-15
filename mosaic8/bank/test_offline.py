"""Tiny local XLM-R. Check serialization, no network and no pretrained path."""
import tempfile
import unittest
from pathlib import Path
import torch

from .packed import pack, save, load
from .verify import verify
from .kd import Controller


class Offline(unittest.TestCase):
    def test_replay(self):
        from transformers import XLMRobertaConfig, AutoModel, PreTrainedTokenizerFast
        from tokenizers import Tokenizer, models
        torch.set_num_threads(1)
        tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
            models.WordLevel(vocab={'hello':0,'<pad>':1,'<unk>':2},unk_token='<unk>')),
            pad_token='<pad>',unk_token='<unk>')
        cfg = XLMRobertaConfig(hidden_size=32,intermediate_size=128,num_hidden_layers=3,
                               num_attention_heads=4,vocab_size=8,max_position_embeddings=32)
        model = AutoModel.from_config(cfg,attn_implementation='sdpa').eval()
        batch = dict(input_ids=torch.tensor([[0,2,2],[0,3,5],[0,2,4]]),attention_mask=torch.ones(3,3))
        result = verify(model,batch,1)
        self.assertLess(max(t['embedding_max'] for t in result['trials']),1e-5)
        routes = [[0,2],[2,3],[4,3]]
        pack(model,routes)
        before = model(**batch).last_hidden_state.detach()
        ctrl = Controller(model,dict(routes=routes,selected=[1,5],
                                     candidates=[[2,0],[3,4]]),'joint')
        after = model(**batch).last_hidden_state
        torch.testing.assert_close(before,after)
        after[0,0,0].backward()
        self.assertGreater(ctrl.logits.grad.abs().sum(),0)
        ctrl.freeze(model)
        with tempfile.TemporaryDirectory() as tmp:
            save(model,tok,Path(tmp))
            fresh,tok2 = load(Path(tmp),'cpu')
            self.assertEqual(tok('hello')['input_ids'],tok2('hello')['input_ids'])
            torch.testing.assert_close(model(**batch).last_hidden_state,
                                       fresh(**batch).last_hidden_state,rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
