import json
import struct
from dataclasses import asdict

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch

from mosaic14.model import Config, Model
from mosaic14.bench import KVCache, benchmark, forward_cached, verify_cache
from mosaic14.bench.__main__ import main


class BenchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        config = Config(kind="hier", d=16, heads=2, layers=4, hidden=32, vocab=32, seq=12,
                        stage_skip=True, stage_scale="dense")
        model = Model(config).eval()
        ids = torch.randint(config.vocab, (2, 9))
        self.fixture = config, model, ids[:, :6], ids[:, 6:]


    def test_cache_matches_reference_without_reprojecting_prefix(self):
        config, model, prompt, continuation = self.fixture
        parity = verify_cache(model, prompt, continuation, atol=5e-5, rtol=5e-4)
        assert parity["decode_max_abs_error"] < 5e-5

        widths = []
        hook = model.layers[0].qkv.register_forward_pre_hook(
            lambda _, args: widths.append(args[0].size(1))
        )
        cache = KVCache(model, 9)
        forward_cached(model, prompt, cache, last_only=True)
        prefix_keys = cache.layers[0][0][:, :, :6].clone()
        first = [forward_cached(model, token, cache) for token in continuation.split(1, dim=1)]
        cache.rewind(6)
        second = [forward_cached(model, token, cache) for token in continuation.split(1, dim=1)]
        hook.remove()
        assert widths == [6, 1, 1, 1, 1, 1, 1]
        assert cache.length == 9
        assert cache.nbytes == 2 * config.layers * 2 * config.d * 9 * 4
        torch.testing.assert_close(cache.layers[0][0][:, :, :6], prefix_keys, atol=0, rtol=0)
        torch.testing.assert_close(torch.cat(first, dim=1), torch.cat(second, dim=1), atol=0, rtol=0)


    def test_overflow_and_multitoken_decode_preserve_length(self):
        _, model, prompt, continuation = self.fixture
        cache = KVCache(model, 7)
        forward_cached(model, prompt, cache)
        with self.assertRaises(ValueError):
            forward_cached(model, continuation[:, :2], cache)
        assert cache.length == 6
        forward_cached(model, continuation[:, :1], cache)
        with self.assertRaises(ValueError):
            forward_cached(model, continuation[:, 1:2], cache)
        assert cache.length == 7


    def test_cpu_benchmark_and_checkpoint_cli(self):
        config, model, prompt, continuation = self.fixture
        result = benchmark(model, prompt, continuation, warmup=1, repeats=2)
        assert result["clock"] == "perf_counter"
        assert result["batch"] == 2
        assert result["decode"]["ms_per_step"] > 0
        assert len(result["prefill"]["samples_ms"]) == 2
        assert result["prefill"]["peak_allocated_bytes"] is None

        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        tmp_path = Path(folder.name)
        state = dict(model=model.state_dict(), config=dict(model=asdict(config), seed=config.seed))
        torch.save(state, tmp_path / "last.pt")
        tokens = torch.cat((prompt, continuation), dim=1).flatten().tolist()
        (tmp_path / "dev.bin").write_bytes(struct.pack(f"<{len(tokens)}H", *tokens))
        out = tmp_path / "bench.json"
        main(["--run", str(tmp_path), "--data", str(tmp_path), "--out", str(out),
              "--device", "cpu", "--batch", "2", "--prompt", "6", "--decode", "3",
              "--warmup", "1", "--repeats", "2"])
        payload = json.loads(out.read_text())
        assert payload["parity"]["decode_max_abs_error"] < 5e-5
        assert len(payload["checkpoint_sha256"]) == 64
        assert len(payload["tokens_sha256"]) == 64

    def test_last_only_prefill_matches_full_logits(self):
        _, model, prompt, _ = self.fixture
        cache = KVCache(model, prompt.size(1))
        actual = forward_cached(model, prompt, cache, last_only=True)
        expected = model(prompt)[:, -1:]
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-4)
