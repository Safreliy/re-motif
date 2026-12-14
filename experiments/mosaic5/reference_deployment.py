"""Post-freeze numerical equivalence on the endpoints of each test image list."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
import codec
import data
from reference_real import Capture, compare


def check(root, archives, inputs):
    # A dispatcher has a local copy. Published raw results refer to docs/.
    index_path = root / "test.json"
    if not index_path.exists():
        index_path = Path(__file__).resolve().parents[2] / "docs/mosaic5/test.json"
    raw_index = index_path.read_bytes()
    index = json.loads(raw_index)
    for path in archives:
        plan = json.loads((root / (path.stem + ".plan")).read_bytes())
        assert plan["freeze_commit"] == "f8ab9eb6868ced44ab912c39b75be9d739873bae"
        assert plan["test_sha256"] == "20346045392ef322f8596d20171270aa29cdd4dee1f817f7f8646c3d87bdb086"
        assert hashlib.sha256(raw_index).hexdigest() == plan["test_sha256"]
        expect = {j["id"] for j in plan["jobs"]}
        with zipfile.ZipFile(path) as z:
            for item in json.loads(z.read("index.json")):
                meta = item["meta"]
                assert meta["split"] == "test" and meta["k"] == 100
                assert meta["method"] in ("static", "frequency", "local_static", "local_frequency")
                expect.remove(meta["id"])
                parts = [z.read(item[k] + "." + k) for k in ("bank", "task")]
                assert [hashlib.sha256(b).hexdigest() for b in parts] == [item["bank"], item["task"]]
                m = codec.decode(*parts)
                m.__class__ = Capture
                m.requires_grad_(True)
                raw = root / path.stem / (meta["id"] + ".npz")
                assert hashlib.sha256(raw.read_bytes()).hexdigest() == meta["npz_sha"]
                with np.load(raw) as f:
                    official = np.concatenate(index[meta["task"]])
                    np.testing.assert_array_equal(official, f["example_id"])
                    ids = official[[0, -1]]
                    expected = torch.from_numpy(f["logits"][[0, -1]])
                dataset = "c10" if meta["task"] == "c10all" else "c100"
                x = torch.from_numpy(inputs[dataset][ids]).float().sub_(127.5).div_(127.5)
                yield dict(compare(m, x, expected, meta, ids, record_classes=True), dataset=dataset, task_sha=item["task"])
        assert not expect


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("c100", type=Path)
    parser.add_argument("c10", type=Path)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    inputs = {key: data.read(getattr(args, key), key)[0]["test"] for key in ("c100", "c10")}
    for row in check(args.root, args.archives, inputs):
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
