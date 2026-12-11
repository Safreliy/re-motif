"""CPU preflight on pinned CLRS training records without TensorFlow or test data."""

import argparse
import hashlib
import json
from pathlib import Path
from struct import Struct
import tarfile
from types import SimpleNamespace

import torch

from nsgraph.training import train_step

from .clrs import SPEC, NodeProcessor, accuracy, adapt_batch, meta_episode, official_batches
from .models import placement

FRAME_HEADER = Struct("<QI")


def first_examples(path, per_algorithm):
    """Read a fixed prefix of the first training shard for each declared algorithm."""
    from tfrecord.example_pb2 import Example

    counts = {}
    with path.open("rb") as compressed:
        if hashlib.file_digest(compressed, "sha256").hexdigest() != SPEC["sha256"]:
            raise ValueError("CLRS archive does not match its pin")
    prefixes = {f"clrs_dataset/{algorithm}_train/1.0.0/clrs_dataset-train.tfrecord-00000": algorithm
                for algorithm in SPEC["algorithms"]}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            prefix = next((prefix for prefix in prefixes if name.startswith(prefix)), None)
            if prefix is None:
                continue
            algorithm = prefixes.pop(prefix)
            stream = archive.extractfile(member)
            rows = []
            for _ in range(per_algorithm):
                length, _ = FRAME_HEADER.unpack(stream.read(FRAME_HEADER.size))
                record = Example.FromString(stream.read(length))
                if len(stream.read(4)) != 4:
                    raise ValueError(f"Truncated TFRecord in {name}")
                rows.append(record.features.feature)
            fields = ["key", "pos", "target"] if algorithm == "binary_search" else ["key", "pos"]
            points = tuple(make_point(rows, "input_", field) for field in fields)
            output = make_point(rows, "output_", SPEC["algorithms"][algorithm])
            features = SimpleNamespace(inputs=points)
            x, y = adapt_batch(algorithm, features, (output,))
            if x.shape != (per_algorithm, SPEC["official_splits"]["train"][1], 4):
                raise ValueError(f"Unexpected pinned input shape in {name}")
            counts[algorithm] = len(y)
            yield algorithm, x, y
            if not prefixes:
                break
    if len(counts) != len(SPEC["algorithms"]):
        raise ValueError("Missing a pinned training shard")


def make_point(rows, prefix, field):
    values = [list(row[prefix + field].float_list.value) for row in rows]
    return SimpleNamespace(name=field, data=torch.tensor(values, dtype=torch.float32))


def verify(path):
    torch.set_num_threads(1)
    torch.manual_seed(617)
    results = {}
    for algorithm, x, y in first_examples(Path(path), 16):
        graph = placement(11)
        episode, split = meta_episode([(x, y)], graph, episode_id=0, seed=617, support=8, query=8)
        rows = {}
        for variant in ("coherent", "independent", "closed", "untied", "compact"):
            graph = placement(11, closed=variant == "closed")
            model = NodeProcessor(variant, iterations=SPEC["processor_iterations"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
            variant_episode = type(episode)(episode.support_x, episode.support_y,
                                            episode.query_x, episode.query_y, graph)
            loss = train_step(model, optimizer, [variant_episode], steps=1, lr=0.1)
            with torch.no_grad():
                scores = model(episode.query_x, graph, model.initial_boundary(graph))
            if not torch.isfinite(scores).all() or not torch.isfinite(torch.tensor(loss)):
                raise FloatingPointError(f"Nonfinite result for {algorithm} {variant}")
            assert accuracy(y, y) == 1.0
            rows[variant] = {"finite_full_meta_update": True,
                             "adaptation_parameters": model.accounting(graph, x.shape[1])["adaptation"]}
        results[algorithm] = {"trajectories_read": len(y), "length": x.shape[1],
                              "trajectory_ids": split, "variants": rows}
    return {"archive_sha256": SPEC["sha256"], "split": "train", "device": "cpu",
            "purpose": "adapter and full meta-gradient preflight",
            "results": results}

def verify_official(path, folder):
    """Cross-check actual upstream TFDS records and scoring on CPU."""
    from importlib.metadata import version

    import clrs
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    results = {}
    for algorithm, raw_x, raw_y in first_examples(Path(path), 16):
        batches = list(official_batches(folder, algorithm, "train", 31))
        x, y = (torch.cat(columns) for columns in zip(*batches, strict=True))
        assert len(y) == SPEC["official_splits"]["train"][0]
        torch.testing.assert_close(x[:16], raw_x)
        torch.testing.assert_close(y[:16], raw_y)
        scores = y[:16].clone()
        scores[1::2] = scores[1::2].roll(1, dims=-1)
        name = SPEC["algorithms"][algorithm]
        truth = clrs.DataPoint(name, "node", "mask_one", y[:16].numpy())
        pred = clrs.DataPoint(name, "node", "mask_one", scores.numpy())
        expected = clrs.evaluate((truth,), {name: pred})["score"]
        assert accuracy(scores, y[:16]) == expected == 0.5
        results[algorithm] = {
            "input_shape": list(x.shape), "last_batch_size": len(batches[-1][1]),
            "direct_record_prefix_matches": True, "controlled_half_correct_accuracy": expected,
        }
    packages = ("dm-clrs", "tensorflow", "tfds-nightly", "numpy", "protobuf")
    return {"device": "cpu", "split": "train", "versions": {p: version(p) for p in packages},
            "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--official-data-dir")
    args = parser.parse_args()
    result = (verify_official(args.archive, args.official_data_dir)
              if args.official_data_dir else verify(args.archive))
    print(json.dumps(result, indent=2))
