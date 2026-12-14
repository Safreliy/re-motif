"""Reproduce the Neural Mosaic VII pilot on CPU."""
import argparse
import copy
import csv
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

from experiments.mosaic5.controls import cnn


CODEBOOK_SIZE = 256
KERNEL_SIZE = 9
LAYERS = (4, 8)


def evaluation_data(path, support_ids):
    # CIFAR-10 binary records start with the label, followed by 3072 RGB bytes.
    with tarfile.open(path, mode="r:gz") as archive:
        rows = np.concatenate([
            np.frombuffer(archive.extractfile(f"cifar-10-batches-bin/data_batch_{i}.bin").read(),
                          dtype=np.uint8).reshape(-1, 3073)
            for i in range(2, 6)
        ])
    batch_offset = 10_000
    available = np.setdiff1d(np.arange(len(rows)), support_ids - batch_offset)
    rng = np.random.default_rng(724)
    selected = np.concatenate([
        rng.choice(available[rows[available, 0] == label], 1000, replace=False)
        for label in range(10)
    ])
    assert not np.intersect1d(selected + batch_offset, support_ids).size
    x = torch.from_numpy(rows[selected, 1:].reshape(-1, 3, 32, 32))
    return (x.float() - 127.5) / 127.5, torch.from_numpy(rows[selected, 0]).long()


def encode_residual(vectors):
    """Fit one shared codebook with Lloyd's algorithm and serialize its indices."""
    centers = vectors[torch.randperm(len(vectors))[:CODEBOOK_SIZE]].clone()
    for _ in range(20):
        indices = (centers.square().sum(1) - 2 * vectors @ centers.T).argmin(1)
        counts = indices.bincount(minlength=CODEBOOK_SIZE)
        sums = torch.zeros_like(centers).index_add_(0, indices, vectors)
        centers = torch.where(counts[:, None] > 0, sums / counts.clamp(min=1)[:, None], centers)
    indices = (centers.square().sum(1) - 2 * vectors @ centers.T).argmin(1)
    return centers.numpy().astype("<f4").tobytes() + indices.numpy().astype("u1").tobytes()


def decode_residual(payload):
    center_values = CODEBOOK_SIZE * KERNEL_SIZE
    centers = np.frombuffer(payload, dtype="<f4", count=center_values).reshape(CODEBOOK_SIZE, KERNEL_SIZE)
    indices = np.frombuffer(payload, dtype="u1", offset=center_values * 4)
    return torch.from_numpy(centers[indices])


@torch.no_grad()
def reproduce(path, output):
    torch.set_num_threads(4)
    torch.manual_seed(688)
    teacher = cnn(10).eval()
    with np.load(Path(__file__).with_name("cnn.npz"), allow_pickle=False) as data:
        images, labels = evaluation_data(path, data["support_id"])
        teacher.load_state_dict({
            key: torch.from_numpy(data[key]) for key in data.files if key != "support_id"
        })

    def predict(model):
        return torch.cat([model(batch) for batch in images.split(64)]).argmax(1)

    original_predictions = predict(teacher)
    kernels = [teacher[layer].weight.reshape(-1, KERNEL_SIZE) for layer in LAYERS]
    vectors = torch.cat(kernels)
    assert tuple(vectors.shape) == (8192, KERNEL_SIZE)
    encoded_names = {f"{layer}.weight" for layer in LAYERS}
    unchanged = sum(
        tensor.numel() * 4 for name, tensor in teacher.state_dict().items()
        if name not in encoded_names and not name.endswith("num_batches_tracked")
    )
    original = unchanged + vectors.numel() * 4

    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["method", "payload_bytes", "ratio", "accuracy_pct", "agreement_pct",
                     "corrected", "new_errors"])

    def record(method, size, predictions):
        correct = predictions.eq(labels)
        teacher_correct = original_predictions.eq(labels)
        writer.writerow([
            method, size, round(original / size, 3), round(int(correct.sum()) * 100 / len(labels), 2),
            round(int(predictions.eq(original_predictions).sum()) * 100 / len(labels), 2),
            int((correct & ~teacher_correct).sum()), int((~correct & teacher_correct).sum()),
        ])

    record("FP32", original, original_predictions)
    approximation = torch.zeros_like(vectors)
    size = unchanged
    for _ in range(3):
        payload = encode_residual(vectors - approximation)
        size += len(payload)
        approximation += decode_residual(payload)

    student = copy.deepcopy(teacher)
    for layer, block in zip(LAYERS, approximation.split([len(kernel) for kernel in kernels])):
        student[layer].weight.copy_(block.view_as(student[layer].weight))
    record("Three shared codebooks", size, predict(student))

    for bits in (8, 6, 4):
        student = copy.deepcopy(teacher)
        size = unchanged
        for layer in LAYERS:
            weight = student[layer].weight
            maximum = 2 ** (bits - 1) - 1
            scales = weight.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-20) / maximum
            weight.copy_((weight / scales).round().clamp(-maximum, maximum) * scales)
            size += weight.numel() * bits // 8 + 4 * len(scales)
        record(f"INT{bits}", size, predict(student))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to cifar-10-binary.tar.gz")
    reproduce(parser.parse_args().archive, sys.stdout)
