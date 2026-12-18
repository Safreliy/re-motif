"""Reconstruct dev initializations and compare FFN weights and indices bitwise."""
from hashlib import sha256
import json
from mosaic18.train import build_model


def hashes(width, gate):
    model = build_model(f"width_bank:w{width}" + ("_gate" if gate else ""), seed=180701)
    return {key:sha256(getattr(model.ffn,key).detach().numpy().tobytes()).hexdigest()
            for key in ('G','U','D','maps')}


if __name__ == '__main__':
    output = {}
    for width in (512, 640):
        output[width] = hashes(width, False)
        if output[width] != hashes(width, True):
            raise ValueError(f"Initialization mismatch for {width}")
    print(json.dumps(output, indent=2))
