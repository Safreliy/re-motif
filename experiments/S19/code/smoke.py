"""Exercise the S19 patch on a synthetic donor. Historical evaluation is untouched."""

from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

import a_inputs


def verify(donor_path):
    from b_codec import ADDRESS, AddressSwitcher, address_payload, decode_patch, paid_patch
    from b_models import build_arm, project
    from codec_s17 import capture, encode
    from model_s17 import RoutedLM

    torch.set_num_threads(2)
    torch.manual_seed(2027)
    base, ledger = encode(capture(RoutedLM("static", learned=True)))
    donor_path.write_bytes(base)
    model = build_arm("projected", donor_path, base, 19301)
    actual = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert len(actual) == len(model.projection_modules())
    torch_input = torch.randint(0, 256, (2, 32))
    model(torch_input).square().mean().backward()
    assert all(parameter.grad is not None and parameter.grad.isfinite().all() for parameter in actual)
    # Aim residuals toward a distinct code to exercise hard reassignment deterministically.
    first = model.projection_modules()[0]
    book = model.books_for_forward()[0]
    with torch.no_grad():
        from model_s17 import gather
        neighbor = (first.ids + 1) % 16
        first.residual.copy_(gather(book, neighbor) - gather(book, first.ids))
    assert project(model, 0.0, 50.0) > 0
    target, _ = encode(capture(model))
    payload = address_payload(base, target, ledger)
    patch = paid_patch(base, target, ADDRESS, payload)
    assert len(base) == 234_635
    assert len(patch) == 9_293
    decoded, rebuilt = decode_patch(base, patch, expected_method=ADDRESS)
    assert rebuilt == target and rebuilt != base
    switcher = AddressSwitcher(base, {"synthetic": patch})
    first_output = switcher.switch("wt")(torch_input)
    assert torch.equal(decoded(torch_input), switcher.switch("synthetic")(torch_input))
    assert torch.equal(first_output, switcher.switch("wt")(torch_input))


def main():
    with TemporaryDirectory() as folder:
        input_root = Path(folder)
        support = Path(__file__).resolve().parent / "support"
        hashes = []
        for path in sorted(support.glob("*.py")):
            raw = path.read_bytes()
            shutil.copyfile(path, input_root / path.name)
            hashes.append(f"{sha256(raw).hexdigest()}  {path.name}\n")
        manifest = "".join(hashes).encode()
        (input_root / "SHA256SUMS").write_bytes(manifest)
        a_inputs.INPUT = input_root
        a_inputs.INPUT_SHA = sha256(manifest).hexdigest()
        a_inputs.bind_inputs()
        verify(input_root / "base.s19")
    print("S19 synthetic patch gradient, byte ledger, application and restoration passed")


if __name__ == "__main__":
    main()
