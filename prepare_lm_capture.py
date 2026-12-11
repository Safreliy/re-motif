"""Make a standalone copy of the LM trainer that saves weights after evaluation."""
import argparse
from pathlib import Path
from shutil import copyfile


def prepare(source, output):
    output.mkdir(parents=True, exist_ok=False)
    trainer = (source / "train_lm.py").read_bytes()
    marker = b"\n\ndef main():"
    if trainer.count(marker) != 1:
        raise ValueError("Unexpected trainer layout")
    capture = b'    torch.save(model.state_dict(), output / f"{variant}.pt")\n'
    (output / "train_lm.py").write_bytes(trainer.replace(marker, capture + marker))
    copyfile(source / "lm_models.py", output / "lm_models.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(Path(__file__).resolve().parent, args.destination)
