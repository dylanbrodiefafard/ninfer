"""VQ4B6_BOOK32 for the measurements: the committed encoder on the CPU and a decoder on the device.

An encoded expert is one file, LL-EEE.npz: the row segments of `gate`, `up` and `down`, or of the plane that was
wanted, as the encoder returns them, the `books` that they were encoded with, and the encoder's `recipe`.
"""

import functools
import hashlib
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

# The format's text is docs/maintainer/tensor-formats.md Section 3.9 of this commit of deepseek-1214-vq4.
COMMIT = "89ce52a48"
FEEDBACK_COMMIT = "334d63f6b"  # Its encoder also takes a factor for error feedback; format and books are the same.
BOOKS_SHA256 = "7b112631325b46fe10d0dfa999e272d0b4cb47cea764687f3483f03fff059143"
MATRICES = (
    "gate",
    "up",
    "down",
)  # The order of measure_forward.EXPERTS: the w1, w3 and w2 of the checkpoint.
SEGMENT_BYTES = 57


def committed(path, commit):
    command = ["git", "-C", str(Path(__file__).parent), "show", f"{commit}:{path}"]
    return subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout


@functools.cache
def encoder(commit=COMMIT):
    """The committed encoder module, compiled, beside the measurement worktree's `tools`."""
    geometry = types.ModuleType("tools.artifact.geometry")
    geometry.VQ4B6_SEGMENT_BYTES = SEGMENT_BYTES
    names = {
        "tools.artifact.vq4b6": "tools/artifact/vq4b6.py",
        "vq4_encode": "tools/convert/deepseek_v4_1_flash/vq4_encode.py",
    }
    before = {name: sys.modules.get(name) for name in ("tools.artifact.geometry", *names)}
    with tempfile.TemporaryDirectory(prefix="c4x-vq4-") as folder:
        source = Path(folder) / "vq4_encoder.cpp"
        source.write_bytes(committed("tools/convert/deepseek_v4_1_flash/vq4_encoder.cpp", commit))
        sys.modules["tools.artifact.geometry"] = geometry
        try:
            for name, path in names.items():
                module = sys.modules[name] = types.ModuleType(name)
                module.__file__ = str(Path(folder) / Path(path).name)
                exec(compile(committed(path, commit), path, "exec"), module.__dict__)
            module._library()  # Compile while its source is there; the module keeps the result.
        finally:
            for name, old in before.items():
                if old is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old
    if hashlib.sha256(module.BOOKS.tobytes()).hexdigest() != BOOKS_SHA256:
        raise ValueError("these are not the expected VQ4B6 books")
    return module


def decode(segments, books):
    """The FP32 weights [rows, columns] of uint8 row segments [rows, columns / 256, 57]. The values are exact."""
    base, descriptor = segments[..., 0].int(), segments[..., 1:9].int()
    field = segments[..., 9:].reshape(*descriptor.shape, 6).long()
    field = sum(field[..., i] << (8 * i) for i in range(6))
    code = torch.stack(
        [field >> (6 * m) & 63 for m in range(8)], -1
    ).int()  # [rows, segment, sub-block, group]
    entry = books[
        (descriptor & 31)[..., None].long(), (code & 31).long()
    ].int()  # [..., four weights]
    late = torch.tensor([0, 0, 1, 1], device=segments.device)
    flip = (code >> 5)[..., None] ^ (descriptor >> 5 & 1)[..., None, None] * late
    value = (entry ^ -flip) * (5 + (descriptor >> 6))[..., None, None]
    scale = torch.ldexp((8 + base % 8).float(), base // 8 - 35)
    return (value * scale[..., None, None, None]).flatten(1)


class Plane:
    """One encoded matrix on the device. Kept packed; it takes 1.8 bits a weight."""

    def __init__(self, segments, books):
        self.segments, self.books = segments, books

    def weights(self):
        return decode(self.segments, self.books).to(torch.bfloat16)


def name(layer, expert):
    return f"{layer:02d}-{expert:03d}.npz"


def read(folder, layer, expert, device):
    """{projection: Plane} of the matrices that an encoded expert has."""
    with np.load(folder / name(layer, expert)) as data:
        if hashlib.sha256(data["books"].tobytes()).hexdigest() != BOOKS_SHA256:
            raise ValueError(f"expert {layer}:{expert} was encoded with other books")
        books = torch.from_numpy(data["books"]).to(device)
        found = {p: data[m] for p, m in enumerate(MATRICES) if m in data}
        return {p: Plane(torch.from_numpy(x).to(device), books) for p, x in found.items()}
