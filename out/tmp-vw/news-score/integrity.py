"""Checks that the layer-streamed reference works on undamaged data.

A flipped bit rarely gives a non-finite value: the next norm turns a huge row into zeros, and the scores stay
finite. Three checks find damage and say where it happened. None of them changes a value.

  copy         a large copy to the card, or a stored row, differs from its source; it is repeated once
  memory       stored rows, or a weight on the card, no longer have the sum that they had when they were stored
  calculation  a tile has a non-finite or impossibly large residual, although all its inputs have the right sums;
               it is computed once more from the same inputs

Every message starts with "INTEGRITY" and one of these words. A sum adds the 8-byte words of a tensor modulo
2^64. It finds every single flipped bit and a lost or stale block, but not words that changed places. A wrong
result that stays in the normal range is not found.
"""

from dataclasses import dataclass

import numpy as np
import torch

# The reference makes thousands of smaller copies, of indices; they are not checked.
COPY_BYTES = 1 << 16

# The largest residual after each layer: the first token's peak, over a source and two packed arms (layers 0-21,
# c3-tests-20261219-173141/check-bos.json) and two sequences with known massive activations (layers 0-37,
# c4x-20261221/massive/check.json). Layers 38 and 39 were not recorded and take the value of layer 36.
LARGEST = (
    8.6, 60.5, 56, 53.5, 53.5, 66.5, 66.5, 66.5, 248, 248,
    1020, 1020, 1020, 1020, 1280, 10112, 10944, 11200, 11584, 11904,
    40192, 46080, 67584, 95232, 118272, 139264, 154624, 160768, 196608, 212992,
    215040, 219136, 219136, 221184, 222208, 221184, 237568, 236544, 237568, 237568,
)  # fmt: skip
# Another arm may build a peak a few layers earlier. A flip of the top exponent bit of a value below 1, or of the
# next two of a value above 2, still lands far above the limits.
MARGIN, EARLIER = 64, 2
LIMITS = tuple(MARGIN * max(LARGEST[: layer + EARLIER + 1]) for layer in range(len(LARGEST)))
MIX_LIMIT = 2.0  # A mixing weight is a sigmoid plus 1e-6.


class IntegrityError(RuntimeError):
    """Stored data or a copy is damaged, so that a repetition from it would be wrong too."""


def log(text):
    print(f"INTEGRITY {text}", flush=True)


def total(tensor):
    """The sum of a tensor's 8-byte words modulo 2^64, as a scalar on its device."""
    flat = tensor.contiguous().flatten()
    if flat.storage_offset() * flat.element_size() % 8:
        flat = flat.clone()
    data = flat.view(torch.uint8)
    size = len(data) // 8 * 8
    words = data[:size].view(torch.int64)
    if words.device.type == "cpu":  # NumPy adds these about twice as fast.
        words = torch.tensor(int(words.numpy().sum(dtype=np.int64)))
    whole = words.sum()
    return whole + data[size:].sum(dtype=torch.int64) if size < len(data) else whole


def row_totals(rows):
    """The same sum for each row of a tensor whose rows are whole 8-byte words."""
    words = rows.contiguous().flatten(1).view(torch.int64)
    if words.device.type == "cpu":
        return torch.from_numpy(words.numpy().sum(axis=1, dtype=np.int64))
    return words.sum(1)


def is_upload(source, copy):
    return source.device.type == "cpu" and copy.device.type != "cpu"


MOVE = torch.Tensor.to


def check_large_copies():
    """Compare each large copy from host memory to a card with its source, and repeat it once if they differ.

    A copy that also converts the values is not compared.
    """

    def to(tensor, *args, **options):
        # torch.compile traces with a subclass of Tensor that has no data.
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cpu"
            or tensor.nbytes < COPY_BYTES
        ):
            return MOVE(tensor, *args, **options)
        options.pop("non_blocking", None)
        for _ in range(2):
            copy = MOVE(tensor, *args, **options)
            if not is_upload(tensor, copy) or copy.dtype != tensor.dtype:
                return copy
            if int(total(copy)) == int(total(tensor)):
                return copy
            log(f"copy: {tensor.nbytes} bytes {tuple(tensor.shape)} arrived wrong on {copy.device}")
        raise IntegrityError("copy: two copies of the same data arrived wrong")

    torch.Tensor.to = to


class Seals:
    """The sums of tensors that stay on the card, taken when they were made."""

    def __init__(self):
        self.entries = []

    def add(self, name, tensor):
        self.entries.append((name, tensor, total(tensor)))

    def changed(self):
        """The names of the tensors whose sum is no longer the same. Waits for the card once."""
        if not self.entries:
            return []
        now = torch.stack([total(tensor) for _, tensor, _ in self.entries])
        differ = (now != torch.stack([want for *_, want in self.entries])).tolist()
        return [name for (name, *_), bad in zip(self.entries, differ, strict=True) if bad]

    def verify(self, where):
        if names := self.changed():
            log(f"memory: on the card, {where}: {', '.join(names[:8])} changed after loading")
            raise IntegrityError(f"memory: {len(names)} tensors on the card changed ({where})")


class Store:
    """Rows in host memory with a sum for each row, which goes with them to the card and back."""

    def __init__(self):
        self.sums = {}

    def seal(self, name, rows):
        """Take the sums of rows that were made in host memory."""
        self.sums[name] = row_totals(rows)

    def save(self, name, rows, at, value, want=None):
        """Store `value` from the card in `rows[at]`. `want` is its row sums, if they are known."""
        want = row_totals(value).cpu() if want is None else want
        for _ in range(2):
            rows[at] = value.cpu()
            wrong = (row_totals(rows[at]) != want).nonzero().flatten()
            if not len(wrong):
                self.sums[name][at] = want
                return
            log(
                f"copy: {len(wrong)} rows of {name}, the first {at.start + int(wrong[0])}, "
                "differ in host memory from the card"
            )
        raise IntegrityError(f"copy: {name} was stored wrong twice")

    def load(self, name, rows, at, device):
        """`rows[at]` on the card."""
        host, want = rows[at], self.sums[name][at]
        for _ in range(2):
            value = MOVE(host, device)
            wrong = (row_totals(value).cpu() != want).nonzero().flatten()
            if not len(wrong):
                return value
            where = f"{len(wrong)} rows of {name}, the first at {int(wrong[0])} of {len(want)}"
            if bool((row_totals(host) != want).any()):
                log(f"memory: in host memory, {where}, changed after they were stored")
                raise IntegrityError(f"memory: {name} changed in host memory")
            log(f"copy: {where}, arrived wrong on the card; host memory is right")
        raise IntegrityError(f"copy: {name} arrived wrong twice")


@dataclass
class Output:
    """One stream's residual rows after a layer, with what the checks and `Store.save` need."""

    X: torch.Tensor
    sums: torch.Tensor  # host, for each row
    bad: torch.Tensor  # host, for each row
    peaks: tuple  # of the stream's first position and of all others


def inspect(X, before, first, layer):
    """The checks of one stream's rows [first, ...) after `layer`."""
    peak = X.abs().flatten(1).amax(1).float()
    good = X.isfinite().flatten(1).all(1) & (peak <= LIMITS[layer])
    good &= ((before >= 0) & (before <= MIX_LIMIT)).all(1)
    peak, bad = peak.cpu(), ~good.cpu()
    head = 1 if first == 0 else 0
    peaks = tuple(float(p.max()) if len(p) else 0.0 for p in (peak[:head], peak[head:]))
    return Output(X, row_totals(X).cpu(), bad, peaks)


class Repeats:
    """What a run had to repeat, and the largest residuals of each arm and layer, for its result file."""

    def __init__(self):
        self.tiles = 0
        self.largest = {}

    def record(self, arm, layer, peaks):
        old = self.largest.setdefault(arm, {}).get(layer, (0.0, 0.0))
        self.largest[arm][layer] = tuple(map(max, old, peaks))
