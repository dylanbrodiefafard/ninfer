"""PM6 input identities, result contract, and per-pair host admission budget."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path.home() / "ai/deepseek-1214-calib/private/multictx-20261219T2350Z"
BASE = ROOT / "analysis/pm6"
SOURCE = Path("/ssdpool2nvme/local_llm/models/deepseek_v4.1_flash_1214")
PACKS = Path(__file__).resolve().parents[6] / "models/deepseek-1214-packs"
B_RUN = PACKS / "max-1214-protected-03u4n"
W0_RUN = PACKS / "max-1214-protected-03n"
RAISES = {(19, 130), (37, 16), (38, 215), (38, 319)}
DROPS = {(21, 38), (22, 297), (24, 289), (28, 68), (31, 3), (31, 189), (33, 288)}
ARMS = ("full", "cal1", "b", "w0", "raises")
COHORTS = ("loop", "control")
ORDER = (("c6", 75), ("c8", 110), ("c7", 90), ("c6-extra", 75))
METRICS = ["tc", "eos", "target"]
KL = "kl_full_to_arm_nats_per_token"
WINDOW = 32
CHUNK_ROWS = 2048
GIB = 1 << 30
SNAPSHOT_VERSION = 1
SNAPSHOT_TEMP = "checkpoint-image.partial"
# PM6 uses no helper. The 20 GB helper-on floor does not apply.
HOST_FLOOR_BYTES = 45 * 10**9


def load(path):
    return json.loads(path.read_bytes())


def publish(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def weights_binding():
    index = SOURCE / "model.safetensors.index.json"
    shards = sorted(set(load(index)["weight_map"].values()))
    return {
        "source_index": digest(index),
        "tokenizer": digest(SOURCE / "tokenizer.json"),
        "source_shards": {name: stamp(SOURCE / name) for name in shards},
        "packs": {
            arm: {
                "artifact": stamp(run / "step2/superset.ninfer"),
                "keep": digest(run / "step1/keep.json"),
                "swap": digest(run / "step2/swap-receipt.json"),
            }
            for arm, run in (("b", B_RUN), ("w0", W0_RUN))
        },
    }


def panel_input(directory):
    """Bind the prepared cohort metadata and both complete ID files, without returning IDs."""
    path = directory / "panel.json"
    raw = path.read_bytes()
    doc = json.loads(raw)
    (group,) = doc["groups"]
    rows = group["continuations"]
    if (
        group["name"] != directory.name
        or group["replay"] is not True
        or doc["prompt_mode"] != "source-template"
        or doc["criterion"] not in ("line", "paragraph")
        or tuple(s["name"] for s in rows) != COHORTS
        or rows[0]["sample"] == rows[1]["sample"]
    ):
        raise ValueError("wrong PM6 panel")
    tokens = {}
    lengths = []
    for row in rows:
        path = directory / f"{row['name']}.u32"
        length = group["prompt_length"] + doc["onset"] + 1
        if (
            Path(row["path"]) != path
            or row["draw"] != "u4n-decomp"
            or row["length"] != length
            or path.stat().st_size != length * 4
            or len(row["probes"]) != WINDOW
            or [p["pos"] for p in row["probes"]] != list(range(length - WINDOW - 1, length - 1))
        ):
            raise ValueError("wrong PM6 cohort or probe window")
        tokens[row["name"]] = digest(path)
        lengths.append(length)
    return {"manifest": hashlib.sha256(raw).hexdigest(), "ids": tokens}, max(lengths)


def host_budget(rows):
    """Conservative anonymous working set plus headroom, in bytes, for the longer sequence."""
    # The layer-19 fork has eight live paths plus one new BF16 residual. Each path can
    # also retain encoder main (BF16) and keys (FP32) at ratio 2, and int32 top-512.
    residual = rows * 4 * 5120 * 2
    encoder_state = (rows // 2) * (512 * 2 + 128 * 4) + rows * 512 * 4
    enc_peak = 9 * residual + 8 * encoder_state
    # Engram is used before the W0 fork: two FP32 planes at 24 x 256 per position.
    # The page gather and decode are tiled, so page slabs do not scale with context.
    eng_peak = 7 * residual + 6 * encoder_state + 2 * rows * 24 * 256 * 4
    # Five GiB for the 1 GiB source row cache, tiled transfers/page gathers, reader
    # staging (including heads), route/pre arrays and runtime. Six GiB of safety margin.
    return max(HOST_FLOOR_BYTES, max(enc_peak, eng_peak) + (5 + 6) * GIB)


def checkpoint_path(directory, next_layer):
    return directory / f"checkpoint-{next_layer:02d}.pt"


def checkpoint_info(directory, binding):
    """Only a published, unchanged image can advance a panel's layer frontier."""
    try:
        saved = load(directory / "checkpoint.json")
        layer = saved["next_layer"]
        if (
            saved["version"] == SNAPSHOT_VERSION
            and saved["binding"] == binding
            and type(layer) is int
            and 0 < layer < 40
            and stamp(checkpoint_path(directory, layer)) == saved["image"]
        ):
            return saved
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        pass
    return None


def discard_checkpoints(directory, keep=None):
    if keep is None:
        (directory / "checkpoint.json").unlink(missing_ok=True)
    (directory / SNAPSHOT_TEMP).unlink(missing_ok=True)
    for layer in range(1, 40):
        if layer != keep:
            checkpoint_path(directory, layer).unlink(missing_ok=True)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def layer_complete(layer, index):
    if layer["layer"] != index or set(layer["arms"]) != set(ARMS[1:]):
        return False
    for arm in layer["arms"].values():
        if not all(
            finite(arm[k]) for k in ("residual_rel_rms", "premix_rel_rms", "missed_route_mass")
        ):
            return False
        for expert, record in arm["records"].items():
            if not 0 <= int(expert) < 384 or record["kind"] not in (
                "src",
                "native",
                "iq",
                "pruned",
            ):
                return False
            if not all(finite(x) for k, x in record.items() if k != "kind"):
                return False
    return True


def completed(directory, binding):
    """Return only a complete result for the current panel, weights and metric schema."""
    try:
        result = load(directory / "result.json")
        if (
            result["binding"] != binding
            or result["metrics"] != METRICS
            or not finite(result["seconds"])
            or set(result["values"]) != set(COHORTS)
        ):
            return None
        for cohort in result["values"].values():
            terms, kl, layers = (cohort[k] for k in ("terms", KL, "layers"))
            if set(terms) != set(ARMS) or set(kl) != set(ARMS) or len(layers) != 40:
                return None
            for arm in ARMS:
                if (
                    len(terms[arm]) != WINDOW
                    or any(
                        len(row) != len(METRICS) or not all(map(finite, row)) for row in terms[arm]
                    )
                    or len(kl[arm]) != WINDOW
                    or not all(map(finite, kl[arm]))
                ):
                    return None
            if not all(layer_complete(layer, i) for i, layer in enumerate(layers)):
                return None
        return result
    except (FileNotFoundError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
        return None
