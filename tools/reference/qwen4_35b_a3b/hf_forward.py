#!/usr/bin/env python3
"""Layer-streamed Hugging Face reference forward of the Qwen4-35B-A3B text model (CPU).

The model is the unmodified Transformers `Qwen4MoeTextModel` (`modeling_qwen4_moe.py`, eager
attention, no cache), built on the meta device. A forward pre-hook materializes one decoder
layer from the BF16 checkpoint just before it runs and a forward hook releases it afterwards,
so host memory holds one layer, the embedding and the head rather than the 70 GB text model.
The only substitution is storage: the n-gram `nn.Embedding` (one 160M-row table in HF, 128 row
shards in the checkpoint) is replaced by a module that gathers the addressed rows from the
shards; HF's own code still computes every n-gram row id.

`--dtype float32` upcasts every weight and runs the whole model in FP32 (the mathematical
reference); `--dtype bfloat16` is HF's native BF16 execution, residual stream included.

Writes to --out:
  tokens.npy      int32 [S, T] (copy of --tokens)
  residuals.npy   float32 [L, S, T, 4 * hidden]  hyper-connection residual after each layer
  logprobs.npy    float32 [S, T - 1, vocab]      log-softmax of the head at positions 0..T-2
  run.json        provenance and timing
"""

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

PREFIX = "model.language_model."
NGRAM = ".ple.ple_embedding.ngram_embedding."


class Checkpoint:
    """Tensor access by name through the safetensors index; payloads are read on demand."""

    def __init__(self, root: Path):
        self.root = root
        index = json.loads((root / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = index["weight_map"]

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.weight_map if n.startswith(prefix))

    def read(self, name: str) -> torch.Tensor:
        with safe_open(self.root / self.weight_map[name], framework="pt", device="cpu") as fh:
            return fh.get_tensor(name).clone()

    def memmap(self, name: str) -> np.memmap:
        """Read-only BF16 bit-pattern view of one stored tensor."""
        path = self.root / self.weight_map[name]
        with open(path, "rb") as fh:
            header_bytes = struct.unpack("<Q", fh.read(8))[0]
            info = json.loads(fh.read(header_bytes))[name]
        if info["dtype"] != "BF16":
            raise ValueError(f"{name}: expected BF16, got {info['dtype']}")
        begin, _ = info["data_offsets"]
        return np.memmap(
            path,
            dtype=np.uint16,
            mode="r",
            offset=8 + header_bytes + begin,
            shape=tuple(info["shape"]),
        )


class ShardedNgramRows(nn.Module):
    """Row-gathering stand-in for the n-gram `nn.Embedding` over the checkpoint's row shards.

    HF reads `ngram_embedding.weight.device` to place the ids, so an empty `weight` buffer
    carries the device and the run dtype; it is not part of the state dict.
    """

    def __init__(self, ckpt: Checkpoint, layer: int, dtype: torch.dtype):
        super().__init__()
        prefix = f"{PREFIX}layers.{layer}{NGRAM}shard_"
        names = sorted(ckpt.names(prefix), key=lambda n: int(n[len(prefix) :].split(".")[0]))
        self.shards = [ckpt.memmap(n) for n in names]
        self.rows_per_shard, self.width = self.shards[0].shape
        if any(s.shape != self.shards[0].shape for s in self.shards):
            raise ValueError("n-gram shards differ in shape")
        self.register_buffer("weight", torch.empty(0, dtype=dtype), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).numpy()
        if flat.min() < 0 or flat.max() >= self.rows_per_shard * len(self.shards):
            raise IndexError("n-gram row id outside the table")
        shard, local = np.divmod(flat, self.rows_per_shard)
        out = np.empty((flat.size, self.width), dtype=np.uint16)
        for s in np.unique(shard):
            sel = shard == s
            out[sel] = self.shards[int(s)][local[sel]]
        rows = torch.from_numpy(out).view(torch.bfloat16).to(self.weight.dtype)
        return rows.reshape(*ids.shape, self.width)


def load_module(module: nn.Module, ckpt: Checkpoint, prefix: str, dtype: torch.dtype) -> None:
    """Allocate `module` on the CPU and fill every state-dict entry from `prefix`."""
    module.to_empty(device="cpu")
    state = {}
    for name in ckpt.names(prefix):
        if NGRAM + "shard_" in name:
            continue
        tensor = ckpt.read(name)
        state[name[len(prefix) :]] = tensor.to(dtype) if tensor.is_floating_point() else tensor
    missing, unexpected = module.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"{prefix}: missing {missing}, unexpected {unexpected}")


def check_ngram_constants(layer: nn.Module) -> None:
    """The checkpoint's n-gram hash constants must equal the ones HF derives from the config."""
    emb = layer.ple.ple_embedding
    derived = hf._build_layer_multipliers(
        emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed
    )
    if not torch.equal(emb.layer_multipliers, derived):
        raise ValueError("checkpoint layer_multipliers differ from the HF derivation")
    if emb.ngram_heads_vocab_sizes.tolist() != emb.head_vocab_sizes:
        raise ValueError("checkpoint ngram_heads_vocab_sizes differ from the HF derivation")
    if emb.ngram_heads_offsets.tolist() != emb.head_offsets:
        raise ValueError("checkpoint ngram_heads_offsets differ from the HF derivation")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokens", type=Path, required=True, help="int .npy [S, T], T >= 2")
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dtype = getattr(torch, args.dtype)
    tokens = np.load(args.tokens).astype(np.int32)
    if tokens.ndim != 2 or tokens.shape[1] < 2:
        raise ValueError(f"tokens must be [S, T] with T >= 2, got {tokens.shape}")
    S, T = tokens.shape

    ckpt = Checkpoint(args.checkpoint)
    text = json.loads((args.checkpoint / "config.json").read_text())["text_config"]
    config = Qwen4MoeTextConfig(**text)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = hf.Qwen4MoeTextModel(config).to(dtype).eval()
    model.rotary_emb = hf.Qwen4MoeTextRotaryEmbedding(config)
    load_module(model.embed_tokens, ckpt, PREFIX + "embed_tokens.", dtype)
    load_module(model.hyper_connection_mixer, ckpt, PREFIX + "hyper_connection_mixer.", dtype)
    head = ckpt.read("lm_head.weight").to(dtype)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "tokens.npy", tokens)
    width = config.hc_count * config.hidden_size
    residuals = np.lib.format.open_memmap(
        args.out / "residuals.npy",
        mode="w+",
        dtype=np.float32,
        shape=(config.num_hidden_layers, S, T, width),
    )
    layer_seconds = []

    def materialize(index: int):
        def hook(layer, _args, _kwargs):
            start = time.time()
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = ShardedNgramRows(ckpt, index, dtype)
            load_module(layer, ckpt, f"{PREFIX}layers.{index}.", dtype)
            if layer.ple is not None:
                check_ngram_constants(layer)
            layer_seconds.append(time.time() - start)

        return hook

    def release(index: int):
        def hook(layer, _args, _kwargs, output):
            residuals[index] = output.float().numpy()
            layer.to_empty(device="meta")
            print(f"[layer {index:2d}] done", flush=True)

        return hook

    for index, layer in enumerate(model.layers):
        layer.register_forward_pre_hook(materialize(index), with_kwargs=True)
        layer.register_forward_hook(release(index), with_kwargs=True)

    start = time.time()
    with torch.no_grad():
        hidden = model(input_ids=torch.from_numpy(tokens).long(), use_cache=False).last_hidden_state
        residuals.flush()
        logprobs = np.lib.format.open_memmap(
            args.out / "logprobs.npy",
            mode="w+",
            dtype=np.float32,
            shape=(S, T - 1, config.vocab_size),
        )
        for s in range(S):
            logits = nn.functional.linear(hidden[s, :-1], head)
            logprobs[s] = torch.log_softmax(logits.float(), dim=-1).numpy()
        logprobs.flush()
    (args.out / "run.json").write_text(
        json.dumps(
            {
                "source": "transformers Qwen4MoeTextModel, eager attention, layer-streamed",
                "transformers": __import__("transformers").__version__,
                "torch": torch.__version__,
                "dtype": args.dtype,
                "threads": args.threads,
                "tokens_shape": [S, T],
                "seconds": time.time() - start,
                "weight_load_seconds": sum(layer_seconds),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {args.out} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
