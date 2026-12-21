"""Independent CPU clean-pack oracle for the bounded real-record splice test.

The pinned llama-quantize executable defines the IQ fitting recipe. Source slicing, GGUF
staging, importance reduction and the wire-format writer do not use converter code.
"""

import json
import struct
import subprocess

import gguf
import numpy as np

BLOCK_BYTES = {"iq1_m": 56, "iq2_xxs": 66, "iq2_xs": 74, "mxfp4": 136}
PROJECTIONS = {"gate": ("w1", 2304, 5120), "up": ("w3", 2304, 5120), "down": ("w2", 5120, 2304)}


class Checkpoint:
    def __init__(self, root):
        self.root = root
        self.index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.headers = {}

    def tensor(self, name, dtype, shape):
        path = self.root / self.index[name]
        with path.open("rb") as stream:
            if path not in self.headers:
                (length,) = struct.unpack("<Q", stream.read(8))
                self.headers[path] = 8 + length, json.loads(stream.read(length))
            offset, header = self.headers[path]
            t = header[name]
            assert t["dtype"] == dtype and tuple(t["shape"]) == shape
            begin, end = t["data_offsets"]
            stream.seek(offset + begin)
            data = stream.read(end - begin)
        assert len(data) == end - begin
        return data

    def matrix(self, layer, expert, projection):
        tag, rows, cols = PROJECTIONS[projection]
        prefix = f"layers.{layer}.ffn.experts.{expert}.{tag}."
        codes = self.tensor(prefix + "weight", "I8", (rows, cols // 2))
        scales = self.tensor(prefix + "scale", "F8_E8M0", (rows, cols // 32))
        return (
            np.frombuffer(codes, np.uint8).reshape(rows, cols // 32, 16),
            np.frombuffer(scales, np.uint8).reshape(rows, cols // 32),
        )

    def native(self, layer, expert, projection):
        codes, scales = self.matrix(layer, expert, projection)
        return np.concatenate(
            (scales.reshape(codes.shape[0], -1, 8), codes.reshape(codes.shape[0], -1, 128)), axis=-1
        )

    def router(self, layer, ids, part):
        stem = f"layers.{layer}.ffn.gate."
        if part == "gate":
            data, width = self.tensor(stem + "weight", "BF16", (384, 5120)), 10240
        else:
            data, width = self.tensor(stem + "bias", "F32", (384,)), 4
        return b"".join(data[expert * width : (expert + 1) * width] for expert in ids)


def write_gguf(writer, path):
    writer.write_header_to_file(path=path)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()


def weight_header(source):
    """Emit the quantizer's text header directly from 1214 config, without loading a model."""
    cfg = json.loads((source.root / "config.json").read_bytes())["text_config"]
    writer = gguf.GGUFWriter(None, "deepseek41")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_MXFP4_MOE)
    writer.add_expert_count(192)
    writer.add_uint32("deepseek41.expert_gating_func", 4)  # sqrtsoftplus
    writer.add_uint32("deepseek41.hash_layer_count", 0)
    for key, name in {
        "block_count": "num_hidden_layers",
        "context_length": "max_position_embeddings",
        "embedding_length": "hidden_size",
        "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_key_value_heads",
        "attention.key_length": "head_dim",
        "attention.value_length": "head_dim",
        "rope.dimension_count": "qk_rope_head_dim",
        "attention.q_lora_rank": "q_lora_rank",
        "attention.sliding_window": "sliding_window",
        "expert_feed_forward_length": "moe_intermediate_size",
        "expert_used_count": "num_experts_per_tok",
        "expert_shared_count": "n_shared_experts",
        "attention.indexer.head_count": "index_n_heads",
        "attention.indexer.key_length": "index_head_dim",
        "attention.indexer.top_k": "index_topk",
        "attention.output_group_count": "o_groups",
        "attention.output_lora_rank": "o_lora_rank",
        "hyper_connection.count": "hc_mult",
        "hyper_connection.sinkhorn_iterations": "hc_sinkhorn_iters",
    }.items():
        writer.add_uint32("deepseek41." + key, cfg[name])
    for key, name in {
        "attention.layer_norm_rms_epsilon": "rms_norm_eps",
        "expert_weights_scale": "routed_scaling_factor",
        "swiglu_clamp_exp": "swiglu_limit",
        "attention.compress_rope_freq_base": "compress_rope_theta",
        "hyper_connection.epsilon": "hc_eps",
    }.items():
        writer.add_float32("deepseek41." + key, cfg[name])
    writer.add_bool("deepseek41.expert_weights_norm", cfg["norm_topk_prob"])
    for key, name, subtype in (
        ("compress_ratios", "compress_ratios", gguf.GGUFValueType.INT32),
        ("kv_source_layers", "kv_source_layer_ids", gguf.GGUFValueType.UINT32),
        ("indexer.source_layers", "index_source_layer_ids", gguf.GGUFValueType.UINT32),
    ):
        writer.add_key_value(
            "deepseek41.attention." + key, cfg[name], gguf.GGUFValueType.ARRAY, subtype
        )
    return writer


def clean_iq(source, collector, keep, executable, work, layer, expert, pair):
    """Stage all three projections of a record in one independent clean GGUF."""
    raw, importance, encoded = (work / name for name in ("raw.gguf", "importance.gguf", "iq.gguf"))
    weights = weight_header(source)
    stats = gguf.GGUFWriter(None, "imatrix")
    stats.add_array("imatrix.datasets", collector.fields["imatrix.datasets"].contents())
    stats.add_uint32("imatrix.chunk_count", 1)
    stats.add_uint32("imatrix.chunk_size", collector.fields["imatrix.chunk_size"].contents())
    full = {t.name: t.data for t in collector.tensors}
    overrides = []
    for projection in PROJECTIONS:
        codec = pair[projection == "down"].upper()
        name = f"blk.{layer}.ffn_{projection}_exps.weight"
        source_codes, scales = source.matrix(layer, expert, projection)
        # GGUF MXFP4 pairs weight j with weight j+16; safetensors pairs adjacent weights.
        nibbles = np.empty((*scales.shape, 32), np.uint8)
        nibbles[..., ::2], nibbles[..., 1::2] = source_codes % 16, source_codes // 16
        blocks = np.concatenate(
            (scales[..., None], nibbles[..., :16] + 16 * nibbles[..., 16:]), axis=-1
        )
        weights.add_tensor(
            name, blocks.reshape(1, scales.shape[0], -1), raw_dtype=gguf.GGMLQuantizationType.MXFP4
        )
        counts, sums = full[name + ".counts"], full[name + ".in_sum2"]
        total = np.zeros(sums.shape[1], dtype=np.float64)
        n = 0
        own = np.zeros_like(total)
        own_n = 0
        for src, count, square in zip(keep, counts, sums, strict=True):
            total += square
            n += int(count)
            if src == expert:
                own, own_n = square, int(count)
        stats.add_tensor(name + ".in_sum2", np.float32(own + 128 * (total / n)))
        stats.add_tensor(name + ".counts", np.array([own_n + 128], dtype=np.float32))
        overrides.append(f"^{name.replace('.', '[.]')}$={codec}\n")
    write_gguf(weights, raw)
    write_gguf(stats, importance)
    types = work / "types.txt"
    types.write_text("".join(overrides))
    with (work / "quant.log").open("w+") as log:
        result = subprocess.run(
            [
                str(executable),
                "--pure",
                "--allow-requantize",
                "--max-buffer-size",
                "512",
                "--tensor-type-file",
                str(types),
                "--imatrix",
                str(importance),
                str(raw),
                str(encoded),
                "IQ2_XXS",
                "1",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if result.returncode:
            log.seek(0)
            raise ValueError(log.read())
    return {
        t.name.split("_")[1]: t.data.reshape(
            PROJECTIONS[t.name.split("_")[1]][1],
            -1,
            BLOCK_BYTES[pair[t.name.split("_")[1] == "down"]],
        )
        for t in gguf.GGUFReader(encoded).tensors
    }


def clean_plane(codec, first, second=None):
    """Emit Section 8 lane fields as integer words, one vector of chunks at a time."""
    rows, columns, block = first.shape
    if second is None:
        chunks = first.reshape(rows // 16, 16, columns, block).transpose(0, 2, 1, 3)
    else:
        # The low eight rows of each chunk are gate; the high eight are up.
        chunks = np.concatenate(
            (first.reshape(-1, 8, columns, block), second.reshape(-1, 8, columns, block)), axis=1
        ).transpose(0, 2, 1, 3)
    src = chunks.reshape(-1, 16, block)
    out = np.zeros((len(src), 16 * block), dtype=np.uint8)

    def read(row, at, size):
        return src[:, row, at : at + size].view(f"<u{size}").reshape(-1)

    def store(at, size, value):
        out[:, at : at + size] = np.asarray(value, dtype=f"<u{size}").reshape(-1, 1).view(np.uint8)

    for row in range(16):
        group, half = row % 8, row // 8
        if codec == "mxfp4":
            out[:, 2048 + 16 * group + 8 * half : 2056 + 16 * group + 8 * half] = src[:, row, :8]
        elif codec == "iq1_m":
            scale = [read(row, 48 + 2 * w, 2) for w in range(4)]
            store(
                864 + 4 * group + 2 * half,
                2,
                sum((w >> 12) << (4 * j) for j, w in enumerate(scale)),
            )
            # Four 12-bit words are the 48 local-scale bits of one row, in order.
            word = sum((w.astype(np.uint64) & 4095) << (12 * j) for j, w in enumerate(scale))
            for j in range(6):
                out[:, 768 + 12 * group + 6 * half + j] = (word >> (8 * j)) & 255
        else:
            store((1024 if codec == "iq2_xxs" else 1152) + 4 * group + 2 * half, 2, read(row, 0, 2))
        for i in range(8):
            entry = 2 * i + half
            if codec == "iq2_xs":
                out[:, 1024 + 16 * group + 2 * i + half] = src[:, row, 66 + i]
            for t in range(4):
                lane = 4 * group + t
                if codec == "mxfp4":
                    store(
                        512 * (entry // 4) + 16 * lane + 4 * (entry % 4),
                        4,
                        read(row, 8 + 16 * i + 4 * t, 4),
                    )
                elif codec == "iq2_xs":
                    store(
                        512 * (i // 4) + 16 * lane + 2 * (entry % 8),
                        2,
                        read(row, 2 + 8 * i + 2 * t, 2),
                    )
                elif codec == "iq1_m":
                    out[:, 16 * lane + entry] = src[:, row, 4 * i + t]
                    high = (src[:, row, 32 + 2 * i + t // 2] >> (4 * (t % 2))) & 15
                    out[:, 512 + 8 * lane + i] |= high << (4 * half)
                else:
                    out[:, 16 * lane + entry] = src[:, row, 2 + 8 * i + t]
                    signs = read(row, 6 + 8 * i, 4)
                    at = 512 + 16 * lane + 8 * (i // 4)
                    word = out[:, at : at + 8].view("<u8").reshape(-1)
                    word |= ((signs >> (7 * t)) & 127).astype(np.uint64) << (7 * (entry % 8))
                    if t == i // 2:
                        at = 512 + 16 * lane + 8 * (i % 2) + 7
                        out[:, at] |= ((signs >> 28) << (4 * half)).astype(np.uint8)
    return out.tobytes()
