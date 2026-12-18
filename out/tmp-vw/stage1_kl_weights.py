"""Bridge the selected .ninfer weight bytes to the layer-streamed native KL reference."""

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch
from tools.reference.deepseek_v4_1_flash.measure_weights import ROUTER, SOURCE_EXPERTS, source_name

from tools.artifact.ggml_layouts import decode_iq_lane_tiles_plane
from tools.artifact.layouts import dequantize_row_split
from tools.convert.deepseek_v4_1_flash.inventory import EXPERTS, build_plan, expected_gguf_tensors
from tools.convert.deepseek_v4_1_flash.profiles import layer_prefix
from tools.reference.deepseek_v4_1_flash import codecs


class PackedWeights:
    def __init__(self, artifact, source, code_keep):
        self.artifact, self.source, self.code_keep = artifact, source, code_keep
        self.names = {}
        self.model = SimpleNamespace(tensors={})
        expected = expected_gguf_tensors()
        for item in build_plan(artifact.find("frontend/bpe_vocabulary.json").bytes):
            if len(item.sources) == 1 and item.sources[0] in expected:
                name = item.sources[0]
                self.names[name] = item.spec.name
                kind, ne = expected[name]
                self.model.tensors[name] = SimpleNamespace(ne=ne, type_name=kind)
        for layer in range(len(code_keep)):
            pre = f"blk.{layer}."
            self.model.tensors[pre + ROUTER[2]] = SimpleNamespace(ne=(SOURCE_EXPERTS,))
            for suffix, part in zip(ROUTER[:2], ("gate", "bias"), strict=True):
                self.names[pre + suffix] = layer_prefix(layer) + "router/code/" + part

    def rows(self, name, rows, device):
        obj = self.artifact.find(self.names[name])
        with self.artifact.payload(obj) as raw:
            encoded = np.frombuffer(raw, np.uint8).reshape(obj.shape[0], -1)[rows].copy()
        return torch.from_numpy(codecs.decode("Q5_K", encoded).reshape(-1, obj.shape[-1])).to(
            device
        )

    def dense(self, name, device, dtype=torch.float32):
        _, layer, suffix = name.split(".", 2) if name.startswith("blk.") else (None, None, None)
        if suffix in ROUTER:
            # The shared bank is indexed by native expert ID. The route lists restrict each arm
            # to its packed rows. Fill unused router rows from source for the bank's slice check;
            # bias_vl is not stored or used by the text model.
            weight = self.source.weight(source_name(name), device).to(dtype=dtype)
            if suffix == ROUTER[2]:
                return weight
            ids = self.code_keep[int(layer)]
            obj = self.artifact.find(self.names[name])
            bits = "<i2" if suffix == ROUTER[0] else "<f4"
            with self.artifact.payload(obj) as raw:
                rows = np.frombuffer(raw, bits).reshape(obj.shape)[: len(ids)].copy()
            values = torch.from_numpy(rows)
            if suffix == ROUTER[0]:
                values = values.view(torch.bfloat16)
            weight = weight.clone()
            weight[ids] = values.to(device=device, dtype=dtype)
            return weight
        obj = self.artifact.find(self.names[name])
        shape = tuple(reversed(self.model.tensors[name].ne))
        with self.artifact.payload(obj) as raw:
            if obj.format == "W8G32_F16S":
                return dequantize_row_split(bytes(raw), obj.format, obj.shape, device=device).to(
                    dtype
                )
            if obj.format == "GGML_Q5_K":
                cols = shape[-1]
                encoded = np.frombuffer(raw, np.uint8).reshape(-1, cols // 256 * 176)
                out = torch.empty((encoded.shape[0], cols), dtype=dtype)
                for start in range(0, len(encoded), 512):
                    blocks = encoded[start : start + 512]
                    out[start : start + len(blocks)].copy_(
                        torch.from_numpy(codecs.decode("Q5_K", blocks).reshape(-1, cols))
                    )
                del blocks, encoded
                return out.reshape(shape).to(device)
            if obj.format == "BF16":
                values = torch.from_numpy(np.frombuffer(raw, "<i2").copy()).view(torch.bfloat16)
            elif obj.format == "FP32":
                values = torch.from_numpy(np.frombuffer(raw, "<f4").copy())
            else:
                raise ValueError(f"unhandled KL weight encoding: {obj.name}")
        return values.reshape(obj.shape)[: shape[0]].reshape(shape).to(device=device, dtype=dtype)

    def experts(self, layer, device):
        pre = layer_prefix(layer)
        with ExitStack() as stack:
            with self.artifact.payload(pre + "router/code/rows") as raw:
                rows = np.frombuffer(raw, "<i4").reshape(-1, 3).copy()
            if rows[:, 0].tolist() != self.code_keep[layer]:
                raise ValueError("code router order differs from the audited keep")

            def get(part):
                name = pre + "routed_experts/" + part
                obj = self.artifact.find(name)
                core = stack.enter_context(self.artifact.payload(obj))
                extra = stack.enter_context(
                    self.artifact.payload(pre + "routed_experts/extra/" + part)
                )
                size = obj.bytes // EXPERTS
                n, k = obj.shape[-2:]
                fmt = obj.format.removeprefix("GGML_")
                return core, extra, size, n, k, fmt

            def plane(storage, slot):
                core, extra, size, n, k, fmt = storage
                bank, i = (core, slot) if slot < EXPERTS else (extra, slot - EXPERTS)
                with bank[i * size : (i + 1) * size] as record:
                    return decode_iq_lane_tiles_plane(np.frombuffer(record, np.uint8), fmt, n, k)

            gu, down = get("gate_up"), get("down")
            # Both profile routers address the same packed records by native ID. Rows outside
            # code are never selected by either profile.
            gate = np.zeros((SOURCE_EXPERTS, gu[2] // 2), np.uint8)
            up = np.zeros_like(gate)
            dw = np.zeros((SOURCE_EXPERTS, down[2]), np.uint8)
            for i, slot, _ in rows:
                packed = plane(gu, slot).reshape(-1, 2, 8, gu[4] // 256, codecs.BLOCK[gu[5]][0])
                gate[i] = packed[:, 0].reshape(-1)
                up[i] = packed[:, 1].reshape(-1)
                dw[i] = plane(down, slot).reshape(-1)
            return [
                (
                    torch.from_numpy(data).to(device),
                    SimpleNamespace(ne=(k, n, SOURCE_EXPERTS), type_name=fmt),
                )
                for data, (k, n, fmt) in zip(
                    (gate, up, dw),
                    (
                        (gu[4], gu[3] // 2, gu[5]),
                        (gu[4], gu[3] // 2, gu[5]),
                        (down[4], down[3], down[5]),
                    ),
                    strict=True,
                )
            ]
