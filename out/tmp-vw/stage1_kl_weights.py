"""Bridge the selected .ninfer weight bytes to the layer-streamed native KL reference."""

from types import SimpleNamespace

import numpy as np
import torch
from iq_bank_decode import decode_bank
from tools.reference.deepseek_v4_1_flash.measure_forward import LayerWeights
from tools.reference.deepseek_v4_1_flash.measure_weights import ROUTER, SOURCE_EXPERTS, source_name

from tools.artifact.geometry import TILE_ROWS
from tools.artifact.layouts import dequantize_row_split
from tools.convert.deepseek_v4_1_flash.inventory import EXPERTS, build_plan, expected_gguf_tensors
from tools.convert.deepseek_v4_1_flash.profiles import layer_prefix, native_ids
from tools.reference.deepseek_v4_1_flash import codecs


def _gate_up_tiles(data):
    # Each 16-row tile stores eight gate rows followed by eight up rows.
    records, rows, k_blocks, block_bytes = data.shape
    return data.view(records, rows // TILE_ROWS, 2, TILE_ROWS // 2, k_blocks, block_bytes)


class PackedWeights:
    def __init__(self, artifact, source, keep, profile):
        self.artifact, self.source, self.keep = artifact, source, keep
        self.profile = profile
        self.names = {}
        self.model = SimpleNamespace(tensors={})
        expected = expected_gguf_tensors()
        for item in build_plan(artifact.find("frontend/bpe_vocabulary.json").bytes):
            if len(item.sources) == 1 and item.sources[0] in expected:
                name = item.sources[0]
                self.names[name] = item.spec.name
                kind, ne = expected[name]
                self.model.tensors[name] = SimpleNamespace(ne=ne, type_name=kind)
        for layer in range(len(keep)):
            pre = f"blk.{layer}."
            self.model.tensors[pre + ROUTER[2]] = SimpleNamespace(ne=(SOURCE_EXPERTS,))
            for suffix, part in zip(ROUTER[:2], ("gate", "bias"), strict=True):
                self.names[pre + suffix] = layer_prefix(layer) + f"router/{profile.name}/" + part

    def rows(self, name, rows, device):
        obj = self.artifact.find(self.names[name])
        with self.artifact.payload(obj) as raw:
            if obj.format == "BF16":
                selected = np.frombuffer(raw, "<i2").reshape(obj.shape)[rows].copy()
                return torch.from_numpy(selected).view(torch.bfloat16).to(device, torch.float32)
            if obj.format != "GGML_Q5_K":
                raise ValueError(f"unhandled KL row encoding: {obj.name}")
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
            ids = self.keep[int(layer)]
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

    def _decode_bank(self, obj, device):
        count, n, k = obj.shape
        with self.artifact.payload(obj) as raw:
            # Give Torch writable, owning storage rather than a view of the read-only mapping.
            host = torch.from_numpy(np.frombuffer(raw, np.uint8).copy()).view(count, -1)
        return decode_bank(host.to(device, non_blocking=True), obj.format, n, k)

    def native(self, layer, device):
        ids = native_ids(self.artifact, layer, self.profile)
        if not ids:
            return None
        prefix = layer_prefix(layer) + self.profile.extra_path + "native/"
        planes = []

        def split(data, rows):
            # A segment stores eight UE8M0 scales before its 128 E2M1 code bytes.
            return (
                data[..., 8:].reshape(len(ids), rows, -1),
                data[..., :8].reshape(len(ids), rows, -1),
            )

        gate_up = self._decode_bank(self.artifact.find(prefix + "gate_up"), device)
        n = gate_up.shape[1]
        tiles = _gate_up_tiles(gate_up)
        planes.extend(split(tiles[:, :, p], n // 2) for p in (0, 1))
        del gate_up, tiles
        down = self._decode_bank(self.artifact.find(prefix + "down"), device)
        planes.append(split(down, down.shape[1]))
        index = torch.full((SOURCE_EXPERTS,), -1, dtype=torch.int32, device=device)
        index[ids] = torch.arange(len(ids), dtype=torch.int32, device=device)
        return index, planes

    def _place_iq_bank(self, obj, part, ids, device, outputs=None):
        data = self._decode_bank(obj, device)
        projections = _gate_up_tiles(data).unbind(2) if part == "gate_up" else (data,)
        if outputs is None:
            outputs = [
                torch.zeros((SOURCE_EXPERTS, *view.shape[1:]), dtype=torch.uint8, device=device)
                for view in projections
            ]
        for out, view in zip(outputs, projections, strict=True):
            out.index_copy_(0, ids, view)
        return outputs

    def experts(self, layer, device):
        pre = layer_prefix(layer)
        with self.artifact.payload(pre + f"router/{self.profile.name}/rows") as raw:
            rows = np.frombuffer(raw, "<i4").reshape(-1, 3).copy()
        if rows[:, 0].tolist() != self.keep[layer]:
            raise ValueError("candidate router order differs from the audited keep")

        native = set(native_ids(self.artifact, layer, self.profile))
        core = rows[rows[:, 1] < EXPERTS]
        core_ids = torch.as_tensor(core[core[:, 1].argsort(), 0], device=device, dtype=torch.long)
        extra_ids = [int(i) for i, slot, _ in rows if slot >= EXPERTS and i not in native]
        extra = torch.tensor(extra_ids, device=device) if extra_ids else None

        # Keep slots indexed by native ID for the existing ExpertDecode/gather_experts path.
        projections = []
        for part in ("gate_up", "down"):
            obj = self.artifact.find(pre + "routed_experts/" + part)
            outputs = self._place_iq_bank(obj, part, core_ids, device)
            if extra is not None:
                obj_extra = self.artifact.find(pre + self.profile.extra_path + part)
                self._place_iq_bank(obj_extra, part, extra, device, outputs)
            n, k = obj.shape[-2:]
            info = SimpleNamespace(
                ne=(k, n // len(outputs), SOURCE_EXPERTS),
                type_name=obj.format.removeprefix("GGML_"),
            )
            projections.extend((out.flatten(1), info) for out in outputs)
        return projections


class PackedLayerWeights(LayerWeights):
    """Resolve quantized and source-precision rows in one native-ID-indexed reference bank."""

    def __init__(self, source, quant, layer, keep, full, device, decode, *, promoted=None):
        super().__init__(source, quant, layer, keep, full, device, decode)
        self.native_bank = promoted.native(layer, device) if promoted is not None else None
        if self.native_bank is not None:
            self.promoted_bank = dict.fromkeys(range(3))
        if self.native_bank is not None and keep != list(range(SOURCE_EXPERTS)):
            raise ValueError("mixed precision reference requires native expert indices")

    def promoted_expert(self, projection, slots):
        weights = self.experts(projection, slots, True)
        index, planes = self.native_bank
        ids = index[slots]
        take = ids >= 0
        if take.any():
            data, scales = planes[projection]
            weights[take] = self.decode.mxfp4(data[ids[take]], scales[ids[take]])
        return weights.transpose(1, 2)
