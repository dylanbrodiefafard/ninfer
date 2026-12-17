"""Checkpoint provenance shared by the DeepSeek conversion tools.

The unquantized output norm identifies the two registered releases without an extra artifact
object. The C++ loader uses the same tensor identities and expected Engram source digests.
"""

from __future__ import annotations

import hashlib
import json

from tools.artifact.container import Artifact, ArtifactIdentity, TensorObject

from .inventory import HIDDEN, MODEL_ID, WEIGHTS_ID

OUTPUT_NORM = "text/output_norm"
NORM_IDENTITIES = {
    "106d923ec10eacd33ab35b4c7cc49feca6b3393ec2d1915ae1008ee999c813cf": "1017",
    "c4fee5b978b28fc40f4ab0011a6e65beb293bff966838c32dcf9728575888cd6": "1214",
}
ENGRAM_SOURCE_SHA256 = {
    "1017": "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3",
    "1214": "3cdd2f60798e829eb1c826ed78ce6b93b8406de0c12e3ac6b3649706b673bbe8",
}


def _descriptor(name: str, shape: tuple[int, ...], fmt: str, layout: str, size: int) -> bytes:
    return json.dumps([name, shape, fmt, layout, [[0, size]]], separators=(",", ":")).encode()


def tensor_content_identity(artifact: Artifact, names: tuple[str, ...]) -> str:
    """The container's tensor-sha256-v1 identity for a set of whole tensors."""
    digest = hashlib.sha256()
    for name in sorted(names):
        obj = artifact.find(name)
        if not isinstance(obj, TensorObject):
            raise ValueError(f"{name} is not a tensor")
        digest.update(_descriptor(name, obj.shape, obj.format, obj.layout, obj.bytes))
        digest.update(artifact.payload(obj))
    return "tensor-sha256-v1:" + digest.hexdigest()


def _checkpoint(digest: str) -> str:
    if digest not in NORM_IDENTITIES:
        raise ValueError(f"unrecognized DeepSeek checkpoint provenance: {OUTPUT_NORM} is {digest}")
    return NORM_IDENTITIES[digest]


def artifact_checkpoint(artifact: Artifact) -> str:
    if artifact.identity != ArtifactIdentity(MODEL_ID, WEIGHTS_ID):
        raise ValueError("the artifact must be deepseek-v4.1-flash/gsq-rco-coder")
    return _checkpoint(
        tensor_content_identity(artifact, (OUTPUT_NORM,)).removeprefix("tensor-sha256-v1:")
    )


def gguf_checkpoint(norm: memoryview) -> str:
    digest = hashlib.sha256(
        _descriptor(OUTPUT_NORM, (HIDDEN,), "FP32", "contiguous-le-v1", HIDDEN * 4)
    )
    digest.update(norm)
    return _checkpoint(digest.hexdigest())
