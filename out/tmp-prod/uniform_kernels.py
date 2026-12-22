#!/usr/bin/env python3
"""Check that uniform packs run the base build's kernel instructions (CPU only, about a minute).

    uniform_kernels.py BASE_BUILD NEW_BUILD
    uniform_kernels.py --r9700-digest BUILD
    uniform_kernels.py --5090-digest BUILD

Runs where both build trees and the GPU toolchains are visible. The kernels of a uniform pack are the
ones the base build has. On the 5090 each must have a twin with identical instructions, or a
counterpart that adds at most a few and is then listed. On the R9700 its counterpart (template
argument `Mixed` false) may differ only by a few scheduling instructions: the larger kernel-argument
struct reorders some scalar loads.

The 5090's changed decode kernels are counted but not judged: their activation loads advance by a stride, which
changes registers and spills in all of them. The Op tests of the new build and whole-model logits
against the base build cover them. The same holds for the R9700's changed projection kernels of IQ1_M,
IQ2_XXS, IQ2_XS and MXB3, which group their table reads; every other R9700 kernel is judged.

The second form prints one SHA-256 of the instructions, with operands, of every R9700 expert kernel,
so that test results of one build can be tied to another. The third does so for the 5090's kernels that
the first form reads; it leaves out their names, which contain a hash of the build.
"""

import collections
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROCM = Path("/opt/rocm/core-10.0/lib/llvm/bin")
CUDA = Path("/usr/local/cuda/bin")
CUDA_OBJECTS = (
    "src/CMakeFiles/ninfer_ops.dir/ops/launcher/iq_clamped_experts.cu.o",
    "src/CMakeFiles/ninfer_ops.dir/ops/launcher/iq_expert_partition.cu.o",
    "src/CMakeFiles/ninfer_core.dir/core/expert_mailbox.cu.o",
)
HIP_OBJECTS = "src/CMakeFiles/ninfer_hip_ops.dir/ops/r9700"
# The homogeneous, the mixed, the VQ4B6 and the VQ4B7 kernels.
HIP_OBJECT_COUNT = 4
HIP_OBJECT = f"{HIP_OBJECTS}/iq_clamped_experts_helper.hip.o"
# The base has 64 gfx1201 kernels here, the largest of about 7,500 instructions.
MAX_LENGTH_CHANGE = 6
# decode_warp_tile's kernels.
REWRITTEN = re.compile("iq_(gate_up|down)_decode_kernel")
# The R9700 projection kernels of IQ1_M, IQ2_XXS, IQ2_XS and MXB3, by their IqExpertCodec values.
HIP_REWRITTEN = re.compile(r"(gate_up|down)_kernel<\(ninfer::ops::IqExpertCodec\)[0124],")
# The partition and mailbox kernels take a larger argument struct on the 5090 as well.
MAX_CUDA_GROWTH = 4
# Instructions that carry a kernel's work: weight and activation access, products and sums.
WORK = re.compile(r"^(global_|scratch_|buffer_|v_dot|v_wmma|v_perm|ds_store|ds_load_b(64|96|128))")


def output(*argv, text=None):
    return subprocess.run(
        [str(a) for a in argv], check=True, capture_output=True, text=True, input=text
    ).stdout


def demangle(names, tool):
    names = list(names)
    return dict(zip(names, output(tool, text="\n".join(names)).splitlines(), strict=True))


def cuda_kernels(path):
    kernels, name = {}, None
    for line in output(CUDA / "cuobjdump", "-sass", path).splitlines():
        if found := re.search(r"Function : (\S+)", line):
            name = found[1]
            kernels[name] = []
        elif name and (found := re.match(r"\s*/\*[0-9a-f]+\*/\s+(.*?;)", line)):
            kernels[name].append(re.sub(r"\s+", " ", found[1]))
    return kernels


def hip_disassembly(path):
    with tempfile.TemporaryDirectory() as scratch:
        bundle, code = Path(scratch, "bundle"), Path(scratch, "code")
        output(ROCM / "llvm-objcopy", "--dump-section", f".hip_fatbin={bundle}", path, os.devnull)
        bundler = (ROCM / "clang-offload-bundler", "--type=o", f"--input={bundle}")
        (target,) = (t for t in output(*bundler, "--list").split() if "amdgcn" in t)
        output(*bundler, "--unbundle", f"--targets={target}", f"--output={code}")
        text = output(ROCM / "llvm-objdump", "-d", "--no-show-raw-insn", "--no-leading-addr", code)
    return text


def hip_kernels(path):
    """The instruction lines of each kernel, without addresses and symbols of the build tree."""
    kernels, name = {}, None
    for line in hip_disassembly(path).splitlines():
        if found := re.match(r"^(?:[0-9a-f]+ )?<(.*)>:", line):
            name = found[1]
            kernels[name] = []
        elif name and line.strip():
            kernels[name].append(re.sub(r"<.*?>|//.*", "", line).strip())
    names = demangle(kernels, "c++filt")
    return {
        re.sub(
            r"^void |\(ninfer::(ops::\(anonymous namespace\)::Params|ExpertMailboxView).*", "", full
        ): kernels[raw]
        for raw, full in names.items()
        if "_kernel" in full
    }


def cuda_operations(code):
    """Opcode counts without predicates, modifiers and the padding after the last branch."""
    words = (line.split() for line in code)
    names = (w[1] if w[0].startswith("@") else w[0] for w in words)
    counts = collections.Counter(name.split(".")[0].rstrip(";") for name in names)
    del counts["NOP"]
    return counts


def check_cuda(base, new):
    failures, total, identical, rewritten = [], 0, 0, 0
    for path in CUDA_OBJECTS:
        old, now = cuda_kernels(base / path), cuda_kernels(new / path)
        if not old or not now:
            failures.append(f"5090 {path}: no kernels found")
            continue
        twins = {tuple(code) for code in now.values()}
        counts = [cuda_operations(code) for code in now.values()]
        for name, code in old.items():
            total += 1
            if tuple(code) in twins:
                identical += 1
                continue
            before = cuda_operations(code)
            if REWRITTEN.search(name):
                rewritten += 1
                continue
            nearest = min(counts, key=lambda c: ((c - before) + (before - c)).total())
            growth = nearest - before
            label = re.sub(r".*_cu_[0-9a-f]{8}", "", name)[:70]
            if growth.total() > MAX_CUDA_GROWTH:
                failures.append(
                    f"5090 {label}: {before.total()} instructions, added {dict(growth)}"
                )
            else:
                print(f"  5090 {label}: {before.total()} -> {nearest.total()} instructions")
    print(
        f"5090: {identical} of {total} base kernels have an identical twin; {rewritten} decode "
        "kernels are rewritten and need the Op tests"
    )
    return failures


def check_hip(base, new):
    old, new = hip_kernels(base / HIP_OBJECT), hip_kernels(new / HIP_OBJECT)
    failures, same, rewritten = [], 0, 0
    for name, code in old.items():
        uniform = f"{name[:-1]}, false>" if name.endswith(">") else f"{name}<false>"
        other = new.get(uniform, new.get(name))
        if other is None:
            failures.append(f"R9700 {name}: missing")
            continue
        if HIP_REWRITTEN.search(name):
            rewritten += 1
            continue
        a, b = (collections.Counter(line.split()[0] for line in c) for c in (code, other))
        work = {
            op: b[op] - a[op] for op in a.keys() | b.keys() if a[op] != b[op] and WORK.match(op)
        }
        same += a == b
        if work or abs(len(other) - len(code)) > MAX_LENGTH_CHANGE:
            failures.append(f"R9700 {name}: {len(code)} -> {len(other)} instructions, work {work}")
    print(
        f"R9700: {len(old) - len(failures) - rewritten} of {len(old)} base kernels match, {same} "
        f"exactly; {rewritten} projection kernels are rewritten and need the Op tests"
    )
    if not old:
        failures.append("no R9700 kernels found")
    return failures


def r9700_digest(build):
    objects = sorted((build / HIP_OBJECTS).glob("iq_clamped_experts_helper*.hip.o"))
    if len(objects) != HIP_OBJECT_COUNT:
        raise SystemExit(f"{build} has {len(objects)} R9700 expert objects, not {HIP_OBJECT_COUNT}")
    kernels = [
        "\n".join([name, *code]) for path in objects for name, code in hip_kernels(path).items()
    ]
    return hashlib.sha256("\0".join(sorted(kernels)).encode()).hexdigest()


def cuda_digest(build):
    kernels = []
    for path in CUDA_OBJECTS:
        found = cuda_kernels(build / path)
        if not found:
            raise SystemExit(f"5090 {build / path}: no kernels found")
        kernels += ["\n".join([path, *code]) for code in found.values()]
    return hashlib.sha256("\0".join(sorted(kernels)).encode()).hexdigest()


def main():
    if sys.argv[1] == "--5090-digest":
        print(cuda_digest(Path(sys.argv[2])))
        return 0
    if sys.argv[1] == "--r9700-digest":
        print(r9700_digest(Path(sys.argv[2])))
        return 0
    base, new = map(Path, sys.argv[1:3])
    failures = check_cuda(base, new) + check_hip(base, new)
    for failure in failures:
        print("CHANGED", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
