#!/usr/bin/env python3
"""Check that a build has the base build's kernels except the expected changes (CPU only, a minute).

    uniform_kernels.py BASE_BUILD NEW_BUILD
    uniform_kernels.py --5090-digest BUILD

Runs where both build trees and the GPU toolchains are visible. It compares the kernels of the expert, the
partition and the mailbox units on the 5090 and those of every R9700 expert unit. A 5090 kernel must
have a twin with identical instructions. An R9700 kernel must have the same number of every
instruction, since the addresses of tables move. Kernels that only the new build has are listed.

EXPECTED_5090 and EXPECTED_R9700 name the kernels that this build changes: the check of the R9700s'
partial results where the 5090 adds them, the NaN-safe rounding of those results, and the grouping of
mixed calls for one launch. The Op tests cover them.

The second form prints one SHA-256 of the instructions of the 5090's expert kernels, without their
names, which contain a hash of the build.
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
EXPERTS = "src/CMakeFiles/ninfer_ops.dir/ops/launcher/iq_clamped_experts.cu.o"
CUDA_OBJECTS = (
    EXPERTS,
    "src/CMakeFiles/ninfer_ops.dir/ops/launcher/iq_expert_partition.cu.o",
    "src/CMakeFiles/ninfer_core.dir/core/expert_mailbox.cu.o",
)
HIP_OBJECTS = "src/CMakeFiles/ninfer_hip_ops.dir/ops/r9700"
EXPECTED_5090 = re.compile(r"(?<=\d)(pair_mailbox_acquire_join|join_kernel)(?=E)")
EXPECTED_R9700 = re.compile(
    r"(^|::)(down_kernel<.*|mixed_merge_kernel|group_kernel<true>|import_group_kernel<.*, true>)$"
)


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


def check_cuda(base, new):
    failures, expected, total = [], [], 0
    for path in CUDA_OBJECTS:
        old, now = cuda_kernels(base / path), cuda_kernels(new / path)
        if not old or len(old) != len(now):
            failures.append(f"5090 {path}: {len(old)} and {len(now)} kernels")
        twins = {tuple(code) for code in now.values()}
        for name, code in old.items():
            total += 1
            if tuple(code) not in twins:
                found = EXPECTED_5090.search(name)
                (expected if found else failures).append(f"5090 {found[0] if found else name}")
    print(f"5090: {total - len(failures) - len(expected)} of {total} kernels identical")
    print("5090: changed as expected:", ", ".join(expected) or "none")
    return failures


def check_hip(base, new):
    old, now = (
        {
            f"{path.name.split('.')[0]}: {name}": code
            for path in sorted((build / HIP_OBJECTS).glob("iq_clamped_experts_helper*.hip.o"))
            for name, code in hip_kernels(path).items()
        }
        for build in (base, new)
    )
    failures, expected = [], 0
    for name, code in old.items():
        if name not in now:
            failures.append(f"R9700 {name}: missing")
            continue
        a, b = (collections.Counter(line.split()[0] for line in c) for c in (code, now[name]))
        if a != b:
            if EXPECTED_R9700.search(name.split(": ", 1)[1]):
                expected += 1
            else:
                failures.append(f"R9700 {name}: {len(code)} -> {len(now[name])} instructions")
    if not old:
        failures.append("no R9700 kernels found")
    print(f"R9700: {len(old) - len(failures) - expected} of {len(old)} kernels equal")
    print(
        f"R9700: {expected} changed as expected; {len(now.keys() - old.keys())} only in the new build"
    )
    return failures


def cuda_digest(build):
    kernels = ["\n".join(code) for code in cuda_kernels(build / EXPERTS).values()]
    if not kernels:
        raise SystemExit(f"5090 {build / EXPERTS}: no kernels found")
    return hashlib.sha256("\0".join(sorted(kernels)).encode()).hexdigest()


def main():
    if sys.argv[1] == "--5090-digest":
        print(cuda_digest(Path(sys.argv[2])))
        return 0
    base, new = map(Path, sys.argv[1:3])
    failures = check_cuda(base, new) + check_hip(base, new)
    for failure in failures:
        print("CHANGED", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
