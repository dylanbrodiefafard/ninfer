"""CPU delta publication and exact comparison of all retained bytes."""

import subprocess
import sys
from pathlib import Path

from stage1 import BASE, KEEP, MANIFEST, SOURCE, require

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import base_specs
from tools.convert.deepseek_v4_1_flash.profiles import (
    CODE,
    CODE_WIDTHS,
    core_keep,
    object_spec,
    profile_specs,
    read_keep,
    validate_profile_directory,
)


def preflight():
    with Artifact.open(BASE) as artifact:
        base_specs(artifact)
        core = core_keep(artifact)
    code = read_keep(KEEP, CODE)
    require(
        all(set(a) <= set(b) for a, b in zip(core, code, strict=True)),
        "code keep does not contain the cal1 core",
    )


def main(audit, cal, work):
    output = work / "superset.ninfer"
    subprocess.run(
        [
            "nice",
            "-n",
            "19",
            sys.executable,
            "-m",
            "tools.convert.deepseek_v4_1_flash.pack_1214_delta",
            "--base",
            BASE,
            "--source",
            SOURCE,
            "--keep",
            KEEP,
            "--manifest",
            MANIFEST,
            "--audit-receipt",
            audit,
            "--collection",
            cal,
            "--out",
            output,
            "--threads",
            "8",
        ],
        check=True,
    )
    with Artifact.open(BASE) as base, Artifact.open(output) as superset:
        validate_profile_directory(superset)
        extras = sum(
            superset.find(spec.name).bytes
            for layer in range(40)
            for spec in profile_specs(layer, CODE, CODE_WIDTHS[layer])[4:]
        )
        require(extras == 1_499_996_160, "wrong code expert byte total")
        require(
            len(superset.objects)
            == len(base.objects)
            + sum(
                len(profile_specs(layer, CODE, width)) for layer, width in enumerate(CODE_WIDTHS)
            ),
            "unexpected superset inventory",
        )
        for obj in base.objects:
            other = superset.find(obj.name)
            require(
                other is not None
                and object_spec(obj) == object_spec(other)
                and obj.bytes == other.bytes,
                f"retained descriptor differs: {obj.name}",
            )
            with base.payload(obj) as left, superset.payload(other) as right:
                for start in range(0, obj.bytes, 16 << 20):
                    end = start + (16 << 20)
                    require(left[start:end] == right[start:end], obj.name)
            (work / "heartbeat").touch()
        print(
            f"{len(base.objects)} retained payloads exact; {extras} code expert bytes", flush=True
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        preflight()
    else:
        main(*map(Path, sys.argv[1:]))
