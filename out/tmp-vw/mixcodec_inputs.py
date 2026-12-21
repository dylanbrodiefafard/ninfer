"""CPU-side assembly and evidence sealing for the mixed-codec qualification."""

import argparse
import hashlib
import json
import os
import subprocess as sp
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from mixcodec_qual import (
    KV,
    PROFILES,
    TARGET,
    TEST,
    file_identity,
    load,
    require,
    sha,
    stamp,
    write,
)

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash.inventory import LAYERS

# Pin the 03n receipt itself; its artifact SHA alone does not authenticate its verdict chain.
W0_PACK_DIGEST_SHA = "dc40dbd670c5bbad3f80629348c0b6f872e9c7d524c87ff4099345ba0f0e5038"
# The adopted 02 collection seal binds the worker receipt and thus its canonical fit receipt.
W0_COLLECTION_SEAL_SHA = "b5f7a930010554d0ff05ab14dfd08269111f0bc0abbf05893955ad0585fe43f6"
W0_SHA = "bd0ddde7887d21fffd0e1258ccf4f1a9a796b893f87494d2c7e9c05e013e0941"
BASE = "7a2ac0d939ab39426c5922b2adceb0ead9b8a206"
REVIEWED = "d114dfcf2b5f7e4157a632b22f7a42758edade69"
ROLES = {
    "cuda_uuid": "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810",
    "hot": {"pci": "0000:03:00.0", "uuid": "GPU-61cf1f37e8b26ed6"},
    "cold": {"pci": "0000:16:00.0", "uuid": "GPU-c2146e1b61370523"},
}


def describe(path, *, digest=False):
    path = path.resolve(strict=True)
    result = {"path": str(path), "stat": stamp(path)}
    if digest:
        result["sha256"] = sha(path)
        require(result["stat"] == stamp(path), f"file changed during digest: {path}")
    return result


@dataclass(frozen=True)
class SealedW0:
    path: Path
    incarnation: tuple[int, ...]

    @contextmanager
    def open(self):
        """Expose the mapped donor only while its descriptor matches the 03n seal."""
        with Artifact.open(self.path) as artifact:
            require(self.matches(artifact), "opened W0 differs from the sealed 03n artifact")
            yield artifact
            require(self.matches(artifact), "opened W0 changed during use")

    def matches(self, artifact):
        return tuple(file_identity(os.fstat(artifact.fileno()))) == self.incarnation


def sealed_json(path, expected):
    """Parse the exact bytes verified against an independently supplied digest."""
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"{path}: audited digest mismatch")
    return json.loads(data)


def binding(root):
    artifact = root / "step2/superset.ninfer"
    freeze_path = root / "step1/freeze.json"
    digest = sealed_json(root / "step2/pack-digest.json", W0_PACK_DIGEST_SHA)
    verdict_bytes = (root / "step2/verdict").read_bytes()
    verdict = json.loads(verdict_bytes)
    snapshot = file_identity(artifact.stat())
    require(
        digest["sha256"] == W0_SHA
        and digest["artifact"] == snapshot
        and digest["verdict_sha256"] == hashlib.sha256(verdict_bytes).hexdigest()
        and verdict["status"] == "PASS"
        and verdict["supervised"] is True
        and verdict["artifact"] == snapshot,
        "03n W0 receipt mismatch",
    )
    swap = (root / "step2/swap-receipt.json").read_bytes()
    swap_sha = hashlib.sha256(swap).hexdigest()
    require(swap_sha == verdict["swap"]["receipt_sha256"], "W0 swap receipt mismatch")
    receipt = json.loads(swap)
    freeze_bytes = freeze_path.read_bytes()
    freeze_sha = hashlib.sha256(freeze_bytes).hexdigest()
    require(
        receipt["inputs"]["freeze/freeze.json"] == verdict["freeze_sha256"] == freeze_sha
        and receipt["collection"]["imatrix_sha256"] == verdict["importance"]["imatrix_sha256"],
        "W0 freeze or collection mismatch",
    )
    freeze = json.loads(freeze_bytes)
    screen = sealed_json(root / "step0/screen.json", freeze["screen_sha256"])
    protected_sha = screen["ablation"]["inputs"]["PROTECTED.json"]
    protected = sealed_json(root / "step1/protected.json", protected_sha)["kept_experts"]
    require(
        protected.keys() == {str(layer) for layer in range(LAYERS)}, "wrong protected inventory"
    )
    return (
        SealedW0(artifact, tuple(snapshot)),
        {(int(layer), i) for layer, ids in protected.items() for i in ids},
        freeze,
        {
            "w0_sha256": W0_SHA,
            "w0_pack_digest_sha256": W0_PACK_DIGEST_SHA,
            "w0_swap_receipt_sha256": swap_sha,
            "w0_collection": receipt["collection"],
            "w0_collection_seal_sha256": W0_COLLECTION_SEAL_SHA,
            "selection_policy": {
                "freeze_sha256": freeze_sha,
                "screen_sha256": freeze["screen_sha256"],
                "protected_sha256": protected_sha,
            },
        },
    )


def baseline(source, reviewed):
    """Add exact map readback and widen only the DSpark diagnostic parser on the legacy tree."""
    path = source / "tools/parity/deepseek_v4_1_flash"
    dspark = path / "dspark.cpp"
    before = dspark.read_text()
    guard = '(o.expert_profile != "cal1" && o.expert_profile != "code")'
    require(before.count(guard) == 1, "unexpected incumbent parser")
    dspark.write_text(
        before.replace(
            guard,
            '(o.expert_profile != "cal1" && o.expert_profile != "code" &&\n'
            '             o.expert_profile != "decomp" && !o.expert_profile.empty())',
        )
    )
    p5 = path / "p5.cpp"
    before = p5.read_text()
    current = (reviewed / p5.relative_to(source)).read_text()
    lookup = current[
        current.index("std::vector<std::int32_t> source_ids(") : current.index(
            "int run(const Options& o)"
        )
    ]
    map_output = current[
        current.index("    if (!o.map_out.empty()) {\n        const auto& plan") : current.index(
            '    nlohmann::json summary;\n    summary["kv_capacity_pages"]'
        )
    ]
    for key, new in (
        ("    fs::path logit_output;", "    fs::path logit_output, map_out;"),
        (
            '        } else if (a == "--logit-output") {',
            (
                '        } else if (a == "--expert-map-out") {\n            o.map_out = take();\n'
                '        } else if (a == "--logit-output") {'
            ),
        ),
        ("int run(const Options& o)", lookup + "int run(const Options& o)"),
        (
            '    nlohmann::json summary;\n    summary["expert_profile"]',
            map_output
            + '    nlohmann::json summary;\n    summary["kv_capacity_pages"] = options.kv_capacity_pages;\n'
            '    summary["expert_profile"]',
        ),
    ):
        require(before.count(key) == 1, f"unexpected incumbent P5: {key}")
        before = before.replace(key, new)
    # Incumbent layer inventories store source_ids separately from the packed plane descriptors.
    p5.write_text(before)


def check_roster(fixture):
    require(
        fixture["p5_prompt"] >= 256
        and 8 <= fixture["p5_steps"] <= 64
        and len(fixture["panels"]) == 16
        and len(set(fixture["panels"])) == 16
        and 1 <= len(fixture["dspark_prompts"]) <= 16,
        "bad matched fixture geometry",
    )
    for mode in ("replay", "full"):
        require(
            len(fixture["identity_kv"][mode]) == 2 and 0 < fixture["program_kv"][mode] <= 3_000_000,
            "bad fixture KV",
        )
        for profile in PROFILES:
            entry = fixture["live"][profile][mode]
            require(
                all(0 < entry.get(k, KV) <= 3_000_000 for k in ("audit_kv", "start_kv")),
                "bad live KV",
            )
    for i, path in enumerate(fixture["panels"]):
        ids = load(Path(path))
        require(
            len(ids) >= fixture["p5_prompt"] + 8 * i + 64
            and all(isinstance(token, int) and 0 <= token < 129280 for token in ids),
            f"bad compact P5 panel: {path}",
        )
    for path in fixture["dspark_prompts"]:
        ids = load(Path(path))
        require(
            1 <= len(ids) <= 16_384
            and all(isinstance(token, int) and 0 <= token < 129280 for token in ids),
            f"bad DSpark prompt: {path}",
        )


def seal(args):
    from mixcodec_pack import code_donor

    output = args.output
    w0, _, _, inputs = binding(args.w0)
    paths = {
        "w0": w0.path,
        "prod": args.prod,
        "engram": args.engram,
        "candidate_freeze": output / "candidate.json",
        "fixture": args.fixture,
    }
    for pack_name in ("candidate", "marked_w0", "marked_code", "code"):
        paths[pack_name] = output / f"{pack_name}.ninfer"
        ledger = output / f"{pack_name}.json"
        require(load(ledger)["artifact"] == describe(paths[pack_name]), f"unsealed {pack_name}")
        paths[f"{pack_name}_ledger"] = ledger
    candidate_inputs = load(paths["candidate_freeze"])["inputs"]
    require(
        all(candidate_inputs.get(key) == value for key, value in inputs.items())
        and candidate_inputs.get("encoding_audits", {}).get("selection_audit"),
        "candidate pack does not bind the audited W0 selection policy",
    )
    with code_donor(paths["code"]) as (_, code_sha):
        require(
            code_sha == candidate_inputs["code_sha256"], "candidate used a different code donor"
        )
    fixture = load(args.fixture)
    check_roster(fixture)
    paths.update({f"panel_{i}": Path(path) for i, path in enumerate(fixture["panels"])})
    paths.update({f"dspark_{i}": Path(path) for i, path in enumerate(fixture["dspark_prompts"])})
    paths["fixture_review"] = output / "fixture-review.json"
    paths["engram_p1"] = Path(str(args.engram) + ".p1.json")
    paths["engram_conversion"] = Path(str(args.engram) + ".conversion.json")
    paths["prod_conversion"] = Path(str(args.prod) + ".conversion.json")
    paths["prod_dspark_p1"] = Path(str(args.prod) + ".dspark.p1.json")
    # The ELF build paths are those in the approved runner. Probe there, never on GPUs.
    builds = load(args.build_receipt)
    require(
        builds["reviewed_source"] == REVIEWED and builds["legacy_source"] == BASE,
        "baseline does not identify the reviewed and last pre-mixed source trees",
    )
    paths["build_receipt"] = args.build_receipt
    paths["incumbent_review"] = output / "incumbent-controls.json"
    path = output / "seal.json"
    require(not path.exists(), "preflight already sealed")
    files = {
        name: describe(item, digest=item.suffix not in (".ninfer", ".bin"))
        for name, item in paths.items()
    }
    controls = load(paths["incumbent_review"])
    require(
        controls["w0_sha256"] == W0_SHA
        and controls["reviewed_source"] == REVIEWED
        and controls["legacy_source"] == BASE
        and controls["roles"] == ROLES
        and controls["build_receipt_sha256"] == files["build_receipt"]["sha256"],
        "incumbent review applies to another node, source or executable",
    )
    write(
        path,
        dict(
            files=files,
            inputs=inputs,
            roles=ROLES,
            seal_path=str(path),
            incarnation=builds,
            build=builds["build"],
            base_build=builds["base_build"],
            prod_build=builds["prod_build"],
            rocprof=builds["rocprof"],
            incumbent_controls=controls["missing_commands"],
            incumbent_engine=controls["engine_command"],
            incumbent_engine_env=controls["engine_env"],
        ),
    )


def prepare_fixture(args):
    """Freeze one compact panel and a distinct preselected DSpark panel from sealed W0 stage 3."""
    binding(args.w0)
    archive = args.w0 / "step3"
    record = load(archive / "tested-inputs.json")
    require(record["artifact"]["sha256"] == W0_SHA, "archived panels were not run on 03n W0")
    output = args.output
    fixture = output / "fixture.json"
    if fixture.exists():
        check_roster(load(fixture))
        return
    folder = output / "panels"
    folder.mkdir(exist_ok=True)
    source = [archive / f"lane{i}.json" for i in range(12)]
    panels = []
    for i in range(16):
        data = load(source[i % 12])
        start = 0 if i < 12 else 512
        name = folder / f"p5-{i}.json"
        write(name, data[start : start + 512])
        panels.append(str(name))
    verification = []
    for i in (0, 4, 8, 11):
        name = folder / f"dspark-{i}.json"
        write(name, load(source[i])[: 1100 + 8 * i])
        verification.append(str(name))
    audit_kv = 2_000_000
    config = dict(
        p5_prompt=256,
        p5_steps=8,
        panels=panels,
        dspark_prompts=verification,
        program_kv={"full": KV, "replay": KV},
        identity_kv={"full": [KV, KV], "replay": [KV, KV]},
        live={
            profile: {mode: {"start_kv": KV, "audit_kv": audit_kv} for mode in ("full", "replay")}
            for profile in PROFILES
        },
    )
    check_roster(config)
    write(
        output / "fixture-review.json",
        {
            "panel_source": {str(path): sha(path) for path in source},
            "archived_w0": record,
            "live_witness_status": "pending GPU verification",
            "note": "No archived result is credited to a new mode, artifact or ELF.",
        },
    )
    write(fixture, config)


def incumbent_controls(args):
    build = load(args.build_receipt)
    w0, _, _, _ = binding(args.w0)
    base = build["base_build"] + "/" + TEST
    cuda = base + "iq_clamped_experts_test"
    hip = base + "iq_clamped_experts_helper_test"
    gpu = {"ROCR_VISIBLE_DEVICES": ROLES["hot"]["uuid"]}
    weights = {"NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": str(w0.path)}
    engine = weights | {
        "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": str(args.engram),
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": ROLES["hot"]["pci"],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": ROLES["cold"]["pci"],
    }
    write(
        args.output / "incumbent-controls.json",
        dict(
            w0_sha256=W0_SHA,
            reviewed_source=REVIEWED,
            legacy_source=BASE,
            roles=ROLES,
            build_receipt_sha256=sha(args.build_receipt),
            reused_gpu_receipts=[],
            missing_commands=[
                [
                    "legacy-cuda-sanitizer",
                    [
                        "compute-sanitizer",
                        "--tool",
                        "memcheck",
                        "--error-exitcode",
                        "1",
                        cuda,
                        "--sanitizer",
                    ],
                    {},
                ],
                ["legacy-hip-synthetic", [hip], gpu],
                ["legacy-cuda-w0", [cuda, "--real"], weights],
                ["legacy-hip-w0", [hip, "--real"], weights | gpu],
            ],
            engine_command=[
                base + "deepseek_v4_1_flash_engine_real_test",
                "--expert-profiles",
                "--prefill-mode",
                "replay",
            ],
            engine_env=engine,
        ),
    )


def build_receipt(args):
    from max_gpu import planner_symbol
    from mixcodec_dma import table

    bases = dict(build=args.build, base_build=args.base_build, prod_build=args.prod_build)
    programs = {
        "build": [
            "apps/ninfer-serve",
            TARGET + "dspark",
            TARGET + "p5",
            *(
                TEST + name + "_test"
                for name in (
                    "iq_clamped_experts",
                    "iq_clamped_experts_helper",
                    "iq_pair_round_partition",
                    "iq_pair_mailbox",
                    "expert_mailbox",
                    "deepseek_v4_1_flash_engine_real",
                    "deepseek_v4_1_flash_helper_real",
                )
            ),
        ],
        "base_build": [
            TARGET + "p5",
            TARGET + "dspark",
            *(
                TEST + name + "_test"
                for name in (
                    "iq_clamped_experts",
                    "iq_clamped_experts_helper",
                    "deepseek_v4_1_flash_engine_real",
                )
            ),
        ],
        "prod_build": ["apps/ninfer-serve"],
    }
    binaries = {}
    for name, paths in programs.items():
        for path in paths:
            binary = Path(bases[name]) / path
            record = describe(binary, digest=True)
            record["elf"] = sp.check_output(["readelf", "-n", binary], text=True).strip()
            if path.endswith("ninfer-serve"):
                record["planner"] = planner_symbol(binary)
            binaries[f"{name}:{path}"] = record
    gdb = sp.check_output(
        ["gdb", "--nx", "--batch", "-ex", "python print('PYTHON_GDB_OK')"], text=True
    )
    require("PYTHON_GDB_OK" in gdb, "GDB has no Python")
    rocprof = sp.check_output([args.rocprof, "--help"], text=True)
    for flag in (
        "--selected-regions",
        "--hip-runtime-trace",
        "--marker-trace",
        "--kernel-trace",
        "--memory-copy-trace",
    ):
        require(flag in rocprof, f"ROCprofiler-SDK runner missing {flag}")
    # Run just ROCTx on the CPU in the same profiler image. This checks selected-region
    # capture and the actual CSV header, not the GPU copy or kernel activity path.
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix="roctx-cpu-") as tmp:
        sp.run(
            [
                args.rocprof,
                "--selected-regions",
                "--marker-trace",
                "--output-format",
                "csv",
                "--output-directory",
                tmp,
                "--",
                sys.executable,
                "-c",
                """
import ctypes
r = ctypes.CDLL('librocprofiler-sdk-roctx.so.1')
r.roctxMarkA(b'outside-qualification')
assert r.roctxProfilerResume(0) == 0
assert r.roctxRangePushA(b'ninfer-dma:ab:42:wait') >= 0
assert r.roctxRangePop() >= 0
assert r.roctxProfilerPause(0) == 0
""",
            ],
            check=True,
        )
        markers = table(Path(tmp), "marker_api")
        tagged = [row for row in markers if row["Function"] == "ninfer-dma:ab:42:wait"]
        require(
            len(tagged) == 1
            and int(tagged[0]["Start_Timestamp"]) < int(tagged[0]["End_Timestamp"])
            and not any(row["Function"] == "outside-qualification" for row in markers),
            "ROCTx selected-region CPU capture did not isolate its tagged APIs",
        )
    write(
        args.output,
        bases
        | dict(
            reviewed_source=REVIEWED,
            legacy_source=BASE,
            rocprof=args.rocprof,
            binaries=binaries,
            roctx_cpu_capture=tagged[0],
            runner_image=args.image_id,
            diagnostic_commit=args.commit,
            sanitizer=sp.check_output(["compute-sanitizer", "--version"], text=True).strip(),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p_pack = commands.add_parser("pack")
    p_pack.add_argument("kind", choices=("code", "marked_w0", "marked_code", "candidate"))
    p_pack.add_argument("--approval", type=Path)
    p_pack.add_argument("--code-staging", type=Path)
    p_base = commands.add_parser("baseline")
    p_base.add_argument("source", type=Path)
    p_base.add_argument("reviewed", type=Path)
    p_seal = commands.add_parser("seal")
    for name in ("fixture", "engram", "build-receipt"):
        p_seal.add_argument("--" + name, type=Path, required=True)
    for subparser in (p_pack, p_seal):
        for name in ("w0", "prod", "output"):
            subparser.add_argument("--" + name, type=Path, required=True)
    p_fixture = commands.add_parser("fixture")
    p_fixture.add_argument("--w0", required=True, type=Path)
    p_fixture.add_argument("--output", required=True, type=Path)
    p_controls = commands.add_parser("incumbent-controls")
    for name in ("w0", "engram", "output", "build-receipt"):
        p_controls.add_argument("--" + name, required=True, type=Path)
    p_build = commands.add_parser("build-receipt")
    for name in ("build", "base-build", "prod-build", "rocprof", "image-id", "commit"):
        p_build.add_argument("--" + name, required=True)
    p_build.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "baseline":
        baseline(args.source, args.reviewed)
    elif args.command == "pack":
        from mixcodec_pack import pack

        pack(args)
    else:
        {
            "seal": seal,
            "fixture": prepare_fixture,
            "incumbent-controls": incumbent_controls,
            "build-receipt": build_receipt,
        }[args.command](args)


if __name__ == "__main__":
    main()
