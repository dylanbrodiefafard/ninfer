"""Preflight the max-size keep and pack its sealed, candidate-native delta."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from max_confirmation import digest
from max_inputs import (
    PACK_RESULT,
    SEALED_IMPORTANCE,
    SWAP_RECEIPT,
    UNBOUND_PACK_SEAL_CAMPAIGN,
    file_stamp,
    open_verified,
    swap_binding,
)
from max_leak import write_seal
from stage1 import BASE, GIB, MANIFEST, SOURCE, V4, require

from tools.artifact.container import Artifact, TensorSpec
from tools.artifact.geometry import encoded_size
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import (
    BF16_EMBEDDING,
    EMBEDDING_NAME,
    IMATRIX,
    LLAMA,
    PIN,
    Source,
    audited_row_count,
    base_specs,
    check_adoption,
    check_decomp_selection,
    source_embedding_descriptor,
)
from tools.convert.deepseek_v4_1_flash.profiles import (
    DECOMP,
    core_keep,
    freeze_inventory,
    object_spec,
    profile_specs,
    read_keep,
    read_native_keep,
    record_bytes,
    router_stride,
    validate_profile_directory,
)
from tools.convert.deepseek_v4_1_flash.source_copy import VerifiedSource
from tools.convert.deepseek_v4_1_flash.swap_1214_delta import derive_freeze, write_freeze

EXTRA_CAP = 16_352_501_760
Q5K_EMBEDDING = TensorSpec(EMBEDDING_NAME, BF16_EMBEDDING.shape, "GGML_Q5_K", "ggml-block-rows-v1")


def size(spec):
    return encoded_size(spec.layout, spec.format, spec.shape)


def fit_keep(args):
    """Freeze the exact IQ/MXFP4 inventory; only discretionary proposal extras may be dropped."""
    with Artifact.open(BASE) as base:
        core = core_keep(base)
    kept = read_keep(args.keep, DECOMP)
    protected = read_keep(args.protected, DECOMP)
    screen = json.loads(args.confirmation.read_bytes())
    report = json.loads(args.selector_report.read_bytes())
    require(
        digest(args.keep) == screen["ablation"]["inputs"]["s-fill-protected.json"]
        and digest(args.protected) == screen["ablation"]["inputs"]["PROTECTED.json"]
        and digest(args.selector_report) == screen["ablation"]["inputs"]["report.json"],
        "selector inputs changed after step zero",
    )
    # PROTECTED contains the entire core, not a precision annotation. The selector's missed-mass
    # protection can only nominate outside cal1. The intrinsic and explicit sets cover in-core IDs.
    sources = {
        "selector_protected_extras": [
            sorted(set(p) - set(c)) for p, c in zip(protected, core, strict=True)
        ],
        "selector_unfunded_stable": report["protected"]["unfunded_stable"],
        "confirmed_super": screen["ablation"]["confirmed_super"],
        "fit_extremes": screen["fit_extremes"],
        "diverse_extremes": screen["diverse_extremes"],
        "explicit_upgrades": read_native_keep(args.native_keep),
    }
    required, native = [], []
    reserve = 0
    require(all(len(rows) == len(core) for rows in sources.values()), "invalid protection rows")
    for layer, (baseline, protect) in enumerate(zip(core, protected, strict=True)):
        overlay = set().union(*(rows[layer] for rows in sources.values()))
        require(all(type(e) is int and 0 <= e < 384 for e in overlay), "invalid protected ID")
        minimum = set(baseline) | overlay
        require(set(baseline) <= set(protect) <= minimum, "invalid selector protection")
        require(len(minimum) <= 320, f"layer {layer}: protected set overflows the 320-row bucket")
        required.append(minimum)
        native.append(sorted(overlay))
        reserve += len(overlay) * record_bytes(layer, native=True) - len(
            overlay & set(baseline)
        ) * record_bytes(layer)
    require(
        reserve <= EXTRA_CAP, "native protected inventory alone exceeds the routed byte envelope"
    )
    summary = V4 / "full/summary.json"
    raw = summary.read_bytes()
    seal = json.loads((summary.parent / "manifest-audit-result.json").read_bytes())
    require(
        seal["bindings"][str(summary)] == hashlib.sha256(raw).hexdigest(), "stale full-count fit"
    )
    mass = json.loads(raw)["routing_mass"]
    value = np.zeros((40, 384))
    for domain, share in (("work", 0.8), ("decomp", 0.2)):
        groups = [
            np.asarray(mass[f"{domain}/{r}"]["mass_by_source_expert"])
            for r in ("context", "reasoning", "text", "tool_call")
        ]
        score = groups[0] + 4 * sum(groups[1:])
        require(np.isfinite(score).all() and np.all(score.sum(axis=1) > 0), "invalid fit mass")
        value += share * score / score.sum(axis=1, keepdims=True)
    # The supplied keep defines the candidate pool. If an addition displaces usage records,
    # retain the most valuable affordable proposal records and skip oversized records.
    costs = [record_bytes(i) for i in range(40)]
    candidates = sorted(
        (-value[layer, expert] / costs[layer], layer, expert)
        for layer, ids in enumerate(kept)
        for expert in ids
        if expert not in required[layer]
    )
    for _, layer, expert in candidates:
        if len(required[layer]) < 320 and reserve + costs[layer] <= EXTRA_CAP:
            required[layer].add(expert)
            reserve += costs[layer]
    for name, table in (("keep.json", [sorted(ids) for ids in required]), ("native.json", native)):
        payload = {"kept_experts": dict(enumerate(table))} if name == "keep.json" else table
        with (args.work / name).open("x") as stream:
            json.dump(payload, stream)
    ordered = [sorted(ids) for ids in required]
    fields = freeze_inventory(core, ordered, native)
    require(
        fields["durable_bytes"]
        == reserve + sum(len(c) * cost for c, cost in zip(core, costs, strict=True)),
        "fit reserve differs from the frozen routed inventory",
    )
    with (args.work / "freeze.json").open("x") as stream:
        json.dump(
            {
                "ordered_keep": ordered,
                "native_sha256": digest(args.work / "native.json"),
                "screen_sha256": digest(args.confirmation),
                "protection": sources,
                **fields,
                "hot_mirror_min_bytes": args.hot_mirror_min_bytes,
            },
            stream,
        )
    print(
        f"frozen routed bytes over cal1: {reserve}; source-precision records: {sum(map(len, native))}"
    )


def derive_keep(args):
    """Freeze an exact target map of a sealed campaign's freeze, with no fit.

    The fit can only choose among the screened proposal's records, so it cannot express a
    chosen set of drops, nor drops without refilling the freed bytes. The derived campaign keeps
    the base's proposal, protection, screen and Hot mirror floor, and records the map and the
    base freeze it applies to; its routed bytes stay within the fit's envelope.

    `--derive-freeze-sha256` is the freeze SHA-256 of the base's admitted, instance-bound pack
    seal. Each input is read once: the base freeze buffer must have that digest and serves both
    the screen check and the derivation, and the overlay buffer must be the one it binds. The
    proposal and protection must be the step 0 screen's inputs. Files are written only after
    every check, including the envelope, has passed.
    """
    base = args.derive_from
    freeze_raw = (base / "freeze.json").read_bytes()
    native_raw = (base / "native.json").read_bytes()
    proposal, protected = args.keep.read_bytes(), args.protected.read_bytes()
    screen_raw = args.confirmation.read_bytes()
    with Artifact.open(BASE) as cal1:
        core = core_keep(cal1)
    files = derive_freeze(
        freeze_raw,
        args.derive_freeze_sha256,
        native_raw,
        core,
        json.loads(args.target_map.read_bytes()),
    )
    frozen = json.loads(freeze_raw)
    screened = json.loads(screen_raw)["ablation"]["inputs"]
    require(
        hashlib.sha256(screen_raw).hexdigest() == frozen["screen_sha256"]
        and hashlib.sha256(proposal).hexdigest() == screened["s-fill-protected.json"]
        and hashlib.sha256(protected).hexdigest() == screened["PROTECTED.json"]
        and proposal == (base / "proposal.json").read_bytes()
        and protected == (base / "protected.json").read_bytes(),
        "derived freeze inputs differ from the base campaign's screened inputs",
    )
    derived = json.loads(files["freeze.json"])
    extras = derived["durable_bytes"] - sum(len(c) * record_bytes(i) for i, c in enumerate(core))
    require(0 < extras <= EXTRA_CAP, f"derived routed bytes over cal1 {extras} exceed the envelope")
    write_freeze(files, args.work)
    print(
        f"frozen routed bytes over cal1: {extras}; source-precision records: "
        f"{sum(map(len, json.loads(files['native.json'])))}; "
        f"target map: {len(derived['target_map'])} records"
    )


def inventory(rows, protected, work, *, fitting=False, native_keep=None, source_bf16=False):
    with Artifact.open(BASE) as base:
        base_specs(base)
        core = core_keep(base)
        embedding_delta = (
            size(BF16_EMBEDDING) - base.find(EMBEDDING_NAME).bytes if source_bf16 else 0
        )
        require(
            not validate_profile_directory(base), "max pack requires the plain cal1 + DSpark base"
        )
    required = read_keep(protected, DECOMP) if protected else core
    require(
        all(set(a) <= set(b) <= set(c) for a, b, c in zip(core, required, rows, strict=True)),
        "keep must contain the calibrated core and all protected records",
    )
    native = read_native_keep(native_keep)
    layers = []
    replaced_core = 0
    for i, (baseline, ids, overlay) in enumerate(zip(core, rows, native, strict=True)):
        require(set(overlay) <= set(ids), f"layer {i}: unselected native IDs")
        from_core = len(set(overlay) & set(baseline))
        replaced_core += from_core * record_bytes(i)
        layers.append(profile_specs(i, DECOMP, len(ids), len(overlay), len(overlay) - from_core))
    added = sum(
        size(s)
        for specs in layers
        for s in specs
        if "/decomp_extra/" in s.name and s.name.endswith(("/gate_up", "/down"))
    )
    extras = added - replaced_core
    require(
        0 < extras <= EXTRA_CAP or (fitting and extras > 0),
        f"routed extra bytes {extras} exceed the approved S-fill envelope or are zero",
    )
    need = BASE.stat().st_size + added + embedding_delta + 12 * GIB
    filesystem = next(path for path in (work, *work.parents) if path.is_dir())
    require(shutil.disk_usage(filesystem).free >= need, f"pack needs {need} free bytes")
    return rows, extras, layers


def adopted_collection(args, keep, native):
    """Verify another campaign's sealed collection; every IQ record here must be a donor IQ one.

    With the step 1 record (`--adopted-collection`), also pin the donor files and this freeze to
    the digests that step 1 sealed, as the packer does on its private snapshots.
    """
    raw = args.collection_freeze.read_bytes()
    frozen = json.loads(raw)
    collected = frozen["ordered_keep"]
    donor_native = read_native_keep(args.collection_native_keep)
    for layer, (ids, overlay, observed, donor) in enumerate(
        zip(keep, native, collected, donor_native, strict=True)
    ):
        require(
            set(ids) - set(overlay) <= set(observed) - set(donor),
            f"layer {layer}: a recipient IQ record is not an IQ record of the adopted collection",
        )
    if args.adopted_collection:
        check_adoption(
            json.loads(args.adopted_collection.read_bytes()),
            args.collection_freeze,
            args.collection_native_keep,
            args.collection / IMATRIX,
            args.freeze,
            keep,
            args.native_keep,
            args.hot_mirror_min_bytes,
        )
    args.profile, args.source, args.manifest = DECOMP.name, SOURCE, MANIFEST
    rows = audited_row_count(
        args,
        collected,
        args.collection / IMATRIX,
        freeze=args.collection_freeze,
        native_path=args.collection_native_keep,
        hot_floor=frozen["hot_mirror_min_bytes"],
    )
    require(args.collection_freeze.read_bytes() == raw, "adopted freeze changed during audit")
    return rows


def embedding_binding(artifact):
    obj = artifact.find(EMBEDDING_NAME)
    require(object_spec(obj) == BF16_EMBEDDING, "expected packed source BF16 embedding")
    with artifact.payload(obj) as payload:
        return dict(format=obj.format, bytes=obj.bytes, sha256=hashlib.sha256(payload).hexdigest())


def check_packed_embedding(artifact, identity, freeze, verdict, *, source_bf16):
    """Check the pack seal: sealed importance, this artifact instance and its BF16 embedding.

    `identity` is the stat identity of the descriptor `artifact` maps (`open_verified`).
    """
    if source_bf16:
        receipt = json.loads(verdict.read_bytes())
        sealed = dict(
            status="PASS",
            supervised=True,
            freeze_sha256=digest(freeze),
            embedding=embedding_binding(artifact),
        )
        if verdict.parent.parent.name != UNBOUND_PACK_SEAL_CAMPAIGN:
            require(
                receipt.get("importance", {}).get("kind") == SEALED_IMPORTANCE,
                "the packed artifact used unsealed experimental importance",
            )
            require(receipt.get("artifact") == identity, "packed artifact is not the sealed one")
            sealed.update(importance=receipt["importance"], artifact=receipt["artifact"])
            if "swap" in receipt:
                raw = verdict.with_name(SWAP_RECEIPT).read_bytes()
                sealed["swap"], packed = swap_binding(raw, identity)
                require(
                    packed
                    == dict(
                        freeze_sha256=receipt["freeze_sha256"],
                        imatrix_sha256=receipt["importance"]["imatrix_sha256"],
                    ),
                    "the pack seal names another freeze or imatrix than its swap packed with",
                )
        require(receipt == sealed, "packed BF16 embedding differs from the pack seal")
    else:
        require(
            object_spec(artifact.find(EMBEDDING_NAME)) == Q5K_EMBEDDING,
            "expected inherited Q5_K embedding",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", required=True, type=Path)
    parser.add_argument("--protected", type=Path)
    parser.add_argument("--native-keep", type=Path)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--selector-report", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--check-packed", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--audit-receipt", type=Path)
    parser.add_argument("--collection", type=Path)
    parser.add_argument("--collection-freeze", type=Path, help="adopted collection's freeze")
    parser.add_argument("--collection-native-keep", type=Path)
    parser.add_argument("--adopted-collection", type=Path, help="step 1 adoption record")
    parser.add_argument("--check-collection", action="store_true")
    parser.add_argument("--payload-source-receipt", type=Path)
    parser.add_argument("--weighted-importance", type=Path, help="unsealed W1 experiment")
    parser.add_argument("--unsealed-experiment", action="store_true")
    parser.add_argument("--hot-mirror-min-bytes", type=int, default=0)
    parser.add_argument("--derive-from", type=Path, help="sealed base campaign's step 1")
    parser.add_argument("--target-map", type=Path, help="exact record states over that freeze")
    parser.add_argument(
        "--derive-freeze-sha256", help="freeze SHA-256 its admitted pack seal binds"
    )
    parser.add_argument("--swap-base", type=Path, help="sealed base campaign's superset")
    parser.add_argument("--swap-base-step1", type=Path)
    parser.add_argument("--swap-base-seal", type=Path, help="its published step 2 verdict")
    parser.add_argument("--swap-base-digest", type=Path, help="SHA-256 record of its instance")
    parser.add_argument("--swap-base-seal-sha256", help="SHA-256 of the admitted seal bytes")
    parser.add_argument("--swap-base-digest-sha256", help="SHA-256 of the admitted digest bytes")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--before-fit", action="store_true")
    parser.add_argument("--source-bf16-embedding", action="store_true")
    args = parser.parse_args()
    if args.source_bf16_embedding and (args.selector_report or not args.freeze):
        parser.error("--source-bf16-embedding selects storage after step 1 is frozen")
    if (
        (args.collection_freeze is None) != (args.collection_native_keep is None)
        or (args.check_collection and not (args.collection_freeze and args.freeze))
        or (args.adopted_collection and not args.collection_freeze)
    ):
        parser.error("an adopted collection needs its freeze, its overlay and this freeze")
    # Same rule as pack_1214_delta: reweighting, or adoption without a step 1 record when
    # packing, is an unsealed experiment, and sealed checks never accept one.
    unsealed = args.weighted_importance is not None or bool(
        args.collection_freeze
        and not (args.adopted_collection or args.check_collection or args.check_packed)
    )
    if unsealed != args.unsealed_experiment or (
        args.unsealed_experiment
        and (args.adopted_collection or args.check_collection or args.check_packed)
    ):
        parser.error(
            "reweighted importance or unrecorded adoption is an unsealed experiment, "
            "never a sealed campaign"
        )
    swap = (
        args.swap_base,
        args.swap_base_step1,
        args.swap_base_seal,
        args.swap_base_digest,
        args.swap_base_seal_sha256,
        args.swap_base_digest_sha256,
    )
    if any(swap) and not (
        all(swap)
        and args.adopted_collection
        and args.native_keep
        and args.source_bf16_embedding
        and args.payload_source_receipt
        and args.freeze is not None
        and args.freeze.name == "freeze.json"
    ):
        parser.error(
            "a swap pack needs the sealed base, its admitted seal and digest, this campaign's "
            "record and step 1 freeze.json, the base's source BF16 embedding and a source copy "
            "receipt"
        )
    if args.swap_base and args.unsealed_experiment:
        parser.error("a swap pack is sealed; target-map swaps run swap_1214_delta directly")
    if len(
        {args.derive_from is None, args.target_map is None, args.derive_freeze_sha256 is None}
    ) != 1 or (
        args.derive_from
        and (
            args.selector_report
            or args.native_keep
            or args.freeze
            or args.hot_mirror_min_bytes
            or not (args.protected and args.confirmation)
        )
    ):
        parser.error(
            "a derived freeze needs the base step 1, its sealed freeze SHA-256, a target map, "
            "the base's proposal, protection and screen, and takes its overlay and Hot floor "
            "from the map and base"
        )
    if args.derive_from:
        derive_keep(args)
        return
    if args.selector_report:
        fit_keep(args)
        return
    keep = read_keep(args.keep, DECOMP)
    if args.freeze:
        freeze_bytes = args.freeze.read_bytes()
        frozen = json.loads(freeze_bytes)
        args.hot_mirror_min_bytes = frozen["hot_mirror_min_bytes"]
        require(digest(args.native_keep) == frozen["native_sha256"], "native overlay changed")
        require(digest(args.confirmation) == frozen["screen_sha256"], "confirmation screen changed")
        require(keep == frozen["ordered_keep"], "ordered keep changed")
    # Packing audits its private snapshot of the adopted collection in pack_1214_delta.
    if args.collection_freeze and (args.check_collection or args.check_packed):
        adopted_collection(args, keep, read_native_keep(args.native_keep))
        if args.check_collection:
            return
    if args.check_packed:
        args.profile, args.source, args.manifest = DECOMP.name, SOURCE, MANIFEST
        if not args.collection_freeze:
            audited_row_count(args, keep, args.collection / IMATRIX, native_path=args.native_keep)
        with open_verified(args.check_packed) as (artifact, identity):
            check_decomp_selection(
                artifact, keep, read_native_keep(args.native_keep), args.hot_mirror_min_bytes
            )
            check_packed_embedding(
                artifact,
                identity,
                args.freeze,
                args.check_packed.with_name("verdict"),
                source_bf16=args.source_bf16_embedding,
            )
        return
    rows, extras, layers = inventory(
        keep,
        args.protected,
        args.work,
        fitting=args.before_fit,
        native_keep=args.native_keep,
        source_bf16=args.source_bf16_embedding,
    )

    @contextmanager
    def payload_source():
        """Yield the payload reader; a verified copy is read through a private snapshot."""
        if not args.payload_source_receipt:
            yield Source(SOURCE)
            return
        # A step 2 dry run checks the copy before its step directory exists.
        parent = args.work if args.work.is_dir() else args.work.parent
        with tempfile.TemporaryDirectory(dir=parent) as snapshot:
            reader = VerifiedSource(args.payload_source_receipt, SOURCE, Path(snapshot) / "source")
            yield reader
            reader.close()

    if args.source_bf16_embedding:
        with payload_source() as reader:
            source_embedding_descriptor(reader)
    print(
        json.dumps(
            {
                "routed_extra_bytes": extras,
                "extra_records": sum(len(r) - 192 for r in rows),
                "widths": list(map(len, rows)),
                "wide_layers": sum(router_stride(len(r)) == 320 for r in rows),
            }
        ),
        flush=True,
    )
    quantizer = LLAMA / "build-cpu/bin/llama-quantize"
    require(
        quantizer.is_file()
        and subprocess.check_output(["git", "-C", LLAMA, "rev-parse", "HEAD"], text=True).strip()
        == PIN,
        "missing pinned cal1 CPU quantizer",
    )
    if args.dry_run:
        return
    output = args.work / "superset.ninfer"
    swap_receipt = args.work / SWAP_RECEIPT
    if args.swap_base:
        # Copy every unchanged record from the sealed base campaign's pack; encode the rest.
        converter = [
            "tools.convert.deepseek_v4_1_flash.swap_1214_delta",
            "--cal1-base",
            BASE,
            "--base",
            args.swap_base,
            "--base-step1",
            args.swap_base_step1,
            "--base-seal",
            args.swap_base_seal,
            "--base-digest",
            args.swap_base_digest,
            "--base-seal-sha256",
            args.swap_base_seal_sha256,
            "--base-digest-sha256",
            args.swap_base_digest_sha256,
            "--base-iq2-control",
            args.swap_base.parent / "iq2-control",
            "--freeze-dir",
            args.freeze.parent,
            "--receipt",
            swap_receipt,
        ]
    else:
        converter = [
            "tools.convert.deepseek_v4_1_flash.pack_1214_delta",
            "--profile",
            "decomp",
            "--base",
            BASE,
            "--keep",
            args.keep,
            "--freeze",
            args.freeze,
            "--hot-mirror-min-bytes",
            str(args.hot_mirror_min_bytes),
        ]
    subprocess.run(
        [
            sys.executable,
            "-m",
            *converter,
            "--source",
            SOURCE,
            "--manifest",
            MANIFEST,
            "--audit-receipt",
            args.audit_receipt,
            "--collection",
            args.collection,
            "--out",
            output,
            "--threads",
            "4",
            *(
                ["--payload-source-receipt", args.payload_source_receipt]
                if args.payload_source_receipt
                else []
            ),
            *(
                ["--weighted-importance", args.weighted_importance]
                if args.weighted_importance
                else []
            ),
            *(["--unsealed-experiment"] if args.unsealed_experiment else []),
            *(["--adopted-collection", args.adopted_collection] if args.adopted_collection else []),
            *(
                [
                    "--collection-freeze",
                    args.collection_freeze,
                    "--collection-native-keep",
                    args.collection_native_keep,
                ]
                if args.collection_freeze
                else []
            ),
            *(
                ["--iq2-control", args.work / "iq2-control"]
                if args.swap_base
                else ["--native-keep", args.native_keep, "--iq2-control", args.work / "iq2-control"]
                if args.native_keep
                else []
            ),
            # A swap copies the base's sealed BF16 embedding; it has no storage choice.
            *(
                ["--source-bf16-embedding"]
                if args.source_bf16_embedding and not args.swap_base
                else []
            ),
        ],
        check=True,
    )
    with Artifact.open(BASE) as base, open_verified(output) as (candidate, verified):
        if args.swap_base:
            # The swap reread exactly this instance; its receipt is read once and sealed as read.
            swap_raw = swap_receipt.read_bytes()
            swap, packed = swap_binding(swap_raw, verified)
            # The child read `freeze.json` beside `--freeze`; it must be the freeze admitted here.
            require(
                packed["freeze_sha256"] == hashlib.sha256(freeze_bytes).hexdigest(),
                "the swap packed another freeze than the one this pack admitted",
            )
        validate_profile_directory(candidate)
        require(
            len(candidate.objects) == len(base.objects) + 1 + sum(map(len, layers)),
            "unexpected max-profile inventory",
        )
        inherited = 0
        for obj in base.objects:
            if args.source_bf16_embedding and obj.name == EMBEDDING_NAME:
                continue
            inherited += 1
            retained = candidate.find(obj.name)
            require(
                object_spec(retained) == object_spec(obj) and retained.bytes == obj.bytes,
                f"retained descriptor differs: {obj.name}",
            )
            with base.payload(obj) as left, candidate.payload(retained) as right:
                for start in range(0, obj.bytes, 16 << 20):
                    chunk = slice(start, start + (16 << 20))
                    require(left[chunk] == right[chunk], f"retained payload differs: {obj.name}")
                    (args.work / "heartbeat").touch()
        if args.source_bf16_embedding:
            embedding = embedding_binding(candidate)
            with payload_source() as reader:
                desc = source_embedding_descriptor(reader)
                require(
                    embedding["sha256"] == hashlib.sha256(desc.mmap_bytes()).hexdigest(),
                    "packed embedding differs from source BF16 bytes",
                )
    print(f"{inherited} retained payloads exact; {extras} added routed bytes", flush=True)
    if args.source_bf16_embedding:
        require(args.freeze.read_bytes() == freeze_bytes, "collection freeze changed during pack")
        require(file_stamp(output) == verified, "packed artifact changed after verification")
        if args.swap_base:
            # The imatrix snapshot the swap audited and packed with, not a later lookup.
            imatrix_sha256 = packed["imatrix_sha256"]
        elif args.weighted_importance:
            weighted = json.loads(
                (args.weighted_importance / "turn-weighted.receipt.json").read_bytes()
            )
            imatrix_sha256 = weighted["imatrix_sha256"]
        else:
            imatrix_sha256 = digest(args.collection / IMATRIX)
        importance = dict(
            kind="unsealed-experiment" if args.unsealed_experiment else SEALED_IMPORTANCE,
            imatrix_sha256=imatrix_sha256,
        )
        write_seal(
            args.work / PACK_RESULT,
            dict(
                freeze_sha256=hashlib.sha256(freeze_bytes).hexdigest(),
                embedding=embedding,
                importance=importance,
                artifact=verified,
                # Only a swap pack records its sealed base and the swap receipt.
                **(dict(swap=swap) if args.swap_base else {}),
            ),
        )


if __name__ == "__main__":
    main()
