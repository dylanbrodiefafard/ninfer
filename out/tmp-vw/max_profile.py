"""Reviewed 1214 max-profile campaign; dry runs never acquire GPU locks or use devices."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess as sp
import sys
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import max_leak as leak
from max_confirmation import selection_verdict
from max_inputs import (
    EMBEDDING_NAME,
    PACK_DIGEST,
    PACK_RESULT,
    SEALED_IMPORTANCE,
    SWAP_RECEIPT,
    UNBOUND_PACK_SEAL_CAMPAIGN,
    artifact_identity,
    file_stamp,
    swap_binding,
)
from stage1 import (
    ENGRAM,
    GIB,
    GPU_OFF,
    HERE,
    IMAGE,
    KL_GROUP_FLOOR,
    LLAMA,
    MANIFEST,
    MEASURE,
    MPY,
    PPY,
    PRIVATE,
    REFERENCE,
    ROOT,
    SOURCE,
    UUID,
    V4_RECEIPT,
    WT,
    Supervisor,
    check_idle,
    docker_command,
    load,
    read_file,
    require,
)

BUILD = "/build/deepseek-1214-maxprofile"
# The separate multi-context adapter still imports this archived runner configuration.
C2_BUILD = "/build/deepseek-1214-max-c2"
C2_IMAGE = "local/ninfer-maxprofile-c2:gdb"
C2_CAMPAIGN = "max-max-1214-protected-02"
C3_CAMPAIGN = "max-max-1214-protected-03"
# Step 2 storage choices. Qualification derives this choice from the published pack.
BF16_CAMPAIGNS = (C2_CAMPAIGN, C3_CAMPAIGN)
TURNCTL = WT.with_name("deepseek-1214-turnctl")
PROD = ROOT / "models/deepseek-v4.1-flash-1214-cal1/deepseek-v4.1-flash-1214-cal1-dspark.ninfer"
ESTIMATES = (1800, 10_800, 21_600, 10_800, 21_600, leak.CAMPAIGN_ESTIMATE)
MODE = {0: "step0", 1: "step1", 2: "step2", 3: "step3", 4: "step4", 5: "step4-leak"}
PACK_ENV = f"{WT}:{LLAMA}:{LLAMA}/gguf-py"
REFERENCE_ENV = f"{MEASURE}:{REFERENCE}:{LLAMA}/gguf-py"
HYBRID_ENV = f"{WT}:{MEASURE}:{REFERENCE}:{LLAMA}/gguf-py"
COLLECTOR = "calibrate_1214_max.py"
FROZEN_FILES = ("proposal.json", "protected.json", "keep.json", "native.json", "freeze.json")
# Step 1 record of a campaign that adopts another campaign's sealed collection.
ADOPTED_COLLECTION = "collection.json"
PACK_VERDICT_RECORD = "verdict.pack-record"
VERDICT_RECORD = "verdict.record"
SCREEN_RECEIPT = "screen-receipt.json"
SCREEN_READOUTS = ("bos.json", "precision.json")


def env(path, *, gpu=False):
    result = os.environ | {"PYTHONPATH": path, "TORCHINDUCTOR_COMPILE_THREADS": "1"}
    return result | (GPU_OFF | ({"CUDA_VISIBLE_DEVICES": UUID} if gpu else {}))


def private_path(path):
    require(
        path.resolve(strict=True).is_relative_to(PRIVATE.resolve(strict=True)),
        "expected a path inside the private store",
    )
    return path.resolve(strict=True)


def collect_options(args, keep):
    return argparse.Namespace(
        source=SOURCE, keep=keep, manifest=MANIFEST, audit_receipt=args.audit, out=args.collection
    )


def pack_options(work, keep, protected):
    return [
        PPY,
        HERE / "max_pack.py",
        "--work",
        work,
        "--keep",
        keep,
        *(["--protected", protected] if protected else []),
    ]


def source_bf16_embedding(work, args):
    """Step 2 storage choice: the listed campaigns, and every swap, which copies its base's
    sealed source BF16 embedding."""
    return work.parent.name in BF16_CAMPAIGNS or args.swap_base is not None


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collecting_step1(campaign):
    return HERE / "runs" / f"max-{campaign}" / "step1"


def adopted_collection(step1):
    """Return the adopted campaign ID and its pack options, or None for an own collection.

    The record binds the adopted campaign's frozen keep, overlay and imatrix bytes. The packer
    re-audits that sealed collection against those frozen inputs before it reads importance.
    """
    path = step1 / ADOPTED_COLLECTION
    if not path.is_file():
        return None
    record = load(path)
    donor = collecting_step1(record["campaign"])
    freeze, native = donor / "freeze.json", donor / "native.json"
    imatrix = PRIVATE / f"max-profile-{record['campaign']}" / "worker/imatrix-llama-collector.gguf"
    require(
        record
        == dict(
            campaign=record["campaign"],
            freeze_sha256=file_sha256(freeze),
            native_sha256=file_sha256(native),
            imatrix_sha256=file_sha256(imatrix),
            recipient_freeze_sha256=file_sha256(step1 / "freeze.json"),
        ),
        "adopted collection or this freeze changed after step 1",
    )
    return record["campaign"], [
        "--adopted-collection",
        path,
        "--collection-freeze",
        freeze,
        "--collection-native-keep",
        native,
    ]


def adopt_collection(args, work, guard):
    """Publish step 1 without a GPU collection by adopting a sealed sibling collection.

    Every IQ record of this freeze must have been observed by the adopted collection; records
    present only here are source MXFP4 and never quantized. The adopted routing differs by the
    freeze delta, which is an explicit operator decision recorded in the campaign notes.
    """
    donor = collecting_step1(args.reuse_collection)
    require((donor / "verdict").read_bytes() == b"PASS\n", "adopted collection did not PASS")
    freeze, native = donor / "freeze.json", donor / "native.json"
    record = dict(
        campaign=args.reuse_collection,
        freeze_sha256=file_sha256(freeze),
        native_sha256=file_sha256(native),
        imatrix_sha256=file_sha256(args.collection / "worker/imatrix-llama-collector.gguf"),
        recipient_freeze_sha256=file_sha256(work / "freeze.json"),
    )
    guard.run(
        [
            *frozen_pack_options(work.parent / "step2", work),
            "--audit-receipt",
            args.audit,
            "--collection",
            args.collection,
            "--collection-freeze",
            freeze,
            "--collection-native-keep",
            native,
            "--check-collection",
        ],
        [],
        env=env(PACK_ENV),
    )
    leak.write_seal(work / ADOPTED_COLLECTION, record)
    require(adopted_collection(work) is not None, "adopted collection changed during step 1")


def qualification_bf16(work):
    verdict = work.parent / "step2/verdict"
    if not verdict.is_file() or verdict.read_bytes() == b"PASS\n":
        return False
    require_published_pack(verdict)
    return True


def step_name(step, attempt, *, speed_only=False):
    name = "step4-speed" if speed_only else MODE[step]
    return name if attempt == 1 else f"{name}-attempt-{attempt}"


def predecessor_verdict(work, args):
    step = 3 if args.step == 5 else args.step - 1
    return work.parent / step_name(step, args.previous_attempt) / "verdict"


def pass_receipt(raw):
    require(raw not in (b"PASS\n", b"FAIL\n"), "expected a sealed PASS receipt")
    receipt = json.loads(raw)
    require(receipt["status"] == "PASS", "predecessor did not PASS")
    return receipt


def numerics_receipt(work, args):
    path = predecessor_verdict(work, args)
    raw = read_published_verdict(path)
    receipt = pass_receipt(raw)
    artifact = receipt["artifact"]
    executable = receipt["executable"]
    require(
        re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"])
        and re.fullmatch(r"[0-9a-f]{64}", executable["server_sha256"])
        and re.fullmatch(r"sha256:[0-9a-f]{64}", executable["image_id"])
        and executable["build_dir"] == args.build_dir,
        "invalid step 3 input identity",
    )
    return dict(
        path=str(path.relative_to(work.parent)), sha256=hashlib.sha256(raw).hexdigest()
    ), receipt


class AwaitingJudgement(RuntimeError):
    """4b stopped before any verdict: its captures or its private judgement do not yet cover
    the work list. The stage writes no verdict file; the cause stays in the stage log and, for
    a failed visit, in that block's failure diagnostic."""


def require_leak_completion(work, args, numerics=None):
    if args.allow_before_leak:  # Dry runs only (main refuses it otherwise).
        return
    verdict = work.parent / step_name(5, args.leak_attempt) / "verdict"
    require(verdict.is_file(), f"required 4a needs completed {verdict.parent.name} first")
    raw = read_published_verdict(verdict)
    completion = json.loads(raw)
    incident = completion.get("incident_status")
    # 4a needs a 4b PASS: a FAIL, an inconclusive screen or a missing verdict never admits it.
    require(
        incident == "pass" and completion["status"] == "PASS",
        f"4b did not pass ({incident}, {completion['status']})",
    )
    if numerics is None:
        numerics, _ = numerics_receipt(work, args)
    require(completion["numerics"] == numerics, "selected 4b screened a different step 3 receipt")
    # Only the judged gate attests its coverage; a publication without it never admits 4a.
    attestation = completion.get("judgement")
    rule = completion.get("release_rule")
    require(
        isinstance(attestation, dict)
        and rule in leak.RELEASE_RULES
        and attestation.get("release_rule") == rule
        and all(
            isinstance(attestation.get(key), str)
            and re.fullmatch(r"[0-9a-f]{64}", attestation[key])
            for key in ("worklist_sha256", "judged_sha256")
        ),
        "4b verdict carries no judgement attestation for its release rule",
    )
    require(
        rule == args.release_rule or (rule == "strict" and args.release_rule == "beat-cal1"),
        f"4b release rule {rule} does not satisfy requested {args.release_rule}",
    )
    binding_sha256 = completion["binding_sha256"]
    require(re.fullmatch(r"[0-9a-f]{64}", binding_sha256), "invalid 4b binding digest")
    return dict(
        path=str(verdict.relative_to(work.parent)),
        sha256=hashlib.sha256(raw).hexdigest(),
        binding_sha256=binding_sha256,
        release_rule=rule,
        improved_over_cal1=completion["improved_over_cal1"],
    )


@contextmanager
def verdict_publication_lock(work, mode):
    fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("verdict publication is in progress") from error
        yield
    finally:
        os.close(fd)


def publish_verdict(work, receipt, guard, *, record_name=VERDICT_RECORD):
    verdict = work / "verdict"
    record = work / record_name
    with verdict_publication_lock(work, fcntl.LOCK_EX):
        try:
            guard.check()
            # The receipt's rename and directory fsync must finish before the verdict is visible.
            leak.write_seal(record, receipt)
            guard.check()
            # Losing the admission link on a crash leaves the durable receipt inadmissible.
            os.link(record, verdict)
            # Readers are fenced until this check settles cancellation during the final link.
            guard.check()
        except BaseException:
            # Invalidate the admission record while readers are still fenced. The launcher
            # writes FAIL at the public path when it unwinds.
            record.unlink(missing_ok=True)
            verdict.unlink(missing_ok=True)
            raise


def read_published_verdict(verdict, *, record_name=VERDICT_RECORD):
    with verdict_publication_lock(verdict.parent, fcntl.LOCK_SH):
        record = verdict.with_name(record_name)
        require(
            record.is_file() and verdict.samefile(record),
            f"{verdict.parent.name} verdict has no complete launcher publication record",
        )
        return verdict.read_bytes()


def require_published_pack(verdict):
    """Admit only a supervised pack of sealed importance, still the instance it sealed.

    Return the admitted seal bytes, read once, and their parsed receipt. A swap pack's seal must
    still match the swap receipt beside it, including the imatrix that the swap packed with.
    """
    raw = read_published_verdict(verdict, record_name=PACK_VERDICT_RECORD)
    receipt = pass_receipt(raw)
    require(receipt.get("supervised") is True, "pack PASS was not supervised")
    if verdict.parent.parent.name == UNBOUND_PACK_SEAL_CAMPAIGN:
        return raw, receipt
    require(
        receipt.get("importance", {}).get("kind") == SEALED_IMPORTANCE,
        "the packed artifact used unsealed experimental importance",
    )
    require(
        receipt.get("artifact") == file_stamp(verdict.with_name("superset.ninfer")),
        "packed artifact is not the instance its pack seal binds",
    )
    if "swap" in receipt:
        binding, packed = swap_binding(
            verdict.with_name(SWAP_RECEIPT).read_bytes(), receipt["artifact"]
        )
        require(
            binding == receipt["swap"]
            and packed
            == dict(
                freeze_sha256=receipt["freeze_sha256"],
                imatrix_sha256=receipt["importance"]["imatrix_sha256"],
            ),
            "the swap pack's seal differs from its swap receipt",
        )
    return raw, receipt


def predecessor(work, args):
    if args.step == 0:
        return False
    previous = predecessor_verdict(work, args)
    if previous.is_file():
        if args.step >= 4:
            # A BF16 campaign's sealed pack must still be the artifact every later step reads.
            qualification_bf16(work)
            numerics_receipt(work, args)
        elif args.step == 3:
            if not qualification_bf16(work):
                require(previous.read_bytes() == b"PASS\n", "predecessor did not PASS")
        else:
            require(previous.read_bytes() == b"PASS\n", "predecessor did not PASS")
        print(f"Predecessor PASS: {previous.parent.name}")
        return True
    require(args.dry_run, "previous max-profile verdict is required")
    print("Deferred: predecessor and generated inputs do not exist yet.")
    return False


def container_command(
    step, work, live, *, build, image, timing=False, leak_inputs=(), superset=None
):
    """Shared runner resources; an independent multi-context arm supplies its own artifact."""
    mounts = ["-v", f"{WT}:/repo:ro", "-e", "PYTHONPATH=/repo"]
    if step == 3 and live and not timing:
        mounts += [
            "--cap-add",
            "SYS_PTRACE",
            "-v",
            f"{PROD}:/input/prod.ninfer:ro",
            "-v",
            f"{work.parent / 'step1/freeze.json'}:/input/freeze.json:ro",
        ]
    if step == 5:
        packages = MPY.parents[1] / "lib/python3.11/site-packages"
        mounts += [
            "-v",
            f"{TURNCTL}:/turnctl:ro",
            "-v",
            f"{packages}:/client-packages:ro",
            "-e",
            "PYTHONPATH=/turnctl:/repo:/client-packages",
            "-v",
            f"{SOURCE}/tokenizer.json:/input/tokenizer.json:ro",
        ]
        mounts.extend(leak_inputs)
    return docker_command(
        work,
        step,
        live,
        build=build,
        worker="max_gpu.py",
        mounts=mounts,
        image=image,
        volume_subpath=Path(build).name,
        speed_priority=True,
        superset=superset,
    )


def container(args, work, live, *, image_id=None, timing=False):
    build = getattr(args, "build_dir", C2_BUILD)
    leak_inputs = []
    if args.step == 5 and live:
        # Private request bytes travel only over the isolated container's loopback.
        leak_inputs = [
            "-v",
            f"{args.request}:{args.request}:ro",
            "-v",
            f"{args.loop_panel}:{args.loop_panel}:ro",
            "-v",
            f"{args.leak_out}:{args.leak_out}:rw",
        ]
    command = container_command(
        args.step,
        work,
        live,
        build=build,
        image=image_id if image_id is not None else args.image,
        timing=timing,
        leak_inputs=leak_inputs,
    )
    return [
        *command,
        str(args.step),
        "--build-dir",
        build,
        *(["--source-bf16-embedding"] if qualification_bf16(work) else []),
        "--engram",
        str(ENGRAM),
        "--repeats",
        str(args.repeats),
        "--prod-kv",
        str(args.prod_kv),
        "--cal1-kv",
        str(args.cal1_kv),
        *(["--timing-probe"] if timing else []),
    ]


def preflight(args, work):
    if args.allow_before_leak:
        print("Operator override: required 4a is not waiting for 4b completion", flush=True)
    read_file(ENGRAM)
    for entry in (args.keep, MANIFEST, SOURCE / "model.safetensors.index.json"):
        read_file(entry)
    chained = predecessor(work, args)
    if args.step == 0 or (args.dry_run and args.step >= 2):
        step1 = work.parent / "step1"
        options = pack_options(work, args.keep, None)
        if args.step >= 2 and (step1 / "freeze.json").is_file():
            require_proposal(args, step1)
            options = frozen_pack_options(work, step1)
            bf16 = source_bf16_embedding(work, args) if args.step == 2 else qualification_bf16(work)
            if bf16:
                options.append("--source-bf16-embedding")
            if args.swap_base:
                swap_base_options(args)
            if args.step == 2:
                require_derived_swap(args, step1)
            if args.payload_source_receipt:
                options += ["--payload-source-receipt", args.payload_source_receipt]
        sp.run(
            [*options, "--dry-run", *(["--before-fit"] if args.step == 0 else [])],
            check=True,
            env=env(PACK_ENV),
        )
    if args.step == 0:
        if args.dry_run:
            sp.run(
                [MPY, HERE / "max_screen.py", "--dry-run", "--out", work / "screen.json"],
                env=env(REFERENCE_ENV),
                check=True,
            )
    elif args.step == 1:
        require(
            args.collection.exists() == bool(args.reuse_collection),
            "collection directory must be absent, or present when adopted",
        )
        prepare_step1(args, work, chained)
    elif args.step == 2 and chained:
        for item in (
            "gate-passed",
            "manifest-audit-result.json",
            "worker/imatrix-llama-collector.gguf",
        ):
            read_file(args.collection / item)
    elif args.step >= 3:
        if chained:
            read_file(work.parent / "step2/superset.ninfer")
        if args.step == 3:
            read_file(PROD)
        if args.step == 3 or (args.dry_run and (args.step == 5 or args.speed_only)):
            check_gdb = ["--require-gdb"] if not args.dry_run else []
            image_id = runner_executable(args, work)["image_id"] if args.step == 5 else None
            sp.run(
                [*container(args, work, False, image_id=image_id), "--dry-run", *check_gdb],
                check=True,
                timeout=120,
            )
        if args.step == 4 and not args.speed_only:
            from max_kl import opus_exclusions

            opus_exclusions()
        if args.step == 5 and not args.dry_run:
            leak.inputs(args.request, args.request_sha256, args.loop_panel, args.loop_panel_sha256)


def require_proposal(args, step1):
    require(
        args.keep.read_bytes() == (step1 / "proposal.json").read_bytes(),
        "proposal differs from the campaign's frozen selection",
    )


def seal_pack_digest(campaign):
    """Record the SHA-256 of a published pack's sealed artifact instance.

    The pack seal binds the instance by stat identity. The digest is taken through one
    descriptor whose identity equals the seal's before and after hashing; since a write would
    change the instance's ctime, it is the content of the sealed instance. A swap from this
    base must stream exactly these bytes.
    """
    require(campaign.name != UNBOUND_PACK_SEAL_CAMPAIGN, "c2's pack seal is not instance-bound")
    step2 = campaign / "step2"
    raw, sealed = require_published_pack(step2 / "verdict")
    record = step2 / PACK_DIGEST
    require(not record.exists(), "the pack digest is already recorded")
    hashed = artifact_identity(step2 / "superset.ninfer")
    require(hashed["snapshot"] == sealed["artifact"], "packed artifact is not the sealed instance")
    leak.write_seal(
        record,
        dict(
            verdict_sha256=hashlib.sha256(raw).hexdigest(),
            artifact=sealed["artifact"],
            sha256=hashed["sha256"],
        ),
    )


def swap_pack_seal(work, result, freeze_sha256, admitted):
    """Return the seal of a swap pack, derived only from verified sources.

    Every field comes from the swap receipt (its verified output instance, packed freeze and
    imatrix, copied embedding hash and base binding), the admitted base seal and digest
    (`admitted`: their SHA-256s and the base seal's embedding binding) and the admitted step 1
    freeze (`freeze_sha256`). The packer's `result` is only a cross-check: it must equal the
    derived seal exactly, so a changed, missing or extra field refuses.
    """
    raw = (work / SWAP_RECEIPT).read_bytes()
    receipt = json.loads(raw)
    binding, packed = swap_binding(raw, receipt["output_identity"])
    embedding = admitted["embedding"]
    require(
        binding["base_seal_sha256"] == admitted["base_seal_sha256"]
        and binding["base_digest_sha256"] == admitted["base_digest_sha256"]
        and packed["freeze_sha256"] == freeze_sha256
        and receipt["object_sha256"][EMBEDDING_NAME] == embedding["sha256"],
        "the swap receipt differs from the admitted base, freeze or embedding",
    )
    sealed = dict(
        freeze_sha256=freeze_sha256,
        embedding=embedding,
        importance=dict(kind=SEALED_IMPORTANCE, imatrix_sha256=packed["imatrix_sha256"]),
        artifact=receipt["output_identity"],
        swap=binding,
    )
    require(result == sealed, "the pack result differs from the swap's verified sources")
    return sealed


def require_derived_swap(args, step1):
    """Pack a derived step 1 freeze only as a swap from the sealed base it was derived from.

    The swap converter replays the freeze's target map over that admitted base; a full pack
    would not, so it never packs a derived selection. Call after `swap_base_options`.
    """
    frozen = load(step1 / "freeze.json")
    # `profiles.DERIVED_FIELDS`, which this interpreter cannot import from this checkout.
    lineage = frozen.keys() & {"target_map", "base_freeze_sha256"}
    if lineage:
        require(
            len(lineage) == 2
            and args.swap_base is not None
            and args.swap_admitted["base_freeze_sha256"] == frozen["base_freeze_sha256"],
            "a derived freeze is packed only by a swap from the base it was derived from",
        )


def swap_base_options(args):
    """Bind a swap pack to a sealed base campaign's published step 2 pack and its digest.

    The base's pack seal must be sealed importance on the same artifact instance, and its
    digest record must bind those seal bytes. The swap converter checks the seal, the digest
    record and the streamed bytes itself; the base need not have passed step 3, because the
    swapped candidate runs its own steps 3, 4b and 4a.
    """
    base = HERE / "runs" / f"max-{args.swap_base}"
    require(base.name != UNBOUND_PACK_SEAL_CAMPAIGN, "a swap base needs an instance-bound seal")
    pack = base / "step2/verdict"
    raw, sealed = require_published_pack(pack)
    digest_raw = (base / "step2" / PACK_DIGEST).read_bytes()
    record = json.loads(digest_raw)
    require(
        record["verdict_sha256"] == hashlib.sha256(raw).hexdigest()
        and record["artifact"] == sealed["artifact"],
        "the base pack digest does not bind its published seal",
    )
    # The converter reads these paths again and refuses any bytes but the admitted ones.
    args.swap_admitted = dict(
        base_seal_sha256=hashlib.sha256(raw).hexdigest(),
        base_digest_sha256=hashlib.sha256(digest_raw).hexdigest(),
        base_freeze_sha256=sealed["freeze_sha256"],
        embedding=sealed["embedding"],
    )
    return [
        "--swap-base",
        base / "step2/superset.ninfer",
        "--swap-base-step1",
        base / "step1",
        "--swap-base-seal",
        pack,
        "--swap-base-digest",
        base / "step2" / PACK_DIGEST,
        "--swap-base-seal-sha256",
        args.swap_admitted["base_seal_sha256"],
        "--swap-base-digest-sha256",
        args.swap_admitted["base_digest_sha256"],
    ]


def frozen_pack_options(work, step1):
    adopted = adopted_collection(step1)
    return [
        *pack_options(work, step1 / "keep.json", step1 / "protected.json"),
        "--freeze",
        step1 / "freeze.json",
        "--native-keep",
        step1 / "native.json",
        "--confirmation",
        work.parent / "step0/screen.json",
        *(adopted[1] if adopted else []),
    ]


def freeze_inputs(args, work, confirmation):
    proposal = work / "proposal.json"
    proposal.write_bytes(args.keep.read_bytes())
    protected = work / "protected.json"
    protected.write_bytes(private_path(args.keep.parent / "PROTECTED.json").read_bytes())
    if args.derive_from:
        # Derive only from a pack seal bound to its instance, the base a step 2 swap would copy;
        # the packer applies the map only to the freeze bytes that seal binds.
        base = HERE / "runs" / f"max-{args.derive_from}"
        require(base.name != UNBOUND_PACK_SEAL_CAMPAIGN, "a derived freeze needs a bound seal")
        _, sealed = require_published_pack(base / "step2/verdict")
        sp.run(
            [
                *pack_options(work, proposal, protected),
                "--confirmation",
                confirmation,
                "--derive-from",
                base / "step1",
                "--derive-freeze-sha256",
                sealed["freeze_sha256"],
                "--target-map",
                args.target_map,
            ],
            env=env(PACK_ENV),
            check=True,
        )
        return
    sp.run(
        [
            *pack_options(work, proposal, protected),
            "--confirmation",
            confirmation,
            "--selector-report",
            private_path(args.keep.parent / "report.json"),
            "--hot-mirror-min-bytes",
            str(args.hot_mirror_min_bytes),
            *(["--native-keep", args.native_keep] if args.native_keep else []),
        ],
        env=env(PACK_ENV),
        check=True,
    )


def prepare_step1(args, work, confirmed):
    if not confirmed:
        sp.run(
            [*pack_options(work, args.keep, None), "--dry-run", "--before-fit"],
            check=True,
            env=env(PACK_ENV),
        )
        dry_collect(args, args.keep)
        return

    # Publish only a complete freeze, not a collection verdict. Reproduce it before collecting
    # so a CPU-reviewed freeze cannot silently select different inputs from the live command.
    with TemporaryDirectory(dir=work.parent) as temp:
        frozen = Path(temp) / "step1"
        frozen.mkdir(mode=0o700)
        freeze_inputs(args, frozen, work.parent / "step0/screen.json")
        options = frozen_pack_options(work, frozen)
        sp.run([*options, "--dry-run"], check=True, env=env(PACK_ENV))
        if work.exists():
            require(
                all(
                    (work / name).read_bytes() == (frozen / name).read_bytes()
                    for name in FROZEN_FILES
                ),
                "step 1 inputs differ from the CPU freeze",
            )
        if args.dry_run:
            if not args.reuse_collection:
                dry_collect(args, frozen / "keep.json", frozen)
        elif not work.exists():
            frozen.rename(work)


def dry_collect(args, keep, frozen=None):
    call = collect_options(args, keep)
    sp.run(
        [
            MPY,
            REFERENCE / COLLECTOR,
            "--source",
            call.source,
            "--keep",
            call.keep,
            "--manifest",
            call.manifest,
            "--audit-receipt",
            call.audit_receipt,
            "--out",
            call.out,
            "--dry-run",
            *(
                ["--freeze", frozen / "freeze.json", "--native-keep", frozen / "native.json"]
                if frozen
                else []
            ),
        ],
        check=True,
        env=env(REFERENCE_ENV),
    )


def runner_image(args):
    image_id = sp.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", args.image], text=True, timeout=15
    ).strip()
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", image_id), "invalid runner image ID")
    return image_id


def runner_executable(args, work):
    image_id = runner_image(args)
    server_sha = (
        sp.check_output(
            [*container(args, work, False, image_id=image_id), "--server-sha256"],
            text=True,
            timeout=120,
        )
        .rstrip()
        .rpartition("\n")[2]
    )  # The image entrypoint may print a startup banner.
    require(re.fullmatch(r"[0-9a-f]{64}", server_sha), "invalid server binary SHA-256")
    return dict(image_id=image_id, build_dir=args.build_dir, server_sha256=server_sha)


def run_numerics(args, work, guard, fds):
    executable = runner_executable(args, work)
    image_id = executable["image_id"]
    require(
        args.expected_server_sha256 in (None, executable["server_sha256"]),
        "step 3 server SHA-256 differs from the reviewed build",
    )
    beat = work / "heartbeat"
    guard.run(
        [
            *container(args, work, True, image_id=image_id),
            "--image-id",
            image_id,
            "--expected-server-sha256",
            executable["server_sha256"],
        ],
        fds,
        progress=beat,
        container=True,
    )
    tested = load(work / "tested-inputs.json")
    require(tested["executable"] == executable, "numerics runner executable changed")
    require(
        file_stamp(work.parent / "step2/superset.ninfer") == tested["artifact"]["snapshot"],
        "packed artifact changed after numerics",
    )
    publish_verdict(work, dict(status="PASS", **tested), guard)
    if args.attribute_speed:
        # The keeper still fences probe teardown under the GPU locks, even after PASS is public.
        try:
            guard.run(
                container(args, work, True, image_id=image_id, timing=True),
                fds,
                progress=beat,
                container=True,
            )
        except Exception as error:
            with suppress(OSError):
                print(f"Diagnostic speed attribution failed: {error}", flush=True)


def tested_runner_inputs(args, work, tested, artifact_path):
    executable = runner_executable(args, work)
    require(executable == tested["executable"], "step 3 executable environment changed")
    artifact = artifact_identity(artifact_path)
    require(artifact["sha256"] == tested["artifact"]["sha256"], "step 3 packed artifact changed")
    return executable, artifact


def leak_campaign(args, work, guard, fds):
    numerics, tested = numerics_receipt(work, args)
    artifact_path = work.parent / "step2/superset.ninfer"
    executable, artifact = tested_runner_inputs(args, work, tested, artifact_path)
    guard.check()
    root = args.leak_out
    root.mkdir(mode=0o700, exist_ok=True)
    private_path(root)
    config = dict(
        numerics=numerics,
        release_rule=args.release_rule,
        request_sha256=args.request_sha256,
        loop_panel_sha256=args.loop_panel_sha256,
        port=args.port,
        executable=executable,
        artifact=artifact,
        engram=file_stamp(ENGRAM),
    )
    for path in (
        HERE / "max_profile.py",
        HERE / "max_leak.py",
        HERE / "max_gpu.py",
        HERE / "max_inputs.py",
        HERE / "stage1.py",
        HERE / "stage1_gpu.py",
        HERE / "stage1_container.py",
        SOURCE / "tokenizer.json",
        TURNCTL / "tools/reference/deepseek_v4_1_flash/leak_gate_1214.py",
        TURNCTL / "tools/reference/deepseek_v4_1_flash/post_answer_deliberation.py",
    ):
        with path.open("rb") as stream:
            config[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    binding = root / "inputs.json"
    if not binding.exists():
        require(
            not any(leak.seal_path(root, i).exists() for i in range(len(leak.BLOCKS))),
            "sealed blocks have no input binding",
        )
        leak.write_seal(binding, config)
    raw = binding.read_bytes()
    require(json.loads(raw) == config, "sealed replay inputs or executable environment changed")
    binding_sha256 = hashlib.sha256(raw).hexdigest()
    prefix = leak.read_prefix(root, binding_sha256)
    if len(prefix) < len(leak.BLOCKS):
        check_idle(25 * GIB, check=guard.check)
    for index in range(len(prefix), len(leak.BLOCKS)):
        print(
            f"Running ABBA block {index + 1}/{len(leak.BLOCKS)} ({leak.BLOCKS[index][0]})",
            flush=True,
        )
        try:
            guard.run(
                [
                    *container(args, work, True, image_id=executable["image_id"]),
                    "--image-id",
                    executable["image_id"],
                    "--binding-sha256",
                    binding_sha256,
                    "--attempt",
                    str(args.attempt),
                    "--block",
                    str(index),
                    "--port",
                    str(args.port),
                    "--request",
                    str(args.request),
                    "--request-sha256",
                    args.request_sha256,
                    "--loop-panel",
                    str(args.loop_panel),
                    "--loop-panel-sha256",
                    args.loop_panel_sha256,
                    "--leak-out",
                    str(root),
                ],
                fds,
                progress=work / "heartbeat",
                container=True,
                cap=3 * leak.BLOCK_ESTIMATES[index],
            )
        except Exception as error:
            # A truncated, unparsable or otherwise failed capture seals no block, so capture
            # coverage is incomplete: no verdict, as for an incomplete judgement. The visit's
            # failure diagnostic and this log keep the cause; a later attempt reruns the block.
            raise AwaitingJudgement(
                f"leak gate capture coverage incomplete: block {index + 1} visit failed: {error}"
            ) from error
        prefix = leak.read_prefix(root, binding_sha256)
        if len(prefix) != index + 1:
            raise AwaitingJudgement("leak gate capture coverage incomplete: block without a seal")
    require(numerics_receipt(work, args)[0] == numerics, "numerics verdict changed")
    require(binding.read_bytes() == raw, "sealed replay input binding changed")
    require(file_stamp(artifact_path) == artifact["snapshot"], "packed artifact changed")
    require(file_stamp(ENGRAM) == config["engram"], "Engram changed")
    try:
        judgement, attestation = leak.read_judgement(root, prefix)
    except leak.IncompleteJudgement as error:
        # Invalid or partial coverage is not a screen result: publish nothing, as when unjudged.
        raise AwaitingJudgement(
            f"leak gate judgement does not cover the work list: {error}"
        ) from error
    result = leak.report(prefix, judgement, release_rule=args.release_rule)
    leak.write_seal(root / "summary.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)
    incident = result["status"]
    # The judged leak count needs a private judgement of the work list (leak.judge_worklist)
    # in root/judged.json. Until it exists no verdict is published; rerunning this step after
    # judging visits no block and only scores the sealed blocks.
    if incident == "awaiting_judgement":
        raise AwaitingJudgement("leak gate awaiting_judgement")
    publish_verdict(
        work,
        dict(
            status="PASS" if incident == "pass" else "FAIL",
            incident_status=incident,
            release_rule=args.release_rule,
            checks=result["checks"],
            improved_over_cal1=result["improved_over_cal1"],
            numerics=numerics,
            binding_sha256=binding_sha256,
            judgement=dict(attestation, release_rule=args.release_rule),
            completion_ids_sha256=[leak.completion_ids_digest(root, i) for i in range(len(prefix))],
        ),
        guard,
    )
    require(incident == "pass", f"leak gate {incident}")


def adopt_quality_screen(args, work, numerics):
    donor = work.parent / step_name(4, args.reuse_screen)
    require(donor.resolve().parent == work.parent.resolve(), "screen is from a different campaign")
    raw = (donor / SCREEN_RECEIPT).read_bytes()
    receipt = json.loads(raw)
    require(receipt["campaign"] == args.id, "screen is from a different campaign")
    require(receipt["attempt"] == args.reuse_screen, "screen is from a different attempt")
    require(receipt["numerics"] == numerics, "screen used a different step 3 receipt")
    readouts = {}
    for name in SCREEN_READOUTS:
        data = (donor / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == receipt["readouts"][name], f"changed {name}")
        readouts[name] = json.loads(data)
    # Keep the donor's measurement untouched; the new attempt applies its own release policy.
    for name, report_only in zip(
        SCREEN_READOUTS, (args.release_rule == "beat-cal1", args.precision_report_only), strict=True
    ):
        leak.write_seal(work / name, dict(readouts[name], report_only=report_only))
    return dict(
        attempt=args.reuse_screen,
        path=str((donor / SCREEN_RECEIPT).relative_to(work.parent)),
        sha256=hashlib.sha256(raw).hexdigest(),
        readouts=receipt["readouts"],
    )


def seal_quality_screen(args, work, numerics, reused):
    precision = load(work / "precision.json")
    require(
        isinstance(precision["passed"], bool)
        and precision["report_only"] is args.precision_report_only,
        "invalid protected precision receipt",
    )
    receipt = dict(
        campaign=args.id,
        attempt=args.attempt,
        numerics=numerics,
        precision={key: precision[key] for key in ("passed", "report_only")},
        readouts={name: file_sha256(work / name) for name in SCREEN_READOUTS},
    )
    if reused is not None:
        receipt["reuse_screen"] = reused
    leak.write_seal(work / SCREEN_RECEIPT, receipt)
    return receipt


def quality_screen_verdict(receipt):
    keys = ("numerics", "precision", "readouts", "reuse_screen")
    return {key: receipt[key] for key in keys if key in receipt}


def qualify_quality(args, work, guard, fds, gpu_env):
    numerics, tested = numerics_receipt(work, args)
    screened = require_leak_completion(work, args, numerics)
    relative = args.release_rule == "beat-cal1"
    artifact_path = work.parent / "step2/superset.ninfer"
    executable, artifact = tested_runner_inputs(args, work, tested, artifact_path)
    snapshot = json.dumps(artifact["snapshot"])
    keep = work.parent / "step1/keep.json"
    confirmation = work.parent / "step0/screen.json"
    worker_env = env(HYBRID_ENV, gpu=True) | gpu_env
    reused = None
    if args.reuse_screen is not None:
        reused = adopt_quality_screen(args, work, numerics)
    else:
        guard.run(
            [
                MPY,
                HERE / "max_screen.py",
                "--keep",
                keep,
                "--native-keep",
                work.parent / "step1/native.json",
                "--artifact",
                artifact_path,
                "--artifact-snapshot",
                snapshot,
                "--confirmation",
                confirmation,
                "--out",
                work / "precision.json",
                *(["--bos-report-only"] if relative else []),
                *(["--precision-report-only"] if args.precision_report_only else []),
            ],
            fds,
            progress=work / "heartbeat",
            env=worker_env,
        )
    screen = seal_quality_screen(args, work, numerics, reused)
    bos = load(work / "bos.json")
    require(
        bos["passed"] or relative, "packed BOS residual peak is outside 10% of full; see bos.json"
    )
    precision = screen["precision"]
    require(
        precision["passed"] or precision["report_only"],
        "protected precision gate failed; see numeric report",
    )
    guard.run(
        [
            MPY,
            HERE / "max_kl.py",
            *(["--non-inferior"] if relative else []),
            work,
            keep,
            confirmation,
            snapshot,
        ],
        fds,
        progress=work / "heartbeat",
        env=worker_env,
    )
    require(runner_executable(args, work) == executable, "executable environment changed during 4a")
    require(numerics_receipt(work, args)[0] == numerics, "numerics verdict changed during 4a")
    require(
        require_leak_completion(work, args, numerics) == screened,
        "selected 4b attestation changed during 4a",
    )
    require(file_stamp(artifact_path) == artifact["snapshot"], "packed artifact changed during 4a")
    require(
        all(file_sha256(work / name) == sha for name, sha in screen["readouts"].items()),
        "screen readouts changed during 4a",
    )
    evidence = quality_screen_verdict(screen)
    evidence["readouts"] = screen["readouts"] | {
        name: file_sha256(work / name) for name in ("kl-work.json", "kl-decomp.json")
    }
    require(
        not relative
        or screened["improved_over_cal1"]
        or any(
            load(work / f"kl-{view}.json")["paired_family_ci95_nats"][0] > 0
            for view in ("work", "decomp")
        ),
        "beat-cal1 needs an improvement in 4b or paired KL",
    )
    publish_verdict(
        work,
        dict(
            status="PASS",
            release_rule=args.release_rule,
            leak=screened,
            bos=bos,
            executable=executable,
            artifact=artifact,
            **evidence,
        ),
        guard,
    )


def execute(args, work):
    from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

    guard = Supervisor(work, args.step, estimate=ESTIMATES[args.step], stall=leak.STALL)
    beat = work / "heartbeat"
    step1 = work.parent / "step1"
    keep = step1 / "keep.json"
    if args.step >= 2:
        require_proposal(args, step1)
        bf16 = source_bf16_embedding(work, args) if args.step == 2 else qualification_bf16(work)
        supplied = (
            *frozen_pack_options(work, step1),
            *(["--source-bf16-embedding"] if bf16 else []),
            "--audit-receipt",
            args.audit,
            "--collection",
            args.collection,
        )
        if args.step == 2:
            copy = (
                ["--payload-source-receipt", args.payload_source_receipt]
                if args.payload_source_receipt
                else []
            )
            base = swap_base_options(args) if args.swap_base else []
            require_derived_swap(args, step1)
            # No GPU devices or locks during quantization.
            guard.run(
                ["ionice", "-c3", *supplied, *copy, *base], [], progress=beat, env=env(PACK_ENV)
            )
            if bf16:
                result_path = work / PACK_RESULT
                result = load(result_path)
                if args.swap_base:
                    result = swap_pack_seal(
                        work, result, file_sha256(step1 / "freeze.json"), args.swap_admitted
                    )
                require(
                    result.keys() - {"swap"}
                    == {"freeze_sha256", "embedding", "importance", "artifact"}
                    and ("swap" in result) == bool(args.swap_base)
                    and result["importance"]["kind"] == SEALED_IMPORTANCE,
                    "invalid pack result",
                )
                # The packer stamped the instance it verified; publish only that instance.
                require(
                    result["artifact"] == file_stamp(work / "superset.ninfer"),
                    "packed artifact is not the instance the packer verified",
                )
                result_path.unlink()
                publish_verdict(
                    work,
                    dict(result, status="PASS", supervised=True),
                    guard,
                    record_name=PACK_VERDICT_RECORD,
                )
            return
        guard.run(
            [*supplied, "--check-packed", work.parent / "step2/superset.ninfer"],
            [],
            env=env(PACK_ENV),
        )
    if args.step == 1 and args.reuse_collection:
        adopt_collection(args, work, guard)
        return
    with ExitStack() as stack:
        fds = guard.locks(stack)
        if args.step == 1:
            guard.calibration(
                collect_options(args, keep),
                fds,
                worker_name=COLLECTOR,
                worker_inputs=[
                    "--freeze",
                    str(step1 / "freeze.json"),
                    "--native-keep",
                    str(step1 / "native.json"),
                ],
            )
            return
        if args.step == 5:
            leak_campaign(args, work, guard, fds)
            return
        quality = args.step == 4 and not args.speed_only
        if quality:
            check_idle(61 * GIB, KL_GROUP_FLOOR, check=guard.check)
        else:
            check_idle((45 if args.step == 0 else 25) * GIB, check=guard.check)
        gpu_env = {watch.HEARTBEAT_ENV: str(beat)}
        if args.step == 0:
            guard.run(
                [
                    MPY,
                    HERE / "max_screen.py",
                    "--outliers",
                    args.keep.parent / "outlier-report.json",
                    "--ablation",
                    work / "ablation.json",
                    "--out",
                    work / "screen.json",
                ],
                fds,
                progress=beat,
                env=env(REFERENCE_ENV, gpu=True) | gpu_env,
            )
            return
        if quality:
            qualify_quality(args, work, guard, fds, gpu_env)
            return
        if args.step == 3:
            run_numerics(args, work, guard, fds)
            return
        guard.run(container(args, work, True), fds, progress=beat, container=True)
        band = "met" if (work / "speed.pass").is_file() else "not met"
        print(f"Diagnostic speed band: {band}; see speed.jsonl", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=MODE)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute-reviewed", action="store_true")
    mode.add_argument("--freeze-only", action="store_true", help="publish step 1 inputs on CPU")
    mode.add_argument(
        "--seal-pack-digest",
        action="store_true",
        help="step 2: record the SHA-256 of the published pack, which a swap base needs",
    )
    parser.add_argument("--keep", type=Path)
    parser.add_argument("--native-keep", type=Path, help="step-1 approved sensitivity upgrades")
    parser.add_argument("--ablation-watchdog", type=Path)
    parser.add_argument("--ablation-output", type=Path, default=PRIVATE / "turnctl-confirmation")
    parser.add_argument("--audit", type=Path, default=V4_RECEIPT)
    parser.add_argument(
        "--reuse-collection",
        metavar="ID",
        help="step 1: adopt this campaign's sealed collection instead of collecting on the GPU",
    )
    parser.add_argument(
        "--derive-from",
        metavar="ID",
        help="step 1: freeze --target-map over this sealed campaign's freeze instead of fitting",
    )
    parser.add_argument("--target-map", type=Path, help="step 1: exact record states to derive")
    parser.add_argument(
        "--payload-source-receipt",
        type=Path,
        help="step 2: read checkpoint payloads from the copy this source_copy.py receipt proves",
    )
    parser.add_argument(
        "--swap-base",
        metavar="ID",
        help="step 2: copy unchanged records from this sealed campaign's published pack",
    )
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--build-dir", default=BUILD)
    parser.add_argument("--expected-server-sha256", help="step 3: pin the reviewed server ELF")
    parser.add_argument("--hot-mirror-min-bytes", type=int, default=0)
    parser.add_argument("--prod-kv", type=int, default=2_970_000)
    parser.add_argument("--cal1-kv", type=int, default=2_970_000)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--speed-only", action="store_true", help="run optional 4a speed bands")
    parser.add_argument(
        "--measure-only",
        action="store_true",
        help="4a: absolute candidate KL and top-1 vs full, without a gate verdict",
    )
    parser.add_argument(
        "--release-rule",
        choices=leak.RELEASE_RULES,
        help="required 4a and 4b rule (default: strict)",
    )
    parser.add_argument(
        "--precision-report-only",
        action="store_true",
        help="beat-cal1 4a: record protected precision failures without blocking paired KL",
    )
    parser.add_argument(
        "--reuse-screen",
        type=int,
        metavar="ATTEMPT",
        help="required 4a: reuse an earlier sealed BOS and precision screen bound to step 3",
    )
    parser.add_argument(
        "--leak-attempt",
        type=int,
        help="select the completed 4b attempt for required 4a (default: 1)",
    )
    parser.add_argument(
        "--allow-before-leak",
        action="store_true",
        help="dry run only: run required 4a without a judged 4b PASS",
    )
    parser.add_argument(
        "--attribute-speed", action="store_true", help="add two short step-3 timing probes"
    )
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--previous-attempt", type=int, default=1)
    parser.add_argument("--port", type=int, default=18077)
    parser.add_argument("--request", type=Path, default=PRIVATE / "turnctl-replay/request-a.json")
    parser.add_argument("--request-sha256")
    parser.add_argument(
        "--loop-panel", type=Path, default=PRIVATE / "turnctl-replay/loop-panel.json"
    )
    parser.add_argument("--loop-panel-sha256")
    parser.add_argument("id")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", args.id):
        parser.error("invalid campaign ID")
    if args.measure_only:
        from max_kl_measure import CAMPAIGNS, launch

        if (
            args.step != 4
            or args.id not in CAMPAIGNS
            or not (args.dry_run or args.execute_reviewed)
            or args.keep is not None
            or args.speed_only
            or args.release_rule is not None
            or args.precision_report_only
            or args.reuse_screen is not None
            or args.leak_attempt is not None
            or args.allow_before_leak
            or args.attempt != 1
            or args.previous_attempt != 1
        ):
            parser.error("measurement-only 4a selects 03u4n or 03n, without gate options")
        os.umask(0o077)
        os.environ.update(GPU_OFF, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        launch(args.id, dry_run=args.dry_run)
        return 0
    if (args.keep is None) != args.seal_pack_digest or (args.seal_pack_digest and args.step != 2):
        parser.error(
            "every step needs the campaign keep; only step 2's --seal-pack-digest omits it"
        )
    if (
        args.attempt < 1
        or args.previous_attempt < 1
        or (args.attempt != 1 and args.step < 3)
        or (args.previous_attempt != 1 and args.step < 4)
    ):
        parser.error("only numerics, qualification and leak allow immutable retries")
    if args.speed_only and args.step != 4:
        parser.error("only step 4a supports --speed-only")
    gate = args.step in (4, 5) and not args.speed_only
    if args.release_rule is not None and not gate:
        parser.error("only required 4a and 4b support --release-rule")
    args.release_rule = args.release_rule or "strict"
    quality = args.step == 4 and not args.speed_only
    if args.precision_report_only and not (quality and args.release_rule == "beat-cal1"):
        parser.error("--precision-report-only requires beat-cal1 4a")
    if args.reuse_screen is not None and not (quality and 1 <= args.reuse_screen < args.attempt):
        parser.error("--reuse-screen requires an earlier positive 4a attempt")
    if args.leak_attempt is not None or args.allow_before_leak:
        if args.step != 4 or args.speed_only:
            parser.error("only required 4a selects or overrides the 4b completion")
        if args.leak_attempt is not None and (args.leak_attempt < 1 or args.allow_before_leak):
            parser.error("select a positive --leak-attempt or use --allow-before-leak, not both")
        if args.allow_before_leak and not args.dry_run:
            # A live required 4a always needs the judged 4b PASS (candidate 3 onward).
            parser.error("--allow-before-leak is for required 4a dry runs only")
    if args.leak_attempt is None:
        args.leak_attempt = 1
    if args.attribute_speed and args.step != 3:
        parser.error("only step 3 supports --attribute-speed")
    if not re.fullmatch(r"/build/[a-zA-Z0-9][a-zA-Z0-9_-]*", args.build_dir):
        parser.error("--build-dir must select a named subdirectory of /build")
    if args.expected_server_sha256 is not None and (
        args.step != 3 or not re.fullmatch(r"[0-9a-f]{64}", args.expected_server_sha256)
    ):
        parser.error("--expected-server-sha256 requires step 3 and a lowercase SHA-256")
    if args.repeats < 4 or args.repeats % 2:
        parser.error("need an even number of matched wave pairs, at least four")
    if args.freeze_only and args.step != 1:
        parser.error("only step 1 supports --freeze-only")
    if args.reuse_collection is not None and (
        args.step != 1
        or args.freeze_only
        or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", args.reuse_collection)
        or args.reuse_collection == args.id
    ):
        parser.error("only a step 1 collection may adopt another valid campaign's collection")
    if (args.derive_from is None) != (args.target_map is None) or (
        args.derive_from is not None
        and (
            args.step != 1
            or args.native_keep
            or args.hot_mirror_min_bytes
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", args.derive_from)
            or args.derive_from == args.id
        )
    ):
        parser.error(
            "only step 1 derives a freeze, from another valid campaign with a target map; "
            "the map and the base set the overlay and Hot floor"
        )
    if args.payload_source_receipt is not None and args.step != 2:
        parser.error("only step 2 reads checkpoint payloads from a verified copy")
    if args.execute_reviewed or args.freeze_only:
        if args.step == 0 and args.ablation_watchdog is None:
            parser.error("step 0 requires the completed --ablation-watchdog watchdog.json")
        if args.step in (0, 1) and args.keep.name != "s-fill-protected.json":
            parser.error("steps 0 and 1 require the selector's s-fill-protected.json")
        if args.step == 5 and (
            not all(
                re.fullmatch(r"[a-f0-9]{64}", digest or "")
                for digest in (args.request_sha256, args.loop_panel_sha256)
            )
            or not 1 <= args.port <= 65535
        ):
            parser.error(
                "step 4 leak needs both approved SHA-256 digests and a valid loopback port"
            )
    os.umask(0o077)
    os.environ.update(
        GPU_OFF,
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    os.environ.pop("NINFER_DEEPSEEK_ROUND_TIMING", None)
    if args.seal_pack_digest:
        seal_pack_digest(HERE / "runs" / f"max-{args.id}")
        return 0
    args.keep = args.keep.resolve(strict=True)
    if args.native_keep and args.step != 1:
        parser.error("only step 1 selects additional native records")
    if not 0 <= args.hot_mirror_min_bytes < 1 << 63 or (
        args.step != 1 and args.hot_mirror_min_bytes
    ):
        parser.error("only step 1 freezes the Hot mirror floor; it must be nonnegative")
    if args.native_keep:
        args.native_keep = private_path(args.native_keep)
    if args.target_map:
        args.target_map = private_path(args.target_map)
    if args.execute_reviewed and args.step == 5:
        args.request = private_path(args.request)
        args.loop_panel = private_path(args.loop_panel)
    campaign = HERE / "runs" / f"max-{args.id}"
    adopted = args.reuse_collection
    if args.step >= 2 and (record := adopted_collection(campaign / "step1")):
        adopted = record[0]
    args.collection = PRIVATE / f"max-profile-{adopted or args.id}"
    args.leak_out = PRIVATE / f"max-leak-{args.id}-abba"
    work = campaign / step_name(args.step, args.attempt, speed_only=args.speed_only)
    if args.attempt != 1:
        prior = campaign / step_name(args.step, args.attempt - 1, speed_only=args.speed_only)
        earlier = prior / "verdict"
        # An uncatchable stop leaves no verdict. The GPU keeper still fences removal under locks.
        if earlier.is_file():
            raw = earlier.read_bytes()
            retry = raw == b"FAIL\n" or (
                gate and raw != b"PASS\n" and json.loads(raw)["status"] == "FAIL"
            )
        else:
            retry = args.step == 5 and prior.is_dir()
        require(retry, "retry requires a failed or interrupted prior attempt")
    if args.step == 4 and not args.speed_only:
        require_leak_completion(work, args)
    require(args.swap_base is None or args.step == 2, "--swap-base selects a step 2 pack")
    if args.step == 1:
        require(
            not any((work / name).exists() for name in ("stage.log", "verdict")),
            "step 1 collection already started",
        )
        if args.freeze_only:
            require(not work.exists(), "step 1 freeze already exists")
        preflight(args, work)
        if args.freeze_only:
            print(f"CPU FREEZE COMPLETE: {work}")
            return 0
    elif args.dry_run:
        require(not work.exists(), "step output already exists")
        preflight(args, work)
    if args.dry_run:
        print("CPU DRY RUN PASS")
        return 0
    ablation = None
    if args.step == 0:
        watchdog = args.ablation_watchdog
        require(
            watchdog.is_file(), "awaiting completed ablation watchdog receipt; retry this command"
        )
        watchdog = private_path(watchdog)
        require(load(watchdog)["exit_status"] == 0, "ablation watchdog did not pass")
        ablation = selection_verdict(
            private_path(args.keep.parent), private_path(args.ablation_output), watchdog
        )
    if args.step != 1:
        work.mkdir(mode=0o700, parents=True)
    if ablation is not None:
        with (work / "ablation.json").open("x") as stream:
            json.dump(ablation, stream, allow_nan=False)
    with (work / "stage.log").open("x", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        status = "FAIL"
        verdict = work / "verdict"
        try:
            if args.step != 1:
                preflight(args, work)
            for key in ("TMPDIR", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                directory = work / key.lower()
                directory.mkdir()
                os.environ[key] = str(directory)
            try:
                execute(args, work)
            except AwaitingJudgement:
                status = None  # No verdict of any kind until the judgement covers the work list.
                raise
            status = "PASS"
        finally:
            failed_pack = args.step == 2 and status == "FAIL"
            if status is not None and (failed_pack or not verdict.exists()):
                staged = work / "verdict.tmp"
                if gate:
                    receipt = dict(status=status, release_rule=args.release_rule)
                    if args.step == 4:
                        bos = work / "bos.json"
                        if bos.is_file():
                            receipt["bos"] = load(bos)
                        screen = work / SCREEN_RECEIPT
                        if screen.is_file():
                            receipt.update(quality_screen_verdict(load(screen)))
                    staged.write_text(json.dumps(receipt, allow_nan=False) + "\n")
                else:
                    staged.write_text(status + "\n")
                staged.rename(verdict)
            if args.step == 2 and status == "FAIL":
                with suppress(FileNotFoundError):
                    (work / PACK_RESULT).unlink()
            with suppress(FileNotFoundError):
                (work / "heartbeat").unlink()
    return 0


if __name__ == "__main__":
    if Path(sys.executable) != MPY:
        os.execve(
            MPY,
            [str(MPY), "-u", __file__, *sys.argv[1:]],
            env(HYBRID_ENV if "--measure-only" in sys.argv else REFERENCE_ENV)
            | {"PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        )
    sys.exit(main())
