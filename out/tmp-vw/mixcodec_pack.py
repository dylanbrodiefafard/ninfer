"""Publish the qualification's code, marked W0, marked code and mixed packs on NVMe."""

import contextlib
import hashlib
import json
import os
from dataclasses import asdict

from mixcodec_inputs import binding, describe
from mixcodec_qual import file_identity, load, require, write

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash import mixed_decomp as mix
from tools.convert.deepseek_v4_1_flash import profiles as p


def exact(left, right):
    require(len(left) == len(right), "payload sizes differ")
    chunk = 8 << 20
    for begin in range(0, len(left), chunk):
        end = begin + chunk
        require(bytes(left[begin:end]) == bytes(right[begin:end]), f"payload differs at {begin}")


def is_decomp(name):
    return (
        "/router/decomp/" in name
        or "/routed_experts/decomp_extra/" in name
        or name in (p.DECOMP_MIRROR_FLOOR, p.DECOMP_CODEC_VERSION.name)
    )


def is_code(name):
    return "/router/code/" in name or "/routed_experts/extra/" in name


def same_selected(left, right, chosen, *, same_inventory=True):
    names = {obj.name for obj in left.objects if chosen(obj.name)}
    if same_inventory:
        require(
            names == {obj.name for obj in right.objects if chosen(obj.name)},
            "selected inventories differ",
        )
    require(left.identity == right.identity, "checkpoint identity differs")
    for name in sorted(names):
        require(
            p.object_spec(left.find(name)) == p.object_spec(right.find(name)),
            f"selected descriptor differs: {name}",
        )
        with left.payload(name) as a, right.payload(name) as b:
            try:
                exact(a, b)
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
    return len(names)


def same_w0_routes(w0, marked, receipt):
    for layer, core in enumerate(p.core_keep(w0)):
        prefix = p.layer_prefix(layer)
        active, records = mix._w0_records(w0, layer, core)
        for part in ("rows", "gate", "bias"):
            name = prefix + "router/decomp/" + part
            with w0.payload(name) as a, marked.payload(name) as b:
                exact(a, b)
        seen = set()
        for pair in p.CODEC_PAIRS:
            names = {obj.name for obj in marked.objects}
            specs = p.bucket_specs(layer, pair, 1)
            if specs[0].name not in names:
                continue
            for slot, source in enumerate(mix._ids(marked, specs[0].name)):
                old = records[source]
                require(source not in seen and old.pair == pair, "W0 selected pair differs")
                seen.add(source)
                for part, codec, spec in zip(("gate_up", "down"), pair, specs[1:], strict=True):
                    size = mix.plane_bytes(codec, part)
                    prior, _ = mix._read_plane(w0, old, part, size)
                    with marked.payload(spec.name) as raw:
                        exact(prior, raw[slot * size : (slot + 1) * size])
        expected = {
            source
            for source in active
            if source not in core or records[source].pair != p.default_pair(layer)
        }
        require(seen == expected, "W0 rewrite dropped an active bucket record")
    require(receipt["durable_bytes"] > 0, "empty W0 rewrite")


def forbidden(*_args):
    raise ValueError("same-content rewrite unexpectedly requested a supplied plane or router row")


@contextlib.contextmanager
def code_donor(path):
    """Hash the exact code objects to be copied, and hold their descriptor through use."""
    before = file_identity(path.stat())
    with Artifact.open(path) as code:
        require(before == file_identity(os.fstat(code.fileno())), "code donor changed during open")
        specs = mix.code_specs(code)
        hashed = hashlib.sha256()
        hashed.update(
            json.dumps([asdict(code.identity), *map(asdict, specs)], sort_keys=True).encode()
        )
        for spec in specs:
            with code.payload(spec.name) as data:
                hashed.update(data)
        require(
            before == file_identity(os.fstat(code.fileno())), "code donor changed during digest"
        )
        yield code, hashed.hexdigest()
        require(before == file_identity(os.fstat(code.fileno())), "code donor changed during use")


def candidate_changes(path, *, expected_sha256=None):
    changes = mix.read_pair_map(path, expected_sha256=expected_sha256)
    # A native-only or inherited-only selection cannot exercise mixed IQ.
    require(
        any(
            isinstance(pair, tuple) and pair != p.NATIVE_PAIR and pair != p.default_pair(layer)
            for (layer, _), pair in changes.items()
        ),
        "candidate must select a changed IQ codec pair",
    )
    return changes


def selection_audit(data):
    return {
        **data["w0"]["selection_policy"],
        "pair_map_sha256": data["pair_map"]["sha256"],
        "code_sha256": data["code_sha256"],
    }


AUDITS = (
    "checkpoint_audit",
    "collection_audit",
    "encoder_audit",
    "selection_audit",
    "selection_review",
)


def approval_digest(data):
    """Bind the owner's selection review to all inputs and outputs, excluding the review itself."""
    payload = {key: value for key, value in data.items() if key != "selection_review"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class ApprovedPlanes:
    """Resolve only exact, audited encoded planes; this is not a calibration or donor selector."""

    def __init__(self, approval, w0_inputs):
        self.root = approval.parent.resolve()
        raw = approval.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.data = json.loads(raw)
        self.used = set()
        require(self.data["w0"] == w0_inputs, "approved selection does not bind the W0 seal")
        require(self.data["selection_review"] is not None, "bundle has no owner selection review")
        audit = {key: self.checked_document(self.data[key]) for key in AUDITS}
        require(
            audit["selection_audit"] == selection_audit(self.data),
            "selection audit does not bind the exact policy, pair map and code donor",
        )
        review = audit["selection_review"]
        require(
            review["approval_payload_sha256"] == approval_digest(self.data)
            and review["approved_low_support_iq"] == self.data["low_support_iq"],
            "selection review does not approve these exact inputs and low-support IQ planes",
        )
        collection = audit["collection_audit"]
        require(
            collection["seal_sha256"] == w0_inputs["w0_collection_seal_sha256"]
            and all(collection[key] == value for key, value in w0_inputs["w0_collection"].items()),
            "encoder collection audit differs from W0",
        )
        checkpoint = audit["checkpoint_audit"]
        encoder = audit["encoder_audit"]
        for entry in self.data["planes"].values():
            donor = entry["donor"]
            if donor["kind"] == "inherited-cal1":
                require(donor["seal"] == w0_inputs["w0_sha256"], "cal1 donor differs from W0")
                continue
            require(
                donor["checkpoint"] == checkpoint["canonical"], "plane source differs from audit"
            )
            if donor["kind"] == "cal1-cpu-quantizer":
                require(
                    donor["imatrix_sha256"] == collection["imatrix_sha256"]
                    and encoder["quantizer"],
                    "IQ donor differs from audited collection or encoder",
                )
            else:
                require(donor["kind"] == "source-mxfp4", "unknown plane donor")
        path = self.checked_path(self.data["pair_map"])
        self.changes = candidate_changes(path, expected_sha256=self.data["pair_map"]["sha256"])

    def checked_path(self, identity):
        path = (self.root / identity["path"]).resolve(strict=True)
        require(path.is_relative_to(self.root), f"approval entry escapes its NVMe bundle: {path}")
        return path

    def checked_document(self, identity):
        path = self.checked_path(identity)
        data = path.read_bytes()
        require(
            hashlib.sha256(data).hexdigest() == identity["sha256"],
            f"approval digest mismatch: {path}",
        )
        return json.loads(data)

    def router(self, layer, source, part):
        return self.read("router_rows", f"{layer}:{source}:{part}")

    def plane(self, layer, source, part, codec):
        key = f"{layer}:{source}:{part}:{codec}"
        data = self.read("planes", key)
        info = self.data["planes"][key]
        require(
            info["recipe"] == self.data["recipes"][codec],
            f"plane uses a different encoding recipe: {key}",
        )
        return data, {
            "sha256": info["sha256"],
            "recipe": info["recipe"],
            "donor": info["donor"],
            "source": self.data["checkpoint_audit"]["sha256"],
            "calibration": self.data["collection_audit"]["sha256"],
            "encoder": self.data["encoder_audit"]["sha256"],
        }

    def read(self, table, key):
        info = self.data[table][key]
        path = self.checked_path(info)
        if "offset" in info:
            # The approval can bind a byte range in a sealed encoded donor without staging a copy.
            require(info["offset"] >= 0 and 0 < info["bytes"] <= 32 << 20, "bad donor plane range")
            with path.open("rb") as stream:
                stream.seek(info["offset"])
                data = stream.read(info["bytes"])
            require(len(data) == info["bytes"], f"short donor plane: {key}")
        else:
            require(path.stat().st_size <= 32 << 20, f"oversized supplied plane: {key}")
            data = path.read_bytes()
        require(
            hashlib.sha256(data).hexdigest() == info["sha256"], f"supplied plane changed: {key}"
        )
        self.used.add((table, key))
        return data

    def complete(self):
        all_planes = {
            (table, key) for table in ("planes", "router_rows") for key in self.data[table]
        }
        require(self.used == all_planes, "approval contains unused/stale supplied bytes")


def validate_code(prod, code):
    with Artifact.open(prod) as left, Artifact.open(code) as right:
        specs = p.validate_profile_directory(right)
        require(
            sum(
                right.find(s.name).bytes
                for s in specs
                if is_code(s.name) and s.name.endswith(("/gate_up", "/down"))
            )
            == 1_499_996_160,
            "wrong code IQ inventory",
        )
        checked = same_selected(left, right, lambda n: not is_code(n))
        embedding = left.find("text/token_embedding")
        require(
            embedding.format == "GGML_Q5_K"
            and any(o.name.startswith("dspark/") for o in left.objects),
            "served check needs native Q5_K embedding and active DSpark",
        )
    return checked


def pack(args):
    sealed_w0, protected, frozen, audited = binding(args.w0)
    output = args.output
    target = output / f"{args.kind}.ninfer"
    ledger = output / f"{args.kind}.json"
    if args.kind != "candidate" and ledger.exists():
        require(load(ledger)["artifact"] == describe(target), f"{args.kind} pack changed")
        return
    if args.kind == "code":
        require(not target.exists(), f"unsealed output: {target}; move offline before retrying")
        # The build command runs the canonical code packer, which audits collection/source/keep.
        # Publish only after independently checking all retained production bytes, including DSpark.
        checked = validate_code(args.prod, args.code_staging)
        os.link(args.code_staging, target)
        args.code_staging.unlink()
        write(
            ledger,
            {
                "artifact": describe(target),
                "prod": describe(args.prod),
                "exact_retained_objects": checked,
            },
        )
        return
    changes = {}
    approval = None
    if args.kind == "candidate":
        approval = ApprovedPlanes(args.approval, audited)
        changes = approval.changes
        audited["approval_sha256"] = approval.sha256
        audited["encoding_audits"] = {key: approval.data[key]["sha256"] for key in AUDITS}
    pending = output / f".{args.kind}.unchecked.ninfer"
    with contextlib.ExitStack() as context:
        w0 = context.enter_context(sealed_w0.open())
        extras = {}
        if approval:
            code, code_sha = context.enter_context(code_donor(output / "code.ninfer"))
            require(code_sha == approval.data["code_sha256"], "code donor differs from approval")
            audited["code_sha256"] = code_sha
            if ledger.exists():
                receipt = load(ledger)
                require(
                    receipt["inputs"] == audited and receipt["artifact"] == describe(target),
                    "candidate pack or its audited inputs changed",
                )
                return
            extras["code_source"] = code
        elif args.kind == "marked_code":
            code = context.enter_context(Artifact.open(output / "code.ninfer"))
            extras["inactive_base"] = code
        require(not target.exists(), f"unsealed output: {target}; move offline before retrying")
        receipt = mix.assemble_mixed_decomp(
            w0,
            pending,
            changes,
            protected=protected,
            ceiling_bytes=frozen["durable_bytes"],
            restore_router=approval.router if approval else forbidden,
            supply_plane=approval.plane if approval else forbidden,
            audited_inputs=audited,
            **extras,
        )
        if approval:
            approval.complete()
        else:
            require(receipt["durable_bytes"] == frozen["durable_bytes"], "W0 durable bytes changed")
        marked = context.enter_context(Artifact.open(pending))
        if args.kind == "marked_code":
            receipt["exact_inactive_objects"] = same_selected(
                code, marked, lambda n: not is_decomp(n)
            )
        else:
            receipt["exact_inactive_objects"] = same_selected(
                w0,
                marked,
                lambda n: not is_decomp(n) and not is_code(n),
            )
            if approval:
                receipt["exact_code_objects"] = same_selected(code, marked, is_code)
        if not approval:
            same_w0_routes(w0, marked, receipt)
        native_bytes = wide = 0
        for layer in receipt["layers"]:
            active = [
                record["new"] for record in layer["records"].values() if record["new"] != "dropped"
            ]
            native_bytes += sum(mix._record_size(pair) for pair in active if pair == p.NATIVE_PAIR)
            layer["router_rows"] = len(active)
            layer["router_bucket"] = 224 if len(active) <= 224 else 320
            layer["durable_bytes"] = sum(map(mix._record_size, active))
            wide += int(layer["router_bucket"] == 320)
        receipt |= dict(
            native_bytes=native_bytes,
            wide_layers=wide,
            hot_mirror_min_bytes=frozen["hot_mirror_min_bytes"],
        )
    os.link(pending, target)
    pending.unlink()
    write(ledger, receipt | {"artifact": describe(target)})
