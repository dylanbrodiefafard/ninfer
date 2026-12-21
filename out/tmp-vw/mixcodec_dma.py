"""Correlate tagged DeepSeek DMA submissions with ROCprofiler-SDK activity clocks."""

import csv
from pathlib import Path


def need(ok, message):
    if not ok:
        raise ValueError(message)


def single(items, what):
    values = list(items)
    need(len(values) == 1, f"expected one {what}, got {len(values)}")
    return values[0]


def table(directory, pattern):
    path = single(Path(directory).rglob(f"*_{pattern}_trace.csv"), pattern)
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def start(row):
    return int(row["Start_Timestamp"])


def end(row):
    return int(row["End_Timestamp"])


def cid(row):
    return int(row["Correlation_Id"])


def tags(log, roles, mode):
    groups = {}
    for line in log.splitlines():
        if not line.startswith("dma "):
            continue
        fields = dict(item.split("=", 1) for item in line.split()[1:])
        if fields.get("joined") != "1":
            continue  # The destructive submit is deliberately not a settled ticket.
        role, span = fields["role"], fields["span"]
        need(fields["pci"] == roles[role]["pci"], "trace PCI does not match role")
        need(fields["profile"] == "decomp", "untagged profile")
        for field in ("round", "ticket", "slot", "columns", "wait_export", "mixed"):
            fields[field] = int(fields[field])
        if fields["records"]:
            records = [record.split(":") for record in fields["records"].split(",")]
            need(len({r[0] for r in records}) == len(records), "duplicated Work ID")
            fields["pairs"] = sorted({r[1] for r in records})
        else:
            fields["pairs"] = []
        groups.setdefault((role, span), []).append(fields)
    spans = ("encoder", "tail") if mode == "replay" else ("full",)
    need(
        groups.keys() == {(r, s) for r in ("hot", "cold") for s in spans},
        "incomplete role/span trace",
    )
    return groups


def correlate(groups, markers, apis, copies, kernels):
    ranges = {}
    for row in markers:
        name = row["Function"]
        if not name.startswith("ninfer-dma:"):
            continue
        _, stream, ticket, stage = name.split(":")
        key = (int(stream, 16), int(ticket), stage)
        need(key not in ranges and start(row) < end(row), f"invalid marker range {key}")
        ranges[key] = row

    def api_calls(packet, stage, stream):
        ticket = packet["ticket"]
        marker = ranges[int(packet[stream], 16), ticket, stage]
        return [
            row
            for row in apis
            if row["Thread_Id"] == marker["Thread_Id"]
            and row["Process_Id"] == marker["Process_Id"]
            and start(marker) <= start(row) < end(row) <= end(marker)
        ]

    def payload(packet):
        call = single(
            (
                r
                for r in api_calls(packet, "export", "response_stream")
                if r["Function"] in ("hipMemcpyAsync", "hipMemcpyDtoHAsync")
            ),
            "response payload API",
        )
        copy = single((row for row in copies if cid(row) == cid(call)), "payload activity")
        sizes = [
            v for k, v in copy.items() if k.lower() in ("bytes", "size_in_bytes", "copy_bytes")
        ]
        need(
            copy["Direction"].upper().endswith("DEVICE_TO_HOST")
            and int(single(sizes, "payload byte size field")) == packet["columns"] * 5120 * 2
            and start(copy) < end(copy),
            "payload direction, size or clock is not the tagged BF16 transfer",
        )
        return copy

    def writer(packet):
        selected = {cid(row) for row in api_calls(packet, "compute", "compute_stream")}
        dispatches = sorted((row for row in kernels if cid(row) in selected), key=start)
        # Mixed result storage belongs only to merge; homogeneous down may be scheduled as
        # several workgroups, but that launch is the first one able to write the result slot.
        name = "mixed_merge_kernel" if packet["mixed"] else "down_kernel"
        return single((row for row in dispatches if name in row["Kernel_Name"]), "result writer")

    evidence = []
    agents = {}
    for (role, span), packets in groups.items():
        need(len({p["round"] for p in packets}) == 1, f"{role}/{span}: ambiguous round")
        need(
            any(p["mixed"] and len(p["pairs"]) > 1 for p in packets),
            f"{role}/{span}: no mixed Work packet",
        )
        indexed = {packet["ticket"]: packet for packet in packets}
        need(len(indexed) == len(packets), "duplicated Work ticket")
        witnesses = []
        for packet in packets:
            if packet["wait_export"] == 0:
                continue
            pred = indexed[packet["wait_export"]]
            need(
                pred["slot"] == packet["slot"]
                and pred["ticket"] < packet["ticket"]
                and all(
                    pred[field] == packet[field]
                    for field in ("response_stream", "compute_stream", "exported_event")
                ),
                "reuse wait not directed to its predecessor in the same ring slot",
            )
            wait = single(
                (
                    r
                    for r in api_calls(packet, "wait", "compute_stream")
                    if r["Function"] == "hipStreamWaitEvent"
                ),
                "slot reuse API",
            )
            copy = payload(pred)
            first = writer(packet)
            need(copy["Source_Agent_Id"] == first["Agent_Id"], "writer on the wrong GPU")
            agents.setdefault(role, set()).add(first["Agent_Id"])
            need(end(copy) <= start(first), "slot writer raced its predecessor's payload")
            if start(copy) < end(wait) < end(copy):
                witnesses.append(
                    dict(
                        predecessor=pred["ticket"],
                        ticket=packet["ticket"],
                        slot=packet["slot"],
                        copy=copy,
                        wait=wait,
                        writer=first,
                    )
                )
        need(witnesses, f"{role}/{span}: no physical DMA overlap with a same-slot reuse submission")
        evidence.append(
            dict(
                role=role,
                span=span,
                pci=packets[0]["pci"],
                round=packets[0]["round"],
                witnesses=witnesses,
            )
        )
    need(
        all(len(ids) == 1 for ids in agents.values()) and agents["hot"].isdisjoint(agents["cold"]),
        "physical agent identity changed or aliases the other role",
    )
    return evidence


def correlate_capture(directory, log, roles, mode):
    return correlate(
        tags(log, roles, mode),
        table(directory, "marker_api"),
        table(directory, "hip_api"),
        table(directory, "memory_copy"),
        table(directory, "kernel"),
    )
