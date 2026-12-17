"""Export aggregate expert hits from the private 1214 serving gate and compare placement priors."""

import argparse
import json
from pathlib import Path


def extract(archive):
    cells = {}
    placement = None
    for k in (0, 2, 3, 5):
        arm = archive / f"B-K{k}"
        current = json.loads((arm / "placement.json").read_text())
        if placement is not None and current != placement:
            raise ValueError("1214 serving arms do not share a durable map")
        placement = current
        with (arm / "rounds.jsonl").open() as file:
            for line in file:
                record = json.loads(line)
                c = record["c"]
                if record["k"] != k:
                    raise ValueError("not a matched fixed-shape round")
                cell = cells.setdefault(
                    f"C{c}K{k}",
                    {"columns": c * (k + 1), "rounds": 0, "counts": [0] * len(current["owners"])},
                )
                cell["rounds"] += 1
                for layer, hits in enumerate(record["routes_by_layer"]):
                    for expert, owner, _ in hits:
                        i = layer * 192 + expert
                        if current["owners"][i] != current["owner_codes"][owner]:
                            raise ValueError("round and placement disagree on durable ownership")
                        cell["counts"][i] += 1
    return {"placement": placement, "cells": cells}


def compare(archive, calibration, keep_path, generated):
    import numpy as np

    from tools.convert.deepseek_v4_1_flash.route_counts import (
        GENERATED_ROLES,
        generated_counts,
        read_calibration,
        read_generated_routing,
    )
    from tools.reference.deepseek_v4_1_flash.expert_pair_placement import (
        CASES,
        Oracle,
        describe,
        probabilities,
        tier_digest,
    )

    def similarity(a, b):
        a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
        return {
            "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
            "mass_overlap": float(np.minimum(a / a.sum(), b / b.sum()).sum()),
        }

    def shares(hits, owners):
        hits = hits.ravel()
        return {side: float(hits[owners == side].sum() / hits.sum()) for side in "PHCR"}

    def predict(counts, columns):
        return 1 - (1 - probabilities(np.asarray(counts).reshape(40, 192))) ** columns

    def model(counts):
        placement = Oracle(sizes, np.asarray(counts).reshape(40, 192)).solve(CASES["nominal"])
        return np.array(list("PHC"))[placement.selected], {
            "bytes_phc": describe(placement.selected, sizes),
            "digest": tier_digest(placement.selected),
        }

    old, keep, _ = read_calibration(calibration, keep_path)
    placement = archive["placement"]
    if keep != [i for ids in placement["packed_to_source_id"] for i in ids]:
        raise ValueError("serving and calibration use different packed expert IDs")
    actual_owners = np.asarray(list(placement["owners"]))
    sizes = np.asarray(placement["record_bytes_by_layer"])
    old_model, old_layout = model(old)
    result = {"nominal_all_position_layout": old_layout, "served": {}}
    candidate = None
    if generated is not None:
        passes, candidate_keep = read_generated_routing(generated)
        if candidate_keep != keep:
            raise ValueError("generated-position run uses a different packed keep list")
        n, candidate = generated_counts(passes)
        if not n:
            raise ValueError("generated-position run has no assistant routes")
        new_model, new_layout = model(candidate)
        result["assistant_generated"] = {
            "positions": n,
            "vs_all_position": similarity(candidate, old),
            "nominal_layout": new_layout,
            "roles": {},
            "passes": [],
        }
        section = result["assistant_generated"]
        for role in GENERATED_ROLES:
            positions = sum(sweep[role][0] for sweep in passes)
            counts = np.sum([sweep[role][1] for sweep in passes], axis=0, dtype=float)
            section["roles"][role] = {
                "positions": positions,
                "vs_all_position": similarity(counts, old) if positions else None,
                "nominal_c1k0_share": shares(counts, new_model) if positions else None,
            }
        first_rows, first = generated_counts(passes[:1])
        cell_columns = {"C1K0": 1} | {
            name: cell["columns"] for name, cell in archive["cells"].items()
        }
        first_predictions = (
            {columns: predict(first, columns) for columns in set(cell_columns.values())}
            if first_rows
            else {}
        )
        for i, sweep in enumerate(passes):
            rows, disjoint = generated_counts([sweep])
            prefix_rows, prefix = generated_counts(passes[: i + 1])
            # Hold ownership fixed at the pooled layout so share changes reflect only the sample.
            disjoint_by_cell = {}
            for name, columns in cell_columns.items():
                if not rows:
                    disjoint_by_cell[name] = None
                    continue
                prediction = predict(disjoint, columns)
                disjoint_by_cell[name] = {
                    "share_on_final_map": shares(prediction, new_model),
                    "vs_first_pass": similarity(prediction, first_predictions[columns])
                    if first_rows
                    else None,
                }
            section["passes"].append(
                {
                    "positions_by_role": {role: value[0] for role, value in sweep.items()},
                    "vs_first_pass": similarity(disjoint, first) if rows and first_rows else None,
                    "disjoint_by_cell": disjoint_by_cell,
                    "prefix_vs_final": similarity(prefix, candidate) if prefix_rows else None,
                    "prefix_c1k0_share_on_final_map": shares(np.asarray(prefix), new_model)
                    if prefix_rows
                    else None,
                }
            )
    for name, cell in archive["cells"].items():
        served = np.asarray(cell["counts"])
        columns = cell["columns"]
        old_prediction = predict(old, columns)
        data = {
            "rounds": cell["rounds"],
            "all_position_vs_served": similarity(old_prediction, served),
            "predicted_archived_map": shares(old_prediction, actual_owners),
            "observed_durable": shares(served, actual_owners),
            "predicted_nominal_map": shares(old_prediction, old_model),
        }
        if candidate is not None:
            prediction = predict(candidate, columns)
            data.update(
                generated_vs_served=similarity(prediction, served),
                generated_predicted_archived_map=shares(prediction, actual_owners),
                generated_predicted_nominal_map=shares(prediction, new_model),
                served_counterfactual_generated_nominal_map=shares(served, new_model),
            )
        result["served"][name] = data
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("extract").add_argument("archive", type=Path)
    report = modes.add_parser("compare")
    report.add_argument("served_counts", type=Path)
    report.add_argument("calibration", type=Path)
    report.add_argument("keep", type=Path)
    report.add_argument("--generated", type=Path)
    args = parser.parse_args()
    if args.mode == "extract":
        result = extract(args.archive)
    else:
        result = compare(
            json.loads(args.served_counts.read_text()), args.calibration, args.keep, args.generated
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
