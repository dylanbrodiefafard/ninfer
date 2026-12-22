"""Served qualification cells executed in the sealed GDB runner."""

import json
import os
import re
import sys
from pathlib import Path

import max_gpu
import stage1_gpu as gpu
from mixcodec_qual import load, require, write


def served(step, seal, out):
    files = {key: item["path"] for key, item in seal["files"].items()}
    gpu.WORK = out
    gpu.BUILD = Path(seal["build"])
    gpu.INCUMBENT = Path(seal["prod_build"])
    gpu.SUPER = files["candidate"]
    gpu.SERVER_NICE = os.getpriority(os.PRIO_PROCESS, 0)
    gpu.HOT, gpu.COLD = [seal["roles"][r]["pci"] for r in ("hot", "cold")]
    gpu.PAIR = ["--expert-helper-pci", gpu.HOT, "--expert-helper-pci", gpu.COLD]
    gpu.HELPERS = tuple(seal["roles"][r]["uuid"] for r in ("hot", "cold"))
    max_gpu.PROD = files["prod"]
    engram = files["engram"]
    frozen = load(Path(files["candidate_freeze"]))
    if step.startswith("identity-"):
        mode = step.removeprefix("identity-")
        prod_kv, cal1_kv = load(Path(files["fixture"]))["identity_kv"][mode]
        max_gpu.identity(engram, prod_kv, cal1_kv, cal1_weights=files["code"], modes=(mode,))
    elif step == "admission":
        os.environ["NINFER_KV_RAM_LOG_BYTES"] = "1"
        with max_gpu.speed_server("decomp", engram, "admission", frozen=frozen):
            log = (out / "admission.server.log").read_text()
            require(
                re.search(r"KV capacity explicit resolved=2970048 tokens pages=46407/46407\b", log),
                "production KV pool shrank or resolved to different geometry",
            )
            require(
                re.search(r"\bkv-ram=6442450944(?: B)?\b", log),
                "live server did not admit 6 GiB KV RAM",
            )
    elif step == "sentinel":
        max_gpu.sentinel(engram, frozen)
    elif step == "waves":
        results = []
        for arm, pair in (("candidate", 1), ("w0", 1), ("w0", 2), ("candidate", 2)):
            gpu.SUPER = files[arm]
            with max_gpu.speed_server("decomp", engram, f"waves-{arm}-{pair}") as (
                model,
                placement,
            ):
                for lanes, long in ((1, False), (8, True)):
                    for seed, trial in ((100 + pair, "warmup"), (pair, "timed")):
                        result = gpu.wave(model, lanes, seed, long, decode_timing=True)
                        results.append(
                            dict(
                                result,
                                arm=arm,
                                pair=pair,
                                placement=placement,
                                lanes=lanes,
                                long=long,
                                trial=trial,
                            )
                        )
        require(
            all(
                len({r["placement"] for r in results if r["arm"] == arm}) == 1
                for arm in ("candidate", "w0")
            ),
            "served placement changed within matched wave",
        )
        ratios = []
        timed = [r for r in results if r["trial"] == "timed"]
        for lanes in (1, 8):
            for pair in (1, 2):
                matched = {r["arm"]: r for r in timed if r["lanes"] == lanes and r["pair"] == pair}
                ratios.append(
                    dict(
                        lanes=lanes,
                        pair=pair,
                        candidate_over_w0={
                            metric: matched["candidate"][metric] / matched["w0"][metric]
                            for metric in (
                                "decode_tok_s",
                                "completion_tok_s",
                                "p95_sse_ms",
                                "ttft_ms",
                            )
                            if metric in matched["w0"] and matched["w0"][metric] > 0
                        },
                    )
                )
        write(out / "waves.json", {"visits": results, "matched_ratios": ratios})
    else:
        raise ValueError(f"unknown served step {step}")
    (out / "served-pass.json").write_text(json.dumps({"step": step, "pass": True}) + "\n")


if __name__ == "__main__":
    step, binding, destination = sys.argv[1:]
    served(step, load(Path(binding)), Path(destination))
