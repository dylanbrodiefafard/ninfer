"""Build the timing-only S31 control from its existing objects, without writing to S31."""

import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

BASE = Path("/build/deepseek-s31")
CONTROL = Path("/build/deepseek-s30-control")
SOURCE = Path("src/targets/deepseek_v4_1_flash/impl/engine/engine_program.cpp")
SOURCE_BLOB = "e6ad424a552cc9bbe28fb9e549c14398fc8d7132"
PATCH = (
    (
        "    if (self.speculation_log) { self.log_round(lanes, accepted_tokens, speculative); }\n",
        "",
    ),
    (
        (
            "        self.program.resolve_speculation(\n"
            "            std::span<const std::int32_t>(published).first(lanes.size()));\n"
            "        for (std::size_t row = 0; row < lanes.size(); ++row) {\n"
            "            Impl::LaneRecord& entry = self.record(lanes[row]);\n"
        ),
        (
            "        const auto started = Clock::now();\n"
            "        self.program.resolve_speculation(\n"
            "            std::span<const std::int32_t>(published).first(lanes.size()));\n"
            "        settlement_seconds = seconds_since(started);\n"
            "        self.round_seconds += settlement_seconds;\n"
            "    }\n"
            "    if (self.speculation_log) { self.log_round(lanes, accepted_tokens, speculative); }\n"
            "    if (speculative) {\n"
            "        for (std::size_t row = 0; row < lanes.size(); ++row) {\n"
            "            Impl::LaneRecord& entry = self.record(lanes[row]);\n"
            "            entry.timings.decode_seconds += settlement_seconds;\n"
        ),
    ),
    (
        "    self.pending_size = 0;\n    if (speculative) {\n",
        "    self.pending_size = 0;\n    double settlement_seconds = 0.0;\n    if (speculative) {\n",
    ),
    (
        "    const auto started = Clock::now();\n    // Plain rounds skip the exchange;",
        "    // Plain rounds skip the exchange;",
    ),
    (
        "    self.program.decode(std::span<const Lane>(self.decode_lanes).first(batch),",
        (
            "    const auto started = Clock::now();\n"
            "    self.program.decode(std::span<const Lane>(self.decode_lanes).first(batch),"
        ),
    ),
)


def build():
    if any(
        os.environ.get(key) != ""
        for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    ):
        raise RuntimeError("build the gate-only control with all GPU visibility variables empty")
    entries = json.loads((BASE / "compile_commands.json").read_text())
    (entry,) = (entry for entry in entries if entry["file"].endswith("/" + str(SOURCE)))
    source = Path(entry["file"]).read_bytes()
    if (
        hashlib.sha1(f"blob {len(source)}\0".encode() + source, usedforsecurity=False).hexdigest()
        != SOURCE_BLOB
    ):
        raise RuntimeError("S31 engine source does not match the reviewed control")
    text = source.decode()
    for old, new in PATCH:
        if text.count(old) != 1:
            raise RuntimeError("S31 timing overlay did not match uniquely")
        text = text.replace(old, new)

    CONTROL.mkdir(exist_ok=True)
    overlay = CONTROL / "engine_program.cpp"
    obj = CONTROL / "engine_program.cpp.o"
    binary = CONTROL / "ninfer-serve"
    pending_binary = CONTROL / "ninfer-serve.pending"
    overlay.write_text(text)
    command = shlex.split(entry["command"])
    command[command.index(entry["file"])] = str(overlay)
    command[command.index("-o") + 1] = str(obj)
    subprocess.run(command, cwd=entry["directory"], check=True)

    # A direct object precedes the archives, so ld does not extract the superseded member.
    # Use the control's own link flags, main object and archives, with an isolated output path.
    link = subprocess.check_output(
        ["ninja", "-t", "commands", "apps/ninfer-serve"], cwd=BASE, text=True
    )
    prefix, command, suffix = link.splitlines()[-1].split(" && ")
    if (prefix, suffix) != (":", ":"):
        raise RuntimeError("unexpected S31 link command")
    command = shlex.split(command)
    output = command.index("-o") + 1
    if command[output] != "apps/ninfer-serve":
        raise RuntimeError("unexpected S31 link output")
    command[output] = str(pending_binary)
    command.insert(output + 1, str(obj))
    subprocess.run(command, cwd=BASE, check=True)
    pending_binary.replace(binary)
    print(binary)


if __name__ == "__main__":
    build()
