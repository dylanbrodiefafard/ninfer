import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import max_leak as leak
import max_profile as profile
import pytest


def block(index):
    arm, group = leak.BLOCKS[index]
    return dict(
        block=index,
        arm=arm,
        server_sha256="same-build",
        placement=arm,
        leak=[
            dict(seed=seed, failure=int(arm == "cal1" and seed <= leak.FIRST_SEED + 6), finish=0)
            for seed in leak.schedule(group)
        ],
        loop=[
            dict(
                trial=i,
                seed=leak.LOOP_TRIALS[i][1],
                outcome=None if i == 0 else int(i == 1 and arm == "decomp"),
            )
            for i in leak.loop_indices(group)
        ],
    )


def test_paired_scores_and_censored_loop_trials():
    blocks = [block(index) for index in range(4)]
    result = leak.report(blocks)
    assert result["status"] == "pass"
    assert result["leak"]["pairs"] == 100
    assert result["leak"]["cal1_only"] == 6
    assert result["leak"]["mcnemar_exact_p"] == 0.03125
    assert result["loop"]["censored_pairs"] == 1
    assert result["loop"]["neither"] == 7
    assert result["loop"]["candidate_only"] == 1
    assert result["loop"]["mcnemar_exact_p"] == 1.0
    for row in blocks[1]["leak"]:
        row["failure"] = 0
    assert leak.report(blocks)["status"] == "inconclusive"


def test_interrupted_visit_restarts_only_unsealed_block(tmp_path, monkeypatch):
    campaign = tmp_path / "campaign"
    (campaign / "step2").mkdir(parents=True)
    (campaign / "step2/superset.ninfer").touch()
    (tmp_path / "tokenizer.json").touch()
    engram = tmp_path / "engram"
    engram.touch()
    reference = tmp_path / "tools/reference/deepseek_v4_1_flash"
    reference.mkdir(parents=True)
    for name in ("leak_gate_1214.py", "post_answer_deliberation.py"):
        (reference / name).touch()
    for key, value in dict(
        PRIVATE=tmp_path, SOURCE=tmp_path, ENGRAM=engram, TURNCTL=tmp_path
    ).items():
        monkeypatch.setattr(profile, key, value)
    monkeypatch.setattr(profile, "check_idle", lambda *_: None)
    monkeypatch.setattr(profile, "container", lambda *_: ["test-container"])
    root = tmp_path / "private-seals"
    args = SimpleNamespace(
        leak_out=root,
        request=Path("private-875"),
        request_sha256="875",
        port=18077,
        loop_panel=Path("private-loop"),
        loop_panel_sha256="S37",
    )
    visits = []

    def run(command, fds, **kwargs):
        assert fds == [4, 5] and kwargs["container"]
        assert kwargs["cap"] == 3 * leak.BLOCK_ESTIMATE
        index = int(command[command.index("--block") + 1])
        visits.append(index)
        if visits == [0, 1]:
            (root / "unpublished").write_text('{"block":1')
            raise RuntimeError("interrupted")
        leak.write_seal(leak.seal_path(root, index), block(index))

    guard = SimpleNamespace(run=run)
    with pytest.raises(RuntimeError, match="interrupted"):
        profile.leak_campaign(args, campaign / "attempt-1", guard, None, [4, 5])
    assert not (root / "summary.json").exists()
    profile.leak_campaign(args, campaign / "attempt-2", guard, None, [4, 5])
    assert visits == [0, 1, 1, 2, 3]
    assert json.loads((root / "summary.json").read_bytes())["status"] == "pass"
    args.loop_panel_sha256 = "changed"
    with pytest.raises(RuntimeError, match="inputs changed"):
        profile.leak_campaign(args, campaign / "attempt-3", guard, None, [4, 5])


def test_loop_stream_deadline_preserves_only_completed_repetition_boundaries():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            prefix = "\n".join(f"Synthetic line {i}" for i in range(20))
            if request["closed"]:
                prefix += "\n"
            event = {"choices": [{"index": 0, "delta": {"reasoning_content": prefix}}]}
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            time.sleep(0.5)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            for closed, expected in ((False, None), (True, 1)):
                row = leak.loop_sample(server.server_port, {"closed": closed}, 1, 0.2)
                assert row["deadline"] == 1
                assert row["outcome"] == expected
                assert "Synthetic" not in json.dumps(row)
        finally:
            server.shutdown()
            thread.join()
    assert leak.repetition("\n\n".join(["Synthetic block"] * 10), complete=True)
