"""CPU-only cases for the served 1214 gate's evidence and replay rules."""

import json
import unittest

import gpu_gate as gate


class Stream:
    def __init__(self, *events):
        self.lines = [
            b"data: " + (event if isinstance(event, bytes) else json.dumps(event).encode()) + b"\n"
            for event in events
        ]

    def __iter__(self):
        return iter(self.lines)

    def getheader(self, _name, _default):
        return "text/event-stream; charset=utf-8"


class SmokeTest(unittest.TestCase):
    def test_sse_accepts_usage_trailer_without_choices(self):
        text = {
            "model": "owned",
            "choices": [{"delta": {"content": "Hello"}, "finish_reason": None}],
        }
        finish = {"model": "owned", "choices": [{"delta": {}, "finish_reason": "stop"}]}
        usage = {"model": "owned", "choices": [], "usage": {"completion_tokens": 2}}
        self.assertEqual(
            gate.read_smoke_stream(Stream(text, finish, usage, b"[DONE]"), "owned"),
            {"finish_reason": "stop", "completion_tokens": 2},
        )
        with self.assertRaisesRegex(RuntimeError, "without usage"):
            gate.read_smoke_stream(
                Stream(text, finish, {"model": "owned", "choices": []}, b"[DONE]"), "owned"
            )
        with self.assertRaisesRegex(RuntimeError, "did not deliver"):
            gate.read_smoke_stream(Stream(text, finish, usage), "owned")

    def test_metrics_use_drafts_and_decode_histogram(self):
        result = gate.smoke_metrics(
            {
                "speculative": {"rounds": 10, "draft_tokens": 40, "accepted_tokens": 30},
                "generation": {"output_tokens_per_second": {"sum": 900, "count": 4}},
            }
        )
        self.assertEqual(result["acceptance"], 0.75)
        self.assertEqual(result["mean_request_decode_tok_s"], 225)


def row(*, repeated=False, cap_hit=False, deadline=False, error=None, tokens=10, ms=20):
    return {
        "repeated": repeated,
        "cap_hit": cap_hit,
        "deadline": deadline,
        "error": error,
        "completion_tokens": tokens,
        "finish_reason": None if error else "length" if cap_hit else "stop",
        "first_repetition_scored_token": 30 if repeated else None,
        "wall_seconds": 1,
        "decode_tokens": tokens,
        "decode_ms": ms,
        "decode_tok_s": tokens * 1000 / ms if ms else None,
    }


class ReplayTest(unittest.TestCase):
    def test_nine_matched_s37_trials_keep_caps_and_plain_sampling(self):
        trials = list(gate.trials(gate.s37()))
        expected = {
            "loopa": 2026121605,
            "loopb": 2026121602,
            "loopc": 2026121603,
        }
        self.assertEqual({name: seed for name, seed, _, _ in trials[:3]}, expected)
        self.assertEqual(len(trials), 9)
        self.assertEqual(
            {(n, s) for n, s, _, _ in trials},
            set(expected.items())
            | {(name, seed) for name in expected for seed in gate.EXTRA_SEEDS},
        )
        originals = {name: body for name, _, body, _ in trials[:3]}
        for name, seed, body, _ in trials:
            self.assertEqual(body, {**originals[name], "seed": seed})
            self.assertEqual(body["max_tokens"], 65_536)
            self.assertEqual(body["reasoning_effort"], "xhigh")
            self.assertTrue(body["stream"] and body["stream_options"]["include_usage"])
            self.assertFalse({"temperature", "top_p", "top_k", "min_p"} & body.keys())

    def test_s37_does_not_count_unfinished_line_on_timeout(self):
        score = gate.s37()["score_repetition"]
        text = "\n".join(f"Attempt {i}" for i in range(20))
        partial = {"reasoning": text, "content": "", "error": "hard deadline exceeded"}
        self.assertEqual(score(partial, []), (False, None))
        self.assertEqual(score({**partial, "reasoning": text + "\n"}, []), (True, None))
        self.assertEqual(score({**partial, "error": None}, []), (True, None))

    def test_matched_outcomes_exclude_unknowns_but_keep_observed_loops(self):
        cap, repeated, censored, missing = keys = [("fixture", seed) for seed in range(4)]
        timeout = {"deadline": True, "error": "deadline", "tokens": None, "ms": None}
        a = {
            cap: row(cap_hit=True, tokens=65_536, ms=250_000),
            repeated: row(),
            censored: row(**timeout),
        }
        b = {cap: row(), repeated: row(repeated=True, **timeout), censored: row(), missing: row()}
        report = gate.comparison(keys, {"A": a, "B": b})
        self.assertEqual(
            report["paired_outcomes"],
            {
                "loop->no_loop": 1,
                "no_loop->loop": 1,
                "censored->no_loop": 1,
                "missing->no_loop": 1,
            },
        )
        self.assertEqual(report["common_observed_pairs"], 2)
        self.assertEqual(report["unresolved_pairs"], 2)
        self.assertEqual(
            report["loop_incidence_common_pairs"], {"A": 0.5, "B": 0.5, "B_minus_A": 0}
        )
        self.assertEqual(report["arms"]["A"]["cap_hits"], 1)
        self.assertEqual(report["arms"]["B"]["repetition_hits"], 1)
        self.assertEqual(report["arms"]["A"]["completed_tokens"], 65_546)
        self.assertEqual(report["arms"]["A"]["finish_reasons"], {"length": 1, "stop": 1})
        self.assertAlmostEqual(report["arms"]["A"]["decode_tok_s"], 1000 * 65_546 / 250_020)
        self.assertEqual(report["arms"]["B"]["decode_tok_s"], 500)


if __name__ == "__main__":
    unittest.main()
