"""Exercise private replay attestation with synthetic HTTP servers on ephemeral loopback ports."""

import http.client
import json
import multiprocessing
import os
import select
import unittest
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import gpu_gate

MODEL = "test-refund-candidate"
PAYLOAD = b'{"messages": [{"role": "user", "content": "synthetic fixture"}]}'


class CandidateHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    attested = False

    def log_message(self, *_args):
        pass

    def respond(self, status, body):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.attested = self.path == "/v1/models"
        self.respond(200, json.dumps({"data": [{"id": MODEL}]}).encode())

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        status = 200 if self.attested and self.path == "/v1/chat/completions" else 400
        self.attested = False
        self.respond(status, body)


def stop(child):
    if child.is_alive():
        child.kill()
    child.join(timeout=5)
    if child.is_alive():
        raise RuntimeError("synthetic server did not exit")


@contextmanager
def candidate():
    with HTTPServer(("127.0.0.1", 0), CandidateHandler) as listener:
        port = listener.server_port
        child = multiprocessing.get_context("fork").Process(target=listener.serve_forever)
        child.start()
    # Only the child retains the listener after the fork.
    with ExitStack() as scope:
        scope.callback(stop, child)
        pidfd = os.pidfd_open(child.pid)
        scope.callback(os.close, pidfd)
        watch = select.poll()
        watch.register(pidfd, select.POLLIN)
        scope.enter_context(patch.object(gpu_gate, "PORT", port))
        yield child, watch, port


class ReplayAttestationTest(unittest.TestCase):
    def test_each_post_uses_the_connection_that_reported_the_model(self):
        with candidate() as (child, watch, _port):
            gpu_gate.ready(child.pid, watch, MODEL, 2)
            for _ in range(2):
                with gpu_gate.replay_response(child.pid, watch, MODEL, PAYLOAD, 2) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.read(), PAYLOAD)

    def test_exit_and_rebind_after_readiness_stops_replay(self):
        with candidate() as (child, watch, port):
            gpu_gate.ready(child.pid, watch, MODEL, 2)
            stop(child)
            with HTTPServer(("127.0.0.1", port), CandidateHandler) as replacement:
                with (
                    self.assertRaisesRegex(RuntimeError, "owned server PID .* exited"),
                    gpu_gate.replay_response(child.pid, watch, MODEL, PAYLOAD, 2),
                ):
                    self.fail("replayed after candidate exit")
                self.assertEqual(select.select([replacement], [], [], 0)[0], [])

    def test_exit_and_rebind_after_final_attestation_cannot_receive_post(self):
        with candidate() as (child, watch, port), ExitStack() as scope:
            owner_check = gpu_gate.require_owner
            checks = 0
            replacement = None

            def rebind_after_final_check(pid, pid_watch):
                nonlocal checks, replacement
                owner_check(pid, pid_watch)
                checks += 1
                if checks == 2:
                    stop(child)
                    replacement = scope.enter_context(
                        HTTPServer(("127.0.0.1", port), CandidateHandler)
                    )

            with (
                patch.object(gpu_gate, "require_owner", rebind_after_final_check),
                self.assertRaises((OSError, http.client.HTTPException)),
                gpu_gate.replay_response(child.pid, watch, MODEL, PAYLOAD, 2),
            ):
                self.fail("replayed to a replacement listener")
            self.assertIsNotNone(replacement)
            self.assertEqual(select.select([replacement], [], [], 0)[0], [])
