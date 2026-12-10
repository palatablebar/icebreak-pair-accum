"""Unit tests for CLI commands, workflow integration, and HTTP API endpoints."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import urlopen

from icebreak_pair_accum.cli import main as cli_main
from icebreak_pair_accum.convoy_order_bench import ConvoyOrderBench
from icebreak_pair_accum.http_api import PolarApiRouter, create_http_server
from icebreak_pair_accum.polar_epoch_store import DEFAULT_INITIAL_RULE, PolarEpochRule
from icebreak_pair_accum.workflow import PolarConvoyWorkflow


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = ConvoyOrderBench()
        self.workflow = PolarConvoyWorkflow(":memory:")
        self.router = PolarApiRouter(self.workflow)

    def tearDown(self) -> None:
        self.workflow.close()

    def test_cli_demo_bench_and_fault_replay_json_output(self) -> None:
        for args in (["demo"], ["bench", "--items", "80", "--batches", "2"], ["fault-replay"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main(args)
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertIsInstance(payload, dict)

    def test_http_healthz_routes_and_not_found(self) -> None:
        status_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_epoch"], DEFAULT_INITIAL_RULE.epoch_id)

        status_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = [item["path"] for item in body_r["routes"]]
        self.assertIn("/api/v1/polar/convoys", paths)
        self.assertIn("/api/v1/polar/rollback", paths)

        status_404, body_404 = self.router.dispatch("GET", "/api/v1/polar/unknown")
        self.assertEqual(status_404, 404)
        self.assertEqual(body_404["error"], "route_not_found")

    def test_http_submit_convoys_and_idempotent_replay(self) -> None:
        legs = [leg.to_dict() for leg in self.bench.generate_synthetic_legs(10, seed=9)]
        req = json.dumps({"batch_key": "http-batch-1", "legs": legs, "flush": True}).encode("utf-8")

        st1, body1 = self.router.dispatch("POST", "/api/v1/polar/convoys", req)
        self.assertEqual(st1, 200)
        self.assertFalse(body1["idempotent_replay"])
        self.assertEqual(body1["stepper_state"]["step_count"], 1)

        st2, body2 = self.router.dispatch("POST", "/api/v1/polar/convoys", req)
        self.assertEqual(st2, 200)
        self.assertTrue(body2["idempotent_replay"])
        self.assertEqual(body2["stepper_state"]["step_count"], 1)

    def test_http_state_and_audit_endpoints(self) -> None:
        legs = [leg.to_dict() for leg in self.bench.generate_synthetic_legs(8, seed=3)]
        req = json.dumps({"batch_key": "http-batch-2", "legs": legs, "flush": True}).encode("utf-8")
        self.router.dispatch("POST", "/api/v1/polar/convoys", req)

        st_state, state_body = self.router.dispatch("GET", "/api/v1/polar/state")
        self.assertEqual(st_state, 200)
        self.assertIn("corridor_stats", state_body)
        self.assertIsNotNone(state_body["latest_checkpoint"])

        st_audit, audit_body = self.router.dispatch("GET", "/api/v1/polar/audit?limit=10")
        self.assertEqual(st_audit, 200)
        self.assertEqual(len(audit_body["recent_commits"]), 1)

    def test_http_rollback_propagates_rule_and_clears_pending_grads(self) -> None:
        rule_v2 = PolarEpochRule(
            epoch_id="polar-ep-002",
            version=2,
            watermark_ts=DEFAULT_INITIAL_RULE.watermark_ts + 900,
            baseline_resistance_kpa=DEFAULT_INITIAL_RULE.baseline_resistance_kpa,
            max_drift_kpa=360.0,
            temperature=1.1,
            learning_rate=0.05,
            max_grad_norm=2.0,
            decay_rate=0.95,
            parent_epoch_id=DEFAULT_INITIAL_RULE.epoch_id,
        )
        self.workflow.publish_epoch(rule_v2, expected_version=1, activate=True)

        legs = [leg.to_dict() for leg in self.bench.generate_synthetic_legs(6, seed=5, rule=rule_v2)]
        sub_req = json.dumps({"batch_key": "v2-unflushed", "legs": legs, "flush": False}).encode("utf-8")
        st_sub, _ = self.router.dispatch("POST", "/api/v1/polar/convoys", sub_req)
        self.assertEqual(st_sub, 200)

        rb_req = json.dumps(
            {"target_epoch_id": DEFAULT_INITIAL_RULE.epoch_id, "reason": "regression_guard"}
        ).encode("utf-8")
        st_rb, rb_body = self.router.dispatch("POST", "/api/v1/polar/rollback", rb_req)
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_body["active_epoch"]["epoch_id"], DEFAULT_INITIAL_RULE.epoch_id)
        self.assertGreater(rb_body["switch_summary"]["cleared_pending_samples"], 0)
        self.assertEqual(rb_body["stepper_state"]["pending_active_count"], 0)

    def test_http_bad_request_and_missing_epoch_errors(self) -> None:
        st_bad, _ = self.router.dispatch("POST", "/api/v1/polar/convoys", b"{bad-json")
        self.assertEqual(st_bad, 400)
        rb_missing = json.dumps({"target_epoch_id": "non-existent"}).encode("utf-8")
        st_nf, _ = self.router.dispatch("POST", "/api/v1/polar/rollback", rb_missing)
        self.assertEqual(st_nf, 404)

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, workflow=self.workflow)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
