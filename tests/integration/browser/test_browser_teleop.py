from __future__ import annotations

import io
import json
import unittest
from urllib.request import urlopen

import numpy as np
import pytest

from data_pipeline.mathscavator9000.teleop.browser_teleop import BrowserTeleop

pytestmark = pytest.mark.network


class BrowserTeleopTests(unittest.TestCase):
    def test_browser_controller_has_deadman_and_edge_commands(self):
        controller = BrowserTeleop(port=0, start_server=False)
        try:
            controller._apply_request({"pressed": ["A", "SHIFT"]})
            np.testing.assert_allclose(controller.rates(0.5, 0.25), (1.0, 0.0, 0.0, 0.0))
            controller._apply_request({"pressed": [], "command": "record"})
            self.assertTrue(controller.recording)
            self.assertTrue(controller.consume_start())
            self.assertFalse(controller.consume_start())
            controller._apply_request({"pressed": ["W"]})
            np.testing.assert_allclose(controller.rates(0.5, 0.25), (0.0, 0.25, 0.0, 0.0))
            controller._apply_request({"pressed": ["S"]})
            np.testing.assert_allclose(controller.rates(0.5, 0.25), (0.0, -0.25, 0.0, 0.0))
            controller._apply_request({"pressed": ["A"], "sequence": 2})
            controller._apply_request({"pressed": [], "sequence": 3})
            controller._apply_request({"pressed": ["A"], "sequence": 2})
            np.testing.assert_allclose(controller.rates(0.5, 0.25), (0.0, 0.0, 0.0, 0.0))
            controller._apply_request({"pressed": [], "command": "record"})
            self.assertTrue(controller.capture_finished)
            self.assertTrue(controller.consume_finished())
            self.assertFalse(controller.consume_finished())
        finally:
            controller.close()

    def test_browser_response_ignores_client_disconnect(self):
        controller = BrowserTeleop(port=0, start_server=False)
        try:
            handler_type = controller._handler_type()
            handler = object.__new__(handler_type)
            handler.send_response = lambda status: None
            handler.send_header = lambda name, value: None

            def abort_headers():
                raise ConnectionAbortedError(10053, "client canceled request")

            handler.end_headers = abort_headers
            handler.wfile = io.BytesIO()
            handler._send(204, "text/plain", b"")
        finally:
            controller.close()

    def test_browser_keep_alive_read_ignores_client_reset(self):
        controller = BrowserTeleop(port=0, start_server=False)
        try:
            handler_type = controller._handler_type()
            handler = object.__new__(handler_type)

            def reset_before_next_request():
                raise ConnectionResetError(10054, "browser closed keep-alive socket")

            handler.handle_one_request = reset_before_next_request
            handler.handle()
            self.assertTrue(handler.close_connection)
        finally:
            controller.close()

    def test_browser_sequence_is_scoped_to_page_session(self):
        controller = BrowserTeleop(port=0, start_server=False)
        try:
            controller._apply_request({"client_id": "old-page", "pressed": ["A"], "sequence": 500})
            np.testing.assert_allclose(controller.rates(0.5, 0.25), (0.5, 0.0, 0.0, 0.0))

            # A reload starts its sequence at one and must immediately take
            # control instead of being rejected behind the old page's counter.
            controller._apply_request({"client_id": "new-page", "pressed": ["W"], "sequence": 1})
            np.testing.assert_allclose(controller.rates(0.5, 0.25), (0.0, 0.25, 0.0, 0.0))
            state = json.loads(controller._state_json())
            self.assertEqual(state["active_keys"], ["W"])
            self.assertLess(float(state["input_age_ms"]), 100.0)

            controller._apply_request({"client_id": "new-page", "pressed": ["D"], "sequence": 1})
            np.testing.assert_allclose(controller.rates(0.5, 0.25), (0.0, 0.25, 0.0, 0.0))
        finally:
            controller.close()

    def test_browser_stream_and_cycle_mass_accounting(self):
        controller = BrowserTeleop(port=0, side_view_enabled=True, top_view_enabled=True)
        try:
            initial_state = json.loads(controller._state_json())
            self.assertTrue(initial_state["side_view_enabled"])
            self.assertTrue(initial_state["top_view_enabled"])
            self.assertFalse(initial_state["side_view_ready"])
            self.assertFalse(initial_state["top_view_ready"])
            controller.update_telemetry(
                {
                    "collection_last_outcome": "rejected",
                    "collection_rejection_reasons": ["spillage 25.0% >= 20.0%"],
                    "collection_last_quality": {"retention_ratio": 0.75},
                    "attempt_collision_detected": True,
                    "attempt_collision_steps": 3,
                    "attempt_collision_gate_limit_steps": 0,
                    "attempt_collision_gate_failed": True,
                    "attempt_minimum_truck_clearance_m": -0.04,
                }
            )
            initial_state = json.loads(controller._state_json())
            self.assertEqual(initial_state["collection_last_outcome"], "rejected")
            self.assertEqual(initial_state["collection_rejection_reasons"], ["spillage 25.0% >= 20.0%"])
            self.assertEqual(initial_state["collection_last_quality"]["retention_ratio"], 0.75)
            self.assertTrue(initial_state["attempt_collision_detected"])
            self.assertTrue(initial_state["attempt_collision_gate_failed"])
            self.assertEqual(initial_state["attempt_collision_steps"], 3)
            self.assertAlmostEqual(initial_state["attempt_minimum_truck_clearance_m"], -0.04)
            controller._apply_request({"pressed": [], "command": "record"})
            recording_state = json.loads(controller._state_json())
            self.assertTrue(recording_state["recording"])
            self.assertFalse(recording_state["attempt_collision_gate_failed"])
            controller.update_telemetry(
                {
                    "attempt_collision_detected": True,
                    "attempt_collision_steps": 1,
                    "attempt_collision_gate_failed": True,
                }
            )
            controller._apply_request({"pressed": [], "command": "record"})
            stopped_state = json.loads(controller._state_json())
            self.assertFalse(stopped_state["recording"])
            self.assertFalse(stopped_state["attempt_collision_gate_failed"])
            controller._apply_request({"pressed": [], "command": "record"})
            controller.update_telemetry({"attempt_collision_gate_failed": True})
            controller._apply_request({"pressed": [], "command": "reset"})
            reset_state = json.loads(controller._state_json())
            self.assertFalse(reset_state["recording"])
            self.assertFalse(reset_state["attempt_collision_gate_failed"])
            self.assertEqual(reset_state["phase"], "dig")
            self.assertFalse(reset_state["acceptance_spillage_ready"])
            self.assertIsNone(reset_state["acceptance_spillage_ratio"])
            self.assertEqual(reset_state["spillage_ratio"], 0.0)
            controller.publish(
                b"peak-jpeg",
                {"bucket_mass_kg": 150.0, "delivered_mass_kg": 10.0},
                b"side-jpeg",
                b"top-jpeg",
            )
            controller.publish(b"first-jpeg", {"bucket_mass_kg": 100.0, "delivered_mass_kg": 10.0})
            controller._apply_request({"pressed": [], "command": "carry"})
            controller.publish(b"second-jpeg", {"bucket_mass_kg": 80.0, "delivered_mass_kg": 10.0})
            state = json.loads(controller._state_json())
            self.assertAlmostEqual(state["bucket_load_reference_kg"], 100.0)
            self.assertAlmostEqual(state["spillage_ratio"], 0.2)
            self.assertTrue(state["side_view_ready"])
            self.assertTrue(state["top_view_ready"])

            controller._apply_request({"pressed": [], "command": "dump"})
            controller.publish(b"third-jpeg", {"bucket_mass_kg": 0.0, "delivered_mass_kg": 90.0})
            state = json.loads(controller._state_json())
            self.assertAlmostEqual(state["spillage_ratio"], 0.2)

            for _ in range(10):
                controller.publish(b"fourth-jpeg", {"bucket_mass_kg": 0.0, "delivered_mass_kg": 70.0})
            state = json.loads(controller._state_json())
            self.assertAlmostEqual(state["spillage_ratio"], 0.4)

            with urlopen(f"http://127.0.0.1:{controller.port}/stream.mjpg", timeout=2.0) as response:
                self.assertEqual(response.headers.get_content_type(), "multipart/x-mixed-replace")
                self.assertIn(b"--frame", response.read(32))
            with urlopen(f"http://127.0.0.1:{controller.port}/twin_side.jpg", timeout=2.0) as response:
                self.assertEqual(response.version, 11)
                self.assertEqual(response.read(), b"side-jpeg")
            with urlopen(f"http://127.0.0.1:{controller.port}/twin_top.jpg", timeout=2.0) as response:
                self.assertEqual(response.read(), b"top-jpeg")
        finally:
            controller.close()


if __name__ == "__main__":
    unittest.main()
