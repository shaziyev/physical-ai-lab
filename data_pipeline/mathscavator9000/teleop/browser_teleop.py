"""Dependency-light local browser controller and telemetry stream for teleoperation."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HTML_PATH = Path(__file__).with_name("browser_teleop.html")
_ALLOWED_KEYS = {
    "A",
    "D",
    "W",
    "S",
    "UP",
    "DOWN",
    "Q",
    "E",
    "F",
    "R",
    "SHIFT",
    "CTRL",
}


class BrowserTeleop:
    """Thread-safe browser input state plus an HTTP camera/telemetry server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        *,
        side_view_enabled: bool = False,
        top_view_enabled: bool = False,
        start_server: bool = True,
    ):
        self.host = str(host)
        self.port = int(port)
        self.pressed: set[str] = set()
        self.recording = False
        self.start_requested = False
        self.capture_finished = False
        self.reset_requested = False
        self.stop_requested = False
        self.phase = "dig"
        self._last_input_at = 0.0
        # Sequence numbers are scoped to a browser page session. A global
        # counter makes every input from a freshly reloaded tab look stale.
        self._last_input_sequences: dict[str, int] = {}
        self._telemetry: dict[str, object] = {
            "side_view_enabled": bool(side_view_enabled),
            "top_view_enabled": bool(top_view_enabled),
            "side_view_ready": False,
            "top_view_ready": False,
        }
        self._jpeg = b""
        self._twin_side_jpeg = b""
        self._twin_top_jpeg = b""
        self._lock = threading.Lock()
        self._frame_ready = threading.Condition(self._lock)
        self._frame_sequence = 0
        self._closing = False
        self._metric_phase = "dig"
        self._cycle_metrics_initialized = False
        self._last_bucket_mass_kg = 0.0
        self._last_delivered_mass_kg = 0.0
        self._bucket_load_reference_kg = 0.0
        self._delivered_start_kg = 0.0
        self._spillage_ratio = 0.0
        self._dump_delivered_samples: deque[float] = deque(maxlen=10)
        self._server = None
        self._thread = None
        if not start_server:
            return
        self._server = ThreadingHTTPServer((self.host, self.port), self._handler_type())
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, name="browser-teleop", daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        display_host = "localhost" if self.host in {"127.0.0.1", "0.0.0.0"} else self.host
        return f"http://{display_host}:{self.port}/"

    def close(self) -> None:
        server = getattr(self, "_server", None)
        if server is None:
            return
        with self._frame_ready:
            self._closing = True
            self._frame_ready.notify_all()
        server.shutdown()
        server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._server = None
        self._thread = None

    def rates(self, swing_rate: float, joint_rate: float) -> np.ndarray:
        with self._lock:
            # Dead-man timeout prevents a lost tab or network interruption from
            # leaving a heavy-machine command latched on.
            keys = set(self.pressed) if time.monotonic() - self._last_input_at <= 0.35 else set()
        scale = 2.0 if "SHIFT" in keys else 1.0
        if "CTRL" in keys:
            scale *= 0.25

        def axis(positive: str, negative: str) -> float:
            return float(positive in keys) - float(negative in keys)

        command = np.zeros(4, dtype=np.float32)
        command[0] = float(swing_rate) * axis("A", "D")
        command[1] = float(joint_rate) * (axis("W", "S") + axis("UP", "DOWN"))
        command[2] = float(joint_rate) * axis("Q", "E")
        command[3] = float(joint_rate) * axis("F", "R")
        return command * scale

    def consume_reset(self) -> bool:
        with self._lock:
            value = self.reset_requested
            self.reset_requested = False
            return value

    def consume_start(self) -> bool:
        with self._lock:
            value = self.start_requested
            self.start_requested = False
            return value

    def consume_finished(self) -> bool:
        with self._lock:
            value = self.capture_finished
            self.capture_finished = False
            return value

    def update_telemetry(self, values: dict[str, object]) -> None:
        """Update HUD-only state without waiting for the next rendered frame."""

        with self._lock:
            self._telemetry.update(values)

    def publish(
        self,
        jpeg: bytes,
        telemetry: dict[str, object],
        twin_side_jpeg: bytes | None = None,
        twin_top_jpeg: bytes | None = None,
    ) -> None:
        with self._frame_ready:
            telemetry = dict(telemetry)
            bucket_mass = max(float(telemetry.get("bucket_mass_kg", 0.0)), 0.0)
            delivered_mass = max(float(telemetry.get("delivered_mass_kg", 0.0)), 0.0)
            if self.phase == "dig":
                if not self._cycle_metrics_initialized or self._metric_phase != "dig":
                    self._cycle_metrics_initialized = True
                self._bucket_load_reference_kg = bucket_mass
                self._delivered_start_kg = delivered_mass
                self._spillage_ratio = 0.0
                self._dump_delivered_samples.clear()
            else:
                if self._metric_phase == "dig":
                    # Reference what the bucket actually held at the transition
                    # to carry, rather than a transient peak while still digging.
                    self._bucket_load_reference_kg = max(self._last_bucket_mass_kg, bucket_mass)
                    self._delivered_start_kg = self._last_delivered_mass_kg
                newly_delivered = max(delivered_mass - self._delivered_start_kg, 0.0)
                missing_mass = max(self._bucket_load_reference_kg - bucket_mass - newly_delivered, 0.0)
                raw_spillage_ratio = missing_mass / max(self._bucket_load_reference_kg, 1.0e-6)
                if self.phase == "carry":
                    self._spillage_ratio = raw_spillage_ratio
                    self._dump_delivered_samples.clear()
                else:
                    # Do not report material as spilled while it is visibly in
                    # flight. Finalize after the bucket is empty and retained
                    # bed mass has been stable for roughly half a second.
                    self._dump_delivered_samples.append(delivered_mass)
                    empty_threshold = max(0.01 * self._bucket_load_reference_kg, 10.0)
                    stable_tolerance = max(0.002 * self._bucket_load_reference_kg, 2.0)
                    delivered_stable = (
                        len(self._dump_delivered_samples) == self._dump_delivered_samples.maxlen
                        and max(self._dump_delivered_samples) - min(self._dump_delivered_samples) <= stable_tolerance
                    )
                    if bucket_mass <= empty_threshold and delivered_stable:
                        self._spillage_ratio = raw_spillage_ratio
            self._metric_phase = self.phase
            self._last_bucket_mass_kg = bucket_mass
            self._last_delivered_mass_kg = delivered_mass
            telemetry["spillage_ratio"] = min(max(self._spillage_ratio, 0.0), 1.0)
            telemetry["spillage_mass_kg"] = self._spillage_ratio * self._bucket_load_reference_kg
            telemetry["bucket_load_reference_kg"] = self._bucket_load_reference_kg
            telemetry["side_view_ready"] = bool(twin_side_jpeg or self._twin_side_jpeg)
            telemetry["top_view_ready"] = bool(twin_top_jpeg or self._twin_top_jpeg)
            self._jpeg = bytes(jpeg)
            if twin_side_jpeg is not None:
                self._twin_side_jpeg = bytes(twin_side_jpeg)
            if twin_top_jpeg is not None:
                self._twin_top_jpeg = bytes(twin_top_jpeg)
            self._telemetry = telemetry
            self._frame_sequence += 1
            self._frame_ready.notify_all()

    def _apply_request(self, payload: dict) -> None:
        with self._lock:
            sequence = payload.get("sequence")
            if sequence is not None:
                client_id = str(payload.get("client_id", "legacy"))[:128]
                sequence = int(sequence)
                if sequence <= self._last_input_sequences.get(client_id, -1):
                    return
                self._last_input_sequences[client_id] = sequence
                if len(self._last_input_sequences) > 64:
                    oldest = next(iter(self._last_input_sequences))
                    del self._last_input_sequences[oldest]

            keys = payload.get("pressed", [])
            if isinstance(keys, list):
                self.pressed = {str(key).upper() for key in keys if str(key).upper() in _ALLOWED_KEYS}
                self._last_input_at = time.monotonic()

            command = str(payload.get("command", "")).lower()
            if command == "record":
                if not self.recording:
                    self._clear_attempt_collision()
                    self.recording = True
                    self.start_requested = True
                    self._reset_cycle_metrics()
                else:
                    self.recording = False
                    self.capture_finished = True
                    self._clear_attempt_collision()
            elif command == "reset":
                self.recording = False
                self.capture_finished = False
                self.reset_requested = True
                self._reset_cycle_metrics()
                self._clear_attempt_collision()
            elif command == "stop":
                self.stop_requested = True
            elif command in {"dig", "carry", "dump", "return"}:
                self.phase = command

    def _clear_attempt_collision(self) -> None:
        self._telemetry.update(
            {
                "attempt_collision_detected": False,
                "attempt_collision_steps": 0,
                "attempt_collision_gate_failed": False,
                "attempt_minimum_truck_clearance_m": None,
            }
        )

    def _reset_cycle_metrics(self) -> None:
        self.phase = "dig"
        self._metric_phase = "dig"
        self._cycle_metrics_initialized = False
        self._last_bucket_mass_kg = 0.0
        self._last_delivered_mass_kg = 0.0
        self._bucket_load_reference_kg = 0.0
        self._delivered_start_kg = 0.0
        self._spillage_ratio = 0.0
        self._dump_delivered_samples.clear()
        self._telemetry.update(
            {
                "spillage_ratio": 0.0,
                "spillage_mass_kg": 0.0,
                "bucket_load_reference_kg": 0.0,
                "acceptance_spillage_ready": False,
                "acceptance_spillage_ratio": None,
                "acceptance_retention_ratio": None,
                "acceptance_bucket_reference_kg": None,
                "acceptance_retained_bed_mass_kg": None,
            }
        )

    def _state_json(self) -> bytes:
        with self._lock:
            input_age_s = max(time.monotonic() - self._last_input_at, 0.0)
            input_alive = input_age_s <= 0.35
            state = {
                **self._telemetry,
                "recording": self.recording,
                "phase": self.phase,
                "input_alive": input_alive,
                "input_age_ms": round(1000.0 * input_age_s, 1),
                "active_keys": sorted(self.pressed) if input_alive else [],
            }
        return json.dumps(state, separators=(",", ":"), allow_nan=False).encode("utf-8")

    def _handler_type(self):
        owner = self
        html = HTML_PATH.read_bytes()

        class Handler(BaseHTTPRequestHandler):
            # All finite responses below provide Content-Length, so HTTP/1.1
            # can safely reuse browser connections. MJPEG explicitly opts out
            # with Connection: close because it owns its socket indefinitely.
            protocol_version = "HTTP/1.1"
            timeout = 30

            def log_message(self, format, *args):  # noqa: A002
                return

            def handle(self):
                # HTTP/1.1 keeps the handler alive to read the next request on
                # the same socket. Browser refreshes, canceled fetches, and tab
                # closure can reset that idle socket before a new request line
                # exists, which happens outside do_GET/do_POST and _send.
                try:
                    super().handle()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                    self.close_connection = True
                    return

            def _send(self, status: int, content_type: str, body: bytes, cache: str = "no-store") -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", cache)
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    # In particular, do not call socket.sendall(b"") for a 204
                    # control response. A browser may cancel its superseded
                    # heartbeat at exactly this point, which Windows reports as
                    # WinError 10053 even though no response body is required.
                    if body:
                        self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    # Closing/reloading a tab and superseded heartbeat fetches
                    # routinely disconnect while a response is in flight.
                    self.close_connection = True
                    return

            def do_GET(self):  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/":
                    self._send(200, "text/html; charset=utf-8", html)
                elif path == "/api/state":
                    self._send(200, "application/json", owner._state_json())
                elif path in {"/frame.jpg", "/twin_side.jpg", "/twin_top.jpg"}:
                    jpeg_attribute = {
                        "/frame.jpg": "_jpeg",
                        "/twin_side.jpg": "_twin_side_jpeg",
                        "/twin_top.jpg": "_twin_top_jpeg",
                    }[path]
                    with owner._lock:
                        jpeg = getattr(owner, jpeg_attribute)
                    if jpeg:
                        self._send(200, "image/jpeg", jpeg)
                    else:
                        self._send(503, "text/plain; charset=utf-8", b"camera frame not ready")
                elif path in {"/stream.mjpg", "/twin_side.mjpg", "/twin_top.mjpg"}:
                    jpeg_attribute = {
                        "/stream.mjpg": "_jpeg",
                        "/twin_side.mjpg": "_twin_side_jpeg",
                        "/twin_top.mjpg": "_twin_top_jpeg",
                    }[path]
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    sequence = -1
                    try:
                        while True:
                            with owner._frame_ready:
                                owner._frame_ready.wait_for(
                                    lambda: (
                                        owner._closing
                                        or (bool(getattr(owner, jpeg_attribute)) and owner._frame_sequence != sequence)
                                    ),
                                    timeout=1.0,
                                )
                                if owner._closing:
                                    return
                                jpeg = getattr(owner, jpeg_attribute)
                                if not jpeg or owner._frame_sequence == sequence:
                                    continue
                                sequence = owner._frame_sequence
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpeg)).encode("ascii")
                                + b"\r\n\r\n"
                                + jpeg
                                + b"\r\n"
                            )
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                else:
                    self._send(404, "text/plain; charset=utf-8", b"not found")

            def do_POST(self):  # noqa: N802
                if self.path.split("?", 1)[0] != "/api/control":
                    self._send(404, "text/plain; charset=utf-8", b"not found")
                    return
                try:
                    length = min(int(self.headers.get("Content-Length", "0")), 16_384)
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("JSON body must be an object")
                    owner._apply_request(payload)
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    self._send(400, "text/plain; charset=utf-8", str(exc).encode("utf-8"))
                    return
                self._send(204, "text/plain", b"")

        return Handler
