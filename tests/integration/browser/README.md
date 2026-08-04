# Browser teleoperation integration tests

These 5 network-marked cases exercise the loopback browser controller without
starting Isaac Sim.

## `test_browser_teleop.py`

- `BrowserTeleopTests.test_browser_controller_has_deadman_and_edge_commands`
- `BrowserTeleopTests.test_browser_response_ignores_client_disconnect`
- `BrowserTeleopTests.test_browser_keep_alive_read_ignores_client_reset`
- `BrowserTeleopTests.test_browser_sequence_is_scoped_to_page_session`
- `BrowserTeleopTests.test_browser_stream_and_cycle_mass_accounting`

Run this catalog with:

```powershell
python -m pytest tests\integration\browser -q
```
