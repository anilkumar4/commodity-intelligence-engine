"""Unit tests for CLI application lifecycle commands (start, stop, restart, status)."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from cie import cli


class _DummyProc:
    def __init__(self, pid: int) -> None:
        self.pid = pid

    def poll(self):
        return None


def test_cli_start_status_restart_stop_lifecycle(tmp_cie_settings, monkeypatch) -> None:
    runner = CliRunner()
    monkeypatch.setattr(cli, "CIESettings", lambda: tmp_cie_settings)

    launched: list[list[str]] = []
    terminated: list[int] = []
    running_ports: set[int] = set()
    next_pid = iter([41001, 41002, 42001, 42002])

    def _fake_popen(cmd, **kwargs):
        launched.append(cmd)
        if "uvicorn" in cmd:
            running_ports.add(8000)
        elif "streamlit" in cmd:
            running_ports.add(8501)
        return _DummyProc(next(next_pid))

    def _fake_port_open(host: str, port: int, timeout: float = 0.4) -> bool:
        return port in running_ports

    def _fake_http_200(url: str) -> bool:
        if ":8000/" in url:
            return 8000 in running_ports
        if ":8501/" in url:
            return 8501 in running_ports
        return False

    def _fake_terminate(pid: int) -> None:
        terminated.append(pid)
        running_ports.clear()

    monkeypatch.setattr(cli.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(cli, "_is_port_open", _fake_port_open)
    monkeypatch.setattr(cli, "_is_local_http_200", _fake_http_200)
    monkeypatch.setattr(cli, "_terminate_pid_tree", _fake_terminate)
    monkeypatch.setattr(cli, "_listening_pids_on_port", lambda port: [])

    # 1. Start
    res_start = runner.invoke(cli.app, ["start", "--reload"])
    assert res_start.exit_code == 0, res_start.output
    assert "FastAPI running" in res_start.output
    assert any("uvicorn" in cmd and "--reload" in cmd for cmd in launched)
    pid_file = tmp_cie_settings.cie_root_dir / "logs" / "app-pids.json"
    assert pid_file.exists()
    pid_data = json.loads(pid_file.read_text(encoding="utf-8"))
    assert pid_data["api_pid"] == 41001 and pid_data["ui_pid"] == 41002

    # 2. Status
    res_status = runner.invoke(cli.app, ["status"])
    assert res_status.exit_code == 0
    status_json = json.loads(res_status.output)
    assert status_json["api_healthy"] is True and status_json["ui_healthy"] is True

    # 3. Restart
    res_restart = runner.invoke(cli.app, ["restart"])
    assert res_restart.exit_code == 0
    assert 41001 in terminated and 41002 in terminated
    pid_data2 = json.loads(pid_file.read_text(encoding="utf-8"))
    assert pid_data2["api_pid"] == 42001 and pid_data2["ui_pid"] == 42002

    # 4. Stop
    res_stop = runner.invoke(cli.app, ["stop"])
    assert res_stop.exit_code == 0
    assert not pid_file.exists()
    assert 42001 in terminated and 42002 in terminated
