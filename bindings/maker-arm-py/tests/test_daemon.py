"""`DaemonClient` against a daemon of 40 lines that speaks the wire (`maker_arm::wire`). The
stream itself is tested on the real daemon in crates/maker-arm-cli/tests/client.rs."""

import socket
import struct
import threading
import time

import maker_arm_rs as m
import pytest

HEAD = struct.pack("<IHH", 0x4D41524D, 2, 4)
HOLDING, FOLLOWING, REFUSED = 0, 1, 2


class FakeDaemon:
    def __init__(self, path):
        self.commands, self.mode, self.refused = [], HOLDING, 0
        self.server = socket.socket(socket.AF_UNIX)
        self.server.bind(str(path))
        self.server.listen()
        self.start = time.monotonic()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        conn, _ = self.server.accept()
        with conn, conn.makefile("rb") as f:
            while head := f.read(8):
                _, _, kind = struct.unpack("<IHH", head)
                body = f.read(64 if kind == 3 else 8)
                if kind == 1:
                    continue
                if kind == 3 and self.mode != REFUSED:
                    self.mode = FOLLOWING
                    self.commands.append(struct.unpack_from("<7d", body, 8))
                elif kind == 2 and body[4] in (1, 2):
                    self.mode = HOLDING
                q = self.commands[-1] if self.commands else (0.1,) * 6 + (0.02,)
                conn.sendall(self.state(body[:4], q))

    def state(self, seq, q):
        values = (*q, *(0.5,) * 7, *(1.5,) * 7, *(30.0,) * 7)
        out = HEAD + seq + bytes([self.mode, 0, 0, 0])
        out += struct.pack("<Qd28d", 0xAB, time.monotonic() - self.start, *values)
        return (out + struct.pack("<III", 0, 0, self.refused)).ljust(272, b"\0")


@pytest.fixture
def fake(tmp_path):
    return FakeDaemon(tmp_path / "d.sock"), tmp_path / "d.sock"


def test_the_client_reads_the_state_and_streams_rows(fake):
    daemon, path = fake
    c = m.DaemonClient(socket=path)
    snap = c.snapshot()
    assert snap["mode"] == "holding" and snap["following"] is False and snap["error"] is None
    assert snap["positions"] == [0.1] * 6 + [0.02] and snap["temperatures"] == [30.0] * 7
    assert snap["velocities"] == [0.5] * 7 and snap["torques"] == [1.5] * 7
    assert snap["digest"] == "00000000000000ab"
    with pytest.raises(RuntimeError, match="activate first"):
        c.push(c.now() + 0.1, 1.0, [[0.1] * 7])
    c.activate()
    c.push(c.now() + 0.1, 1.0, [[0.2] * 6 + [0.05]])
    time.sleep(0.3)
    snap = c.snapshot()
    assert snap["mode"] == "following" and snap["following"] and snap["slowed"] == 0
    assert daemon.commands[-1] == pytest.approx((0.2,) * 6 + (0.05,))
    c.deactivate()
    assert c.snapshot()["mode"] == "holding"


def test_a_refused_row_ends_the_stream_with_the_reason(fake):
    daemon, path = fake
    c = m.DaemonClient(socket=path)
    c.activate()
    daemon.mode, daemon.refused = REFUSED, 1
    time.sleep(0.1)
    assert "refused" in c.snapshot()["error"]
    with pytest.raises(RuntimeError, match="refused a row"):
        c.push(c.now() + 0.1, 1.0, [[0.1] * 7])


def test_bad_arguments_and_a_missing_daemon_raise(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="no daemon on"):
        m.DaemonClient(socket=tmp_path / "none.sock")
    with pytest.raises(RuntimeError, match="max_speed"):
        m.DaemonClient(socket=tmp_path / "none.sock", max_speed=6.0)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="maker-arm-can7.sock"):
        m.DaemonClient("can7")
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    with pytest.raises(ValueError, match="XDG_RUNTIME_DIR"):
        m.DaemonClient("can7")
