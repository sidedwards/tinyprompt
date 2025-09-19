import json
import os
import socket
import subprocess
import time


def _find_free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    addr, port = s.getsockname()
    s.close()
    return port


def _wait_for_port(host: str, port: int, timeout: float = 20.0):
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError as e:
            last_err = e
            time.sleep(0.25)
    raise RuntimeError(f"Port {port} not ready: {last_err}")


def test_server_mode_basic_roundtrip():
    port = _find_free_port()
    # Start server
    env = os.environ.copy()
    env.setdefault("TINYPROMPT_RATIO", "0.7")
    # Use fast, CPU, and v1 with a tiny model to avoid heavy downloads
    env.setdefault("TINYPROMPT_MODEL", "distilgpt2")
    p = subprocess.Popen([
        "tinyprompt", "--serve", "--port", str(port), "--cpu", "--algo", "v1"
    ], env=env)
    try:
        _wait_for_port("127.0.0.1", port, timeout=20)
        # Call endpoint
        import urllib.request
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/compress",
            data=json.dumps({"text": "hello world", "ratio": 0.7}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            assert "compressed_prompt" in body
            assert isinstance(body["compressed_prompt"], str)
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
