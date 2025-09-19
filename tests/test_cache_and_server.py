import json
import os
import socket
import subprocess
import time
import urllib.request


def _find_free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    addr, port = s.getsockname()
    s.close()
    return port


def _wait_for_port(host: str, port: int, timeout: float = 20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("server did not start")


def test_result_cache_hit(tmp_path):
    env = os.environ.copy()
    env.setdefault("TINYPROMPT_MODEL", "distilgpt2")
    cache_dir = tmp_path / "hf"
    text = "hello world"
    # first run
    r1 = subprocess.run(
        ["tinyprompt", "--input", text, "--algo", "v1", "--cpu", "--ratio", "0.7", "--cache-dir", str(cache_dir)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    # second run should hit cache quickly
    r2 = subprocess.run(
        ["tinyprompt", "--input", text, "--algo", "v1", "--cpu", "--ratio", "0.7", "--cache-dir", str(cache_dir)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert r1.stdout.strip() == r2.stdout.strip()


def test_port_busy_error():
    port = _find_free_port()
    env = os.environ.copy()
    env.setdefault("TINYPROMPT_MODEL", "distilgpt2")
    p1 = subprocess.Popen(["tinyprompt", "--serve", "--port", str(port), "--algo", "v1", "--cpu"], env=env)
    try:
        _wait_for_port("127.0.0.1", port)
        # second server should fail with exit code 2
        p2 = subprocess.Popen(["tinyprompt", "--serve", "--port", str(port)], env=env)
        ret = p2.wait(timeout=10)
        assert ret == 2
    finally:
        p1.terminate()
        try:
            p1.wait(timeout=5)
        except Exception:
            p1.kill()
