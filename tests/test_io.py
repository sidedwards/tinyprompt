import os
import subprocess
import tempfile


def _common_env():
    env = os.environ.copy()
    env.setdefault("TINYPROMPT_MODEL", "distilgpt2")
    return env


def test_positional_file_input():
    with tempfile.NamedTemporaryFile("w+", delete=True) as f:
        f.write("hello world")
        f.flush()
        out = subprocess.run(
            ["tinyprompt", f.name, "--algo", "v1", "--cpu", "--ratio", "0.7"],
            check=True,
            capture_output=True,
            text=True,
            env=_common_env(),
        )
        assert out.stdout.strip() != ""


def test_flag_input_string():
    out = subprocess.run(
        ["tinyprompt", "--input", "hello world", "--algo", "v1", "--cpu", "--ratio", "0.7"],
        check=True,
        capture_output=True,
        text=True,
        env=_common_env(),
    )
    assert out.stdout.strip() != ""


essay = "the most commonly used techniques for interacting with and prompting LLMs within the CLI"


def test_stdin_input():
    proc = subprocess.run(
        ["tinyprompt", "-", "--algo", "v1", "--cpu", "--ratio", "0.7"],
        input=essay,
        capture_output=True,
        text=True,
        check=True,
        env=_common_env(),
    )
    assert proc.stdout.strip() != ""
