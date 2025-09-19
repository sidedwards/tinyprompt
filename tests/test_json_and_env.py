import json
import os
import subprocess


def test_json_output_and_verbose_metrics():
    env = os.environ.copy()
    env.setdefault("TINYPROMPT_MODEL", "distilgpt2")
    out = subprocess.run(
        ["tinyprompt", "--input", "hello world", "--algo", "v1", "--cpu", "--format", "json", "--verbose"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    obj = json.loads(out.stdout)
    assert "compressed_prompt" in obj
    assert isinstance(obj["compressed_prompt"], str)


def test_env_ratio_override():
    env = os.environ.copy()
    env.setdefault("TINYPROMPT_MODEL", "distilgpt2")
    env["TINYPROMPT_RATIO"] = "0.65"
    out = subprocess.run(
        ["tinyprompt", "--input", "hello world", "--algo", "v1", "--cpu"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert out.returncode == 0
