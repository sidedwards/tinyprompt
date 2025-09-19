import subprocess


def test_help_runs_and_mentions_usage():
    out = subprocess.run(["tinyprompt", "--help"], check=True, capture_output=True, text=True)
    assert "usage: tinyprompt" in out.stdout


