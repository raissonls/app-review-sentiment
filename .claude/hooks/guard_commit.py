"""Claude Code hook: stop a commit or push that would expose private information.

Claude Code sends the command it is about to run as JSON. Exit code 0 lets it run, and
exit code 2 blocks it and sends the message below back to Claude.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
APPS = PROJECT / "data" / "google_play" / "apps.txt"
GIT_COMMAND = re.compile(r"\bgit\b.*\b(commit|push)\b", re.DOTALL)


def block(message):
    print(message, file=sys.stderr)
    sys.exit(2)


def has_term(term, text):
    """Ignore case and separators, so "My App" also finds "my-app"."""
    words = re.findall(r"[^\W_]+", term)
    pattern = r"(?<![^\W_])" + r"[\W_]*".join(words) + r"(?![^\W_])"
    return bool(words) and re.search(pattern, text, re.IGNORECASE)


def main():
    command = json.load(sys.stdin.buffer)["tool_input"].get("command", "")
    if not GIT_COMMAND.search(command):
        return  # not a commit or push, so there is nothing to check

    # 1. The files, the branch names and the commit history
    check = subprocess.run(
        [sys.executable, "src/check_private.py"], cwd=PROJECT, capture_output=True, text=True
    )
    if check.returncode != 0:
        block(f"Blocked: the private check did not pass.\n{check.stdout}{check.stderr}")

    # 2. The command itself, because a new commit message is not in the history yet
    for line in APPS.read_text(encoding="utf-8-sig").splitlines():
        term = line.partition("|")[2]
        if not line.strip().startswith("#") and has_term(term, command):
            block("Blocked: the command has a private term. Use a neutral phrase instead.")


if __name__ == "__main__":
    main()