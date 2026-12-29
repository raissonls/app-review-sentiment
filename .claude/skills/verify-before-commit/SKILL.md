---
name: verify-before-commit
description: Verify the pending changes in this project. Use before any commit or push, or when asked if the changes are ready.
---

# Verify before commit

Do not fix, stage, commit or push anything. Only check and report.

Run every script with the project's `.venv` Python, never the system one: `.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on macOS and Linux. The commands below use the Windows path.

1. Run `git status --short`. List every changed or new file, and flag any that is unexpected.
2. Read the full diff with `git diff HEAD`, and read each new file.
3. Private information: run `.venv/Scripts/python.exe src/check_private.py`. It must say "No matches".
4. Project rules: compare the changes with each rule in CLAUDE.md, and with the labeling rules and the 80% floor in README.md.
5. Existing results: run `.venv/Scripts/python.exe src/grade.py`. It must still say 65% (13 of 20).
6. Collected data: run `.venv/Scripts/python.exe src/check_split.py`. It must say "All checks passed".
7. Text: look for typos in the README, comments and messages.

## Report

Use a table with one row per step: pass, fail or not run, and the evidence.
- For a command, quote the line of its output that proves the result.
- For step 2, name every file read.
- For step 4, list each rule separately, with at least one file and line that shows it was checked.
- For step 7, name the files read, and cite at least one file and line for each kind of text: README, comments and messages.
- For a problem, cite the file and line.
- If a command did not run, say so. Never report it as passed.

End with "Ready to commit" only if every step passed. Otherwise, list what to fix first.