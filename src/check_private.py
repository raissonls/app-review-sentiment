"""Check that nothing listed in data/google_play/apps.txt appears in the repository.

Run it after staging and before every commit, then again before pushing.
"""

import re
import subprocess
import sys
from pathlib import Path

from collect_google_play import read_apps


def git(*arguments, folder="."):
    command = ["git", "-c", "core.quotepath=false", *arguments]
    output = subprocess.run(command, cwd=folder, capture_output=True, check=True).stdout
    return output.decode("utf-8", errors="replace")


def build_pattern(term, whole_word):
    """Match a term in any case, with any separator: "My App", "my_app" and "myapp"."""
    words = re.findall(r"[^\W_]+", term)
    pattern = r"[\W_]*".join(words) if words else re.escape(term)
    if whole_word:  # a short word must not match inside a longer one
        pattern = rf"(?<![^\W_]){pattern}(?![^\W_])"
    return re.compile(pattern, re.IGNORECASE)


def places_to_search():
    """Yield the name and the text of each place that could end up on GitHub."""
    root = Path(git("rev-parse", "--show-toplevel").strip())

    tracked = git("ls-files", "-z", folder=root).split("\0")[:-1]
    new = git("ls-files", "-z", "--others", "--exclude-standard", folder=root).split("\0")[:-1]
    yield "file names", "\n".join(tracked + new)
    for path in tracked + new:
        if (root / path).is_file():
            yield path, (root / path).read_text(encoding="utf-8", errors="replace")

    # What is staged can differ from the file in the folder
    for path in git("diff", "--cached", "--name-only", "--diff-filter=d", "-z", folder=root).split("\0")[:-1]:
        yield f"{path} (staged)", git("show", f":{path}", folder=root)

    refs = ("refs/heads", "refs/remotes", "refs/tags")
    yield "branch and tag names", git("for-each-ref", "--format=%(refname)", *refs, folder=root)

    # A push sends every commit, so text that was added and later removed also counts
    yield (
        "commit history",
        git(
            "log", "--branches", "--remotes", "--tags", "HEAD", "-p", "-m", "--no-color",
            "--no-ext-diff", "--no-textconv", "--format=commit %h%n%an <%ae>%n%B", folder=root,
        ),
    )  # fmt: skip


def main():
    sys.stdout.reconfigure(errors="replace")
    apps, private_words = read_apps()
    patterns = {term: build_pattern(term, whole_word=False) for term in [*apps, *apps.values()]}
    patterns |= {word: build_pattern(word, whole_word=True) for word in private_words}

    places = matches = 0
    for place, text in places_to_search():
        places += 1
        for term, pattern in patterns.items():
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                print(f"FOUND  {place}, line {line}: {term}")
                matches += 1

    if matches:
        sys.exit(f"\n{matches} matches. Do not commit or push.")
    print(f"No matches: {len(patterns)} private terms searched in {places} places.")


if __name__ == "__main__":
    main()
