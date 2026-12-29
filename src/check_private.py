"""Check that nothing listed in data/google_play/apps.txt appears in the repository.

Run it after staging and before every commit, then again before pushing.
"""

import re
import subprocess
import sys
from html import unescape
from pathlib import Path
from unicodedata import normalize
from urllib.parse import unquote

from collect_google_play import read_apps


def git_bytes(*arguments, folder="."):
    command = ["git", "-c", "core.quotepath=false", *arguments]
    return subprocess.run(command, cwd=folder, capture_output=True, check=True).stdout


def git(*arguments, folder="."):
    return git_bytes(*arguments, folder=folder).decode("utf-8", errors="replace")


def read_text(content, place):
    """Decode a file saved as UTF-8 or UTF-16. Stop at any other, such as a spreadsheet."""
    is_utf16 = content.startswith((b"\xff\xfe", b"\xfe\xff"))
    try:
        text = content.decode("utf-16" if is_utf16 else "utf-8")
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:  # normal text never has this character
        sys.exit(f"Cannot read {place}: it is not UTF-8 or UTF-16 text. Do not commit or push.")
    return text


def build_pattern(term, whole_word):
    """Match a term in any case, with any separator: "My App", "my_app" and "myapp"."""
    term = normalize("NFC", term)  # store accented letters in a single way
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
            yield path, read_text((root / path).read_bytes(), path)

    # What is staged can differ from the file in the folder
    for path in git("diff", "--cached", "--name-only", "--diff-filter=d", "-z", folder=root).split("\0")[:-1]:
        place = f"{path} (staged)"
        yield place, read_text(git_bytes("show", f":{path}", folder=root), place)

    refs = ("refs/heads", "refs/remotes", "refs/tags")
    yield "branch and tag names", git("for-each-ref", "--format=%(refname)", *refs, folder=root)

    # A push sends every commit, so text that was added and later removed also counts
    history = ("--branches", "--remotes", "--tags", "HEAD")
    log_format = "--format=commit %h%n%an <%ae>%n%B"
    yield "commit history", git("log", *history, "--name-only", "-m", log_format, folder=root)
    only_files = ("--objects", "--filter=object:type=blob", "--filter-provided-objects")
    for line in git("rev-list", *history, *only_files, folder=root).splitlines():
        file_id, _, path = line.partition(" ")
        place = f"{path} (history, {file_id[:7]})"
        yield place, read_text(git_bytes("cat-file", "blob", file_id, folder=root), place)


def main():
    sys.stdout.reconfigure(errors="replace")
    apps, private_words = read_apps()
    patterns = {term: build_pattern(term, whole_word=False) for term in [*apps, *apps.values()]}
    patterns |= {word: build_pattern(word, whole_word=True) for word in private_words}

    places = matches = 0
    for place, text in places_to_search():
        places += 1
        decoded = normalize("NFC", unquote(unescape(text)))  # "My%20App" becomes "My App"
        text = normalize("NFC", text)
        for term, pattern in patterns.items():
            searched = text if pattern.search(text) else decoded
            for match in pattern.finditer(searched):
                line = searched.count("\n", 0, match.start()) + 1
                print(f"FOUND  {place}, line {line}: {term}")
                matches += 1

    if matches:
        sys.exit(f"\n{matches} matches. Do not commit or push.")
    print(f"No matches: {len(patterns)} private terms searched in {places} places.")


if __name__ == "__main__":
    main()
