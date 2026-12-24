#!/usr/bin/env python3
"""Block environment leaks in tracked files before they are committed or pushed.

A leak is anything that tells a stranger about the private setup a project runs on:
hardware models, machine names, LAN addresses, user names, home and data paths,
host names, internal ports or URLs, keys and tokens.

Private words (machine names, host names, user names) live in an untracked word
list so the guard itself never leaks what it guards.

Word list lookup order:
  1. $LEAK_WORDS (path to a file, one word or phrase per line, # comments ok)
  2. .git/leak-words in the repo being checked
  3. ~/.config/leak-guard/words

Usage:
  leak_check.py [paths...]        check the given files, or all tracked files
  leak_check.py --staged          check only what is staged (pre-commit)
  leak_check.py --range A..B      check files changed in a git range (pre-push)
  leak_check.py --show-words      list the loaded private words (never commit this)

Exit 0 when clean, 1 when anything matches.
"""
import os
import re
import subprocess
import sys

# Generic shapes that are always a leak in a public repo.
GENERIC = [
    ("lan-ip", re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")),
    ("public-ip", re.compile(r"\b(?!127\.|0\.|255\.)(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("unix-home", re.compile(r"(?:/home/|/Users/|/tank/home/)[A-Za-z0-9_.-]+")),
    ("win-home", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("private-host", re.compile(r"\b[a-z0-9][a-z0-9-]*\.(?:local|lan|internal|home\.arpa)\b", re.I)),
    ("secret", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
]

# Machine and GPU model names are also leaks. Kept here because they are model
# families, not the owner's own hostnames; the owner's own hostnames go in the
# private word list.
HARDWARE = [
    ("server-model", re.compile(r"\b(?:r710|r720|r730|r740|dl380|dl360|poweredge)\b", re.I)),
    ("gpu-model", re.compile(r"\b(?:gtx|rtx|rx|quadro|tesla)\s?-?\d{3,4}(?:\s?ti)?\b", re.I)),
    ("nvidia-legacy", re.compile(r"\b(?:gtx\s?10[5-8]0|gtx\s?9\d0|pascal\s?10[5-8]0)\b", re.I)),
]

SKIP_EXT = {".gguf", ".bin", ".safetensors", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".wav", ".zip", ".gz", ".xz", ".pdf", ".ico", ".ttf", ".wasm"}
SKIP_DIRS = {".git", "node_modules", "target", "build", "dist", ".venv", "__pycache__"}
ALLOW_FILE = ".leak-allow"  # lines: <path-glob>|<regex of allowed text>, optional


def git(*args, cwd=None, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True, text=True).stdout


def load_words(start_dir):
    cands = []
    if os.environ.get("LEAK_WORDS"):
        cands.append(os.environ["LEAK_WORDS"])
    try:
        top = git("rev-parse", "--show-toplevel", check=False).strip()
    except Exception:
        top = ""
    if top:
        gitdir = git("rev-parse", "--git-dir", check=False).strip()
        if gitdir:
            cands.append(os.path.join(top, gitdir, "leak-words"))
        elif os.path.isdir(os.path.join(top, ".git")):
            cands.append(os.path.join(top, ".git", "leak-words"))
    cands.append(os.path.expanduser("~/.config/leak-guard/words"))
    for path in cands:
        if path and os.path.isfile(path):
            words = []
            for raw in open(path, encoding="utf-8", errors="replace"):
                line = raw.strip()
                if line and not line.startswith("#"):
                    words.append(line)
            return path, words
    return None, []


def compile_words(words):
    out = []
    for w in words:
        # whole word / phrase, case-insensitive, flexible on underscores and spaces
        pat = re.escape(w).replace(r"\ ", r"[\s_-]+").replace(r"\_", r"[\s_-]+")
        out.append(("private", re.compile(r"(?<![A-Za-z0-9])" + pat + r"(?![A-Za-z0-9])", re.I)))
    return out


def allowed(top, rel, line):
    allow = os.path.join(top, ALLOW_FILE)
    if not os.path.isfile(allow):
        return False
    import fnmatch
    for raw in open(allow, encoding="utf-8", errors="replace"):
        raw = raw.strip()
        if not raw or raw.startswith("#") or "|" not in raw:
            continue
        glob, rx = raw.split("|", 1)
        if fnmatch.fnmatch(rel, glob.strip()):
            try:
                if re.search(rx.strip(), line):
                    return True
            except re.error:
                pass
    return False


def check_file(top, path, rules):
    hits = []
    rel = os.path.relpath(path, top)
    if os.path.splitext(path)[1].lower() in SKIP_EXT:
        return hits
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for no, line in enumerate(fh, 1):
                if len(line) > 20000:
                    line = line[:20000]
                for kind, rx in rules:
                    for m in rx.finditer(line):
                        if allowed(top, rel, line):
                            continue
                        hits.append((rel, no, kind, m.group(0)))
    except (IsADirectoryError, PermissionError):
        pass
    return hits


def changed_files(top, staged_only=False, rng=None):
    if staged_only:
        names = git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines()
    elif rng:
        names = git("diff", "--name-only", "--diff-filter=ACMR", rng).splitlines()
    else:
        names = git("ls-files").splitlines()
    out = []
    for n in names:
        p = os.path.join(top, n)
        if os.path.isfile(p):
            parts = set(n.split(os.sep))
            if parts & SKIP_DIRS:
                continue
            out.append(p)
    return out


def main(argv):
    top = git("rev-parse", "--show-toplevel").strip()
    word_file, words = load_words(top)
    if argv[0:1] == ["--show-words"]:
        print("word file:", word_file or "(none)")
        for w in words:
            print(" ", w)
        return 0
    rules = GENERIC + HARDWARE + compile_words(words)

    staged = "--staged" in argv
    rng = None
    if "--range" in argv:
        rng = argv[argv.index("--range") + 1]
    paths = [a for a in argv if not a.startswith("--") and a != rng]
    if paths:
        files = [os.path.abspath(p) for p in paths]
    else:
        files = changed_files(top, staged, rng)
    if not words and not os.environ.get("LEAK_GUARD_NO_WARN"):
        sys.stderr.write("leak-check: no private word list found (see docstring); hardware and path patterns still checked\n")

    hits = []
    for f in files:
        hits.extend(check_file(top, f, rules))

    if not hits:
        print(f"leak-check: clean ({len(files)} files, {len(rules)} patterns)")
        return 0
    print(f"leak-check: {len(hits)} hit(s) in {len(set(h[0] for h in hits))} file(s)")
    for rel, no, kind, text in hits[:200]:
        print(f"  {rel}:{no}  [{kind}]  {text}")
    if len(hits) > 200:
        print(f"  ... and {len(hits) - 200} more")
    print("Fix every hit. If a match is genuinely public (a real public address, a model name), put an allow rule in .leak-allow as <glob>|<regex>.")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
