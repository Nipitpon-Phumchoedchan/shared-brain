"""Create a clean Git repository from the reviewed source files in HEAD."""
from __future__ import annotations

import argparse
import io
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
INCLUDE = (
    ".gitignore",
    "README.md",
    "brain.py",
    "brain_guard_runtime.py",
    "brain_guard_service.py",
    "digest_guard.py",
    "experiments/synthetic_handoff.py",
    "guarded_workers.py",
    "knowledge_resolver.py",
    "project_settings.py",
    "projects.example.json",
    "publish-private.cmd",
    "publish_private.py",
    "tests/project_fixture.py",
    "tests/test_core_extras.py",
    "tests/test_digest_guard.py",
    "tests/test_knowledge_resolver.py",
)

SECRET_RULES = (
    r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----",
    r"\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b",
    r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b",
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\bAIza[A-Za-z0-9_-]{35}\b",
    r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
)


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args])


def blocklist(file):
    lines = file.read_text(encoding="utf-8-sig").splitlines()
    values = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    if not values:
        raise ValueError("The local blocklist is empty.")
    local_rules = (line[3:] if line.startswith("re:") else re.escape(line) for line in values)
    return [re.compile(rule, re.I) for rule in (*local_rules, *SECRET_RULES)]


def files_for_export(rules):
    archive = git(SOURCE, "archive", "--format=zip", "HEAD", "--", *INCLUDE)
    with zipfile.ZipFile(io.BytesIO(archive)) as snapshot:
        if {name for name in snapshot.namelist() if not name.endswith("/")} != set(INCLUDE):
            raise ValueError("HEAD does not contain the complete source allowlist.")
        files = {}
        blocked = []
        for name in INCLUDE:
            info = snapshot.getinfo(name)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Symlink in the source allowlist: {name}")
            data = snapshot.read(info)
            text = data.decode("utf-8-sig")
            if "\x00" in text:
                raise ValueError(f"Binary file in the source allowlist: {name}")
            if any(rule.search(name) or rule.search(text) for rule in rules):
                blocked.append(name)
            files[name] = data
    if blocked:
        raise ValueError("Blocked content in: " + ", ".join(blocked))
    return files


def prepare(destination, rules):
    if destination.exists():
        raise ValueError("Choose a new destination directory.")
    if not destination.parent.is_dir():
        raise ValueError("The destination's parent directory does not exist.")
    files = files_for_export(rules)
    with tempfile.TemporaryDirectory(prefix=".shared-brain-export-", dir=destination.parent) as temp:
        checkout = Path(temp) / "repository"
        checkout.mkdir()
        for name, data in files.items():
            target = checkout / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        git(checkout, "init", "-q", "-b", "main", "--template=")
        git(checkout, "config", "core.autocrlf", "false")
        git(checkout, "config", "core.hooksPath", ".git/hooks")
        git(checkout, "config", "user.name", "Shared Brain")
        git(checkout, "config", "user.email", "shared-brain@localhost")
        git(checkout, "add", "--", *INCLUDE)
        git(checkout, "-c", "commit.gpgsign=false", "commit", "-qm", "Initial Shared Brain source")
        for name, data in files.items():
            if git(checkout, "show", f"HEAD:{name}") != data:
                raise ValueError(f"Git changed the reviewed content of {name}.")
        checkout.rename(destination)
    return git(destination, "rev-parse", "HEAD").decode().strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Path for the new clean repository")
    parser.add_argument("--blocklist", type=Path, default=SOURCE / "publish-blocklist.txt")
    args = parser.parse_args()
    try:
        commit = prepare(args.destination.resolve(), blocklist(args.blocklist))
    except (OSError, ValueError, re.error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Export stopped: {error}\n")
    print(f"Prepared {len(INCLUDE)} files in a new Git history at {commit}.")


if __name__ == "__main__":
    main()
