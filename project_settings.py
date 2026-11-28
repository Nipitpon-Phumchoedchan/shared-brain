"""Optional local project settings shared by the core, evidence guard, and UI."""
import json
import os
from pathlib import Path


def load_projects(path):
    try:
        with path.open(encoding="utf-8-sig") as handle:
            settings = json.load(handle)
    except FileNotFoundError:
        return {}
    if not isinstance(settings, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return settings


PROJECTS = load_projects(
    Path(os.environ.get("BRAIN_HOME", Path.home() / ".ai-brain")) / "projects.local.json"
)
