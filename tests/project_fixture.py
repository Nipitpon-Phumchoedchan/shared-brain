"""Load fictional projects without consulting the operator's local configuration."""
import json
from pathlib import Path
from unittest.mock import patch

import digest_guard as guard


class ExampleProjects:
    def setUp(self):
        super().setUp()
        path = Path(__file__).resolve().parents[1] / 'projects.example.json'
        settings = json.loads(path.read_text(encoding='utf-8'))
        settings_patch = patch.multiple(
            guard,
            PROJECT_MARKERS={'shared-brain': guard.PROJECT_MARKERS['shared-brain'], **settings['markers']},
            ALIASES=settings['guard_aliases'],
            EXTRA_MARKERS=settings['extra_markers'],
            ROUTING_PARENTS=settings['routing_parents'],
            CONTEXT_PARENTS=settings['context_parents'],
            PLATFORMS=settings['platforms'],
            SIMULATION_PROJECTS=frozenset(settings['simulation_projects']),
        )
        settings_patch.start()
        self.addCleanup(settings_patch.stop)
