"""Core features added by Claude: Thai PDF repair, pause (game mode), project markers for the guard, API guard.
Run with the rest:  venv\\Scripts\\python -m unittest discover -s tests"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import brain
from brain_guard_runtime import install
install(brain)
import digest_guard as guard


class CoreExtras(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = brain._DB, brain.DB_PATH, brain._embed_one, dict(guard.PROJECT_MARKERS)
        brain._DB = None; brain.DB_PATH = Path(self.tmp.name) / "t.db"
        brain._embed_one = lambda *a, **k: np.array([1., 0., 0., 0.], dtype=np.float32)
        brain._PAUSE["until"] = None
        brain.db()

    def tearDown(self):
        brain._DB.close()
        brain._DB, brain.DB_PATH, brain._embed_one, markers = self.old
        guard.PROJECT_MARKERS.clear(); guard.PROJECT_MARKERS.update(markers)
        brain._PAUSE["until"] = None
        self.tmp.cleanup()

    def test_thai_pdf_damage_is_repaired(self):
        self.assertEqual(brain.fix_thai("ในคู่่�มืือสำำหรัับ"), "ในคู่มือสำหรับ")

    def test_pause_until_resumed_and_timer_expiry(self):
        brain._unload_models = lambda: None
        brain.pause_brain(0)
        self.assertTrue(brain.is_paused())
        brain.resume_brain()
        self.assertFalse(brain.is_paused())
        brain.pause_brain(0.0001)            # ~6 ms
        import time; time.sleep(0.05)
        self.assertFalse(brain.is_paused())   # resumes by itself

    def test_paused_agent_does_not_touch_the_model(self):
        brain._unload_models = lambda: None
        brain.pause_brain(0)
        out = []
        brain.agent_chat([{"role": "user", "content": "hi"}], out.append)
        self.assertIn("paused", out[-1]["text"])

    def test_new_project_is_routable_without_changing_existing_markers(self):
        brain.remember("Willow Demo42 uses an Example Relay 42 input", "decision", "willow-demo42-demo43", 3)
        before = dict(guard.PROJECT_MARKERS)
        self.assertGreaterEqual(brain.refresh_guard_projects(), 1)
        for k, v in before.items():
            self.assertEqual(guard.PROJECT_MARKERS[k], v)
        project, problem = guard.route("Demo42 safety relay is Example Relay 42", ["Demo42 safety relay is Example Relay 42"])
        self.assertEqual((project, problem), ("willow-demo42-demo43", None))


    def test_backup_is_verified_and_a_broken_file_is_detected(self):
        brain.remember("backup test fact about the shuttle system", "fact", None, 3)
        old_home, brain.HOME = brain.HOME, Path(self.tmp.name)
        try:
            path = brain.backup()
        finally:
            brain.HOME = old_home
        self.assertTrue(brain.check_backup(path)["ok"])
        Path(path).unlink()
        bad = Path(self.tmp.name) / "backups" / "brain-bad.db"
        bad.write_text("not a database")
        self.assertFalse(brain.check_backup(bad)["ok"])
        bad.unlink()


    def test_archive_moves_old_rejected_rows_and_unarchive_restores(self):
        old_home, brain.HOME = brain.HOME, Path(self.tmp.name)
        try:
            r = brain.remember("an outdated rejected guess about the shuttle report", "fact", None, 3)
            keep = brain.remember("an active fact that must stay put in memory", "fact", None, 3, deduplicate_similar=False)
            brain.db().execute("UPDATE memories SET status='rejected', updated_at=0 WHERE id=?", (r["id"],)); brain.db().commit()
            out = brain.archive_old(1)
            self.assertEqual(out["archived"], 1)
            self.assertIsNone(brain.db().execute("SELECT 1 FROM memories WHERE id=?", (r["id"],)).fetchone())
            self.assertIsNotNone(brain.db().execute("SELECT 1 FROM memories WHERE id=?", (keep["id"],)).fetchone())
            self.assertEqual(brain.unarchive([r["id"]]), 1)
            self.assertEqual(brain.db().execute("SELECT status FROM memories WHERE id=?", (r["id"],)).fetchone()[0], "rejected")
        finally:
            brain.HOME = old_home

    def test_done_message_suggests_closing_the_matching_task_only(self):
        t1 = brain.remember("Acme report API 401 logging patch is not deployed yet", "todo", "acme-shuttle", 4)
        t2 = brain.remember("Orchard test data on 10 Feb still needs cleanup", "todo", "orchard-reporting", 4, deduplicate_similar=False)
        brain.db().execute("UPDATE memories SET created_at=0 WHERE id IN (?,?)", (t1["id"], t2["id"])); brain.db().commit()
        brain.log_turn("deploy Acme 401 logging patch เสร็จแล้ว", "Deployed the Acme report API 401 patch.", "chat-1", agent="codex")
        brain.log_turn("what's the weather", "Sunny.", "chat-2", agent="codex")
        self.assertEqual(brain.scan_done_todos(), 1)
        sugg = brain.todo_suggestions()
        self.assertEqual([x["id"] for x in sugg], [t1["id"]])
        brain.answer_todo_suggestion(t1["id"], close=True)
        self.assertNotEqual(brain.db().execute("SELECT status FROM memories WHERE id=?", (t1["id"],)).fetchone()[0], "active")
        self.assertEqual(brain.db().execute("SELECT status FROM memories WHERE id=?", (t2["id"],)).fetchone()[0], "active")


if __name__ == "__main__":
    unittest.main(verbosity=2)
