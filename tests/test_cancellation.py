"""Cancellation must escape recovery handlers and reap the owned CLI."""
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from solidbody_pipeline.progress import PipelineCancellation, PipelineCancelled


class CancellationTests(unittest.TestCase):
    def test_cancel_survives_stage_error_handlers(self):
        token = PipelineCancellation()
        token.check()
        token.cancel()
        with self.assertRaises(PipelineCancelled):
            try:
                token.check()
            except Exception:
                self.fail("A stage handler swallowed cancellation")

    def test_close_during_inference_reaps_child_without_following_stage(self):
        from solidbody_pipeline import totalsegmentator as ts
        from solidbody_pipeline.ts_worker import InferenceWorker
        for persistent in (False, True):
            with self.subTest(persistent=persistent), tempfile.TemporaryDirectory() as directory:
                script = "import time; time.sleep(60)"
                worker = InferenceWorker(sys.executable, script, None) if persistent else None
                token = PipelineCancellation()
                def update(*args):
                    token.cancel()
                    token.check()
                launched = []
                popen = ts.subprocess.Popen
                def launch(*args, **kwargs):
                    process = popen(*args, **kwargs)
                    launched.append(process)
                    return process
                started = time.monotonic()
                with patch.object(ts.subprocess, "Popen", side_effect=launch), \
                        self.assertRaises(PipelineCancelled):
                    ts._execute_command(
                        SimpleNamespace(app=SimpleNamespace(processEvents=token.cancel)),
                        [sys.executable, "-c", script], str(Path(directory) / "inference.log"),
                        "test", update, worker)
                self.assertIsNotNone(launched[0].poll())
                if persistent:
                    self.assertIsNone(worker.process)
                self.assertLess(time.monotonic() - started, 15)
