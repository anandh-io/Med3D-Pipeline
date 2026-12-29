"""Worker lifecycle and request isolation, without GPU dependencies or patient data."""

from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace

from solidbody_pipeline import ts_worker
from solidbody_pipeline.ts_worker_main import _model_key


class WorkerTests(unittest.TestCase):
    def test_model_key_tracks_folds_weights_and_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("plans.json", "dataset.json", "fold_0/model", "fold_1/model"):
                (root / name).parent.mkdir(exist_ok=True)
                (root / name).write_text("a")
            key = _model_key(root, [0], "model")
            self.assertNotEqual(key, _model_key(root, [1], "model"))
            (root / "fold_0/model").write_text("changed")
            changed = _model_key(root, [0], "model")
            self.assertNotEqual(key, changed)
            (root / "plans.json").write_text("changed")
            self.assertNotEqual(changed, _model_key(root, [0], "model"))

    def test_serial_requests_failure_restart_and_end_of_input(self):
        try:
            from solidbody_pipeline.totalsegmentator import _execute_command
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            self.skipTest("Requires NumPy")
        # Substitute the CLI entry point only inside this disposable child.
        stub = """
import sys, types, importlib.metadata
def predict():
    from pathlib import Path
    if sys.argv[1] == "fail":
        raise RuntimeError("failed request")
    print("inference", sys.argv[1])
    Path(sys.argv[2]).write_text(sys.argv[1])
sys.modules["totalsegmentator.bin.TotalSegmentator"] = types.SimpleNamespace(main=predict)
importlib.metadata.version = lambda name: "test"
"""
        worker = ts_worker.InferenceWorker(sys.executable, stub + ts_worker._program(), None)
        sl = SimpleNamespace(app=SimpleNamespace(processEvents=lambda: None))
        with tempfile.TemporaryDirectory() as tmp:
            def request(index, value, expected=0):
                directory = Path(tmp) / str(index)
                directory.mkdir()
                log = directory / "task.log"
                output = directory / "prediction"
                deadline = time.monotonic() + 20
                def update(*args):
                    self.assertLess(time.monotonic(), deadline)
                code = _execute_command(sl, [sys.executable, "ts", value, str(output)],
                                        str(log), "total", update, worker)
                self.assertEqual(code, expected)
                if expected:
                    self.assertIn("failed request", log.read_text())
                    self.assertIsNone(worker.process)
                else:
                    self.assertEqual(value, output.read_text())
                    self.assertEqual(log.read_text().strip(), "inference " + value)
                return worker.process

            try:
                first = request(1, "A")
                self.assertIs(first, request(2, "B"))
                self.assertIs(first, request(3, "A"))
                request(4, "fail", 1)
                self.assertIsNotNone(first.poll())
                second = request(5, "C")
                self.assertIsNot(first, second)
            finally:
                worker.close()
            self.assertEqual(second.wait(timeout=10), 0)

    def test_bundle_includes_worker_program(self):
        from api.artifacts import module_sources, PIPELINE_MODULES
        sources = module_sources(PIPELINE_MODULES)
        self.assertLess(PIPELINE_MODULES.index("ts_worker"), PIPELINE_MODULES.index("totalsegmentator"))
        self.assertIn(repr(ts_worker._program()), sources["ts_worker"])
