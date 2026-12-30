"""CPU and GPU scheduling tests with no patient data or CUDA requirement."""
from pathlib import Path
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from solidbody_pipeline import parallel, ts_worker
from solidbody_pipeline.progress import PipelineCancelled


class FakeWorker:
    def __init__(self):
        self.busy = False
        self.process = SimpleNamespace(poll=lambda: None)
        self.tasks = []

    def start(self, command, log_path):
        assert not self.busy
        self.busy = True
        self.tasks.append(command[0])
        self.log = Path(log_path)

    def complete(self, error=""):
        self.log.write_text(error)
        self.log.with_suffix(".done").write_text("1" if error else "0")

    def finish(self, marker):
        self.busy = False
        return int(marker.read_text())

    def close(self):
        self.busy = False


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.run = self.enterContext(tempfile.TemporaryDirectory())
        self.workers = [FakeWorker(), FakeWorker()]
        self.enterContext(patch.dict(os.environ, MED3D_GPU_WORKERS="2", MED3D_TS_WORKER="1"))
        self.enterContext(patch.object(ts_worker, "CPU_BUDGET", 20))
        self.capacity = self.enterContext(patch.object(ts_worker, "parallel_capacity", return_value=True))
        self.cuda = self.enterContext(patch.object(ts_worker, "cuda_available", return_value=True))
        self.get = self.enterContext(patch.object(ts_worker, "get_worker",
            side_effect=lambda *args: self.workers[args[-1]]))
        self.enterContext(patch.object(ts_worker.time, "sleep"))
        self.tasks = ("total", "skull", "vessels", "eyes")
        self.sl = SimpleNamespace(app=SimpleNamespace(processEvents=lambda: None))

    def take(self, queue, name, update=lambda msg: None):
        return queue.take(self.sl, "python", {"TotalSegmentator": "2.18.0"}, name,
                          lambda task, path: [task, path], update)

    def test_low_memory_forces_serial_and_one_worker_setting_is_respected(self):
        for memory, slots in ((False, "2"), (True, "1")):
            self.capacity.return_value = memory
            with patch.dict(os.environ, MED3D_GPU_WORKERS=slots), ts_worker.GPUQueue(self.tasks, self.run) as queue:
                self.assertFalse(queue.enabled)
                self.assertIsNone(self.take(queue, "total"))
        self.get.assert_not_called()

    def test_prefetch_only_one_during_support_and_refill_before_cpu_processing(self):
        a, b = self.workers
        with ts_worker.GPUQueue(self.tasks, self.run) as queue:
            def prefetch():
                queue.take(self.sl, "python", {"TotalSegmentator": "2.18.0"}, "total",
                           lambda task, path: [task, path], lambda msg: None, prefetch=True)
            self.capacity.return_value = False
            prefetch()
            self.get.assert_not_called()
            self.capacity.return_value = True
            prefetch()
            prefetch()
            self.assertEqual(a.tasks, ["total"])
            self.assertFalse(b.busy)
            a.complete()
            self.assertEqual(self.take(queue, "total").name, "total")
            self.assertEqual(a.tasks, ["total", "skull"])
            self.assertEqual(b.tasks, ["vessels"])
            a.complete()
            b.complete()
            queue.drain(self.sl, lambda msg: None)
            self.assertFalse(queue.running)
            self.assertEqual(self.take(queue, "skull").code, 0)
            self.assertEqual(self.take(queue, "vessels").code, 0)

    def test_two_slots_and_ordered_consumption(self):
        a, b = self.workers
        def tick(*args):
            self.assertTrue(a.busy)
            self.assertTrue(b.busy)
            if len(b.tasks) < 3:
                b.complete()
            else:
                a.complete()
                b.complete()
        self.sl.app.processEvents = tick
        with ts_worker.GPUQueue(self.tasks, self.run) as queue:
            results = [self.take(queue, task, tick) for task in self.tasks]
            self.assertEqual([job.name for job in results], list(self.tasks))
            self.assertEqual(a.tasks, ["total"])
            self.assertEqual(b.tasks, ["skull", "vessels", "eyes"])
            self.assertEqual(len({job.directory for job in results}), 4)
        self.assertFalse(list(Path(self.run).iterdir()))

    def test_no_cuda_and_manual_cpu_never_start_gpu_workers(self):
        for available, enabled in ((False, True), (True, False)):
            self.cuda.return_value = available
            with ts_worker.GPUQueue(self.tasks, self.run, enabled) as queue:
                self.assertIsNone(self.take(queue, "total"))
        self.get.assert_not_called()

    def test_oom_reuses_successful_job_and_falls_back_for_rest(self):
        a, b = self.workers
        def tick(msg):
            a.complete("CUDA out of memory")
            b.complete()
        with ts_worker.GPUQueue(self.tasks, self.run) as queue:
            self.assertIsNone(self.take(queue, "total", tick))
            self.assertFalse(queue.enabled)
            self.assertEqual(self.take(queue, "skull").code, 0)
            self.assertIsNone(self.take(queue, "vessels"))
        self.assertFalse(a.busy or b.busy)

    def test_model_error_is_not_silently_retried(self):
        a, b = self.workers
        def tick(msg):
            a.complete("model error")
        with ts_worker.GPUQueue(self.tasks, self.run) as queue:
            self.assertEqual(self.take(queue, "total", tick).code, 1)
        self.assertFalse(a.busy or b.busy)

    def test_cancellation_closes_both_before_directory_cleanup(self):
        def cancel(msg):
            raise PipelineCancelled()
        with self.assertRaises(PipelineCancelled), ts_worker.GPUQueue(self.tasks, self.run) as queue:
            self.take(queue, "total", cancel)
        self.assertTrue(all(w.tasks and not w.busy for w in self.workers))
        self.assertFalse(list(Path(self.run).iterdir()))


class ParallelTests(unittest.TestCase):
    def test_nonempty_masks_match_serial_with_thread_limits(self):
        try:
            import numpy as np
            from solidbody_pipeline import air_fat, body, totalsegmentator as ts
        except ImportError as exc:
            self.skipTest(str(exc))
        data = np.random.default_rng(123).integers(0, 10, (32, 48, 42), dtype=np.uint8)
        labels = {str(n): n for n in range(1, 10)}
        pred = ts._MultilabelPrediction(data, labels)
        for key, mask in ts.prediction_masks(None, None, pred, list(labels)):
            np.testing.assert_array_equal(mask, data == labels[key])
        def compute():
            mask = data == 1
            return (body.build_external_body_envelope(mask, (0.5, 0.5, 3), 1.5),
                    body.fill_axial_holes(mask),
                    air_fat._fill_holes_per_slice(mask),
                    air_fat.remove_small_components(mask, 3)[0])
        with patch.object(parallel, "CPU_BUDGET", 1):
            serial = compute()
        with patch.object(parallel, "CPU_BUDGET", 20):
            threaded = compute()
        for first, second in zip(serial, threaded):
            np.testing.assert_array_equal(first, second)
