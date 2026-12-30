"""Persistent inference processes and a run-local queue owned by the main thread."""
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from .parallel import CPU_BUDGET

from .progress import TaskLogProgress, stop_process_tree


_IDLE_MS = 5 * 60 * 1000


def _program():
    # Hosted bundles are isolated and unloaded after every pipeline run.
    if "_WORKER_SOURCE" in globals():
        return _WORKER_SOURCE
    return Path(__file__).with_name("ts_worker_main.py").read_text(encoding="utf-8")


class InferenceWorker:
    def __init__(self, python, program, identity):
        self.identity = identity
        self.process = None
        self.timer = None
        self.python = python
        self.program = program
        self.busy = False

    def start(self, command, log_path):
        if self.busy:
            raise RuntimeError("A TotalSegmentator task is already running.")
        if self.timer is not None:
            self.timer.stop()
        if self.process is None or self.process.poll() is not None:
            self.close()
            self.process = subprocess.Popen(
                [self.python, "-u", "-c", self.program],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                         OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                         ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(min(4, max(1, CPU_BUDGET // 2)))),
                start_new_session=os.name != "nt",
            )
        self.busy = True
        payload = json.dumps({"argv": command[1:], "log": log_path})
        self.process.stdin.write((payload + "\n").encode("utf-8"))
        self.process.stdin.flush()
        print("TotalSegmentator worker started task, pid=%d" % self.process.pid, flush=True)
        return self.process

    def finish(self, marker):
        status = json.loads(marker.read_text(encoding="utf-8"))
        code = int(status["code"])
        print("TotalSegmentator worker pid=%d: %.2fs, model pool=%s, loaded=%d, reused=%d."
              % (self.process.pid, status["elapsed"], status["pool"],
                 status["loaded"], status["reused"]), flush=True)
        if code == 0:
            self.busy = False
            if self.timer is not None:
                self.timer.start(_IDLE_MS)
        return code

    def close(self):
        if self.timer is not None:
            self.timer.stop()
        process, self.process = self.process, None
        was_busy, self.busy = self.busy, False
        if process is not None:
            try:
                if was_busy:
                    stop_process_tree(process)
            finally:
                # EOF also shuts down an idle worker when its parent exits.
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass


def get_worker(slicer, python, versions, slot=0):
    """Retain the owner across API script reloads, never across Slicer sessions."""
    if os.environ.get("MED3D_TS_WORKER", "1") == "0" or not hasattr(slicer, "app"):
        return None
    import qt
    program = _program()
    identity = (python, program, versions, os.environ.get("TOTALSEG_HOME_DIR"),
                os.environ.get("TOTALSEG_WEIGHTS_PATH"), os.environ.get("CUDA_VISIBLE_DEVICES"))
    key = "_med3d_ts_worker" if slot == 0 else "_med3d_ts_worker_2"
    owner = getattr(slicer, key, None)
    if owner is not None and owner.identity != identity:
        owner.close()
        slicer.app.disconnect("aboutToQuit()", owner.close)
        owner.timer.deleteLater()
        owner = None
    if owner is None:
        owner = InferenceWorker(python, program, identity)
        owner.timer = qt.QTimer()
        owner.timer.setSingleShot(True)
        owner.timer.connect("timeout()", owner.close)
        slicer.app.connect("aboutToQuit()", owner.close)
        setattr(slicer, key, owner)
    return owner


def cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except (ImportError, RuntimeError, OSError):
        return False


def parallel_capacity():
    """Conservative admission check. Missing memory telemetry means serial execution."""
    try:
        import psutil
        import torch
        if psutil.virtual_memory().available < 16 * 1024**3:
            return False
        free, total = torch.cuda.mem_get_info()
        return total >= 12 * 1024**3 and free >= 8 * 1024**3
    except (ImportError, AttributeError, OSError, RuntimeError, AssertionError):
        return False


@dataclass
class Job:
    name: str
    directory: str
    command: list
    started: float = 0
    ended: float = 0
    code: int = None
    offset: int = 0
    progress: TaskLogProgress = field(default_factory=TaskLogProgress)

    @property
    def log(self):
        return Path(self.directory) / "totalsegmentator.log"


class GPUQueue:
    """Dispatch up to two CLI jobs. Only the caller audits/imports their files."""

    def __init__(self, tasks, run_dir, enabled=True):
        self.pending = list(tasks)
        self.run_dir = run_dir
        self.enabled = (enabled and CPU_BUDGET >= 4 and bool(run_dir) and len(self.pending) > 1
                        and os.environ.get("MED3D_GPU_WORKERS", "2") == "2"
                        and os.environ.get("MED3D_TS_WORKER", "1") != "0"
                        and cuda_available() and parallel_capacity())
        self.crop = None
        self.workers = []
        self.running = {}
        self.done = {}
        self.stack = ExitStack()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        with self.stack:
            # Terminate children before deleting their output directories.
            with ExitStack() as cleanup:
                for worker in self.workers:
                    if worker.busy:
                        cleanup.callback(worker.close)

    def stop(self):
        # Drop unfinished attempts. Their partial files are never consumed.
        self.enabled = False
        for worker in self.workers:
            worker.close()
        self.running.clear()

    def _poll(self):
        for worker, job in list(self.running.items()):
            marker = job.log.with_suffix(".done")
            if not marker.exists():
                if worker.process is not None and worker.process.poll() is None:
                    continue
                if not marker.exists():
                    raise BrokenPipeError("GPU inference process exited unexpectedly")
            job.code = worker.finish(marker)
            # The caller may have spent time processing a different prediction.
            job.ended = max(job.started, marker.stat().st_mtime)
            del self.running[worker]
            if job.code:
                worker.close()
                with job.log.open("rb") as stream:
                    stream.seek(max(0, job.log.stat().st_size - 65536))
                    tail = stream.read().lower()
                if any(word in tail for word in (b"out of memory", b"outofmemoryerror",
                                                  b"cublas_status_alloc_failed", b"cuda_error_out_of_memory")):
                    print("GPU memory exhausted during %s. Retrying unfinished tasks serially." % job.name, flush=True)
                    # Let the other task finish rather than repeating a long
                    # prediction. Only failed or unstarted tasks run serially.
                    self.enabled = False
                    continue
                # Leave validation and error reporting to the normal audit path.
                self.pending.clear()
            self.done[job.name] = job

    def drain(self, slicer, update):
        """Free GPU slots before an exclusive model or full-grid retry."""
        while self.running:
            getattr(update, "check_cancelled", lambda: None)()
            try:
                self._poll()
            except (OSError, json.JSONDecodeError) as exc:
                print("GPU queue interrupted, using serial inference: %s" % exc, flush=True)
                self.stop()
            if self.running:
                slicer.app.processEvents()
                time.sleep(0.15)

    def take(self, slicer, python, versions, name, make_command, update, *, prefetch=False):
        """Consume in order. During Support inference only one TS slot is available."""
        if prefetch and (not self.enabled or self.workers or CPU_BUDGET < 16
                         or not parallel_capacity()):
            return None
        if name in self.done:
            return self.done.pop(name)
        if not self.enabled and not self.running:
            return None
        if self.enabled and name not in self.pending and not any(
                job.name == name for job in self.running.values()):
            return None
        last_update = 0
        while True:
            getattr(update, "check_cancelled", lambda: None)()
            try:
                if not self.workers:
                    if versions.get("TotalSegmentator") != "2.18.0":
                        print("Using serial inference for this TotalSegmentator version.", flush=True)
                        self.enabled = False
                        return None
                    for slot in range(2):
                        worker = get_worker(slicer, python, versions, slot)
                        if worker is None:
                            self.stop()
                            return None
                        self.workers.append(worker)
                    print("Med3D: two GPU inference workers, separate task outputs.", flush=True)
                self._poll()
                if not self.enabled and not self.running:
                    self.stop()
                # Refill before returning, so CPU audits and mask assembly
                # on the main thread can overlap the next prediction.
                if self.enabled:
                    for worker in self.workers[:1 if prefetch else 2]:
                        if worker in self.running or not self.pending:
                            continue
                        task = self.pending.pop(0)
                        directory = self.stack.enter_context(
                            tempfile.TemporaryDirectory(prefix="Med3D_GPU_", dir=self.run_dir))
                        job = Job(task, directory, make_command(task, directory), time.time())
                        job.log.touch()
                        print("Dispatching %s to GPU worker %d" % (task, self.workers.index(worker) + 1), flush=True)
                        worker.start(job.command, str(job.log))
                        self.running[worker] = job
                if prefetch:
                    return None
                if name in self.done:
                    return self.done.pop(name)
            except (OSError, json.JSONDecodeError) as exc:
                print("GPU queue unavailable (%s). Returning to serial inference." % exc, flush=True)
                self.stop()
                return self.done.pop(name, None)
            if not self.running:
                return None
            now = time.monotonic()
            if now - last_update >= 1:
                messages = []
                for job in self.running.values():
                    with job.log.open("rb") as stream:
                        stream.seek(job.offset)
                        job.progress.feed(stream.read(65536).decode("utf-8", errors="replace"))
                        job.offset = stream.tell()
                    messages.append("%s: %s" % (job.name, job.progress.phase))
                update(" | ".join(messages))
                last_update = now
            else:
                slicer.app.processEvents()
            getattr(update, "check_cancelled", lambda: None)()
            time.sleep(0.2)
