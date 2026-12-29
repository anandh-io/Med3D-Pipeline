"""One serial inference process per Slicer session, owned by the main thread."""
import json
import os
from pathlib import Path
import subprocess

from .progress import stop_process_tree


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
                env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"),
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
                process.stdin.close()


def get_worker(slicer, python, versions):
    """Retain the owner across API script reloads, never across Slicer sessions."""
    if os.environ.get("MED3D_TS_WORKER", "1") == "0" or not hasattr(slicer, "app"):
        return None
    import qt
    program = _program()
    identity = (python, program, versions, os.environ.get("TOTALSEG_HOME_DIR"),
                os.environ.get("TOTALSEG_WEIGHTS_PATH"), os.environ.get("CUDA_VISIBLE_DEVICES"))
    owner = getattr(slicer, "_med3d_ts_worker", None)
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
        slicer._med3d_ts_worker = owner
    return owner
