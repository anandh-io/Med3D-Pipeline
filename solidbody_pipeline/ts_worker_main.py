"""Child process for serial TotalSegmentator requests. No Slicer imports here."""
import contextlib
import functools
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback


# Limit retained CPU tensors. CUDA is shared with Slicer and the MOOSE process.
_MAX_BYTES = 3 * 1024**3
_MIN_FREE = 4 * 1024**3


def _model_key(folder, folds, checkpoint):
    root = Path(folder).resolve()
    files = [root / "plans.json", root / "dataset.json"]
    files.extend(root / ("fold_" + str(fold)) / checkpoint for fold in folds)
    return tuple((str(path), st.st_size, st.st_mtime_ns)
                 for path in files for st in (path.stat(),))


def _install_model_pool(stats):
    """Only adapt the known API, and only in this isolated Python process."""
    if (importlib.metadata.version("TotalSegmentator") != "2.18.0"
            or importlib.metadata.version("nnunetv2") != "2.8.1"
            or os.environ.get("nnUNet_compile", "").lower() in ("true", "1", "t")):
        return
    try:
        import psutil
    except ImportError:
        return
    from totalsegmentator.config import setup_nnunet
    setup_nnunet()
    import totalsegmentator.nnunet as ts
    base = ts.nnUNetPredictor
    pool = {}

    class WarmPredictor(base):
        def initialize_from_trained_model_folder(self, model_training_output_dir,
                                                 use_folds, checkpoint_name="checkpoint_final.pth"):
            folder = model_training_output_dir
            if use_folds is None:
                use_folds = base.auto_detect_available_folds(folder, checkpoint_name)
            folds = [use_folds] if isinstance(use_folds, str) else list(use_folds)
            key = _model_key(folder, folds, checkpoint_name)
            while pool and psutil.virtual_memory().available < _MIN_FREE:
                pool.pop(next(iter(pool)))
            previous = pool.pop(key, None)
            if previous is not None:
                self.manual_initialization(*previous[1])
                stats["reused"] += 1
            else:
                super().initialize_from_trained_model_folder(folder, folds, checkpoint_name)
                stats["loaded"] += 1
            self._pool_key = key

        @functools.wraps(base.predict_from_files)
        def predict_from_files(self, *args, **kwargs):
            # Never retain a predictor, image, output, or patient-specific argument.
            result = super().predict_from_files(*args, **kwargs)
            if psutil.virtual_memory().available < _MIN_FREE:
                return result
            network = self.network.cpu()
            tensors = list(network.parameters()) + list(network.buffers())
            for fold in self.list_of_parameters:
                tensors.extend(fold.values())
            size = sum(t.numel() * t.element_size() for t in tensors)
            if size <= _MAX_BYTES:
                while pool and sum(item[0] for item in pool.values()) + size > _MAX_BYTES:
                    pool.pop(next(iter(pool)))
                pool[self._pool_key] = (size, (
                    network, self.plans_manager, self.configuration_manager, self.list_of_parameters,
                    self.dataset_json, self.trainer_name, self.allowed_mirroring_axes,
                ))
            return result

    ts.nnUNetPredictor = WarmPredictor
    stats["pool"] = True


def _protect_shared_files():
    # TotalSegmentator writes config.json with a read/modify/write, and two
    # different specialists can download the same localization model.
    from filelock import FileLock
    from totalsegmentator import config, libs, python_api
    home = config.get_totalseg_dir()
    home.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(home / "med3d-worker.lock"))

    def guarded(fn):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            with lock:
                return fn(*args, **kwargs)
        return call

    for module, names in ((config, ("setup_totalseg", "get_config_key", "set_config_key",
                                   "increase_prediction_counter", "get_config", "has_valid_license_offline")),
                          (libs, ("download_pretrained_weights",))):
        for name in names:
            original = getattr(module, name, None)
            if original is None:
                continue
            wrapped = guarded(original)
            setattr(module, name, wrapped)
            if getattr(python_api, name, None) is original:
                setattr(python_api, name, wrapped)


def _execute(request, stats):
    start = time.monotonic()
    stats.update(loaded=0, reused=0)
    original_argv = sys.argv
    try:
        # Use the installed CLI entry point so all flags and license checks match.
        sys.argv = request["argv"]
        from totalsegmentator.bin.TotalSegmentator import main
        if "pool" not in stats:
            stats["pool"] = False
            if importlib.metadata.version("TotalSegmentator") == "2.18.0":
                _protect_shared_files()
            _install_model_pool(stats)
        # Keep resampling arrays in process. Joblib's process backend can
        # duplicate CTs and uses extra temporary memmaps on Windows.
        if "--nr_thr_resamp" in sys.argv:
            from joblib import parallel_backend
            with parallel_backend("threading", n_jobs=int(sys.argv[sys.argv.index("--nr_thr_resamp") + 1])):
                main()
        else:
            main()
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code:
            traceback.print_exc()
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        sys.argv = original_argv
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    return dict(stats, code=code, elapsed=round(time.monotonic() - start, 2))


def serve():
    stats = {}
    for line in sys.stdin.buffer:
        request = json.loads(line)
        log = Path(request["log"])
        with log.open("a", encoding="utf-8", buffering=1) as output, \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            response = _execute(request, stats)
        # Publish only after closing the log. A different task never reads this folder.
        marker = log.with_suffix(".done")
        pending = marker.with_suffix(".tmp")
        pending.write_text(json.dumps(response), encoding="utf-8")
        os.replace(pending, marker)
        del request, line, log, marker, pending, output
        if response["code"]:
            return


if __name__ == "__main__":
    serve()
