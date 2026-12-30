"""Memory-bounded TotalSegmentator CLI execution and task-output auditing."""

import gc
import codecs
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig
import tempfile
import time

import numpy as np

from .progress import TaskLogProgress, stop_process_tree
from .ts_worker import get_worker, cuda_available
from .hanseg import restore_crop
from .parallel import ordered_map, CPU_BUDGET
from .config import AI_TITLE, CONFIGURATION_IDENTITY, TOTAL_INDIVIDUAL_LABELS


_THREADS_RESAMPLE = min(8, max(1, CPU_BUDGET // 2)) if os.getenv("MED3D_TS_WORKER") != "0" else 1
_THREADS_SAVING = min(4, max(1, CPU_BUDGET // 2)) if os.getenv("MED3D_TS_WORKER") != "0" else 1
_OPTIONAL_MISSING_LABELS = {"craniofacial_structures": {"teeth_upper", "teeth_lower"}}


def _installed_version(package_name):
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _command_paths(slicer):
    slicer_bin = slicer.app.applicationDirPath()
    python_slicer = shutil.which("PythonSlicer")
    if not python_slicer:
        python_slicer = os.path.join(slicer_bin, "PythonSlicer.exe")
    executable_dir = sysconfig.get_path("scripts")
    total_segmentator = os.path.join(executable_dir, "TotalSegmentator.exe")
    missing = [
        path for path in (python_slicer, total_segmentator)
        if not path or not os.path.isfile(path)
    ]
    if missing:
        raise RuntimeError(
            "Could not locate TotalSegmentator CLI executables: %s"
            % ", ".join(missing)
        )
    return python_slicer, total_segmentator


def _class_map(task_name):
    try:
        from totalsegmentator.map_to_binary import class_map
    except Exception as exc:
        raise RuntimeError(
            "Could not read the installed TotalSegmentator class map: %s" % exc
        )
    if task_name not in class_map:
        raise RuntimeError(
            "Installed TotalSegmentator does not define a class map for task %r."
            % task_name
        )
    return class_map[task_name]


def _expected_labels(task_name):
    return [str(name) for name in _class_map(task_name).values()]


_MULTILABEL_TASKS = {
    "total", "craniofacial_structures", "headneck_bones_vessels",
    "head_glands_cavities", "brain_structures",
}
_MULTILABEL_FILE = "labels.nii.gz"


class _MultilabelPrediction:
    """Keep a single read-only KJI array alive until the task is consumed."""

    def __init__(self, data, codes):
        data.setflags(write=False)
        self.data = data
        self.codes = codes


def prediction_items(source):
    """Return machine IDs and names, including terminology names on legacy nodes."""
    if isinstance(source, _MultilabelPrediction):
        return tuple((name, name) for name in source.codes)
    segmentation = source.GetSegmentation()
    items = []
    for index in range(segmentation.GetNumberOfSegments()):
        label = segmentation.GetNthSegmentID(index)
        items.append((label, segmentation.GetSegment(label).GetName()))
    return tuple(items)


def prediction_mask(slicer, volume, source, label):
    """Return an independent boolean mask in Slicer array order."""
    if isinstance(source, _MultilabelPrediction):
        return source.data == source.codes[label]
    return slicer.util.arrayFromSegmentBinaryLabelmap(source, label, volume).astype(bool)


def prediction_masks(slicer, volume, source, ids):
    """Only read immutable NumPy label maps in parallel. MRML stays on the GUI thread."""
    if not isinstance(source, _MultilabelPrediction):
        for key in ids:
            yield key, prediction_mask(slicer, volume, source, key)
        return
    def extract(key):
        return key, source.data == source.codes[key]
    yield from ordered_map(extract, ids, scratch_bytes=source.data.size)


def release_prediction(slicer, source):
    if isinstance(source, _MultilabelPrediction):
        source.data = None
    else:
        slicer.mrmlScene.RemoveNode(source)


def _audit_multilabel(output_dir, task_name, expected_labels, dimensions, affine):
    """Read once, verify geometry and label identities, then count in bounded slabs."""
    import nibabel as nib
    import xml.etree.ElementTree as ET

    audit = {
        "output_format": "multilabel-v1", "expected": expected_labels,
        "generated": [], "missing": [], "zero_voxel": [], "invalid": [],
        "optional_missing": [], "complete": False,
    }
    try:
        image = nib.load(os.path.join(output_dir, _MULTILABEL_FILE))
        if image.shape != tuple(dimensions) or len(image.shape) != 3:
            raise ValueError("dimensions %s != %s" % (image.shape, dimensions))
        if not np.allclose(image.affine, affine, atol=1e-4, rtol=0):
            raise ValueError("NIfTI affine does not match the CT reference")
        if (image.get_data_dtype().kind not in "iu"
                or image.dataobj.slope != 1 or image.dataobj.inter != 0):
            raise ValueError("expected unscaled integer label IDs")

        # TotalSegmentator embeds its ID-to-name table in a Caret extension.
        # Never infer numeric IDs from dictionary or subset iteration order.
        mapping = _class_map(task_name)
        codes = {}
        for extension in image.header.extensions:
            if extension.get_code() != 0:
                continue
            xml = extension.get_content()
            if b"<CaretExtension" not in xml:
                continue
            for entry in ET.fromstring(xml).findall("./VolumeInformation/LabelTable/Label"):
                code = int(entry.attrib["Key"])
                name = entry.text
                if not name or code <= 0 or mapping.get(code) != name or name in codes:
                    raise ValueError("unexpected or duplicate label %s (%s)" % (name, code))
                codes[name] = code
        missing = [name for name in expected_labels if name not in codes]
        optional = _OPTIONAL_MISSING_LABELS.get(task_name, ())
        audit["missing"] = missing
        audit["optional_missing"] = sorted(set(missing) & set(optional))
        if not codes or set(missing) - set(optional):
            raise ValueError("missing or incomplete TotalSegmentator label table")

        # Both grids are IJK in RAS. Transpose only the array axes, never
        # resample or flip the anatomy according to patient orientation.
        data = np.asanyarray(image.dataobj).transpose(2, 1, 0)
        counts = np.zeros(max(codes.values()) + 1, dtype=np.int64)
        for start in range(0, len(data), 8):
            slab = data[start:start + 8]
            if slab.min() < 0 or slab.max() >= len(counts):
                raise ValueError("unknown voxel label ID")
            counts += np.bincount(slab.ravel().astype(np.intp, copy=False), minlength=len(counts))
        if set(np.flatnonzero(counts)) - set(codes.values()) - {0}:
            raise ValueError("voxel label ID missing from label table")
        audit["generated"] = [name for name in expected_labels if name in codes]
        audit["zero_voxel"] = [name for name in audit["generated"] if not counts[codes[name]]]
        audit["complete"] = True
        return audit, _MultilabelPrediction(data, codes)
    except Exception as exc:
        audit["invalid"].append("%s (%s)" % (_MULTILABEL_FILE, exc))
        return audit, None


def _audit_output_directory(
    output_dir, expected_labels, expected_dimensions, expected_affine, optional_missing_labels=()
):
    import nibabel as nib

    generated = []
    missing = []
    zero_voxel = []
    invalid = []
    for label_name in expected_labels:
        path = os.path.join(output_dir, label_name + ".nii.gz")
        if not os.path.isfile(path):
            missing.append(label_name)
            continue
        try:
            image = nib.load(path)
            if tuple(image.shape[:3]) != tuple(expected_dimensions):
                raise ValueError(
                    "dimensions %s != %s"
                    % (tuple(image.shape[:3]), tuple(expected_dimensions))
                )
            if len(image.shape) != 3:
                raise ValueError("expected a 3D label image")
            if image.get_data_dtype().kind not in "biu":
                raise ValueError(
                    "expected an integer label datatype, got %s"
                    % image.get_data_dtype()
                )
            if not np.allclose(image.affine, expected_affine, atol=1e-4):
                raise ValueError("NIfTI affine does not match the CT reference")
            voxel_count = 0
            for z_start in range(0, image.shape[2], 8):
                slab = np.asanyarray(
                    image.dataobj[:, :, z_start:z_start + 8]
                )
                if slab.dtype.kind not in "biu":
                    if not np.all(np.isfinite(slab)):
                        raise ValueError("label image contains non-finite values")
                voxel_count += int(np.count_nonzero(slab))
            if voxel_count == 0:
                zero_voxel.append(label_name)
            generated.append(label_name)
        except Exception as exc:
            invalid.append("%s (%s)" % (label_name, exc))
    return {
        "expected": expected_labels,
        "generated": generated,
        "missing": missing,
        "zero_voxel": zero_voxel,
        "invalid": invalid,
        "optional_missing": sorted(set(missing) & set(optional_missing_labels)),
        "complete": not (set(missing) - set(optional_missing_labels)) and not invalid,
    }


def _write_audit(path, audit):
    temporary_path = path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as audit_file:
        json.dump(audit, audit_file, indent=2, sort_keys=True)
    os.replace(temporary_path, path)


def _execute_command(slicer, command, log_path, task_name, update_progress, worker):
    """Poll the child without blocking the Slicer UI and reap it on cancellation."""
    process = None
    exit_code = None
    log_progress = TaskLogProgress()
    last_progress_refresh = 0.0
    child_environment = os.environ.copy()
    child_environment["PYTHONUNBUFFERED"] = "1"
    try:
        with open(log_path, "w", encoding="utf-8") as output_log:
            if worker is None:
                process = subprocess.Popen(
                    command, stdout=output_log, stderr=subprocess.STDOUT,
                    env=child_environment, start_new_session=os.name != "nt",
                )
            else:
                marker = Path(log_path).with_suffix(".done")
                process = worker.start(command, log_path)
            # Tail the existing log rather than using a pipe that could block
            # the GUI or fill up while a large model is running.
            with open(log_path, "rb") as progress_log:
                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                while True:
                    if worker is not None and marker.exists():
                        exit_code = worker.finish(marker)
                        break
                    if process.poll() is not None:
                        if worker is None:
                            exit_code = process.wait()
                            break
                        if marker.exists():
                            continue
                        raise RuntimeError("Inference worker stopped unexpectedly (exit %s)." % process.returncode)
                    chunk = progress_log.read(65536)
                    if chunk:
                        log_progress.feed(decoder.decode(chunk))
                    now = time.monotonic()
                    if now - last_progress_refresh >= 1.0:
                        update_progress("%s: %s" % (task_name, log_progress.phase))
                        last_progress_refresh = now
                    else:
                        slicer.app.processEvents()
                    check_cancelled = getattr(update_progress, "check_cancelled", lambda: None)
                    check_cancelled()
                    time.sleep(0.2)
        return exit_code
    finally:
        if worker is None:
            stop_process_tree(process)
        elif exit_code != 0:
            worker.close()


def _task_command(python_slicer, total_segmentator, input_path, task_output_dir,
                  task_name, quality, cpu, higher_order_resampling):
    command = [
        python_slicer,
        total_segmentator,
        "-i", input_path,
        "-o", task_output_dir,
        "--task", task_name,
        "--nr_thr_resamp", str(_THREADS_RESAMPLE),
        "--nr_thr_saving", str(_THREADS_SAVING),
        "--device", "cpu" if cpu else "gpu",
    ]
    if quality == "fast":
        command.append("--fast")
    elif quality == "faster":
        command.append("--fastest")
    elif quality != "normal":
        raise ValueError("Unsupported TotalSegmentator quality setting: %s" % quality)
    if higher_order_resampling:
        command.append("--higher_order_resampling")
    multilabel = task_name in _MULTILABEL_TASKS
    if multilabel:
        command[command.index("-o") + 1] = os.path.join(task_output_dir, _MULTILABEL_FILE)
        command.append("--ml")
    return command


def _versions():
    return {name: _installed_version(name) for name in ("TotalSegmentator", "nnunetv2", "nibabel")}


def _input_for(task, path, queue):
    if queue is not None and queue.crop and task in _MULTILABEL_TASKS:
        return str(queue.crop[0])
    return path


def prefetch_total(slicer, queue, quality, higher_order, update):
    """Support has verified the CT export. Start one independent prediction."""
    if not queue.enabled or queue.workers:
        return
    python, cli = _command_paths(slicer)
    path = os.path.join(queue.run_dir, "input_ct.nii.gz")
    def command(name, directory):
        return _task_command(python, cli, _input_for(name, path, queue), directory,
                             name, quality, False, higher_order)
    queue.take(slicer, python, _versions(), "total", command, update, prefetch=True)


class _CropRejected(ValueError):
    """A crop-specific validation failure allows one fresh full-volume attempt."""


def _run_cli_task(
    slicer, volume, task_name, quality, cpu, update_progress,
    task_output_dir, input_path, required_nonzero_labels=(),
    higher_order_resampling=False, queue=None,
):
    import vtk

    start_time = time.time()
    expected_labels = _expected_labels(task_name)
    requested_device = "cpu" if cpu else "gpu"
    if not cpu and hasattr(slicer, "app") and not cuda_available():
        print("CUDA unavailable. Using serial CPU inference.", flush=True)
        cpu = True
    effective_device = "cpu" if cpu else "gpu"
    versions = _versions()
    settings = {
        "quality": quality,
        "device": effective_device,
        "requested_device": requested_device,
        "nr_thr_resamp": _THREADS_RESAMPLE,
        "nr_thr_saving": _THREADS_SAVING,
        "higher_order_resampling": higher_order_resampling,
        "body_seg": False,
        "force_split": False,
        "remove_small_blobs": False,
        "required_nonzero_labels": sorted(required_nonzero_labels),
    }
    image_dimensions = tuple(volume.GetImageData().GetDimensions())
    if CONFIGURATION_IDENTITY is not None:
        settings["configuration_identity"] = CONFIGURATION_IDENTITY
    reference_matrix_vtk = vtk.vtkMatrix4x4()
    volume.GetIJKToRASMatrix(reference_matrix_vtk)
    reference_affine = np.asarray(
        [
            [
                reference_matrix_vtk.GetElement(row, column)
                for column in range(4)
            ]
            for row in range(4)
        ],
        dtype=np.float64,
    )

    python_slicer, total_segmentator = _command_paths(slicer)
    import nibabel as nib

    # Only the CT export is shared by tasks in a single pipeline invocation.
    # Each prediction always starts in an empty, independently owned directory.
    if not os.path.isfile(input_path):
        update_progress("Exporting the current CT for %s..." % task_name)
        if not slicer.util.exportNode(volume, input_path, {}):
            raise RuntimeError("Could not export the selected CT as temporary NIfTI.")
    input_image = nib.load(input_path)
    if (input_image.shape != image_dimensions
            or not np.allclose(input_image.affine, reference_affine, atol=1e-4)):
        raise RuntimeError("The exported NIfTI input does not match the selected CT geometry.")

    log_path = os.path.join(task_output_dir, "totalsegmentator.log")
    def make_command(name, directory):
        return _task_command(python_slicer, total_segmentator, _input_for(name, input_path, queue), directory,
                             name, quality if name == task_name else "normal", cpu,
                             higher_order_resampling)

    command = make_command(task_name, task_output_dir)
    multilabel = task_name in _MULTILABEL_TASKS
    job = None
    if queue is not None and cpu and queue.running:
        queue.stop()
    if queue is not None and not cpu:
        job = queue.take(slicer, python_slicer, versions, task_name, make_command, update_progress)
        if job is not None:
            task_output_dir = job.directory
            log_path = str(job.log)
            start_time = job.started
            if job.command != make_command(task_name, task_output_dir):
                raise RuntimeError("Queued inference request does not match the requested task.")
            command = job.command
    print(
        "TotalSegmentator %s %s %s; nr_thr_resamp=%d, nr_thr_saving=%d, "
        "quality=%s, requested_device=%s, effective_device=%s, "
        "higher_order_resampling=%s, body_seg=False, force_split=False, "
        "remove_small_blobs=False."
        % (
            _installed_version("TotalSegmentator"),
            _installed_version("nnunetv2"),
            _installed_version("nibabel"),
            _THREADS_RESAMPLE,
            _THREADS_SAVING,
            quality,
            requested_device,
            effective_device,
            higher_order_resampling,
        )
    )
    print(
        "TotalSegmentator task '%s'; input/reference=%s (%s); "
        "output=%s; expected labels=%d."
        % (
            task_name,
            volume.GetName(),
            volume.GetID(),
            command[command.index("-o") + 1],
            len(expected_labels),
        )
    )
    exit_code = None
    task_error = None
    if job is not None:
        exit_code = job.code
        end_time = job.ended
    else:
        update_progress("Running %s task %s..." % (AI_TITLE, task_name))
        try:
            worker = get_worker(slicer, python_slicer, versions)
            exit_code = _execute_command(slicer, command, log_path, task_name, update_progress, worker)
        except Exception as exc:
            task_error = exc
        end_time = time.time()

    if requested_device == "gpu":
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as log_file:
                if any("running on cpu" in line.lower() for line in log_file):
                    effective_device = "cpu"
        except OSError as log_error:
            print(
                "Could not inspect TotalSegmentator device fallback in %s: %s"
                % (log_path, log_error)
            )

    update_progress("Checking %s output files and reference geometry..." % task_name)
    prediction = None
    crop = queue.crop if multilabel and queue is not None else None
    if multilabel:
        dims, affine = crop[1:3] if crop else (image_dimensions, reference_affine)
        audit, prediction = _audit_multilabel(
            task_output_dir, task_name, expected_labels, dims, affine
        )
        if crop and exit_code == 0:
            audit["crop_xy"] = crop[3]
            try:
                if prediction is None or not prediction.data.any():
                    raise ValueError("invalid or empty cropped prediction")
                if set(required_nonzero_labels) & set(audit["zero_voxel"]):
                    raise ValueError("a required label is empty")
                data = restore_crop(prediction.data, image_dimensions, crop[3])
                prediction = _MultilabelPrediction(data, prediction.codes)
            except ValueError as exc:
                audit["invalid"].append(str(exc))
                audit["complete"] = False
    else:
        audit = _audit_output_directory(
            task_output_dir, expected_labels, image_dimensions, reference_affine,
            _OPTIONAL_MISSING_LABELS.get(task_name, ())
        )
    audit.update(
        {
            "task": task_name,
            "started_at": start_time,
            "ended_at": end_time,
            "elapsed_seconds": end_time - start_time,
            "exit_code": exit_code,
            "output_directory": task_output_dir,
            "quality": quality,
            "device": effective_device,
            "requested_device": requested_device,
            "nr_thr_resamp": _THREADS_RESAMPLE,
            "nr_thr_saving": _THREADS_SAVING,
            "higher_order_resampling": higher_order_resampling,
            "body_seg": False,
            "force_split": False,
            "remove_small_blobs": False,
            "required_nonzero_labels": sorted(required_nonzero_labels),
            "required_zero_voxel": sorted(
                set(required_nonzero_labels) & set(audit["zero_voxel"])
            ),
            "completed": (
                exit_code == 0
                and audit["complete"]
                and not (
                    set(required_nonzero_labels) & set(audit["zero_voxel"])
                )
            ),
            "versions": versions,
            "settings": settings,
            "command": command,
        }
    )
    _write_audit(os.path.join(task_output_dir, "task_audit.json"), audit)
    print(
        "TotalSegmentator task '%s' end; elapsed=%.1fs; exit_code=%s."
        % (task_name, audit["elapsed_seconds"], exit_code)
    )
    _print_task_audit(task_name, audit)
    if task_error is not None:
        raise RuntimeError(
            "Could not run TotalSegmentator task '%s': %s" % (task_name, task_error)
        ) from task_error
    if exit_code != 0:
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as log_file:
                log_tail = log_file.read()[-6000:]
        except OSError as cleanup_error:
            log_tail = "Could not read task log: %s" % cleanup_error
        raise RuntimeError(
            "TotalSegmentator task '%s' failed with exit code %s.\n%s"
            % (task_name, exit_code, log_tail)
        )
    if not audit["complete"] or audit["required_zero_voxel"]:
        if crop:
            raise _CropRejected("; ".join(audit["invalid"]))
        raise RuntimeError(
            "TotalSegmentator task '%s' returned incomplete output. "
            "Missing: %s. Invalid: %s. Required but empty: %s."
            % (task_name, audit["missing"], audit["invalid"], audit["required_zero_voxel"])
        )
    # Only pass the in-memory array to the consumer, never into the JSON manifest.
    if prediction is not None:
        audit["_prediction"] = prediction
    return task_output_dir, audit


def _print_task_audit(task_name, audit):
    status = (
        "INCOMPLETE"
        if not audit.get("complete") or not audit.get("completed", True)
        else "PASS_WITH_OPTIONAL_MISSING_LABELS"
        if audit.get("optional_missing")
        else "PASS_WITH_EMPTY_LABELS"
        if audit.get("zero_voxel")
        else "PASS"
    )
    print(
        "Task audit [%s]: expected labels=[%s]; generated/readable labels=[%s]; "
        "missing=%s; invalid=%s; zero-voxel=%s; status=%s; output=%s."
        % (
            task_name,
            ", ".join(audit.get("expected", [])),
            ", ".join(audit.get("generated", [])),
            audit.get("missing", []),
            audit.get("invalid", []),
            audit.get("zero_voxel", []),
            status,
            audit.get("output_directory", "<temporary output>"),
        )
    )


def run_total_task(
    slicer, volume, task_name, subset_labels, update_progress, quality, cpu,
    higher_order_resampling=False,
    required_nonzero_labels=None, run_dir=None, queue=None,
):
    """Run one synchronous task, audit its files, and import only complete output."""
    start_task = getattr(update_progress, "start_task", None)
    if start_task is not None:
        start_task(task_name)
    else:
        update_progress("Preparing %s task %s..." % (AI_TITLE, task_name))
    expected_labels = _expected_labels(task_name)
    labels_to_import = (
        expected_labels if subset_labels is None else list(subset_labels)
    )
    optional_teeth = _OPTIONAL_MISSING_LABELS.get(task_name, set())
    labels_to_import = [name for name in labels_to_import if name in expected_labels or name not in optional_teeth]
    unknown_labels = sorted(set(labels_to_import) - set(expected_labels))
    if unknown_labels:
        raise ValueError(
            "Task %s does not provide requested import labels: %s."
            % (task_name, ", ".join(unknown_labels))
        )
    required_labels = (
        labels_to_import if required_nonzero_labels is None and subset_labels is not None
        else list(required_nonzero_labels or ())
    )
    if set(required_labels) - set(labels_to_import):
        raise ValueError("Required nonempty labels must also be selected for import.")
    def attempt(active_queue):
        with tempfile.TemporaryDirectory(prefix="Med3D_TS_", dir=run_dir) as task_dir:
            input_path = os.path.join(run_dir or task_dir, "input_ct.nii.gz")
            task_output_dir, audit = _run_cli_task(
                slicer, volume, task_name, quality, cpu, update_progress,
                task_dir, input_path, required_nonzero_labels=required_labels, queue=active_queue,
                higher_order_resampling=higher_order_resampling,
            )
            return _import_prediction(
                slicer, volume, task_name, task_output_dir, audit, update_progress,
                labels_to_import, optional_teeth, subset_labels,
            )

    try:
        return attempt(queue)
    except _CropRejected as exc:
        print(f"{task_name} Body crop rejected: {exc}. Retrying on full CT.", flush=True)
        update_progress(f"Checking {task_name} on full CT...")
        queue.drain(slicer, update_progress)
    return attempt(None)


def _import_prediction(
    slicer, volume, task_name, task_output_dir, audit, update_progress,
    labels_to_import, optional_teeth, subset_labels,
):
    absent_optional = optional_teeth & set(audit.get("missing", ()))
    if absent_optional:
        print("TotalSegmentator %s: optional teeth outputs missing (%s); continuing Bone without them." % (
            task_name, ", ".join(sorted(absent_optional))), flush=True)
        labels_to_import = [name for name in labels_to_import if name not in absent_optional]
    prediction = audit.pop("_prediction", None)
    if prediction is not None:
        prediction.codes = {name: prediction.codes[name] for name in labels_to_import}
        update_progress("Validated %s multilabel prediction (%d labels)." % (
            task_name, len(prediction.codes)))
        return prediction

    # Tasks without --ml still use the Slicer importer.
    update_progress("Importing %s labels into Slicer..." % task_name)
    temp_name = slicer.mrmlScene.GenerateUniqueName(
        "_TS_Temporary_" + task_name
    )
    temp_segmentation = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLSegmentationNode", temp_name
    )
    temp_segmentation.CreateDefaultDisplayNodes()
    temp_segmentation.SetReferenceImageGeometryParameterFromVolumeNode(volume)
    temp_segmentation.SetAttribute("SolidBody.TemporaryOwner", "TotalSegmentator")
    temp_segmentation.SetAttribute("SolidBody.TotalSegmentatorTask", task_name)
    try:
        slicer.app.processEvents()
        widget = slicer.modules.totalsegmentator.widgetRepresentation().self()
        if widget.logic is None:
            raise RuntimeError("TotalSegmentator module did not initialize its logic.")
        widget.logic.useStandardSegmentNames = True
        if subset_labels is None and not absent_optional:
            widget.logic.readSegmentationFolder(
                temp_segmentation, task_output_dir, task_name
            )
        else:
            widget.logic.readSegmentationFolder(
                temp_segmentation,
                task_output_dir,
                None,
                subset=labels_to_import,
            )
        segmentation = temp_segmentation.GetSegmentation()
        # The extension creates segments with machine-label IDs, then may
        # rename their display names through Slicer terminology (for example
        # kidney_left -> "Kidney, left"). Validate identity, not presentation.
        actual_labels = {
            segmentation.GetNthSegmentID(index)
            for index in range(segmentation.GetNumberOfSegments())
        }
        missing_imports = sorted(set(labels_to_import) - actual_labels)
        if missing_imports:
            raise RuntimeError(
                "Task '%s' produced complete files but did not import these "
                "labels into Slicer: %s."
                % (task_name, ", ".join(missing_imports))
            )
        expected_shape = tuple(reversed(volume.GetImageData().GetDimensions()))
        for segment_index in range(segmentation.GetNumberOfSegments()):
            update_progress(
                "%s: validating imported label %d/%d..."
                % (task_name, segment_index + 1, segmentation.GetNumberOfSegments())
            )
            segment_id = segmentation.GetNthSegmentID(segment_index)
            label_array = slicer.util.arrayFromSegmentBinaryLabelmap(
                temp_segmentation, segment_id, volume
            )
            if tuple(label_array.shape) != expected_shape:
                raise RuntimeError(
                    "Imported TotalSegmentator label %s does not match the "
                    "reference volume dimensions."
                    % segmentation.GetSegment(segment_id).GetName()
                )
            del label_array
        print(
            "Imported TotalSegmentator task '%s': %d/%d labels; "
            "reference volume=%s (%s)."
            % (
                task_name,
                len(actual_labels),
                len(labels_to_import),
                volume.GetName(),
                volume.GetID(),
            )
        )
        return temp_segmentation
    except Exception:
        slicer.mrmlScene.RemoveNode(temp_segmentation)
        raise
    finally:
        gc.collect()


def normalize_label_name(name):
    """Normalize TS names so display names and machine labels map consistently."""
    return "".join(character.lower() for character in name if character.isalnum())


def group_total_label(segment_id):
    """Map a TotalSegmentator machine label to one final class."""
    name = normalize_label_name(segment_id)
    if name == "costalcartilages":
        return "costal_cartilages"
    if segment_id in TOTAL_INDIVIDUAL_LABELS:
        return segment_id
    if name in ("esophagus", "oesophagus"):
        return "Oesophagus"
    if name == "trachea":
        return "Trachea"
    if name == "spinalcord":
        return "SpinalCord"
    if name == "brain":
        return "Brain"
    if name.startswith("lung"):
        return "Lung"
    if name == "thyroidgland":
        return "Thyroid"
    if name.startswith("autochthon"):
        return "Discard"
    bone_exact = {"skull", "sacrum", "sternum", "costalcartilages"}
    bone_prefixes = (
        "vertebrae", "rib", "hip", "humerus", "scapula", "clavicula", "femur"
    )
    if name in bone_exact or name.startswith(bone_prefixes):
        return "Discard"
    # The final schema intentionally has no catch-all organ/tissue class.
    # Unsupported TotalSegmentator labels are omitted rather than merged.
    return "Discard"
