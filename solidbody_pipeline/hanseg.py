"""Optional, local-only Support model inference and conservative label integration."""
import os
import re
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from .parallel import CPU_BUDGET
from .progress import stop_process_tree

# Dataset702, default 3d_fullres, fold_all. The worker pins and hashes dataset.json.
CODES = {"A_Carotid_L": 1, "A_Carotid_R": 2, "BuccalMucosa": 6, "Cavity_Oral": 7,
         "Cochlea_L": 8, "Cochlea_R": 9, "Glottis": 21, "Larynx_SG": 22,
         "Lips": 23, "OpticChiasm": 24, "Parotid_L": 27, "Parotid_R": 28, "Pituitary": 29}
# Lips stays in the raw ID table only. The contour is never a tissue output.
NEW = ("Glottis", "Larynx_SG", "Pituitary", "BuccalMucosa", "Cavity_Oral")
MANUAL = ("Cochlea_L", "Cochlea_R", "OpticChiasm")


def interpreter():
    root = Path.home() / ".med3d" / "hanseg-2.9.2"
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file() or not (root / "pyvenv.cfg").is_file():
        raise RuntimeError("Support model is not installed. Use Check deps to install it before running Tissues.")
    return python


def read_prediction(path, dimensions, affine):
    import nibabel as nib

    img = nib.load(str(path))
    if (img.shape != tuple(dimensions) or len(img.shape) != 3 or
            not np.allclose(img.affine, affine, rtol=0, atol=1e-4)):
        raise ValueError("Support model prediction does not match the selected CT geometry.")
    data = np.asanyarray(img.dataobj)
    if data.dtype.kind not in "iu" or data.min() < 0 or data.max() > 30:
        raise ValueError("Unexpected Support model label values.")
    # Accumulate RAS centroids in slabs. Avoid allocating float64 volumes per side.
    counts = np.zeros(31, dtype=np.int64)
    sums = np.zeros((31, 3))
    for start in range(0, data.shape[2], 8):
        slab = data[:, :, start:start + 8]
        coords = np.nonzero(slab)
        ids = slab[coords].astype(np.intp)
        counts += np.bincount(ids, minlength=31)
        for axis, coord in enumerate(coords):
            sums[:, axis] += np.bincount(ids, weights=coord + (start if axis == 2 else 0), minlength=31)
    present = set(np.flatnonzero(counts))
    if not present.intersection(CODES.values()):
        raise ValueError("No selected structures were detected by the Support model.")
    warnings = []
    for pair in ("A_Carotid", "Parotid", "Cochlea"):
        left, right = (CODES[pair + side] for side in ("_L", "_R"))
        if not {left, right} <= present:
            warnings.append(pair + " incomplete pair")
            continue
        # Check patient RAS X, independent of image storage order.
        x = [nib.affines.apply_affine(affine, sums[i] / counts[i])[0] for i in (left, right)]
        if x[0] >= x[1]:
            raise ValueError("Support model left/right mismatch for " + pair + ". Check CT orientation.")
    return data.transpose(2, 1, 0), warnings


# Shared, run-local crop. Never resample the original source.
# Slicer arrays are KJI. NIfTI dimensions and offsets are IJK.
MARGIN_MM = 30.0
MIN_AREA_SAVING = 0.10


def body_bounds(skin, interior, ct, support, spacing):
    """Return half-open x/y bounds, or a reason to keep the full volume."""
    if (ct is None or ct.ndim != 3 or any(m is None or m.shape != ct.shape
                                          for m in (skin, interior, support))):
        return None, "missing or mismatched Body reference"
    if not skin.any() or not interior.any():
        return None, "empty Body reference"
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        return None, "invalid spacing"

    # Check shell coverage of the saved interior
    # on each slice so an incomplete shell cannot silently truncate a body.
    bounds = []
    for axis, step in ((1, spacing[0]), (2, spacing[1])):
        shell = skin.any(axis=axis)
        inside = interior.any(axis=axis)
        left = shell.argmax(axis=1)
        right = shell[:, ::-1].argmax(axis=1)
        incomplete = (~shell.any(axis=1) | (inside.argmax(axis=1) < left)
                      | (inside[:, ::-1].argmax(axis=1) < right))
        if np.any(inside.any(axis=1) & incomplete):
            return None, "Body shell does not cover the interior"
        padding = int(np.ceil(MARGIN_MM / step))
        first, last = np.flatnonzero(shell.any(axis=0))[[0, -1]]
        bounds.extend([max(0, int(first) - padding), min(shell.shape[1], int(last) + 1 + padding)])

    # Expand for *all* unexpected dense samples, including isolated ones.
    # The only exemption is the explicitly removed bed. Bound temporary RAM.
    _, height, width = ct.shape
    columns = np.zeros(width, dtype=bool)
    rows = np.zeros(height, dtype=bool)
    for k in range(0, len(ct), 8):
        slab = ct[k:k+8]
        if not np.isfinite(slab).all():
            return None, "non-finite CT data"
        dense = (slab >= -500) & ~support[k:k+8].astype(bool, copy=False)
        columns |= dense.any(axis=(0, 1))
        rows |= dense.any(axis=(0, 2))
    for offset, mask, step in ((0, columns, spacing[0]), (2, rows, spacing[1])):
        if mask.any():
            first, last = np.flatnonzero(mask)[[0, -1]]
            pad = int(np.ceil(MARGIN_MM / step))
            bounds[offset] = min(bounds[offset], max(0, int(first) - pad))
            bounds[offset+1] = max(bounds[offset+1], min(len(mask), int(last) + 1 + pad))
    x0, x1, y0, y1 = bounds
    if (x1 - x0) * (y1 - y0) > (1 - MIN_AREA_SAVING) * height * width:
        return None, "less than 10% area reduction"
    return bounds, None


def save_crop(path, ct, affine, bounds):
    """Copy original HU samples without interpolation. Preserve oblique axes."""
    import nibabel as nib

    x0, x1, y0, y1 = bounds
    shifted = affine.copy()
    shifted[:3, 3] = nib.affines.apply_affine(affine, (x0, y0, 0))
    voxels = ct[:, y0:y1, x0:x1].transpose(2, 1, 0)
    nib.save(nib.Nifti1Image(voxels, shifted), str(path))
    saved = nib.load(str(path))
    if saved.shape != voxels.shape or not np.allclose(saved.affine, shifted, rtol=0, atol=1e-4):
        raise ValueError("cropped CT geometry mismatch")
    return voxels.shape, shifted


def prepare_crop(run_dir, volume, ct, skin, interior, support):
    """Create a single verified crop shared only within this invocation."""
    import vtk
    import nibabel as nib

    dims = tuple(volume.GetImageData().GetDimensions())
    if ct is None or ct.shape != dims[::-1]:
        return None, "CT dimensions do not match Body reference"
    bounds, reason = body_bounds(skin, interior, ct, support, volume.GetSpacing())
    if not bounds:
        return None, reason
    matrix = vtk.vtkMatrix4x4()
    volume.GetIJKToRASMatrix(matrix)
    affine = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)], dtype=float)
    path = Path(run_dir) / "crop.nii.gz"
    try:
        shape, shifted = save_crop(path, ct, affine, bounds)
    except (ValueError, OSError, nib.filebasedimages.ImageFileError) as exc:
        return None, str(exc)
    print(f"Adaptive Body crop: {dims} to {shape}, XY bounds {bounds}", flush=True)
    return (path, shape, shifted, bounds), None


def restore_crop(data, dims, bounds):
    """Reject labels at a new cut face, then paste into the reference KJI grid."""
    x0, x1, y0, y1 = bounds
    if data.shape != (dims[2], y1 - y0, x1 - x0):
        raise ValueError("cropped prediction dimensions changed")
    for cut, face in ((x0 > 0, data[:, :, 0]), (x1 < dims[0], data[:, :, -1]),
                      (y0 > 0, data[:, 0, :]), (y1 < dims[1], data[:, -1, :])):
        if cut and face.any():
            raise ValueError("prediction touches a cropped edge")
    restored = np.zeros(dims[::-1], dtype=data.dtype)
    restored[:, y0:y1, x0:x1] = data
    return restored


class SupportProgress:
    """Read nnU-Net's completed sliding windows, including CR-delimited ticks."""
    _tick = re.compile(r"\d+%\|[^|\r\n]*\|\s*(\d+)/(\d+)\s*\[[^<\r\n]*<([\d:?]+)")

    def __init__(self):
        self.device = ""
        self.pending = ""
        self.ready = False
        self.detail = "Starting worker"

    def feed(self, chunk):
        text = self.pending + chunk
        lines = re.split(r"[\r\n]", text)
        for line in lines:
            if line.startswith("Support model inference on "):
                self.device = "GPU" if line.endswith("cuda") else "CPU"
                self.ready = False
                self.detail = "Preparing CT"
            elif line.startswith("GPU memory exhausted"):
                self.ready = False
                self.detail = "Retrying on CPU"
            else:
                tick = self._tick.search(line)
                if not tick:
                    continue
                done, total = map(int, tick.group(1, 2))
                if not 0 <= done <= total or not total:
                    continue
                self.detail = f"{done}/{total} patches ({100 * done // total}%)"
                # Wait until the predictor has allocated its working buffers.
                self.ready = done > 0
                if done == total:
                    self.detail += " · restoring labels"
                elif done and "?" not in tick[3]:
                    self.detail += " · estimated patch time left " + tick[3]
        self.pending = lines[-1][-512:]
        return ("Support model " + self.device).rstrip() + " · " + self.detail


def run_worker(python, script, src, dest, cpu, env, update, start, on_gpu=None):
    progress = SupportProgress()
    log_path = dest / "worker.log"
    # An independent read handle prevents progress polling from moving the
    # child's write offset. Close both handles before deleting the work folder.
    with log_path.open("wb") as writer, log_path.open("rb") as reader:
        process = subprocess.Popen(
            [str(python), "-I", "-u", str(script), str(src), str(dest), "cpu" if cpu else "auto"],
            cwd=dest, env=env, stdin=subprocess.DEVNULL, stdout=writer, stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while process.poll() is None:
                update(progress.feed(reader.read(65536).decode("utf-8", "replace")))
                if on_gpu and progress.device == "GPU" and progress.ready:
                    on_gpu()
                    on_gpu = None
                if time.monotonic() - start > 3600:
                    raise TimeoutError("Support model exceeded one hour. Check device memory or use a smaller CT.")
                time.sleep(0.15)
        finally:
            stop_process_tree(process)
        if process.returncode:
            reader.seek(max(0, log_path.stat().st_size - 1200))
            detail = reader.read().decode("utf-8", "replace").strip()
            raise RuntimeError("Support model failed. " + (detail[-600:] or str(process.returncode)))
        update(progress.feed(reader.read().decode("utf-8", "replace")))
        print("Support model inference finished on " + progress.device, flush=True)


def run(slicer, volume, run_dir, update, cpu, *, crop=False, skin=None, interior=None,
        ct=None, support=None, prepared_crop=None, on_gpu=None):
    import vtk
    import nibabel as nib
    start = time.monotonic()
    python = interpreter()
    src = Path(run_dir) / "input_ct.nii.gz"
    update("Preparing Support model...")
    if not src.exists() and not slicer.util.exportNode(volume, str(src), {}):
        raise RuntimeError("CT export for the Support model failed.")
    matrix = vtk.vtkMatrix4x4()
    volume.GetIJKToRASMatrix(matrix)
    affine = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
    dims = tuple(volume.GetImageData().GetDimensions())
    img = nib.load(str(src))
    if img.shape != dims or not np.allclose(img.affine, affine, rtol=0, atol=1e-4):
        raise ValueError("Support model input geometry mismatch.")
    source = globals().get("_WORKER_SOURCE") or Path(__file__).with_name("hanseg_worker.py").read_text(encoding="utf-8")
    # Slicer sets Python paths and DLL search paths for its own runtime.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "NNUNET", "SLICER"))}
    if os.name == "nt":
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if "slicer" not in p.lower())
    env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", nnUNet_compile="false",
               OMP_NUM_THREADS=str(min(8, CPU_BUDGET)), MKL_NUM_THREADS=str(min(8, CPU_BUDGET)),
               OPENBLAS_NUM_THREADS="1", ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(min(4, CPU_BUDGET)))
    with tempfile.TemporaryDirectory(prefix="hanseg_", dir=run_dir) as temp:
        dest = Path(temp)
        script = dest / "worker.py"
        script.write_text(source, encoding="utf-8")
        bounds = reason = None
        worker_options = {"on_gpu": on_gpu} if on_gpu else {}
        if crop:
            if prepared_crop is None:
                update("Checking Body coverage and the 30 mm margin...")
                prepared_crop = prepare_crop(run_dir, volume, ct, skin, interior, support)
            box, reason = prepared_crop
            if box is not None:
                cropped, shape, shifted, bounds = box
        if bounds:
            run_worker(python, script, cropped, dest, cpu, env, update, start, **worker_options)
            update("Verifying cropped labels and restoring the CT grid...")
            try:
                data, warnings = read_prediction(dest / "labels.nii.gz", shape, shifted)
                data = restore_crop(data, dims, bounds)
            except (ValueError, FileNotFoundError, nib.filebasedimages.ImageFileError) as exc:
                reason = "missing cropped prediction" if isinstance(exc, FileNotFoundError) else str(exc)
                bounds = None
        if not bounds:
            if reason:
                print(f"Support model using full CT: {reason}", flush=True)
                update("Using full CT · " + reason)
            # Never reuse a previous, rejected prediction on the full-volume pass.
            full = dest / "full"
            full.mkdir()
            run_worker(python, script, src, full, cpu, env, update, start, **worker_options)
            update("Checking Support model geometry and left/right orientation...")
            data, warnings = read_prediction(full / "labels.nii.gz", dims, affine)
            dest = full
        revision = (dest / "revision.txt").read_text(encoding="ascii").strip()
    print("Med3D Pipeline timing: Support model took %.2f s" % (time.monotonic() - start), flush=True)
    return data, {"revision": revision, "warnings": warnings, "actions": {},
                  "crop": {"requested": crop, "xyBounds": bounds, "fallback": reason}}


def carotid_metrics(mask, spacing):
    """Check final geometry without filling gaps or altering the vessel."""
    from scipy import ndimage
    z, y, x = np.nonzero(mask)
    if not z.size:
        return {"volumeMl": 0.0, "components": 0, "gapSlices": 0, "axialEquivalentDiameterMm": None}
    # Restrict connected-component analysis to the vessel's bounding box.
    region = tuple(slice(a.min(), a.max() + 1) for a in (z, y, x))
    components = ndimage.label(mask[region], structure=np.ones((3, 3, 3), dtype=bool))[1]
    slices, counts = np.unique(z, return_counts=True)
    sx, sy, sz = map(float, spacing)
    # Circular equivalent of total axial area, not a centerline diameter.
    diameters = 2 * np.sqrt(counts * sx * sy / np.pi)
    return {"volumeMl": round(z.size * sx * sy * sz / 1000, 4),
            "components": int(components), "gapSlices": int(slices[-1] - slices[0] + 1 - len(slices)),
            "axialEquivalentDiameterMm": [round(float(v), 2) for v in (diameters.min(), diameters.max())]}


def record_carotid_output(audit, candidates, read, spacing):
    """Count each source separately in the final exclusive Slicer labelmaps."""
    for name, (original, additions, original_planes) in candidates.items():
        final = read(name)
        planes = final.any(axis=(1, 2))
        info = audit["carotids"][name]
        info.update(finalSlices=int(planes.sum()), newSlices=int((planes & ~original_planes).sum()),
                    retainedOriginalVoxels=int(np.count_nonzero(final.flat[original])),
                    retainedVoxels=int(np.count_nonzero(final.flat[additions])))
        info.update(carotid_metrics(final, spacing))
        if info["components"] != 1 or info["gapSlices"]:
            audit["warnings"].append(f"{name} has {info['components']} connected regions and "
                                     f"{info['gapSlices']} missing slices. Review the CT.")
        print(f"{name} union: original {info['originalSlices']} slices, support {info['supportSlices']}, "
              f"final {info['finalSlices']}, new {info['newSlices']}; retained "
              f"{info['retainedOriginalVoxels']}/{original.size} original and "
              f"{info['retainedVoxels']}/{additions.size} additional voxels. "
              f"Volume {info['volumeMl']} mL, components {info['components']}, "
              f"missing slices {info['gapSlices']}, axial equivalent diameter range "
              f"{info['axialEquivalentDiameterMm']} mm.", flush=True)


def integrate(data, audit, read, write, existing, protected, interior, air, update):
    """One mask at a time, before the regular exclusive-ownership pass."""
    blocked = ~interior.astype(bool, copy=False) | air
    for name in (set(protected) | {"GTV", "Air", "Trachea", "InternalCarotid_L",
                                    "InternalCarotid_R", "InternalJugular_L", "InternalJugular_R"}) & existing:
        if name not in ("Body", "BodyShell", "Support"):
            blocked |= read(name)
    actions = audit["actions"]
    # Both same-side common + internal unions take precedence over support additions.
    # Exclude shared voxels from the additions so they are counted only once.
    for side in ("_L", "_R"):
        name = "CarotidArtery" + side
        if name in existing and name not in protected:
            blocked |= read(name)
    candidates = {}
    for side in ("_L", "_R"):
        name = "CarotidArtery" + side
        update("Combining TotalSegmentator and Support model for " + name)
        if name not in existing or name in protected:
            actions[name] = "skipped (no editable reference)"
            audit["warnings"].append(name + " missing or protected")
            continue

        # Union on the CT grid. No overlap, continuity or slice-range gate.
        # Keep only sparse coordinates for the post-ownership readback.
        merged = read(name).copy()
        original = np.flatnonzero(merged)
        planes = merged.any(axis=(1, 2))
        prediction = data == CODES["A_Carotid" + side]
        support_planes = prediction.any(axis=(1, 2))
        support_count = int(np.count_nonzero(prediction))
        overlap = int(np.count_nonzero(prediction & merged))
        prediction[blocked] = False
        additions = np.flatnonzero(prediction)
        if additions.size:
            merged |= prediction
            write(name, merged)
            blocked |= prediction
        if not support_count:
            audit["warnings"].append(name + " missing from Support model")
        elif not overlap:
            audit["warnings"].append(name + " has no overlap between models. Review the union.")

        audit.setdefault("carotids", {})[name] = {
            "decision": "union", "originalSlices": int(planes.sum()),
            "supportSlices": int(support_planes.sum()), "originalVoxels": int(original.size),
            "supportVoxels": support_count, "overlapVoxels": overlap,
            "blockedVoxels": support_count - overlap - int(additions.size),
            "candidateVoxels": int(additions.size),
        }
        candidates[name] = (original, additions, planes)
        actions[name] = f"union of both models, {additions.size} additional candidate voxels"
        del merged, prediction
    for name in ("Parotid_L", "Parotid_R", *MANUAL, *NEW):
        update("Preparing Support model label " + name)
        if name in protected or (name in MANUAL and name in existing):
            actions[name] = "existing kept"
            continue
        mask = (data == CODES[name]) & ~blocked
        if not mask.any():
            actions[name] = "no usable prediction"
            audit["warnings"].append(name + " missing")
            continue
        if name.startswith("Cochlea_") and "Cochlea incomplete pair" in audit["warnings"]:
            actions[name] = "unpaired prediction withheld"
            continue
        if name.startswith("Parotid_"):
            original = read(name) if name in existing else None
            # Conservative disagreement guard. This is not a clinical accuracy score.
            overlap = np.count_nonzero(original & mask) if original is not None else 0
            if not overlap or 4 * overlap < np.count_nonzero(original) + np.count_nonzero(mask):
                actions[name] = "original kept (low agreement)"
                audit["warnings"].append(name + " needs review")
                continue
        write(name, mask)
        actions[name] = "predicted"
    return candidates
