"""Optional, local-only Support model inference and conservative label integration."""
import os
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
NEW = ("Glottis", "Larynx_SG", "Pituitary", "Lips", "BuccalMucosa", "Cavity_Oral")
MANUAL = ("Cochlea_L", "Cochlea_R", "OpticChiasm")


def interpreter():
    root = Path.home() / ".med3d" / "hanseg-2.9.2"
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file() or not (root / "pyvenv.cfg").is_file():
        raise RuntimeError("Support model is not installed. Use Check deps to install it or turn off Support model.")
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


def run(slicer, volume, run_dir, update, cpu):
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
        with (dest / "worker.log").open("w+b") as log:
            process = subprocess.Popen(
                [str(python), "-I", "-u", str(script), str(src), str(dest), "cpu" if cpu else "auto"],
                cwd=temp, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                while process.poll() is None:
                    update("Support model · predicting head and neck structures...")
                    if time.monotonic() - start > 3600:
                        raise TimeoutError("Support model exceeded one hour. Check device memory or use a smaller CT.")
                    time.sleep(0.15)
            finally:
                stop_process_tree(process)
            log.seek(0)
            detail = log.read().decode("utf-8", errors="replace").strip()
            if process.returncode:
                raise RuntimeError("Support model failed. " + (detail[-600:] or str(process.returncode)))
            print(detail[-600:], flush=True)
        update("Checking Support model geometry and left/right orientation...")
        data, warnings = read_prediction(dest / "labels.nii.gz", dims, affine)
        revision = (dest / "revision.txt").read_text(encoding="ascii").strip()
    print("Med3D Pipeline timing: Support model took %.2f s" % (time.monotonic() - start), flush=True)
    return data, {"revision": revision, "warnings": warnings, "actions": {}}


def integrate(data, audit, read, write, existing, protected, interior, air, update):
    """One mask at a time, before the regular exclusive-ownership pass."""
    from scipy.ndimage import binary_dilation, generate_binary_structure
    blocked = ~interior.astype(bool, copy=False) | air
    for name in (set(protected) | {"GTV", "Air", "Trachea", "InternalCarotid_L",
                                    "InternalCarotid_R", "InternalJugular_L", "InternalJugular_R"}) & existing:
        if name not in ("Body", "BodyShell", "Support"):
            blocked |= read(name)
    actions = audit["actions"]
    # Keep common carotids within one in-plane neighbour of same-side agreement.
    footprint = generate_binary_structure(3, 1)
    footprint[0] = footprint[2] = False
    for side in ("_L", "_R"):
        name = "CommonCarotidArtery" + side
        update("Reviewing Support model alignment for " + name)
        if name not in existing or name in protected:
            actions[name] = "skipped (no editable reference)"
            audit["warnings"].append(name + " missing or protected")
            continue
        old = read(name).copy()
        pred = data == CODES["A_Carotid" + side]
        agreement = old & pred
        if agreement.any():
            extra = binary_dilation(agreement, structure=footprint) & pred & ~blocked & ~old
            if extra.any():
                old |= extra
                write(name, old)
            actions[name] = "added %d adjacent voxels" % int(extra.sum())
        else:
            actions[name] = "original kept (no agreement)"
            audit["warnings"].append(name + " has no overlap")
        blocked |= old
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
