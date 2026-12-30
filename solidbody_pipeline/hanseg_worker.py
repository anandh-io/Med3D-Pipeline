"""Isolated nnU-Net runner. Only --prepare accesses the network."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

REVISION = "bec0745aa0a299a7c123a2b1b4e3a31e8eba42eb"
VARIANT = "nnUNetTrainer_onlyMirror01_SV__nnUNetPlans__3d_fullres"
FILES = {
    "dataset.json": "e0c7b98a5071f0900453b17d3859060983fca7e21ef1419b0effdf76552ee59c",
    "plans.json": "3604700aa943d854eea71a5df1dfb313f2576bc2b218a8949694fcd1efd23ac4",
    "fold_all/checkpoint_final.safetensors": "fa919199e04e499b6759aa23a188e485e2c435c3944fd05bd17a6f28c648e515",
}


def verify(folder, prepare=False):
    if sys.prefix == sys.base_prefix or version("nnunetv2") != "2.9.2":
        raise RuntimeError("Support model requires its dedicated nnunetv2 2.9.2 virtual environment.")
    for name, digest in FILES.items():
        path = folder / name
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
            continue
        if not prepare:
            raise RuntimeError("Missing or invalid Support model weights. Run Check deps to repair.")
        from urllib.request import urlopen
        url = (f"https://huggingface.co/MIC-DKFZ/nnUNet_hanseg-ct/resolve/{REVISION}/"
               f"Dataset702_HanSeg_ct/{VARIANT}/{name}")
        with urlopen(url, timeout=120) as response:
            data = response.read(70_000_000)
        if sha256(data).hexdigest() != digest:
            raise RuntimeError("Support model checksum mismatch for " + name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def predict(folder, src, dst, device):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    print("Support model inference on " + device, flush=True)
    # Keep inference on the selected device, but accumulate all 31 output
    # channels and blending weights in system RAM. tqdm counts completed tiles.
    predictor = nnUNetPredictor(device=torch.device(device), use_mirroring=False,
                                perform_everything_on_device=False, allow_tqdm=True)
    predictor.initialize_from_trained_model_folder(str(folder), use_folds=["all"],
                                                   checkpoint_name="checkpoint_final.safetensors")
    reader = predictor.plans_manager.image_reader_writer_class()
    image, properties = reader.read_images([src])
    # Use nnU-Net's own writer to restore cropping, spacing and orientation.
    predictor.predict_single_npy_array(image, properties, None, str(dst / "labels"), False)


def main():
    folder = Path(sys.prefix) / ("model-" + REVISION)
    prepare = sys.argv[1:] == ["--prepare"]
    verify(folder, prepare)
    import torch
    if prepare or sys.argv[1:] == ["--check"]:
        import torchvision
        import SimpleITK
        import nibabel
        from nnunetv2.hub import load  # Verify the 2.9 Hub installation.
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        for package, expected in (("torch", "2.11.0"), ("torchvision", "0.26.0")):
            if version(package).split("+")[0] != expected:
                raise RuntimeError(f"Support model requires {package} {expected}.")
        device = "NVIDIA GPU" if torch.cuda.is_available() else "CPU"
        print(f"Support model ready ({device}).")
        return
    src, output, mode = sys.argv[1:]
    dst = Path(output)
    device = "cuda" if mode == "auto" and torch.cuda.is_available() else "cpu"
    retry = False
    try:
        predict(folder, src, dst, device)
    except torch.cuda.OutOfMemoryError:
        if device != "cuda":
            raise
        retry = True
    # Release the failed predictor before allocating CPU tensors.
    if retry:
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print("GPU memory exhausted. Retrying once on CPU.", flush=True)
        predict(folder, src, dst, "cpu")
    (dst / "revision.txt").write_text(REVISION, encoding="ascii")


if __name__ == "__main__":
    main()
