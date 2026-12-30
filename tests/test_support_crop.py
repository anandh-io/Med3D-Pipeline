"""Synthetic CT tests for the optional Support model. No downloads or patient data."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from api.configuration import backend_defaults, configuration_hash, resolve_configuration


class SupportSettingsTests(unittest.TestCase):
    def test_reference_setting_does_not_fork_pipeline_results(self):
        defaults = backend_defaults()
        self.assertFalse(defaults.pop("REFERENCE_LABELS"))
        expected = configuration_hash(defaults)
        for enabled in (False, True):
            cfg = resolve_configuration({"configuration": {"REFERENCE_LABELS": enabled}})
            self.assertIs(cfg["REFERENCE_LABELS"], enabled)
            self.assertEqual(configuration_hash(cfg), expected)

    def test_resume_keys(self):
        cfg = backend_defaults()
        self.assertTrue(cfg.pop("HANSEG_BODY_CROP"))
        self.assertTrue(cfg.pop("TS_BODY_CROP"))
        cfg["HANSEG_CT"] = False
        self.assertEqual(configuration_hash(cfg), configuration_hash(dict(cfg, TS_BODY_CROP=False)))
        self.assertNotEqual(configuration_hash(cfg), configuration_hash(dict(cfg, TS_BODY_CROP=True)))
        original = configuration_hash(cfg)
        self.assertEqual(configuration_hash(dict(cfg, HANSEG_BODY_CROP=True)), original)
        cfg["HANSEG_CT"] = True
        old = configuration_hash(cfg)
        self.assertEqual(configuration_hash(dict(cfg, HANSEG_BODY_CROP=False)), old)
        active = resolve_configuration({"configuration": {"TS_BODY_CROP": False}})
        self.assertFalse(active["TS_BODY_CROP"])
        self.assertTrue(active["HANSEG_BODY_CROP"])
        self.assertNotEqual(configuration_hash(active), old)


class CropTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
            import nibabel as nib
        except ImportError:
            self.skipTest("Needs NumPy and nibabel")
        from solidbody_pipeline import hanseg
        self.np, self.nib, self.h = np, nib, hanseg
        self.ct = np.full((6, 120, 200), -1000, dtype=np.int16)
        self.ct[:, 40:70, 60:110] = 45
        self.interior = np.zeros(self.ct.shape, dtype=bool)
        self.interior[:, 41:69, 61:109] = True
        self.skin = (self.ct == 45) & ~self.interior
        self.support = np.zeros_like(self.skin)
        self.spacing = (1.25, 2.1, 2.5)
        # Rotated axes, unequal X/Y spacing and nonzero origin.
        self.affine = np.array([[0., -2.1, 0., 88.], [1.25, 0., 0., -41.],
                                [0., 0., 2.5, -250.], [0., 0., 0., 1.]])

    def bounds(self):
        return self.h.body_bounds(self.skin, self.interior, self.ct, self.support, self.spacing)

    def test_margin_all_slices_and_bed(self):
        self.support[0, 1, 2] = True
        self.ct[0, 1, 2] = 500
        self.skin[-1, 69, 132] = True
        self.assertEqual(self.bounds(), ([36, 157, 25, 85], None))
        self.support.fill(False)
        self.assertEqual(self.bounds(), ([0, 157, 0, 85], None))
        self.ct[-1, -1, -1] = 500
        self.assertIn("10%", self.bounds()[1])

    def test_incomplete_invalid_or_ineffective(self):
        for bad in (None, self.skin[:-1], self.support):
            self.assertIsNone(self.h.body_bounds(bad, self.interior, self.ct,
                                                 self.support, self.spacing)[0])
        self.skin[2] = False
        self.assertIsNone(self.bounds()[0])
        self.skin[:] = ~self.interior
        self.assertIn("10%", self.bounds()[1])

    def test_rotated_crop_and_restore(self):
        bounds, _ = self.bounds()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "crop.nii.gz"
            shape, shift = self.h.save_crop(path, self.ct, self.affine, bounds)
            self.assertEqual(shape, (98, 60, 6))
            self.np.testing.assert_array_equal(self.np.asarray(self.nib.load(path).dataobj),
                                               self.ct[:, 25:85, 36:134].T)
            self.np.testing.assert_allclose(shift @ [3, 4, 5, 1], self.affine @ [39, 29, 5, 1])
        labels = self.np.zeros(shape[::-1], dtype=self.np.uint8)
        labels[5, 4, 3] = 24
        restored = self.h.restore_crop(labels, self.ct.shape[::-1], bounds)
        self.assertEqual(restored.shape, self.ct.shape)
        self.assertEqual(restored[5, 29, 39], 24)
        self.assertEqual(restored.sum(), 24)
        labels[0, 4, 0] = 24
        with self.assertRaisesRegex(ValueError, "edge"):
            self.h.restore_crop(labels, self.ct.shape[::-1], bounds)
        # A label at the original image boundary is not a new cut.
        self.h.restore_crop(labels, self.ct.shape[::-1], [0, 98, 25, 85])

    def test_full_retry_after_crop_and_no_input_change(self):
        try:
            import vtk
        except ImportError:
            self.skipTest("Needs VTK")
        image = SimpleNamespace(GetDimensions=lambda: self.ct.shape[::-1])
        vol = SimpleNamespace(GetImageData=lambda: image, GetSpacing=lambda: self.spacing,
                              GetIJKToRASMatrix=lambda m: m.DeepCopy(self.affine.ravel()))
        calls = []

        def worker(python, script, src, dest, cpu, env, update, start):
            calls.append(src.name)
            nii = self.nib.load(str(src))
            labels = self.np.zeros(nii.shape, dtype=self.np.uint8)
            if len(calls) == 1:
                labels[0, 10, 2] = 24
            else:
                labels[83, 55, 2] = 29
            self.nib.save(self.nib.Nifti1Image(labels, nii.affine), str(dest / "labels.nii.gz"))
            (dest / "revision.txt").write_text("test", encoding="ascii")

        with tempfile.TemporaryDirectory() as tmp, patch.object(self.h, "interpreter"), \
                patch.object(self.h, "run_worker", side_effect=worker):
            src = Path(tmp) / "input_ct.nii.gz"
            self.nib.save(self.nib.Nifti1Image(self.ct.T, self.affine), str(src))
            original = src.read_bytes()
            result, audit = self.h.run(None, vol, tmp, lambda m: None, False, crop=True,
                                       skin=self.skin, interior=self.interior, ct=self.ct,
                                       support=self.support)
            self.assertEqual(src.read_bytes(), original)
        self.assertEqual(calls, ["crop.nii.gz", "input_ct.nii.gz"])
        self.assertIn("cropped edge", audit["crop"]["fallback"])
        self.assertIsNone(audit["crop"]["xyBounds"])
        self.assertEqual(result[2, 55, 83], 29)
        self.assertEqual(result.sum(), 29)

    def test_progress_split_lines_and_retry(self):
        status = self.h.SupportProgress()
        status.feed("Support model inference on cuda\n\r 12%|##   | 1/")
        msg = status.feed("8 [00:02<00:14,  2.1s/it]\r")
        self.assertIn("GPU", msg)
        self.assertIn("1/8 patches (12%)", msg)
        self.assertIn("00:14", msg)
        self.assertIn("CPU", status.feed("GPU memory exhausted. Retrying once on CPU.\n"))
        self.assertIn("CPU", status.feed("Support model inference on cpu\n"))
        self.assertIn("100%", status.feed("\r100%|#####| 8/8 [00:20<00:00, 2.5s/it]"))

