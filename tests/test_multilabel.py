"""Exercise the TotalSegmentator --ml contract without model weights or a GPU."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import nibabel as nib
    import numpy as np
except ImportError:
    nib = None


@unittest.skipIf(nib is None, "Run with PythonSlicer for NumPy and nibabel")
class MultilabelTests(unittest.TestCase):
    def setUp(self):
        from solidbody_pipeline import totalsegmentator as ts
        self.ts = ts
        self.codes = {7: "trachea", 2: "brain", 9: "empty"}
        self.enterContext(patch.object(ts, "_class_map", return_value=self.codes))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.data = np.zeros((5, 4, 3), dtype=np.uint8)
        self.data[1, 0, 2] = 7
        self.data[3, 2, 1] = 2
        self.affine = np.diag([-0.5, -0.5, 3, 1])
        self.affine[:3, 3] = (14, 16, -82)

    def write(self, path, codes=None, data=None):
        image = nib.Nifti1Image(self.data if data is None else data, self.affine)
        table = "".join('<Label Key="%s"><![CDATA[%s]]></Label>' % row
                        for row in (self.codes if codes is None else codes).items())
        xml = ("<CaretExtension><VolumeInformation><LabelTable>" + table
               + "</LabelTable></VolumeInformation></CaretExtension>")
        image.header.extensions.append(nib.nifti1.Nifti1Extension(0, xml.encode()))
        nib.save(image, path)

    def audit(self, task="total", shape=None, affine=None):
        return self.ts._audit_multilabel(
            str(self.root), task, list(self.codes.values()), shape or self.data.shape,
            self.affine if affine is None else affine)

    def test_invalid_labels_and_geometry_fail_closed(self):
        path = self.root / "labels.nii.gz"
        self.write(path)
        self.assertFalse(self.audit(shape=(3, 4, 5))[0]["complete"])
        self.assertFalse(self.audit(affine=np.eye(4))[0]["complete"])
        for codes in ({}, {**self.codes, 7: "brain"}, {7: "trachea", 2: "brain"}):
            self.write(path, codes)
            self.assertFalse(self.audit()[0]["complete"])
        for value in (1, 255):
            self.data[0, 0, 0] = value
            self.write(path)
            self.assertFalse(self.audit()[0]["complete"])
        self.write(path, data=self.data.astype(np.float32))
        self.assertFalse(self.audit()[0]["complete"])
        path.write_bytes(b"truncated")
        self.assertFalse(self.audit()[0]["complete"])

    def test_optional_teeth_may_be_missing(self):
        self.codes[9] = "teeth_upper"
        self.write(self.root / "labels.nii.gz", {7: "trachea", 2: "brain"})
        audit, source = self.audit("craniofacial_structures")
        self.assertTrue(audit["complete"], audit)
        self.assertEqual(audit["optional_missing"], ["teeth_upper"])
        self.assertNotIn("teeth_upper", source.codes)

    def test_fresh_cli_then_cached_subset_without_mrml(self):
        try:
            import vtk
        except ImportError:
            self.skipTest("Run with PythonSlicer for VTK")
        ts = self.ts
        volume = SimpleNamespace(
            GetImageData=lambda: SimpleNamespace(GetDimensions=lambda: self.data.shape),
            GetIJKToRASMatrix=lambda matrix: matrix.DeepCopy(self.affine.ravel()),
            GetID=lambda: "ct", GetName=lambda: "test")
        cache = self.root / "SlicerTotalSegmentatorCache" / "test"
        cache.mkdir(parents=True)
        nib.save(nib.Nifti1Image(self.data, self.affine), cache / "input_ct.nii.gz")
        self.enterContext(patch.object(ts.tempfile, "gettempdir", return_value=str(self.root)))
        self.enterContext(patch.object(ts, "_input_fingerprint", return_value="test"))
        self.enterContext(patch.object(ts, "_command_paths", return_value=("python", "ts")))
        self.enterContext(patch.object(ts, "_installed_version", return_value="test"))

        def launch(command, **kwargs):
            self.assertIn("--ml", command)
            self.assertIn("--higher_order_resampling", command)
            self.assertIn("--fast", command)
            target = Path(command[command.index("-o") + 1])
            self.assertEqual(target.name, "labels.nii.gz")
            self.write(target)
            return SimpleNamespace(poll=lambda: 0, wait=lambda: 0)

        run = self.enterContext(patch.object(ts.subprocess, "Popen", side_effect=launch))

        def predict(subset):
            return ts.run_total_task(None, volume, "total", subset, lambda msg: None,
                                     "fast", False, higher_order_resampling=True)

        source = predict(None)
        for code, name in self.codes.items():
            mask = ts.prediction_mask(None, volume, source, name)
            self.assertTrue(np.array_equal(mask, self.data.T == code))
            mask[:] = False
        self.assertFalse(source.data.flags.writeable)
        ts.release_prediction(None, source)
        self.assertIsNone(source.data)
        manifest = json.loads((cache / "total" / "task_audit.json").read_text())
        self.assertEqual(manifest["output_format"], "multilabel-v1")
        self.assertEqual(manifest["zero_voxel"], ["empty"])
        source = predict(["trachea"])
        self.assertEqual(ts.prediction_items(source), (("trachea", "trachea"),))
        self.assertEqual(run.call_count, 1)
        (cache / "total" / "labels.nii.gz").write_bytes(b"truncated")
        predict(["brain"])
        self.assertEqual(run.call_count, 2)
        with self.assertRaisesRegex(RuntimeError, "empty"):
            predict(["empty"])
