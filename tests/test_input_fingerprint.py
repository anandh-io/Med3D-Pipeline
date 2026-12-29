"""Regression for the Slicer/VTK namespace error before inference starts."""

from types import SimpleNamespace
import unittest


class FreshInputTests(unittest.TestCase):
    def test_wrong_export_geometry_stops_before_inference(self):
        from pathlib import Path
        from unittest.mock import patch
        try:
            import nibabel as nib
            import numpy as np
            import vtk
        except ImportError:
            self.skipTest("Run with PythonSlicer for NumPy, nibabel and VTK")
        from solidbody_pipeline import totalsegmentator as ts

        volume = SimpleNamespace(
            GetImageData=lambda: SimpleNamespace(GetDimensions=lambda: (4, 3, 2)),
            GetIJKToRASMatrix=lambda matrix: matrix.Identity())
        exported = []

        def export(node, path, properties):
            exported.append(Path(path))
            affine = np.eye(4)
            affine[0, 3] = 10.0
            nib.save(nib.Nifti1Image(np.zeros((4, 3, 2), dtype=np.int16), affine), path)
            return True

        slicer = SimpleNamespace(util=SimpleNamespace(exportNode=export))
        with patch.object(ts, "_expected_labels", return_value=["brain"]), \
                patch.object(ts, "_command_paths", return_value=("python", "ts")), \
                patch.object(ts.subprocess, "Popen") as launch:
            with self.assertRaisesRegex(RuntimeError, "geometry"):
                ts.run_total_task(slicer, volume, "total", None, lambda msg: None, "normal", False)
        launch.assert_not_called()
        self.assertEqual(len(exported), 1)
        self.assertFalse(exported[0].parent.exists())


if __name__ == "__main__":
    unittest.main()
