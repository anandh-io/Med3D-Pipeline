from pathlib import Path
import tempfile
import unittest

class OptionalTeethTests(unittest.TestCase):
    def setUp(self):
        try:
            import nibabel as nib
            import numpy as np
        except ImportError:
            self.skipTest("Run with PythonSlicer")
        from solidbody_pipeline import totalsegmentator as ts
        self.nib, self.np, self.ts = nib, np, ts
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "craniofacial_structures"
        self.output.mkdir()
        self.expected = ["skull", "teeth_lower", "teeth_upper"]
        self.affine = np.eye(4)
        nib.save(nib.Nifti1Image(np.ones((3, 3, 3), dtype=np.uint8), self.affine), self.output / "skull.nii.gz")

    def audit(self):
        return self.ts._audit_output_directory(str(self.output), self.expected, (3, 3, 3), self.affine, self.ts._OPTIONAL_MISSING_LABELS["craniofacial_structures"])

    def test_missing_teeth_accepted_but_missing_skull_rejected(self):
        audit = self.audit()
        self.assertTrue(audit["complete"])
        self.assertEqual(audit["optional_missing"], ["teeth_lower", "teeth_upper"])
        (self.output / "skull.nii.gz").unlink()
        self.assertFalse(self.audit()["complete"])

    def test_corrupt_present_teeth_remain_rejected(self):
        (self.output / "teeth_lower.nii.gz").write_bytes(b"corrupt")
        audit = self.audit()
        self.assertFalse(audit["complete"])
        self.assertTrue(audit["invalid"])

    def test_optional_teeth_present_but_empty_are_audited(self):
        self.nib.save(self.nib.Nifti1Image(self.np.zeros((3, 3, 3), dtype="uint8"), self.affine),
                      self.output / "teeth_lower.nii.gz")
        audit = self.audit()
        self.assertTrue(audit["complete"])
        self.assertEqual(audit["optional_missing"], ["teeth_upper"])
        self.assertEqual(audit["zero_voxel"], ["teeth_lower"])
