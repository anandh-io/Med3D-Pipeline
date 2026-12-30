"""Tests with synthetic NIfTI and segment arrays. No patient data or network."""
import ast
import tempfile
from pathlib import Path
import unittest

from api.artifacts import build_configured_script
from api.configuration import backend_defaults, configuration_hash, resolve_configuration, ConfigurationInvalid


class HaNSegConfigurationTests(unittest.TestCase):
    def test_disabled_preserves_original_key_and_bundle_includes_worker(self):
        defaults = backend_defaults()
        self.assertIs(defaults["HANSEG_CT"], True)
        old = dict(defaults)
        old.pop("HANSEG_CT")
        disabled = resolve_configuration({"configuration": {"HANSEG_CT": False}})
        self.assertEqual(configuration_hash(disabled), configuration_hash(old))
        self.assertNotEqual(configuration_hash(defaults), configuration_hash(old))
        with self.assertRaises(ConfigurationInvalid):
            resolve_configuration({"configuration": {"HANSEG_CT": "true"}})
        script = build_configured_script({})
        tree = ast.parse(script)
        sources = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                       and n.targets[0].id == "_sources")
        self.assertIn("_WORKER_SOURCE =", sources["hanseg"])
        for name, source in sources.items():
            compile(source, name, "exec")
        config = {}
        exec(sources["config"], config)
        self.assertTrue(config["HANSEG_CT"])
        self.assertTrue(config["HANSEG_BODY_CROP"])
        self.assertTrue(config["TS_BODY_CROP"])
        self.assertFalse(config["TS_CPU_ONLY"])


class HaNSegTests(unittest.TestCase):
    def setUp(self):
        try:
            import nibabel as nib
            import numpy as np
        except ImportError:
            self.skipTest("Requires nibabel and numpy in PythonSlicer")
        from solidbody_pipeline import hanseg
        self.h, self.np, self.nib = hanseg, np, nib
        self.shape = (4, 8, 24)
        self.data = np.zeros(self.shape, dtype=np.uint8)
        self.masks = {}
        self.audit = {"actions": {}, "warnings": []}

    def mask(self, name, x):
        result = self.np.zeros(self.shape, dtype=bool)
        result[1, 2, x] = True
        self.masks[name] = result

    def merge(self, protected=()):
        air = self.np.zeros(self.shape, dtype=bool)
        air[1, 2, 20] = True
        return self.h.integrate(self.data, self.audit, lambda name: self.masks[name].copy(),
                         self.masks.__setitem__, set(self.masks), set(protected),
                         self.np.ones(self.shape, dtype=bool), air, lambda message: None)

    def test_lips_reference_only_and_exclusive_ownership(self):
        from solidbody_pipeline.partition import partition_voxels
        from solidbody_pipeline.config import VOXEL_CLASS_PRIORITY
        from solidbody_pipeline.task_selection import bone_outputs
        from api.dataset_export import HANSEG_CLASSES, HANSEG_FULL_ORDER
        self.assertEqual(HANSEG_CLASSES, self.h.NEW)
        self.assertEqual(len(HANSEG_FULL_ORDER), len(set(HANSEG_FULL_ORDER)))
        self.assertFalse(bone_outputs(self.h.NEW))
        self.mask("Body", 0)
        for x, (name, code) in enumerate(self.h.CODES.items(), 1):
            self.data[1, 2, x] = code
            if name.startswith(("A_Carotid", "Parotid")):
                self.mask(name.replace("A_Carotid", "CarotidArtery"), x)
        self.merge()
        self.assertNotIn("Lips", self.masks)
        self.assertNotIn("Lips", self.audit["actions"])
        self.assertNotIn("Lips", HANSEG_FULL_ORDER)
        self.assertEqual(len(self.audit["actions"]), 12)
        self.assertEqual(len(self.masks), 13)
        priority = list(VOXEL_CLASS_PRIORITY[:-1]) + list(self.h.NEW) + ["Air"]
        report = partition_voxels(self.masks.__getitem__, self.masks.__setitem__, list(self.masks),
                                  priority, ~self.masks["Body"], self.masks["Body"],
                                  fill_gaps=False, minimum_island_voxels=1000)
        self.assertEqual(report["overlap_voxels"], 0)
        self.assertEqual(report["outside_voxels"], 0)
        self.assertTrue(all(mask.sum() == 1 for mask in self.masks.values()))

    def test_carotid_union_respects_legacy_internal_and_keeps_parotid_fallback(self):
        self.mask("CarotidArtery_L", 4)
        self.mask("InternalCarotid_L", 3)
        self.mask("Parotid_R", 10)
        self.mask("Parotid_L", 14)
        self.data[1, 2, 2:8] = 1
        self.data[1, 2, 9:11] = 28
        self.data[1, 2, 15:17] = 27
        self.merge()
        self.assertEqual(self.np.flatnonzero(self.masks["CarotidArtery_L"][1, 2]).tolist(), [2, 4, 5, 6, 7])
        self.assertEqual(self.masks["Parotid_R"].sum(), 2)
        self.assertTrue(self.masks["Parotid_L"][1, 2, 14])

    def test_carotid_union_retains_both_sources_including_disconnected_slices(self):
        for side, x, code in [("_L", 4, 1), ("_R", 14, 2)]:
            self.mask("CarotidArtery" + side, x)
            self.masks["CarotidArtery" + side][0, 2, x] = True
            self.data[1, 2, x] = code  # overlap
            self.data[1, 2, x + 3] = code  # separate region
            self.data[3, 2, x] = code  # after a missing plane
        originals = {name: mask.copy() for name, mask in self.masks.items()}
        changes = self.merge()
        for side, code in [("_L", 1), ("_R", 2)]:
            name = "CarotidArtery" + side
            self.np.testing.assert_array_equal(self.masks[name], originals[name] | (self.data == code))
        # Simulate a higher priority label claiming one added voxel.
        self.masks["CarotidArtery_L"][1, 2, 7] = False
        self.h.record_carotid_output(self.audit, changes, self.masks.__getitem__, (1.25, 1.25, 2.5))
        for side in ("_L", "_R"):
            info = self.audit["carotids"]["CarotidArtery" + side]
            self.assertEqual(info["gapSlices"], 1)
            self.assertEqual(info["components"], 2 if side == "_L" else 3)
            self.assertAlmostEqual(info["volumeMl"], round(int(self.masks["CarotidArtery" + side].sum()) * 1.25**2 * 2.5 / 1000, 4))
            self.assertGreater(info["axialEquivalentDiameterMm"][0], 0)
            self.assertEqual((info["originalSlices"], info["supportSlices"], info["finalSlices"]), (2, 2, 3))
            self.assertEqual((info["overlapVoxels"], info["newSlices"], info["blockedVoxels"]), (1, 1, 0))
            self.assertEqual((info["originalVoxels"], info["retainedOriginalVoxels"]), (2, 2))
            self.assertEqual((info["candidateVoxels"], info["retainedVoxels"]), (2, 1 if side == "_L" else 2))

    def test_no_overlap_still_merges_and_warns_without_filling_gap(self):
        name = "CarotidArtery_L"
        self.mask(name, 3)
        self.data[3, 2, 9] = 1
        self.merge()
        self.assertEqual(self.masks[name].sum(), 2)
        self.assertTrue(self.masks[name][1, 2, 3] and self.masks[name][3, 2, 9])
        self.assertTrue(any(name + " has no overlap" in w for w in self.audit["warnings"]))

    def test_carotid_union_respects_ownership_and_protected_edits(self):
        name = "CarotidArtery_L"
        self.mask(name, 2)
        self.data[1, 2, 2:11] = 1
        self.data[1, 2, 20] = 1  # air
        for x, owner in enumerate(("InternalCarotid_L", "InternalJugular_R", "GTV",
                                   "CarotidArtery_R", "Manual", "Trachea"), 3):
            self.mask(owner, x)
        self.data[1, 2, 2] = 2  # support cannot take the opposite original
        self.merge(["Manual"])
        self.assertEqual(self.np.flatnonzero(self.masks[name][1, 2]).tolist(), [2, 9, 10])
        self.assertEqual(self.np.flatnonzero(self.masks["CarotidArtery_R"][1, 2]).tolist(), [6])
        self.assertEqual(self.audit["carotids"][name]["blockedVoxels"], 7)
        before = self.masks[name].copy()
        self.data[0, 2, 1] = 1
        self.merge([name])
        self.np.testing.assert_array_equal(self.masks[name], before)

    def test_absent_support_keeps_original(self):
        name = "CarotidArtery_R"
        self.mask(name, 7)
        original = self.masks[name].copy()
        self.merge()
        self.np.testing.assert_array_equal(self.masks[name], original)

    def test_manual_tumour_and_air_survive(self):
        self.mask("Cochlea_L", 3)
        self.mask("GTV", 6)
        self.data[1, 2, 4] = 8
        self.data[1, 2, 5:22] = 7
        self.merge(["Cochlea_L"])
        self.assertTrue(self.masks["Cochlea_L"][1, 2, 3])
        self.assertFalse(self.masks["Cavity_Oral"][1, 2, 6])
        self.assertFalse(self.masks["Cavity_Oral"][1, 2, 20])

    def test_ras_laterality_affine_range_and_axis_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.nii.gz"
            def load(affine, reference):
                self.nib.save(self.nib.Nifti1Image(self.data.transpose(2, 1, 0), affine), str(path))
                return self.h.read_prediction(path, self.shape[::-1], reference)
            ras = self.np.eye(4)
            self.data[1, 2, 3] = 8
            self.data[1, 2, 17] = 9
            result, warnings = load(ras, ras)
            self.np.testing.assert_array_equal(result, self.data)
            flipped = self.np.diag([-1., 1., 1., 1.])
            with self.assertRaisesRegex(ValueError, "left/right"):
                load(flipped, flipped)
            with self.assertRaisesRegex(ValueError, "geometry"):
                load(flipped, ras)
            self.data[0, 0, 0] = 31
            with self.assertRaisesRegex(ValueError, "label values"):
                load(ras, ras)
            self.data.fill(0)
            with self.assertRaisesRegex(ValueError, "No selected"):
                load(ras, ras)
