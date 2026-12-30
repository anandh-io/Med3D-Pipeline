"""Local, synthetic mouth closure and saved-mask checks."""
import unittest

try:
    import numpy as np
    from solidbody_pipeline import mouth
    from solidbody_pipeline.body import create_fixed_voxel_skin_shell
    from solidbody_pipeline.partition import partition_voxels
except ImportError:
    np = None


@unittest.skipIf(np is None, "Run with PythonSlicer for NumPy and SciPy")
class MouthTests(unittest.TestCase):
    def setUp(self):
        self.matrix = np.diag([1., 1., 2.5])
        domain = np.zeros((36, 112, 100), bool)
        domain[3:32, 8:94, 10:90] = True
        # A narrow opening, a pre-existing internal air pocket, and a
        # second, unrelated notch above the predicted lip region.
        self.opening = np.s_[13:18, 72:94, 40:60]
        domain[self.opening] = False
        domain[24:26, 80:94, 48:53] = False
        self.ct = np.where(domain, 35, -1000).astype(np.int16)
        self.skin = create_fixed_voxel_skin_shell(domain, spacing_xyz=(1, 1, 2.5))
        self.inside = domain & ~self.skin
        self.labels = np.zeros_like(self.ct, np.uint8)
        self.labels[11:13, 90:94, 34:66] = 23
        self.labels[18:20, 90:94, 34:66] = 23
        self.support = np.zeros_like(self.skin)

    def patch(self):
        return mouth.propose_closure(self.labels, 23, self.ct, self.skin, self.inside,
                                     self.support, self.matrix, -150.)

    def updated(self):
        patch, reason = self.patch()
        self.assertIsNone(reason)
        body, core = self.skin.copy(), self.inside.copy()
        body[patch.region], core[patch.region] = patch.skin, patch.interior
        return patch, body, core

    def test_seals_only_the_opening_and_recovers_air(self):
        ct = self.ct.copy()
        before = self.skin | self.inside
        patch, body, core = self.updated()
        np.testing.assert_array_equal(ct, self.ct)
        np.testing.assert_array_equal(before, self.skin | self.inside)
        expected = before.copy()
        expected[self.opening] = True
        np.testing.assert_array_equal(body | core, expected)
        self.assertFalse(np.any(body & core))
        self.assertFalse(np.any(self.inside & ~core))
        self.assertEqual(patch.virtual.sum(), 5*20)
        self.assertEqual(patch.air.sum(), 5*20*21)
        self.assertTrue(body[13:18, 93, 40:60].all())
        self.assertTrue(core[13:18, 72:93, 40:60].all())
        self.assertFalse(body[14, 71, 50])
        record = patch.record()
        region, air = mouth.saved_air(record, body, core)
        np.testing.assert_array_equal(air, patch.air)
        self.assertEqual(region, patch.region)
        body[14, 93, 45] = False
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            mouth.saved_air(record, body, core)

    def test_sloped_gap_matches_the_same_skin_rule_as_the_original_body(self):
        domain = self.skin | self.inside
        domain[:13, 90:94, 40:60] = False
        self.labels[11:13, 86:90, 40:60] = 23
        self.ct = np.where(domain, 35, -1000).astype(np.int16)
        self.skin = create_fixed_voxel_skin_shell(domain, spacing_xyz=(1, 1, 2.5))
        self.inside = domain & ~self.skin
        patch, skin, inside = self.updated()
        expected = create_fixed_voxel_skin_shell(skin | inside, spacing_xyz=(1, 1, 2.5))
        np.testing.assert_array_equal(skin, expected)
        self.assertTrue(patch.air.any())
        self.assertFalse(skin[13, 93, 50])
        self.assertTrue(skin[13, 90, 50])
        self.assertTrue(skin[17, 92, 50])

    def test_shallow_crease_between_lips_needs_no_virtual_surface(self):
        domain = self.skin | self.inside
        domain[13:18, 72:92, 40:60] = True
        self.ct = np.where(domain, 35, -1000).astype(np.int16)
        self.skin = create_fixed_voxel_skin_shell(domain, spacing_xyz=(1, 1, 2.5))
        self.inside = domain & ~self.skin
        patch, reason = self.patch()
        self.assertIsNone(patch)
        self.assertIn("shallow", reason)

    def test_tiny_remote_components_do_not_disqualify_two_supported_lips(self):
        expected, _ = self.patch()
        self.labels[6, 12:14, 75:77] = 23
        self.labels[26, 12, 76] = 23
        raw = self.labels.copy()
        actual, reason = self.patch()
        self.assertIsNone(reason)
        self.assertEqual(actual.record(), expected.record())
        np.testing.assert_array_equal(self.labels, raw)
        # A competing sizeable region must still require manual review.
        self.labels[4:8, 12:17, 75:81] = 23
        self.assertIn("dispersed", self.patch()[1])

    def test_dropouts_on_flat_cheek_do_not_define_new_openings(self):
        self.labels[8:11, 90:94, 35] = 23
        self.labels[10, 90:94, 35] = 0
        patch, reason = self.patch()
        self.assertIsNone(reason)
        self.assertEqual(patch.virtual.sum(), 100)
        # Two real recesses on a profile still require review.
        self.labels[8:10, 90:94, 50] = 23
        self.skin[10, 90:94, 50] = False
        self.inside[10, 90:94, 50] = False
        self.assertIn("ambiguous", self.patch()[1])

    def test_rim_tissue_is_never_air_or_synthetic_skin(self):
        self.ct[14, 72, 45] = 300
        patch, reason = self.patch()
        self.assertIsNone(reason)
        self.assertTrue((self.ct[patch.region][patch.air | patch.virtual] <= -150).all())
        # Reject a band of excluded tissue even if adjacent to skin.
        self.ct[13:18, 72, 40:60] = 300
        self.assertIsNone(self.patch()[0])

    def test_native_axis_flips_and_permutation(self):
        _, body, core = self.updated()
        def transform(mask):
            return mask[::-1, ::-1, :].transpose(2, 0, 1)
        self.ct, self.labels, self.skin, self.inside, self.support = map(
            transform, (self.ct, self.labels, self.skin, self.inside, self.support))
        self.matrix = np.array([[0, 0, 1], [-1, 0, 0], [0, -2.5, 0]])
        _, second_body, second_core = self.updated()
        np.testing.assert_array_equal(second_body, transform(body))
        np.testing.assert_array_equal(second_core, transform(core))

    def test_conditions_that_must_leave_body_unchanged(self):
        for case in ("missing", "one_lip", "oblique", "edge", "tissue", "support",
                     "side_leak", "unbounded", "closed", "fragmented"):
            with self.subTest(case=case):
                self.setUp()
                if case == "missing":
                    self.labels.fill(0)
                elif case == "one_lip":
                    self.labels[:14] = 0
                elif case == "oblique":
                    self.matrix[1, 2] = 0.2
                elif case == "edge":
                    self.labels[0, 45, 55] = 23
                elif case == "tissue":
                    self.ct[14, 88, 45] = 600
                elif case == "support":
                    self.support[14, 88, 45] = True
                elif case == "side_leak":
                    self.labels[:, :, :48] = 0
                elif case == "unbounded":
                    self.skin[14, :, 50] = self.inside[14, :, 50] = False
                elif case == "closed":
                    self.skin[13:18, 93, 40:60] = True
                elif case == "fragmented":
                    self.labels[:, :, 50] = 0
                original = self.skin.copy(), self.inside.copy()
                patch, reason = self.patch()
                self.assertIsNone(patch)
                self.assertTrue(reason)
                np.testing.assert_array_equal(self.skin, original[0])
                np.testing.assert_array_equal(self.inside, original[1])

    def test_oral_component_survives_both_cleanups_without_claiming_tissue(self):
        patch, skin, inside = self.updated()
        air = np.zeros_like(skin)
        air[patch.region] = patch.air
        air[5:12, 12:50, 20:60] = True
        air[20, 30, 30] = True
        masks = {"Body": skin, "Air": air, "Trachea": np.zeros_like(air),
                 "Bone": np.zeros_like(air)}
        masks["Bone"][14, 81, 45] = True
        partition_voxels(masks.__getitem__, masks.__setitem__, list(masks),
                         ["Body", "Bone", "Trachea", "Air"], inside, skin, fill_gaps=False,
                         air_minimum_size_voxels=3000, minimum_island_voxels=3000,
                         mouth_air=(patch.region, patch.air))
        self.assertTrue(masks["Air"][14, 82, 45])
        self.assertTrue(masks["Bone"][14, 81, 45])
        self.assertFalse(masks["Air"][14, 81, 45])
        self.assertFalse(masks["Air"][20, 30, 30])
