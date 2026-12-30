"""Synthetic CT tests for paired virtual nostril closures."""
import unittest

try:
    import numpy as np
    from solidbody_pipeline import mouth
    from solidbody_pipeline.body import create_fixed_voxel_skin_shell
    from solidbody_pipeline.partition import partition_voxels
except ImportError:
    np = None


@unittest.skipIf(np is None, "Use PythonSlicer for NumPy and SciPy")
class NasalTests(unittest.TestCase):
    def setUp(self):
        self.matrix = np.diag([1., 1., 2.5])
        self.domain = np.zeros((45, 140, 128), dtype=bool)
        self.domain[3:41, 10:107, 10:118] = True
        self.left = np.s_[24:28, 77:107, 53:60]
        self.right = np.s_[24:28, 77:107, 68:75]
        self.domain[self.left] = self.domain[self.right] = False
        # A closed mouth and an unrelated lateral (ear) notch.
        self.domain[22:30, 44:60, :21] = False
        self.labels = np.zeros_like(self.domain, np.uint8)
        self.labels[14:20, 103:107, 45:83] = 23
        self.support = np.zeros_like(self.domain)
        self.prepare()

    def prepare(self):
        self.ct = np.where(self.domain, 40, -960).astype(np.int16)
        self.skin = create_fixed_voxel_skin_shell(self.domain, spacing_xyz=(1, 1, 2.5))
        self.inside = self.domain & ~self.skin

    def propose(self, site="nasal"):
        return mouth.propose_closure(self.labels, 23, self.ct, self.skin, self.inside,
                                     self.support, self.matrix, -150., kind=site)

    def updated(self):
        patch, reason = self.propose()
        self.assertIsNone(reason)
        skin, inside = self.skin.copy(), self.inside.copy()
        skin[patch.region], inside[patch.region] = patch.skin, patch.interior
        air = np.zeros_like(skin)
        air[patch.region] = patch.air
        return patch, skin, inside, air

    def test_pair_without_mouth_gap_only_closes_the_two_entrances(self):
        self.assertIsNone(self.propose("mouth")[0])
        original = self.ct.copy()
        patch, skin, inside, air = self.updated()
        np.testing.assert_array_equal(self.ct, original)
        expected = self.domain.copy()
        expected[self.left] = expected[self.right] = True
        np.testing.assert_array_equal(skin | inside, expected)
        np.testing.assert_array_equal(skin, create_fixed_voxel_skin_shell(expected, spacing_xyz=(1, 1, 2.5)))
        self.assertTrue(skin[24:28, 106, 53:60].all())
        self.assertTrue(skin[24:28, 106, 68:75].all())
        self.assertEqual(int(patch.virtual.sum()), 56)
        self.assertEqual(int(air.sum()), 56*29)
        self.assertFalse((air & (skin | self.domain)).any())
        self.assertFalse((self.inside & ~inside).any())
        self.assertFalse(air[:, :, 60:68].any())
        record = patch.record()
        region, restored = mouth.saved_air(record, skin, inside, "nasal")
        np.testing.assert_array_equal(restored, air[region])
        self.assertEqual(region, patch.region)
        skin[25, 106, 70] = False
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            mouth.saved_air(record, skin, inside, "nasal")

    def test_broad_lip_landmark_and_air_behind_a_projecting_tip(self):
        self.labels[14:20, 103:107, 28:100] = 23
        self.labels[5, 18, 25] = 23
        # Narrow entrances partially obscured by a projecting medial rim.
        for xs in (slice(60, 63), slice(65, 68)):
            self.domain[24:28, 89:103, xs] = False
        self.prepare()
        self.matrix[0, 0] = 0.95  # 30 mm landmark radius is not an integer number of pixels.
        _, skin, inside, air = self.updated()
        self.assertTrue(air[25, 94, 61])
        self.assertTrue(air[25, 94, 66])
        self.assertFalse(air[:, :, 63:65].any())
        self.assertFalse((skin | inside)[:, 107:, :].any())

    def test_lower_facing_entrances_are_closed_at_the_rim(self):
        self.domain[self.left] = self.domain[self.right] = True
        self.domain[24:33, 107:126, 46:82] = True
        for xs in (slice(53, 60), slice(68, 75)):
            self.domain[24:30, 112:120, xs] = False
        self.prepare()
        patch, skin, inside, air = self.updated()
        self.assertEqual(patch.virtual.sum(), 112)
        self.assertEqual(air.sum(), 560)
        for xs in (slice(53, 60), slice(68, 75)):
            self.assertTrue(skin[24, 112:120, xs].all())
            self.assertTrue(air[25:30, 112:120, xs].all())
            self.assertFalse((inside | skin)[:24, 112:120, xs].any())

    def test_unbounded_side_branch_cannot_form_a_deep_internal_wall(self):
        self.domain[25:27, 80:83, :55] = False
        self.prepare()
        patch, reason = self.propose()
        self.assertIsNone(patch)
        self.assertIn("behind the rim", reason)

    def test_curved_tip_and_differing_rim_depths(self):
        # A curved, stepped nose with openings of different widths and depths.
        self.domain[self.left] = self.domain[self.right] = True
        for k in range(21, 32):
            for x in range(42, 86):
                depth = int((1 - ((x - 64)/22)**2) * (13 - abs(k-26)))
                self.domain[k, 107:107+depth, x] = True
        self.domain[24:28, 91:122, 53:60] = False
        self.domain[24:29, 83:122, 68:76] = False
        self.prepare()
        _, skin, inside, air = self.updated()
        self.assertTrue(air[25, 102, 55])
        self.assertTrue(air[25, 102, 72])
        self.assertFalse(air[:, :, 60:68].any())
        self.assertFalse((skin | inside)[:, 120:, :].any())

    def test_recover_newly_enclosed_turn_without_claiming_unrelated_hole(self):
        # A posterior bend hidden by a protruding rim in one plane.
        self.domain[25:27, 70:80, 51:54] = False
        self.domain[25:27, 80:83, 80:83] = False
        self.prepare()
        _, _, _, air = self.updated()
        self.assertTrue(air[25, 72, 52])
        self.assertFalse(air[25, 81, 81])

    def test_nasal_and_oral_air_survive_cleanup_together(self):
        patch, skin, inside, air = self.updated()
        extra = np.s_[10:13, 75:78, 60:63]
        air[extra] = True
        air[8, 55, 40] = True
        masks = {"Body": skin, "Air": air, "Trachea": np.zeros_like(air)}
        partition_voxels(masks.__getitem__, masks.__setitem__, list(masks),
                         ["Body", "Trachea", "Air"], inside, skin, fill_gaps=False,
                         air_minimum_size_voxels=5000, minimum_island_voxels=5000,
                         mouth_air=(extra, air[extra]), nasal_air=(patch.region, patch.air))
        self.assertTrue(masks["Air"][extra].all())
        self.assertTrue(masks["Air"][patch.region][patch.air].all())
        self.assertFalse(masks["Air"][8, 55, 40])

    def test_axis_flips_and_permutation(self):
        _, body, core, air = self.updated()
        def transform(mask):
            return mask[::-1, ::-1, :].transpose(2, 0, 1)
        self.ct, self.labels, self.skin, self.inside, self.support = map(
            transform, (self.ct, self.labels, self.skin, self.inside, self.support))
        self.matrix = np.array([[0, 0, 1], [-1, 0, 0], [0, -2.5, 0]])
        _, second_body, second_core, second_air = self.updated()
        for before, after in zip((body, core, air), (second_body, second_core, second_air)):
            np.testing.assert_array_equal(after, transform(before))

    def test_risky_or_ambiguous_candidates_leave_both_sides_unchanged(self):
        for case in ("single", "closed", "tissue", "uncertain", "support", "no_lips",
                     "oblique", "single_slice", "continuous", "shallow", "multiple",
                     "lateral_leak", "unsafe_depth", "truncated"):
            with self.subTest(case=case):
                self.setUp()
                if case == "single":
                    self.domain[self.right] = True
                elif case == "closed":
                    self.domain[self.left] = self.domain[self.right] = True
                elif case == "single_slice":
                    self.domain[25:28, 77:107, 53:75] = True
                elif case == "continuous":
                    self.domain[24:28, 77:107, 60:68] = False
                elif case == "shallow":
                    self.domain[24:28, 77:103, 53:75] = True
                elif case == "multiple":
                    self.domain[24:28, 80:107, 62:65] = False
                elif case == "lateral_leak":
                    self.domain[24:28, 80:107, 68:] = False
                elif case == "unsafe_depth":
                    self.domain[24:28, 12:100, 68:75] = False
                elif case == "truncated":
                    self.domain[27:, :, :] = False
                self.prepare()
                if case == "no_lips":
                    self.labels.fill(0)
                elif case == "oblique":
                    self.matrix[1, 2] = 0.3
                elif case == "support":
                    self.support[26, 97, 70] = True
                elif case == "tissue":
                    self.ct[26, 97, 70] = 80
                elif case == "uncertain":
                    self.ct[self.right] = -220
                before = self.skin.copy(), self.inside.copy()
                patch, reason = self.propose()
                self.assertIsNone(patch, case)
                self.assertTrue(reason)
                np.testing.assert_array_equal(self.skin, before[0])
                np.testing.assert_array_equal(self.inside, before[1])

