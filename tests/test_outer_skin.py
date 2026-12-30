"""Check inward skin, the legacy millimeter utility and envelope restoration."""

import unittest


class OuterSkinTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
            from solidbody_pipeline import body
        except ImportError:
            self.skipTest("Run with PythonSlicer for NumPy/SciPy")
        self.np, self.body = np, body

    def test_skin_is_outside_and_does_not_consume_body_voxels(self):
        mask = self.np.zeros((15, 15, 15), dtype=bool)
        mask[5:10, 5:10, 5:10] = True
        original = mask.copy()
        shell = self.body.create_outer_skin_shell(mask, (1, 1, 1), 3)
        self.assertTrue(shell.any())
        self.assertFalse((shell & mask).any())
        self.assertTrue(shell[7, 7, 2])
        self.assertFalse(shell[7, 7, 1])
        self.np.testing.assert_array_equal(mask, original)

    def test_physical_thickness_for_native_1mm_and_half_mm_grids(self):
        mask = self.np.zeros((31, 31, 31), dtype=bool)
        mask[15, 15, 15] = True
        for spacing, reach_x, reach_z in (((1.101562, 1.101562, 2.5), 2, 1),
                                        ((1, 1, 1), 3, 3), ((0.5, 0.5, 0.5), 6, 6)):
            with self.subTest(spacing=spacing):
                shell = self.body.create_outer_skin_shell(mask, spacing, 3)
                self.assertFalse(shell[15, 15, 15])
                self.assertTrue(shell[15, 15, 15 + reach_x])
                self.assertFalse(shell[15, 15, 16 + reach_x])
                self.assertTrue(shell[15 + reach_z, 15, 15])
                self.assertFalse(shell[16 + reach_z, 15, 15])

    def test_saved_envelope_roundtrip_when_shell_is_clipped_by_image_edges(self):
        mask = self.np.zeros((7, 9, 11), dtype=bool)
        mask[:5, :6, :7] = True
        encoded = self.body.pack_body_envelope(mask)
        restored = self.body.unpack_body_envelope(encoded, mask.shape)
        self.np.testing.assert_array_equal(restored, mask)
        self.assertEqual(restored.dtype, bool)
        with self.assertRaises(RuntimeError):
            self.body.unpack_body_envelope(encoded, (1, 2, 3))
        with self.assertRaises(RuntimeError):
            self.body.unpack_body_envelope("invalid", mask.shape)

    def test_invalid_thickness_and_spacing_are_rejected(self):
        mask = self.np.zeros((5, 5, 5), dtype=bool)
        for spacing, thickness in (((1, 1, 0), 3), ((1, 1, 1), 0), ((1, 1, 1), float("nan"))):
            with self.assertRaises(ValueError):
                self.body.create_outer_skin_shell(mask, spacing, thickness)

    def test_fixed_voxel_layer_is_exactly_one_inner_ring(self):
        mask = self.np.zeros((15, 15, 15), dtype=bool)
        mask[5:10, 5:10, 5:10] = True
        original = mask.copy()
        for layers in (1, 2):
            shell = self.body.create_fixed_voxel_skin_shell(mask, layers)
            expected = mask.copy()
            expected[5+layers:10-layers, 5+layers:10-layers, 5+layers:10-layers] = False
            self.np.testing.assert_array_equal(shell, expected)
            self.np.testing.assert_array_equal(mask, original)

    def test_sloping_shell_is_face_connected_for_surface_generation(self):
        from scipy import ndimage as ndi
        z, y, x = self.np.ogrid[-18:19, -23:24, -26:27]
        mask = (z / 16)**2 + (y / 21)**2 + (x / 24)**2 <= 1
        skin = self.body.create_fixed_voxel_skin_shell(mask)
        self.assertEqual(ndi.label(skin)[1], 1)
        self.np.testing.assert_array_equal(ndi.binary_fill_holes(skin), mask)
        self.assertFalse((skin & ~mask).any())

    def test_thick_slices_release_corner_only_voxels_without_opening_the_shell(self):
        from scipy import ndimage as ndi
        z, y, x = self.np.ogrid[-12:13, -24:25, -24:25]
        mask = (z / 10)**2 + (y / 20)**2 + (x / 20)**2 <= 1
        old = mask & ~ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(3, 3))
        skin = self.body.create_fixed_voxel_skin_shell(mask, spacing_xyz=(1.16, 1.16, 2.5))
        self.assertLess(skin.sum(), old.sum())
        self.assertFalse((skin & ~old).any())
        self.assertEqual(ndi.label(skin)[1], 1)
        edges = ndi.generate_binary_structure(3, 2)
        self.np.testing.assert_array_equal(ndi.binary_fill_holes(skin, structure=edges), mask)
        self.assertTrue(skin[2, 24, 24])  # One-voxel tip.
        self.assertTrue(skin[3, 24, 24])  # Edge contact supports the tip.
        self.assertTrue(old[4, 17, 21])
        self.assertFalse(skin[4, 17, 21])  # Only a distant corner touches air.
        isotropic = self.body.create_fixed_voxel_skin_shell(mask, spacing_xyz=(1, 1, 1))
        self.np.testing.assert_array_equal(isotropic, old)

    def test_spacing_preserves_layer_count_on_flat_surfaces_and_cropped_ends(self):
        mask = self.np.zeros((9, 15, 15), dtype=bool)
        mask[:, 2:13, 2:13] = True
        expected = mask.copy()
        expected[:, 4:11, 4:11] = False
        skin = self.body.create_fixed_voxel_skin_shell(mask, 2, (1, 1, 3))
        self.np.testing.assert_array_equal(skin, expected)

    def test_inner_skin_rejects_invalid_spacing(self):
        mask = self.np.ones((3, 3, 3), dtype=bool)
        for spacing in ((1, 1), (1, 1, 0), (1, -1, 1), (1, 1, float("nan")), (1, 1, float("inf"))):
            with self.assertRaises(ValueError):
                self.body.create_fixed_voxel_skin_shell(mask, spacing_xyz=spacing)

    def test_trim_overhang_preserves_enclosed_air_and_stops_at_tissue(self):
        envelope = self.np.zeros((9, 17, 23), dtype=bool)
        envelope[1:-1, 1:-1, 1:-1] = True
        ct = self.np.where(envelope, 40, -1000)
        ct[:, 4:13, 1:3] = -700
        ct[:, 6:11, 4:10] = -950
        original = ct.copy()
        fitted = self.body.trim_exterior_air(envelope, ct)
        self.assertFalse(fitted[:, 4:13, 1:3].any())
        self.assertTrue(fitted[1:-1, 4:13, 3:10].all())
        self.assertFalse((fitted & ~envelope).any())
        self.np.testing.assert_array_equal(ct, original)
        skin = self.body.create_fixed_voxel_skin_shell(fitted)
        self.assertTrue(skin[4, 8, 3])
        self.assertFalse(skin[4, 8, 4])

    def test_trim_cannot_drain_open_airway(self):
        envelope = self.np.zeros((7, 21, 21), dtype=bool)
        envelope[1:-1, 1:-1, 1:-1] = True
        ct = self.np.where(envelope, 0, -1000)
        ct[3, 10, 1:15] = -950
        fitted = self.body.trim_exterior_air(envelope, ct)
        self.assertTrue(fitted[3, 10, 4:15].all())
        self.assertFalse(fitted[3, 10, 1:4].any())

    def test_surface_fit_corrects_short_steps_from_all_four_sides(self):
        np = self.np
        expected = np.zeros((13, 48, 48), bool)
        expected[:, 8:40, 8:40] = True
        ct = np.where(expected, 20, -1000).astype(np.int16)
        body = expected.copy()
        # An external strip, then a clear gap, then the actual skin.
        body[3, 5:8, 16:33] = True
        ct[3, 5, 16:33] = 75
        # A weak one-pixel peak and a shallow notch over genuine tissue.
        body[6, 7, 16:33] = True
        ct[6, 7, 16:33] = -125
        body[9, 8, 16:33] = False
        original_ct = ct.copy()
        for rotation in range(4):
            def rotate(a):
                return np.rot90(a, rotation, axes=(1, 2))
            result = self.body.refine_auto_v2_surface(
                rotate(body), rotate(ct), rotate(ct > -240), (.921875, .921875, 2.5))
            np.testing.assert_array_equal(result, rotate(expected))
        np.testing.assert_array_equal(ct, original_ct)
        self.assertTrue(body[3, 5, 18])

    def test_surface_fit_protects_real_skin_cavities_and_air(self):
        np = self.np
        mask = np.zeros((15, 40, 44), bool)
        mask[:, 8:33, 7:36] = True
        mask[5, 7, 15:26] = True  # continuous tissue, no separating gap
        mask[9, 8, 15:26] = False  # real air notch
        mask[11, 8, 15:26] = False  # material excluded by the bed cut
        ct = np.where(mask, 10, -1000)
        ct[11, 8, 15:26] = 100
        ct[3:13, 16:23, 18:24] = -980
        result = self.body.refine_auto_v2_surface(mask, ct, mask, (1, 1, 2.5))
        np.testing.assert_array_equal(result, mask)

    def test_surface_fit_respects_physical_depth_and_slice_spacing(self):
        np = self.np
        mask = np.zeros((13, 48, 48), bool)
        mask[:, 8:40, 8:40] = True
        mask[6, 5:8, 12:36] = True
        ct = np.where(mask, 40, -1000)
        ct[6, 6:8, 12:36] = -950
        for spacing in [(1, 1.25, 2.5), (1, 1, 6)]:
            result = self.body.refine_auto_v2_surface(mask, ct, ct > -240, spacing)
            np.testing.assert_array_equal(result, mask)

    def test_trim_with_surface_fit_does_not_extend_airway_cut_or_remove_bone(self):
        np = self.np
        mask = np.zeros((15, 40, 44), bool)
        mask[:, 6:33, 7:36] = True
        mask[2, 4:6, 14:29] = True
        ct = np.where(mask, 10, -1000)
        ct[2, 4, 14:29] = 780
        ct[2, 5, 14:29] = -900
        ct[8, 6:11, 14:29] = -950
        before = self.body.trim_exterior_air(mask, ct)
        after = self.body.trim_exterior_air(mask, ct, original_body=ct > -240, spacing_xyz=(1, 1, 2.5))
        np.testing.assert_array_equal(after, before)

    def test_surface_fit_reduces_error_on_a_curved_neck(self):
        np = self.np
        z, y, x = np.ogrid[:45, :96, :96]
        expected = ((x - 48) / 32)**2 + ((y - 48) / (32 + 5 * np.cos(z / 7)))**2 <= 1
        mask = expected.copy()
        ct = np.where(expected, 20, -1000)
        for k in range(3, 42, 6):
            for i in range(36, 61):
                edge = expected[k, :, i].argmax()
                mask[k, edge-3:edge, i] = True
                ct[k, edge-3, i] = 75
                mask[k+2, expected[k+2, :, i].argmax(), i] = False
        before = self.body.trim_exterior_air(mask, ct)
        after = self.body.trim_exterior_air(mask, ct, original_body=ct > -240,
                                             spacing_xyz=(.921875, .921875, 2.5))
        self.assertLess((after & ~expected).sum(), (before & ~expected).sum())
        self.assertLess((expected & ~after).sum(), (expected & ~before).sum())
        self.assertFalse(((after ^ before) & (before == expected)).any())
        self.assertTrue(after[:, 48, 48].all())

    def test_repeating_mask_ridges_with_and_without_a_visible_gap(self):
        np = self.np
        from scipy import ndimage as ndi
        z, y, x = np.ogrid[:68, :112, :112]
        radius = 36 + 4 * np.cos(z / 13.)
        angle = np.arctan2(y - 56, x - 56) * 36
        mesh = np.cos(angle * .89 + z * 1.3) + np.cos(angle * .89 - z * 1.3) > .35
        for pitch in (.921875, 1.111328):
            spacing = (pitch, pitch, 2.5)
            distance = pitch * np.hypot(x - 56, y - 56)
            truth = distance <= radius
            candidate = distance <= radius + mesh * 1.9
            for gap in (0, .65):
                ct = np.where(truth | (candidate & (distance >= radius + gap)), 40, -1000)
                original = ct.copy()
                fitted = self.body.smooth_mask_imprint(candidate, ct, candidate, spacing, 2.5)
                self.assertLess((fitted & ~truth).sum(), 0.6 * (candidate & ~truth).sum())
                self.assertLess((truth & ~fitted).sum(), .01 * truth.sum())
                self.assertEqual(ndi.label(fitted)[1], 1)
                self.assertTrue(fitted[:, 56, 56].all())
                np.testing.assert_array_equal(original, ct)
                np.testing.assert_array_equal(candidate, distance <= radius + mesh * 1.9)

    def test_mask_smoothing_preserves_air_gaps_and_dense_edges(self):
        np = self.np
        body = np.zeros((38, 64, 64), bool)
        body[:, 8:56, 8:56] = True
        body[15:23, :24, 28:36] = False
        body[31:34, 6:8, 21:42] = True
        ct = np.where(body, 5, -1000)
        ct[31:34, 6:8, 21:42] = 800
        ct[:, 30:35, 26:39] = -900
        fitted = self.body.smooth_mask_imprint(body, ct, body, (1, 1, 2.5), 3)
        self.assertFalse(fitted[15:23, :24, 28:36].any())
        self.assertTrue(fitted[31:34, 6:8, 21:42].all())
        self.assertTrue(fitted[:, 30:35, 26:39].all())

    def test_split_contour_repairs_local_bridge_without_undoing_other_smoothing(self):
        np = self.np
        from scipy import ndimage as ndi
        # The old padded repair left a gap on this long narrow attachment.
        body = np.zeros((12, 20, 54), dtype=bool)
        body[2:10, 3:17, 2:19] = True
        body[6, 10, 19:41] = True
        body[4:8, 8:12, 41:46] = True
        proposed = body.copy()
        proposed[6, 10, 19:41] = False
        proposed[5:7, 3, 8:14] = False
        target = proposed.copy()
        self.assertTrue(self.body._keep_surface_connected(
            body, proposed, target, np.where(body, 20, -1000), np.array([2.5, 1.25, 1.25])))
        self.assertEqual(ndi.label(proposed)[1], 1)
        self.assertTrue(proposed[6, 10, 19:41].all())
        self.assertFalse(proposed[5:7, 3, 8:14].any())
        self.assertFalse((proposed & ~body).any())

    def test_local_link_repair_never_bridges_background_or_retains_floating_additions(self):
        np = self.np
        mask = np.zeros((6, 12, 30), bool)
        mask[2:4, 2:10, 2:20] = True
        result = mask.copy()
        result[3, 6, 25] = True
        self.assertTrue(self.body._restore_surface_links(mask, result))
        np.testing.assert_array_equal(result, mask)
        mask[3, 6, 25] = True
        result = mask.copy()
        self.assertFalse(self.body._restore_surface_links(mask, result))
        np.testing.assert_array_equal(result, mask)

    def test_mask_smoothing_zero_is_exact_and_invalid_inputs_fail(self):
        mask = self.np.ones((8, 16, 16), bool)
        fit = self.body.smooth_mask_imprint
        self.assertIs(fit(mask, mask, mask, (1, 1, 2), 0), mask)
        for sigma in (-1, 5, float("nan")):
            with self.assertRaises(ValueError):
                fit(mask, mask, mask, (1, 1, 2), sigma)
        with self.assertRaises(ValueError):
            fit(mask, mask, mask, (0, 1, 2), 2.5)

    def test_cropped_scan_does_not_turn_the_entire_end_slice_into_skin(self):
        mask = self.np.zeros((8, 9, 9), dtype=bool)
        mask[:, 1:8, 1:8] = True
        skin = self.body.create_fixed_voxel_skin_shell(mask)
        self.assertFalse(skin[:, 4, 4].any())
        self.assertTrue(skin[:, 1, 4].all())

    def test_air_reaches_inner_edge_but_cannot_claim_skin_or_background(self):
        from solidbody_pipeline.air_fat import create_air_mask
        from solidbody_pipeline import config
        from unittest.mock import Mock, patch
        mask = self.np.zeros((9, 13, 13), dtype=bool)
        mask[1:7, 1:12, 1:12] = True
        mask[7, 6, 6] = True  # One-voxel tip.
        skin = self.body.create_fixed_voxel_skin_shell(mask)
        self.assertTrue(skin[7, 6, 6])
        interior = mask & ~skin
        ct = self.np.full(mask.shape, -1000, dtype=self.np.int16)
        ct[4, 6, 6] = 80
        occupied = self.np.zeros_like(mask)
        occupied[4, 6, 7] = True
        trachea = self.np.zeros_like(mask)
        trachea[4, 6, 0:8] = True
        transform = Mock()
        transform.GetElement.side_effect = lambda i, j: 2.5 if i == j else 0
        with patch("solidbody_pipeline.air_fat.ndi.binary_erosion", side_effect=AssertionError):
            air, _ = create_air_mask(ct, interior, occupied, trachea, transform,
                (1, 1, 2.5), config.AIR_MAX_HU, config.AIR_PADDING_MM,
                config.AIR_OPENING_CLOSE_MM, config.AIR_LENGTH_FROM_TOP_MM, skin_mask=skin)
        self.np.testing.assert_array_equal(air, interior & ~occupied)
        self.assertTrue(air[4, 6, 2])
        self.assertFalse((air & skin).any())
        self.assertFalse((air & ~mask).any())

    def test_fixed_layer_does_not_line_an_internal_cavity(self):
        mask = self.np.zeros((15, 15, 15), dtype=bool)
        mask[3:12, 3:12, 3:12] = True
        mask[6:9, 6:9, 6:9] = False
        shell = self.body.create_fixed_voxel_skin_shell(mask, 1)
        self.assertFalse(shell[6:9, 6:9, 6:9].any())
        self.assertTrue(shell[3, 7, 7])
        self.assertFalse(shell[5, 7, 7])

    def test_posterior_face_is_covered_and_shell_encloses_body(self):
        mask = self.np.zeros((15, 15, 15), dtype=bool)
        mask[5:10, 5:10, 5:10] = True
        shell = self.body.create_fixed_voxel_skin_shell(mask, 1)
        self.assertTrue(shell[5:10, 5, 5:10].all())
        self.assertTrue(shell[7, 7, 9])
        self.assertTrue(shell[5, 7, 7])
        from scipy import ndimage as ndi
        enclosed = ndi.binary_fill_holes(shell)
        self.np.testing.assert_array_equal(enclosed, mask)

    def test_closed_one_voxel_skin_for_tapered_body_without_back_opening(self):
        mask = self.np.zeros((25, 25, 25), dtype=bool)
        for k in range(5, 20):
            half_width = 3 + (k - 5) // 4
            mask[k, 7:18, 12 - half_width:13 + half_width] = True
        shell = self.body.create_fixed_voxel_skin_shell(mask, 1)
        from scipy import ndimage as ndi
        self.np.testing.assert_array_equal(ndi.binary_fill_holes(shell), mask)
        self.assertTrue(shell[5:20, 7, 12].all())
        self.assertFalse(shell[5:20, 6, 12].any())

    def test_voxel_layer_count_validation(self):
        mask = self.np.zeros((3, 3, 3), dtype=bool)
        for layers in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                self.body.create_fixed_voxel_skin_shell(mask, layers)

    def test_open_mouth_passage_is_sealed_before_skin_generation(self):
        for axis in range(3):
            with self.subTest(axis=axis):
                mask = self.np.zeros((41, 41, 41), dtype=bool)
                mask[5:36, 5:36, 5:36] = True
                mask[12:29, 12:29, 12:29] = False
                mask[18:23, :14, 18:23] = False
                mask = self.np.swapaxes(mask, 1, axis)
                before = mask.copy()
                envelope = self.body.build_external_body_envelope(mask, (1, 1, 1), 4.0)
                shell = self.body.create_fixed_voxel_skin_shell(envelope, 1)
                self.assertTrue(envelope[12:29, 12:29, 12:29].all())
                self.assertFalse(shell[12:29, 12:29, 12:29].any())
                self.assertFalse((mask & ~envelope).any())
                self.np.testing.assert_array_equal(mask, before)
                from scipy import ndimage as ndi
                self.np.testing.assert_array_equal(ndi.binary_fill_holes(shell), envelope)

    def test_envelope_preserves_back_and_voxels_at_ct_edges(self):
        mask = self.np.zeros((15, 15, 15), dtype=bool)
        mask[:12, :13, :11] = True
        envelope = self.body.build_external_body_envelope(mask, (1.101562, 1.101562, 2.5), 4.0)
        self.assertFalse((mask & ~envelope).any())
        self.assertTrue(envelope[0, 0, 0])
        empty = self.body.build_external_body_envelope(self.np.zeros_like(mask), (1, 1, 1), 4.0)
        self.assertFalse(empty.any())


if __name__ == "__main__":
    unittest.main()
