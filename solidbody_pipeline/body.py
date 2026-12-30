"""Body-mask operations used by the outer-body pipeline stage."""

import numpy as np
from scipy import ndimage as ndi
import base64
import zlib

from .parallel import ordered_map


def build_external_body_envelope(mask, spacing_xyz, close_radius_mm, update=None):
    """Seal narrow entrances before filling, so skin does not follow airways.

    Work in all three planes: axial hole filling alone leaves passages open
    through the nose/mouth. Union with each input slice preserves the existing
    body/back boundary. Padding prevents closing from eroding image edges.
    """
    spacing = np.asarray(spacing_xyz[::-1], dtype=float)
    if spacing.shape != (3,) or np.any(~np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("External envelope requires positive finite spacing.")
    if not np.isfinite(close_radius_mm) or close_radius_mm < 0:
        raise ValueError("External envelope closing radius must be nonnegative and finite.")
    envelope = np.asarray(mask, dtype=bool).copy()
    for axis, title in ((2, "sagittal"), (1, "coronal"), (0, "axial")):
        plane_spacing = np.delete(spacing, axis)
        extent = np.ceil(close_radius_mm / plane_spacing).astype(int)
        padding = tuple((int(n) + 1, int(n) + 1) for n in extent)
        slices = np.moveaxis(envelope, axis, 0)
        def seal(index):
            plane = slices[index]
            if not plane.any():
                return
            padded = np.pad(plane, padding)
            # Physical-radius closing with plane-sized distance buffers; avoid
            # large 3D kernels or whole-volume float distance maps at 0.5 mm.
            dilated = ndi.distance_transform_edt(~padded, sampling=plane_spacing) <= close_radius_mm
            closed = ndi.distance_transform_edt(dilated, sampling=plane_spacing) > close_radius_mm
            closed |= padded
            filled = ndi.binary_fill_holes(closed)
            slices[index] = filled[
                padding[0][0]:padding[0][0] + plane.shape[0],
                padding[1][0]:padding[1][0] + plane.shape[1],
            ]

        # Planes within an axis are disjoint. Finish the whole axis before
        # changing orientation, and keep all Qt callbacks on the main thread.
        scratch = 64 * int(np.prod(np.asarray(slices.shape[1:]) + 2 * (extent + 1)))
        for index, _ in enumerate(ordered_map(seal, range(len(slices)), limit=6, scratch_bytes=scratch)):
            if update and (index % 20 == 0 or index == len(slices) - 1):
                update("Sealing external body envelope: %s slice %d/%d..." % (title, index + 1, len(slices)))
    return ndi.binary_fill_holes(envelope)


def trim_exterior_air(envelope, ct, *, original_body=None, spacing_xyz=None):
    """Trim exterior air and optionally fit Auto-v2 to the pre-opening body."""
    if envelope.shape != ct.shape or envelope.ndim != 3:
        raise ValueError("Body and CT must share the same three-dimensional grid.")
    fitted = np.empty_like(envelope, dtype=bool)
    # Only follow low-HU voxels reachable from the outside in this axial
    # plane. Bound the search so an open nostril cannot drain a whole airway.
    # The CT intensity limit is independent of editable Air task settings.
    def trim(k):
        return ~ndi.binary_dilation(~envelope[k], mask=ct[k] <= -150, iterations=3)

    for k, plane in enumerate(ordered_map(trim, range(len(envelope)), limit=6)):
        fitted[k] = plane
    if original_body is not None:
        fitted = refine_auto_v2_surface(fitted, ct, original_body, spacing_xyz)
    # Remove fragments disconnected by trimming before the layer is extracted.
    fitted, count = largest_island(fitted)
    if not count:
        raise RuntimeError("No body remains after fitting the outer contour to the CT.")
    return fitted


def refine_auto_v2_surface(body, ct, original, spacing_xyz):
    """Fit short surface outliers using adjacent CT profiles in physical space.

    Only inspect the first hit from each side of each axial slice. Never
    smooth the thin shell itself or search along an internal cavity wall.
    All four passes read the same contour so corrections cannot accumulate.
    """
    spacing = np.asarray(spacing_xyz, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Surface fitting requires positive finite CT spacing.")
    spacing = spacing[::-1]
    if body.ndim != 3 or body.shape != ct.shape or body.shape != original.shape:
        raise ValueError("Surface fitting requires matching CT and body grids.")
    result = body.copy()
    for axis in (1, 2):
        step = spacing[axis]
        # Local median depth across adjacent rays and neighbouring sections.
        # Cap the stencil on finely resampled grids.
        dz, dw = spacing[0], spacing[3 - axis]
        kz, kw = min(3, int(3.5 / dz)), min(6, int(3.5 / dw))
        z, w = np.ogrid[-kz:kz+1, -kw:kw+1]
        window = (z * dz)**2 + (w * dw)**2 <= 3.5**2
        if window.sum() < 5 or step > 1.5:
            continue
        for direction in (1, -1):
            surface, image, source, output = (
                np.moveaxis(a, axis, -1)[..., ::direction] for a in (body, ct, original, result)
            )
            depth = surface.argmax(axis=-1).astype(np.int32)
            # Missing rays and scans clipped at the image boundary cannot
            # supply a deeper target for trimming or an anchor for growth.
            depth[depth == 0] = -1
            target = ndi.median_filter(depth, footprint=window, mode="nearest")
            delta = target - depth
            # Require a short peak or notch, not a slope, corner or step.
            isolated = np.zeros_like(depth, dtype=bool)
            for dim, radius in enumerate((kz, kw)):
                if radius == 0:
                    continue
                a, b = np.roll(depth, 1, axis=dim), np.roll(depth, -1, axis=dim)
                # The average of opposing rays follows a locally sloped
                # neck better than assuming both sides lie at one depth.
                agree = (a > 0) & (b > 0) & (np.abs(a + b - 2 * target) * step <= 3.0)
                agree &= (((a > depth) & (b > depth) & (delta > 0)) |
                          ((a <= depth) & (b <= depth) & (a + b <= 2 * depth - 2) & (delta < 0)))
                np.moveaxis(agree, dim, 0)[[0, -1]] = False
                isolated |= agree

            backing = max(2, int(np.ceil(2.0 / step)))
            eligible = isolated & (depth > 0) & (target > 0)
            reach = min(8, int(3.0 / step))
            eligible &= (np.abs(delta) <= reach) & (depth + reach + backing <= surface.shape[-1])
            k, j = np.nonzero(eligible)
            if not k.size:
                continue
            start, end = depth[k, j], target[k, j]
            # A correction must end on sustained tissue, never on an airway.
            index = (k[:, None], j[:, None], start[:, None] + np.arange(reach + backing))
            profile = image[index]
            tissue = surface[index] & (profile > -150)

            # Recover at most one lost voxel from the actual pre-opening body.
            d = start - 1
            restore = (end < start) & tissue[:, :backing].all(axis=1)
            restore &= source[k, j, d] & (image[k, j, d] > -150)
            output[k[restore], j[restore], d[restore]] = True

            # Seek the actual tissue transition near the median, without
            # cutting into continuous tissue to match the median exactly.
            gap = profile <= -500
            for n in range(1, reach + 1):
                if n == 1:
                    evidence = (profile[:, 0] > -150) & (profile[:, 0] <= -100)
                else:
                    # One uninterrupted gap following a layer up to 1.5 mm.
                    evidence = ~gap[:, 0] & gap[:, n - 1] & ((~gap[:, :n]).sum(axis=1) * step <= 1.5)
                    evidence &= ~(gap[:, :n-1] & ~gap[:, 1:n]).any(axis=1)
                    evidence &= (profile[:, :n] < 300).all(axis=1)
                remove = evidence & (end > start) & (np.abs(start + n - end) * step <= 1.5)
                remove &= tissue[:, n:n + backing].all(axis=1)
                output[k[remove, None], j[remove, None], start[remove, None] + np.arange(n)] = False
    removed = np.count_nonzero(body & ~result)
    recovered = np.count_nonzero(result & ~body)
    print("Auto-v2 CT surface fit before island cleanup: trimmed %d voxels, restored %d." %
          (removed, recovered), flush=True)
    return result


def smooth_mask_imprint(body, ct, original, spacing_xyz, sigma_mm):
    """Suppress repeating mesh ridges on the filled body, before shell extraction.

    Gaussian occupancy uses physical distances in all three axes. Sigma controls
    the scale of the ripples, independently of the 2.5 mm inward movement limit.
    Never filter a one-voxel skin label or modify the source CT.
    """
    spacing = np.asarray(spacing_xyz, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Mask smoothing requires positive finite CT spacing.")
    if body.ndim != 3 or body.shape != ct.shape or body.shape != original.shape:
        raise ValueError("Mask smoothing requires matching CT and body grids.")
    if not 0 <= sigma_mm <= 4:
        raise ValueError("Mask smoothing must be between 0 and 4 mm.")
    if not sigma_mm:
        return body
    spacing = spacing[::-1]
    sigma = sigma_mm / spacing
    # Match the filter radius across slabs. Nearest padding continues cropped
    # surfaces through the scan limits instead of rounding the cut ends.
    halo = int(3 * sigma[0] + 0.5)
    target = np.empty_like(body, dtype=bool)
    for first in range(0, len(body), 32):
        last = min(len(body), first + 32)
        lo, hi = max(0, first - halo), min(len(body), last + halo)
        occupancy = ndi.gaussian_filter(body[lo:hi], sigma, output=np.float32,
                                        mode="nearest", truncate=3.0)
        target[first:last] = occupancy[first-lo:last-lo] >= 0.52
        del occupancy

    # Only move a boundary towards an intact, CT-backed part of the smoothed
    # interior. Test opposite rays on the unchanged grid, never propagate a
    # change from one voxel to the next. This also protects thin projections.
    result = body.copy()
    for first in range(0, len(body), 32):
        block = slice(first, first + 32)
        points = np.array(np.nonzero(body[block] ^ target[block]))
        points[0] += first
        index = tuple(points)
        inside = body[index]
        recover = ~inside & original[index] & (ct[index] > -150)
        trim = inside & (ct[index] < 300)
        allowed = np.zeros(len(inside), dtype=bool)
        for axis, pitch in enumerate(spacing):
            depth = min(int(2.5 / pitch), body.shape[axis] - 1)
            if not depth:
                continue
            for sign in (-1, 1):
                outside = np.zeros_like(inside)
                supported = np.zeros_like(inside)
                clear = np.ones_like(inside)
                for n in range(1, depth + 1):
                    offset = sign * n
                    near = list(index)
                    near[axis] = np.clip(points[axis] + offset, 0, body.shape[axis] - 1)
                    near = tuple(near)
                    firm = body[near] & target[near] & (ct[near] > -150)
                    if n == 1 and pitch <= 1.5:
                        allowed |= recover & firm
                    supported |= firm
                    far = list(index)
                    far[axis] = np.clip(points[axis] - offset, 0, body.shape[axis] - 1)
                    far = tuple(far)
                    # Never peel a buried voxel through a retained dense edge.
                    outside |= clear & ~body[far]
                    clear &= ~target[far] & (ct[far] < 300)
                allowed |= trim & outside & supported
        result[index] = np.where(allowed, ~inside, inside)

    _protect_openings(body, result, spacing)
    if not _keep_surface_connected(body, result, target, ct, spacing):
        print("Mask smoothing skipped because the proposed contour split the body.", flush=True)
        return body
    print("Auto-v2 mask smoothing %.1f mm: %d contour voxels changed." %
          (sigma_mm, np.count_nonzero(body ^ result)), flush=True)
    return result


def _protect_openings(body, result, spacing):
    # Protect the rims of deep openings before the later lip and nostril
    # checks. A sharp depth jump between adjacent CT rays is unlike shallow
    # repeating mesh. Keep the original boundary on both sides of the rim.
    for axis in (1, 2):
        for sign in (-1, 1):
            before, after = (np.moveaxis(a, axis, -1)[..., ::sign] for a in (body, result))
            front = before.argmax(axis=-1).astype(np.int32)
            rim = np.zeros_like(front, dtype=bool)
            # Require a recess bounded on both sides. Silhouette tangents
            # can have large depth gradients without an actual opening.
            front[front == 0] = before.shape[-1]
            for dim, pitch in enumerate(spacing[[0, 3-axis]]):
                span = 2 * int(np.ceil(12 / pitch)) + 1
                level = ndi.grey_opening(front, size=(span, 1) if dim == 0 else (1, span), mode="nearest")
                rim |= (front < before.shape[-1]) & ((front - level) * spacing[axis] >= 6)
            # A single grazing ray through a mesh hole is insufficient.
            size = np.clip(np.ceil(3.0 / spacing[[0, 3-axis]]).astype(int), 2, 6)
            rim = ndi.binary_opening(rim, structure=np.ones(size, bool))
            widths = 2 * np.ceil(4.0 / spacing[[0, 3-axis]]).astype(int) + 1
            k, j = np.nonzero(ndi.maximum_filter(rim, size=widths))
            reach = int(2.5 / spacing[axis])
            for offset in range(-1, reach + 1):
                point = (k, j, np.clip(front[k, j] + offset, 0, before.shape[-1] - 1))
                after[point] = before[point]


def _keep_surface_connected(body, result, target, ct, spacing):
    # Rounding can leave individual ridge tips diagonally outside the
    # retained surface. Only remove tiny tips within the same movement limit.
    # Restore the local attachment instead for protected or larger pieces.
    islands, count = ndi.label(result)
    if count > 1:
        sizes = _component_sizes(islands, count)
        main = int(np.argmax(sizes[1:])) + 1
        padding = np.ceil(2.5 / spacing).astype(int) + 1
        for label, box in enumerate(ndi.find_objects(islands), 1):
            if label == main:
                continue
            region = tuple(slice(max(0, s.start - p), s.stop + p) for s, p in zip(box, padding))
            if sizes[label] * spacing.prod() <= 10:
                tip = islands[region] == label
                anchor = (islands[region] == main) & (ct[region] > -150) & target[region]
                if (anchor.any() and not target[region][tip].any() and (ct[region][tip] < 300).all()
                        and (ndi.distance_transform_edt(~anchor, sampling=spacing)[tip] <= 2.5).all()):
                    result[region][tip] = False
                    continue
            result[region] |= body[region]
        del islands
        return _restore_surface_links(body, result)
    return count == 1


def _component_sizes(labels, count):
    # Bound temporary int64 conversions on high-resolution volumes.
    sizes = np.zeros(count + 1, dtype=np.int64)
    for first in range(0, len(labels), 16):
        sizes += np.bincount(labels[first:first+16].ravel(), minlength=count + 1)
    return sizes


def _restore_surface_links(body, result):
    """Undo only cuts that leave detached tissue. Both masks use face connectivity."""
    # A fixed padding around a detached piece can end short of its attachment,
    # or restore part of another removed ridge. Re-check after that first pass.
    for local in (True, False):
        labels, count = ndi.label(result)
        if count <= 1:
            return count == 1
        main = int(np.argmax(_component_sizes(labels, count)[1:])) + 1
        # Only original material can serve as a bridge. Discard isolated
        # additions which have no connection to the input envelope.
        detached = (labels != main) & result
        result[detached] = body[detached]
        detached &= body
        allowed = body & (labels != main)
        del labels
        # First repair short breaks. For longer cuts, follow only the removed
        # material reachable from a detached piece, stopping at the main body.
        # The original body was reduced to one island before smoothing.
        repair = ndi.binary_dilation(detached, mask=allowed, iterations=2 if local else -1)
        restored = np.count_nonzero(repair & ~result)
        result |= repair
        print("Auto-v2 connectivity: detached components=%d, original voxels restored=%d." %
              (count - 1, restored), flush=True)
        del detached, allowed, repair
    return ndi.label(result)[1] == 1


def skin_neighborhood(spacing):
    # Faces cover thin tips. Edges bridge the stair steps on sloping surfaces.
    # A corner-only contact is half a voxel diagonal from the center. Reserve
    # it only within one fine voxel width, avoiding extra depth on thick slices.
    corner_distance = 0.5 * np.linalg.norm(spacing)
    connectivity = 3 if corner_distance <= spacing.min() else 2
    return ndi.generate_binary_structure(3, connectivity)


def create_fixed_voxel_skin_shell(solid_body_mask, layers=1, spacing_xyz=(1., 1., 1.)):
    """Reserve inward voxel layers with spacing-aware corner coverage."""
    if not isinstance(layers, (int, np.integer)) or isinstance(layers, bool) or layers < 1:
        raise ValueError("Skin layer count must be a positive integer.")
    body = np.asarray(solid_body_mask, dtype=bool)
    spacing = np.asarray(spacing_xyz, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Skin shell requires three positive finite voxel spacings.")
    # A cropped CT edge alone is not a skin surface.
    envelope = ndi.binary_fill_holes(fill_axial_holes(body))
    interior = ndi.binary_erosion(
        envelope, structure=skin_neighborhood(spacing),
        iterations=int(layers), border_value=1,
    )
    return body & ~interior


def create_outer_skin_shell(solid_body_mask, spacing_xyz, thickness_mm):
    """Dilate outward in physical millimeters, without consuming body voxels."""
    spacing_kji = np.asarray(spacing_xyz[::-1], dtype=np.float64)
    if spacing_kji.shape != (3,) or not np.all(np.isfinite(spacing_kji)) or np.any(spacing_kji <= 0):
        raise ValueError("Skin shell requires three positive finite voxel spacings.")
    if not np.isfinite(thickness_mm) or thickness_mm <= 0:
        raise ValueError("Skin shell thickness must be positive and finite.")
    extent = np.ceil(thickness_mm / spacing_kji).astype(int)
    k, j, i = np.ogrid[-extent[0]:extent[0] + 1, -extent[1]:extent[1] + 1, -extent[2]:extent[2] + 1]
    kernel = ((k * spacing_kji[0]) ** 2 + (j * spacing_kji[1]) ** 2
              + (i * spacing_kji[2]) ** 2 <= thickness_mm ** 2)
    return ndi.binary_dilation(solid_body_mask, structure=kernel, border_value=0) & ~solid_body_mask


def pack_body_envelope(mask):
    """Store the exact tissue envelope compactly for safe scene resumption."""
    return base64.b64encode(zlib.compress(np.packbits(mask, axis=None).tobytes())).decode("ascii")


def unpack_body_envelope(encoded, shape):
    """Restore an envelope, bounding decompression to the reference geometry."""
    if not encoded:
        raise RuntimeError("The saved skin has no reference body envelope; start a fresh result.")
    voxel_count = int(np.prod(shape))
    byte_count = (voxel_count + 7) // 8
    try:
        decoder = zlib.decompressobj()
        packed = decoder.decompress(base64.b64decode(encoded, validate=True), byte_count + 1)
        if len(packed) != byte_count or not decoder.eof or decoder.unused_data:
            raise ValueError("Saved envelope size differs from the reference grid")
        return np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=voxel_count).reshape(shape).astype(bool)
    except (ValueError, zlib.error) as exc:
        raise RuntimeError("Cannot restore the saved body envelope: %s" % exc) from exc


def create_manual_outer_body(ct, ijk_to_ras, hu_min, cut_depth_mm):
    """Create the thresholded, posterior-cut outer body used by the manual mode."""
    candidate = ct > hu_min
    body_mask, cut_plane_ras_y = posterior_cut_body(
        candidate, ijk_to_ras, cut_depth_mm
    )
    body_mask, component_count = largest_island(body_mask)
    if component_count == 0:
        raise RuntimeError("No body island remains after the posterior cut.")
    removed_mask = candidate & ~body_mask
    return body_mask, removed_mask, cut_plane_ras_y


def create_totalsegmentator_outer_body(
    slicer, volume, array_shape, update_progress, quality,
    higher_order_resampling=False, cpu_only=False,
):
    """Create an outer-body mask from TotalSegmentator's CT body task."""
    print(
        "TotalSegmentator body task input/reference volume: %s (%s)."
        % (volume.GetName(), volume.GetID())
    )
    update_progress("Creating the outer body with TotalSegmentator...")
    try:
        widget = slicer.modules.totalsegmentator.widgetRepresentation().self()
    except Exception as exc:
        raise RuntimeError(
            "TotalSegmentator is not available. Install and load its Slicer "
            "extension, then rerun. Details: %s" % exc
        )

    temp_name = slicer.mrmlScene.GenerateUniqueName("SolidBody_TotSeg_temp")

    temp_segmentation = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLSegmentationNode", temp_name
    )
    temp_segmentation.CreateDefaultDisplayNodes()
    temp_segmentation.SetReferenceImageGeometryParameterFromVolumeNode(volume)
    temp_segmentation.SetAttribute("SolidBody.TemporaryOwner", "TotalSegmentator body task")
    try:
        widget.ui.inputVolumeSelector.setCurrentNode(volume)
        task_index = widget.ui.taskComboBox.findData("body")
        if task_index < 0:
            raise RuntimeError(
                "This TotalSegmentator version does not provide the CT body task."
            )
        widget.ui.taskComboBox.setCurrentIndex(task_index)
        widget.ui.fastRadioButton.checked = quality == "fast"
        widget.ui.fasterRadioButton.checked = quality == "faster"
        widget.ui.higherOrderResamplingCheckBox.checked = higher_order_resampling
        widget.ui.outputSegmentationSelector.setCurrentNode(temp_segmentation)
        slicer.app.processEvents()
        getattr(update_progress, "check_cancelled", lambda: None)()
        previous_cpu = widget.ui.cpuCheckBox.checked
        try:
            widget.ui.cpuCheckBox.checked = cpu_only
            widget.onApplyButton()
        finally:
            widget.ui.cpuCheckBox.checked = previous_cpu
        slicer.app.processEvents()
        getattr(update_progress, "check_cancelled", lambda: None)()

        segmentation = temp_segmentation.GetSegmentation()
        trunk_ids = []
        extremity_ids = []
        whole_body_ids = []
        available_names = []
        for index in range(segmentation.GetNumberOfSegments()):
            segment_id = segmentation.GetNthSegmentID(index)
            name = segmentation.GetSegment(segment_id).GetName()
            available_names.append(name)
            key = name.strip().lower().replace(" ", "_")
            if key == "body_trunc":
                trunk_ids.append(segment_id)
            elif key in ("extremity", "extremities", "body_extremities"):
                extremity_ids.append(segment_id)
            elif key in ("body", "body_mask"):
                whole_body_ids.append(segment_id)

        if not trunk_ids and not whole_body_ids:
            raise RuntimeError(
                "TotalSegmentator returned no body_trunc/body segment. Returned: %s"
                % ", ".join(available_names)
            )

        body_mask = np.zeros(array_shape, dtype=bool)
        selected_ids = trunk_ids + extremity_ids
        if not trunk_ids:
            selected_ids = whole_body_ids
        for segment_id in selected_ids:
            segment_mask = slicer.util.arrayFromSegmentBinaryLabelmap(
                temp_segmentation, segment_id, volume
            )
            if segment_mask is not None:
                if segment_mask.shape != array_shape:
                    raise RuntimeError(
                        "TotalSegmentator body label geometry does not match the CT."
                    )
                body_mask |= segment_mask.astype(bool)

        if not np.any(body_mask):
            raise RuntimeError("The TotalSegmentator body mask is empty.")
        return body_mask
    finally:
        slicer.mrmlScene.RemoveNode(temp_segmentation)


def posterior_cut_body(candidate, ijk_to_ras, cut_depth_mm):
    """Cut the posterior slab from a threshold mask using the RAS Y axis."""
    if not np.any(candidate):
        raise RuntimeError(
            "No voxels exceed the threshold. Check that the selected volume is the CT."
        )

    posterior_y_min = np.inf
    for k in range(candidate.shape[0]):
        j_indices, i_indices = np.nonzero(candidate[k])
        if i_indices.size:
            ras_y = (
                ijk_to_ras.GetElement(1, 0) * i_indices
                + ijk_to_ras.GetElement(1, 1) * j_indices
                + ijk_to_ras.GetElement(1, 2) * k
                + ijk_to_ras.GetElement(1, 3)
            )
            posterior_y_min = min(posterior_y_min, float(ras_y.min()))

    cut_plane_ras_y = posterior_y_min + float(cut_depth_mm)
    body_mask = candidate.copy()
    i_grid = np.arange(candidate.shape[2], dtype=np.float32)[None, :]
    j_grid = np.arange(candidate.shape[1], dtype=np.float32)[:, None]
    for k in range(candidate.shape[0]):
        ras_y = (
            ijk_to_ras.GetElement(1, 0) * i_grid
            + ijk_to_ras.GetElement(1, 1) * j_grid
            + ijk_to_ras.GetElement(1, 2) * k
            + ijk_to_ras.GetElement(1, 3)
        )
        body_mask[k] &= ras_y >= cut_plane_ras_y

    if not np.any(body_mask):
        raise RuntimeError(
            "The posterior cut removed the whole threshold mask. Lower "
            "POSTERIOR_CUT_DEPTH_MM and rerun."
        )
    return body_mask, cut_plane_ras_y


def largest_island(mask):
    """Return a boolean mask containing only the largest connected island."""
    labels, component_count = ndi.label(mask)
    if component_count == 0:
        return np.zeros(mask.shape, dtype=bool), 0
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes)), component_count


def fill_axial_holes(mask):
    """Fill holes independently on each axial slice."""
    filled = np.empty(mask.shape, dtype=bool)
    for index, plane in enumerate(ordered_map(ndi.binary_fill_holes, mask, limit=6)):
        filled[index] = plane
    return filled


def fill_auto_v2_body(mask):
    """Fill enclosed acquired-slice cavities without morphological closing."""
    filled = largest_auto_v2_island(mask)
    filled = fill_axial_holes(filled)
    filled = ndi.binary_fill_holes(filled)
    return largest_auto_v2_island(filled)


def largest_auto_v2_island(mask):
    """Retain diagonal connections in thin Auto-v2 shell masks."""
    labels, count = ndi.label(mask, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if not count:
        raise RuntimeError("Auto-v2 produced an empty body or shell.")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(sizes.argmax())


def create_auto_v2_outer_body(ct, ijk_to_ras, hu_min, cut_depth_mm):
    """Keep the original posterior reference before filtering threshold islands."""
    candidate = ct > hu_min
    cut_mask, cut_plane = posterior_cut_body(candidate, ijk_to_ras, cut_depth_mm)
    body = largest_auto_v2_island(candidate) & cut_mask
    body = largest_auto_v2_island(body)
    return body, candidate & ~body, cut_plane
