"""Air-cavity mask generation for the Air/Fat pipeline stage."""

import numpy as np
from scipy import ndimage as ndi
from .parallel import ordered_map


def _fill_holes_per_slice(volume, closing_kernel=None):
    def process(index, slice_mask):
        if closing_kernel is not None:
            slice_mask = ndi.binary_closing(slice_mask, structure=closing_kernel)
        return ndi.binary_fill_holes(slice_mask)

    return _parallel_slices(volume, process)


def _parallel_slices(volume, process):
    """Process independent axial planes and keep their original order."""
    def apply(index):
        return process(index, volume[index])

    result = np.empty(volume.shape, dtype=bool)
    for index, plane in enumerate(ordered_map(apply, range(len(volume)))):
        result[index] = plane
    return result


def remove_small_components(mask, minimum_voxels, trachea_mask=None, preserve=None):
    """Filter face-connected components without erasing a nonempty class."""
    if minimum_voxels <= 1:
        return mask, 0, 0
    labels, count = ndi.label(mask, structure=ndi.generate_binary_structure(3, 1))
    if count <= 1:
        return mask, 0, 0
    sizes = np.bincount(labels.ravel())
    keep = sizes >= minimum_voxels
    keep[0] = False
    if keep[1:].all():
        return mask, 0, 0

    # Zero is background. Only voxels that survived clipping and priority
    # participate, so retaining an island cannot reclaim another label's voxels.
    if trachea_mask is None:
        if not keep.any():
            keep[1 + sizes[1:].argmax()] = True
    else:
        # Air and Trachea share connectivity, but each needs a surviving
        # component. Count the two classes within each combined island.
        trachea = np.bincount(labels[trachea_mask], minlength=count + 1)
        for counts in (trachea, sizes - trachea):
            if counts[1:].any() and not counts[keep].any():
                keep[1 + counts[1:].argmax()] = True

    if preserve is not None:
        # Protect a confirmed oral pocket even when disconnected from the airway.
        # Touch only components that survived priority and CT thresholding.
        region, selected = preserve
        keep[np.unique(labels[region][selected])] = True
        keep[0] = False
    removed = ~keep[1:]
    # Connectivity and survivor decisions are global. Only their application
    # to independent slabs can run concurrently without splitting islands.
    cleaned = np.empty_like(mask, dtype=bool)
    def filter_slab(start):
        cleaned[start:start + 8] = keep[labels[start:start + 8]]

    for _ in ordered_map(filter_slab, range(0, len(mask), 8), limit=6):
        pass
    return cleaned, int(removed.sum()), int(sizes[1:][removed].sum())


def remove_small_air_islands(air_mask, minimum_voxels, trachea_mask=None, preserve=None):
    """Apply the airway-specific cutoff with the same class protection."""
    if not isinstance(minimum_voxels, (int, np.integer)) or minimum_voxels < 0:
        raise ValueError("Air minimum island size must be a nonnegative integer.")
    return remove_small_components(air_mask, minimum_voxels, trachea_mask, preserve=preserve)


def create_air_mask(
    ct,
    solid_body_mask,
    occupied_mask,
    trachea_air_mask,
    ijk_to_ras,
    spacing_xyz,
    max_hu,
    padding_mm,
    opening_close_mm,
    length_from_top_mm,
    skin_mask=None,
):
    """Build the CT-derived Air cavity and combine it with the trachea label."""
    radius_mm = max(0.0, float(padding_mm))
    # The caller already reserved skin. By default do no second erosion
    # or per-slice closing, so a cavity can abut the inner skin surface.
    safe_body_interior = solid_body_mask
    if radius_mm > 0:
        spacing_kji = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
        extent = tuple(
            int(np.ceil(radius_mm / axis_spacing)) for axis_spacing in spacing_kji
        )
        kk, jj, ii = np.ogrid[
            -extent[0]:extent[0] + 1,
            -extent[1]:extent[1] + 1,
            -extent[2]:extent[2] + 1,
        ]
        air_kernel = (
            (kk * spacing_kji[0]) ** 2
            + (jj * spacing_kji[1]) ** 2
            + (ii * spacing_kji[2]) ** 2
            <= radius_mm ** 2
        )

        close_radius = max(0.0, float(opening_close_mm))
        extent_j = int(np.ceil(close_radius / spacing_xyz[1]))
        extent_i = int(np.ceil(close_radius / spacing_xyz[0]))
        close_j, close_i = np.ogrid[
            -extent_j:extent_j + 1,
            -extent_i:extent_i + 1,
        ]
        closing_kernel = (
            (close_j * spacing_xyz[1]) ** 2
            + (close_i * spacing_xyz[0]) ** 2
            <= close_radius ** 2
        )
        air_envelope = _fill_holes_per_slice(solid_body_mask, closing_kernel)
        safe_body_interior = ndi.binary_erosion(air_envelope, structure=air_kernel)
    air_mask = (ct <= max_hu) & safe_body_interior

    i_grid = np.arange(ct.shape[2], dtype=np.float32)[None, :]
    j_grid = np.arange(ct.shape[1], dtype=np.float32)[:, None]
    body_superior_z = -np.inf
    for slice_index in range(solid_body_mask.shape[0]):
        # Preserve the physical height cutoff relative to the top of the head.
        plane = solid_body_mask[slice_index]
        if skin_mask is not None:
            plane = plane | skin_mask[slice_index]
        body_j, body_i = np.nonzero(plane)
        if body_i.size:
            body_z = (
                ijk_to_ras.GetElement(2, 0) * body_i
                + ijk_to_ras.GetElement(2, 1) * body_j
                + ijk_to_ras.GetElement(2, 2) * slice_index
                + ijk_to_ras.GetElement(2, 3)
            )
            body_superior_z = max(body_superior_z, float(body_z.max()))
    inferior_cutoff_z = body_superior_z - float(length_from_top_mm)
    z_row = (
        ijk_to_ras.GetElement(2, 0) * i_grid
        + ijk_to_ras.GetElement(2, 1) * j_grid
    )
    z_step, z_origin = ijk_to_ras.GetElement(2, 2), ijk_to_ras.GetElement(2, 3)
    def clip_to_height(slice_index, slice_mask):
        slice_z = z_row + z_step * slice_index + z_origin
        return slice_mask & (slice_z >= inferior_cutoff_z)
    air_mask = _parallel_slices(air_mask, clip_to_height)

    # Preserve every HU-based Air candidate inside the selected height region,
    # even when nasal/oral cavities are disconnected from the trachea. Add the
    # TotalSegmentator trachea independently so it continues below the cutoff.
    # Lateral corridor trimming and final island cleanup remove side pockets.
    air_mask |= trachea_air_mask
    air_mask &= solid_body_mask
    air_mask &= ~occupied_mask
    _, island_count = ndi.label(air_mask, structure=ndi.generate_binary_structure(3, 1))
    return air_mask, island_count


def trim_lateral_air(air_mask, solid_body_mask, ijk_to_ras, margin_mm,
                     seed_mask=None, max_seed_distance_mm=None):
    """Keep Air inside a directional clearance along patient left/right."""
    if margin_mm <= 0:
        return air_mask
    linear = np.array([
        [ijk_to_ras.GetElement(row, col) for col in range(3)]
        for row in range(3)
    ])
    direction_kji = np.linalg.solve(linear, [1.0, 0.0, 0.0])[::-1]
    # Sample the RAS X line densely enough to visit neighboring grid voxels.
    samples = int(np.ceil(2 * margin_mm * np.max(np.abs(direction_kji))))
    distances = np.linspace(-margin_mm, margin_mm, 2 * samples + 1)
    offsets = np.rint(distances[:, None] * direction_kji).astype(int)
    extent = np.max(np.abs(offsets), axis=0)
    footprint = np.zeros(tuple(2 * extent + 1), dtype=bool)
    footprint[tuple((offsets + extent).T)] = True
    interior = ndi.binary_erosion(solid_body_mask, structure=footprint)
    trimmed = air_mask & interior
    if seed_mask is None or max_seed_distance_mm is None or max_seed_distance_mm <= 0:
        return trimmed

    # Keep threshold-derived air near the central airway seed. This removes
    # lateral shoulder pockets that happen to have air-like HU values.
    seed_indices = np.nonzero(seed_mask)
    if len(seed_indices[0]) == 0:
        return trimmed
    seed_i = seed_indices[2].astype(np.float32)
    seed_j = seed_indices[1].astype(np.float32)
    seed_k = seed_indices[0].astype(np.float32)
    center_x = float(np.median(
        ijk_to_ras.GetElement(0, 0) * seed_i
        + ijk_to_ras.GetElement(0, 1) * seed_j
        + ijk_to_ras.GetElement(0, 2) * seed_k
        + ijk_to_ras.GetElement(0, 3)
    ))
    i_grid = np.arange(air_mask.shape[2], dtype=np.float32)[None, :]
    j_grid = np.arange(air_mask.shape[1], dtype=np.float32)[:, None]
    x_origin = ijk_to_ras.GetElement(0, 3)
    def corridor_slice(k, slice_mask):
        x = linear[0, 0] * i_grid + linear[0, 1] * j_grid + linear[0, 2] * k + x_origin
        return np.abs(x - center_x) <= float(max_seed_distance_mm)
    corridor = _parallel_slices(air_mask, corridor_slice)
    safe_air = trimmed & corridor
    # Fill enclosed gaps inside the selected central cavity region slice by
    # slice, so partially thresholded sinus/oral/nasal cavities are complete.
    safe_air = _fill_holes_per_slice(safe_air)
    return safe_air & solid_body_mask


def create_fat_mask(solid_body_mask, occupied_mask):
    """Assign the unoccupied part of the solid body envelope to Fat."""
    return solid_body_mask & ~occupied_mask
