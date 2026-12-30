"""Localized mouth and nostril closure on the native CT grid, with no MRML writes."""

from typing import NamedTuple

import numpy as np
from scipy import ndimage as ndi
from .nasal import NO_PAIR, nasal_target
from .body import pack_body_envelope, skin_neighborhood, unpack_body_envelope


class ClosurePatch(NamedTuple):
    region: tuple          # KJI slices into the original CT
    virtual: np.ndarray    # synthetic part of Body
    air: np.ndarray        # low-HU voxels released to Air
    skin: np.ndarray
    interior: np.ndarray
    kind: str

    def record(self):
        return dict(self.summary(), virtualBodyBits=pack_body_envelope(self.virtual),
                    **{self.kind + "AirBits": pack_body_envelope(self.air)})

    def summary(self):
        return {
            "version": 1, "status": "applied",
            "boundsKJI": [[int(s.start), int(s.stop)] for s in self.region],
            "virtualBodyVoxels": int(self.virtual.sum()),
            self.kind + "AirVoxels": int(self.air.sum()),
        }


def saved_air(record, skin, interior, kind="mouth"):
    """Recover only the validated local reference when rerunning Air."""
    bounds = record["boundsKJI"]
    if (record.get("version") != 1 or len(bounds) != 3 or
            any(not 0 <= a < b <= n for (a, b), n in zip(bounds, skin.shape))):
        raise ValueError("Invalid facial closure reference grid.")
    region = tuple(slice(a, b) for a, b in bounds)
    shape = skin[region].shape
    if np.prod(shape) > 8_000_000:
        raise ValueError("Facial closure reference exceeds the local region limit.")
    virtual = unpack_body_envelope(record["virtualBodyBits"], shape)
    air = unpack_body_envelope(record[kind + "AirBits"], shape)
    if (virtual.sum() != record["virtualBodyVoxels"] or air.sum() != record[kind + "AirVoxels"]
            or not skin[region][virtual].all() or not interior[region][air].all()):
        raise ValueError("Facial closure no longer matches the saved Body.")
    return region, air


def locate_lips(labels, lip_code):
    """Find a reliable landmark once, preserving separate upper and lower lips."""
    box = ndi.find_objects(labels, max_label=lip_code)[lip_code - 1]
    if box is None:
        return None
    # Never allocate a second full-size integer CT. Retain the existing
    # truncation and dispersion guards on very large or clipped predictions.
    if (any(s.start < 2 or s.stop > n - 2 for s, n in zip(box, labels.shape))
            or np.prod([s.stop - s.start for s in box]) > 8_000_000):
        return box
    components, count = ndi.label(labels[box] == lip_code, structure=np.ones((3, 3, 3), bool))
    if count == 1:
        return box
    sizes = np.bincount(components.ravel())[1:]
    # Ignore fragments below 2.5% of the largest component only if
    # together they account for at most 5% of the raw prediction.
    small = sizes * 40 < sizes.max()
    if not small.any() or sizes[small].sum() * 20 > sizes.sum():
        return box
    parts = [part for part, discard in zip(ndi.find_objects(components), small) if not discard]
    return tuple(slice(offset.start + min(p[i].start for p in parts),
                       offset.start + max(p[i].stop for p in parts))
                 for i, offset in enumerate(box))


def propose_closure(labels, lip_code, ct, skin, interior, support, ijk_to_ras, air_hu,
                    *, kind="mouth", lip_bounds=None):
    """Return a local change or a review reason. Never edit the input arrays.

    Distances below are conservative engineering guards in mm, not estimates
    of tissue thickness. A virtual surface only spans CT air bracketed by
    supported tissue margins. It cannot remove existing interior voxels.
    """
    if ct.ndim != 3 or any(m.shape != ct.shape for m in (labels, skin, interior, support)):
        return None, "inconsistent reference grids"
    # Work in increasing superior, anterior, right directions, regardless
    # of storage order. Avoid interpolating an oblique acquisition.
    linear = np.asarray(ijk_to_ras, dtype=float)[:3, :3][::-1, ::-1]
    spacing = np.linalg.norm(linear, axis=0)
    if not np.isfinite(spacing).all() or (spacing <= 0).any() or not np.isfinite(air_hu):
        return None, "invalid geometry or Air threshold"
    direction = linear / spacing
    axes = np.abs(direction).argmax(axis=1)
    signs = np.sign(direction[np.arange(3), axes]).astype(int)
    if (len(set(axes)) != 3 or
            not np.allclose(direction, np.eye(3)[axes] * signs[:, None], atol=1e-4)):
        return None, "oblique CT orientation"
    ds, da, dr = spacing[axes]
    flip = tuple(slice(None, None, int(step)) for step in signs)

    def view(array):
        return array.transpose(axes)[flip]

    if kind not in ("nasal", "mouth"):
        raise ValueError("Unknown facial closure site")
    box = locate_lips(labels, lip_code) if lip_bounds is None else lip_bounds
    if box is None:
        return None, "no lip prediction"
    size = np.array(view(ct).shape)
    lo = np.array([box[i].start if sign > 0 else labels.shape[i] - box[i].stop
                   for i, sign in zip(axes, signs)])
    hi = np.array([box[i].stop if sign > 0 else labels.shape[i] - box[i].start
                   for i, sign in zip(axes, signs)])
    if (lo < 2).any() or (hi > size - 2).any():
        return None, "lip prediction at scan boundary"
    if ((hi - lo) * spacing[axes] > (80, 60, 110)).any():
        return None, "lip prediction is too dispersed"
    landmark_lo, landmark_hi = lo.copy(), hi.copy()
    if kind == "nasal":
        # Restrict detection to a central box just above the upper lip.
        # Include the last lip rows to verify the landmark against CT.
        mid = int((lo[2] + hi[2]) // 2)
        lateral = int(np.ceil(30 / dr)) + 2
        top = hi[0] - 1
        lo = np.maximum(0, [top - int(np.ceil(6 / ds)), hi[1] - int(np.ceil(90 / da)), mid - lateral])
        hi = np.minimum(size, [top + int(np.ceil(46 / ds)) + 2,
                               hi[1] + int(np.ceil(44 / da)) + 2, mid + lateral + 1])
        lip_top = top - lo[0]
    else:
        lo -= [2, min(int(lo[1]), int(np.ceil(75 / da)) + 2), 2]
        hi = np.minimum(size, hi + [2, int(np.ceil(6 / da)) + 2, 2])
    if np.prod(hi - lo) > 8_000_000:
        return None, "facial region exceeds working memory limit"
    roi = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    image = view(ct)[roi]
    old = view(skin)[roi]
    inside = view(interior)[roi]
    body = old | inside
    limit = min(float(air_hu), -150.0)
    lip = np.zeros_like(body)
    bounds = tuple(slice(int(a), int(b)) for a, b in
                   zip(np.maximum(0, landmark_lo - lo), landmark_hi - lo))
    lip[bounds] = (view(labels)[roi][bounds] == lip_code) & body[bounds] & (image[bounds] > -150)
    if not lip.any():
        return None, "no tissue-supported lip margins"

    def front(mask):
        return np.where(mask.any(axis=1), mask.shape[1]-1-mask[:, ::-1].argmax(axis=1), -1)

    face, contact = front(body), front(lip)
    surface = np.take_along_axis(old, face[:, None, :], axis=1)[:, 0, :]
    anchors = (contact >= 0) & ((face - contact) * da <= 5) & surface & (face < old.shape[1]-1)
    below = False
    if kind == "nasal":
        # Round the search box outwards but measure the landmark inside
        # its 30 mm radius, excluding the guard pixels and fractional step.
        lateral_mm = np.abs(np.arange(anchors.shape[1]) + lo[2] - mid) * dr
        anchors[:, lateral_mm > 30] = False
        xs = np.flatnonzero(anchors.any(axis=0))
        if xs.size * dr < 8 or not anchors[lip_top].any():
            return None, "uncertain upper lip reference"
        midline = (xs[0] + xs[-1]) / 2
        lip_front = np.median(face[anchors])
        target, reason = nasal_target(face, surface, image, (ds, da, dr), midline,
                                      lip_front, lip_top, air_hu)
        # A downward-facing entrance can be hidden entirely by the nasal tip.
        # Re-examine the same local grid from below, without resampling CT.
        if reason == NO_PAIR:
            below = True
            underside = body[::-1].swapaxes(0, 1)
            face = front(underside)
            surface = np.take_along_axis(old[::-1].swapaxes(0, 1),
                                         face[:, None, :], axis=1)[:, 0, :]
            ds, da = da, ds
            target, reason = nasal_target(face, surface, image[::-1].swapaxes(0, 1),
                                          (ds, da, dr), midline, body.shape[0] - 1 - lip_top,
                                          lip_front, air_hu, below=True)
    else:
        target, reason = _mouth_target(anchors, face, ds, da)
    if reason:
        return None, reason
    # Fit stair steps inward only. Two passes let a steep rim taper to
    # its neighbours without spanning a missing side wall.
    original = target
    for _ in range(2):
        for axis, step in ((0, ds), (1, dr)):
            slope = int(max(4, 2 * step) / da)
            ceiling = ndi.minimum_filter1d(target, 3, axis=axis) + slope
            target = np.maximum(face, np.minimum(target, ceiling))
    if (original - target).max() * da > (10 if kind == "nasal" else 5):
        return None, "opening extends beyond the supported margins"
    opening = target > face
    if not opening.any():
        return None, "no clear open gap between lip margins"
    count = 2 if kind == "nasal" else 1
    if (opening.any(axis=0).sum()*dr < 3 or opening.sum() < 4
            or ndi.label(opening)[1] != count):
        return None, "small or fragmented opening"
    if kind == "mouth" and ((target - face)[opening] * da).max() < 3:
        return None, "shallow lip crease without a clear passage"
    # The inward skin calculation fills axial holes. A downward opening
    # may therefore have a tissue roof without any skin on its inner wall.
    if ((face[opening] < 2).any() or ((target - face)[opening] * da > (32 if below else 70)).any()
            or (not below and not surface[opening].all())):
        return None, "no bounded inner surface"
    # A gap that continues sideways or above/below the predicted lips
    # would leave an artificial deep side wall. Reject that whole proposal.
    for axis, step in ((0, ds), (1, dr)):
        for offset in (-1, 1):
            adjacent = np.roll(target, offset, axis=axis)
            if np.any((target - adjacent)[opening]*da > max(4, 2*step)):
                return None, "opening extends beyond the supported margins"

    a = np.arange(body.shape[0 if below else 1])[None, :, None]
    added = (a > face[:, None, :]) & (a <= target[:, None, :])
    if kind == "nasal" and not below:
        # A projecting tip can hide the medial side of an entrance. Follow
        # only connected CT air behind the local rim in the same axial rows.
        span = 2 * int(np.floor(10 / dr)) + 1
        rim = ndi.maximum_filter1d(np.where(opening, target, -1), span, axis=1)
        behind = np.minimum(face, rim)
        under_tip = ((a <= behind[:, None, :]) & (a > behind[:, None, :] - 32 / da)
                     & ~body & (image <= limit))
        extra = ndi.binary_propagation(added, mask=added | under_tip) & ~added
        target = np.where(extra.any(axis=1), behind, target)
        added |= extra
    if below:
        # A roof with neither existing skin nor tissue is unverified.
        roof = np.take_along_axis(image[::-1].swapaxes(0, 1), face[:, None, :], axis=1)[:, 0, :]
        if not (surface | (roof > -150))[opening].all():
            return None, "unverified roof of nasal opening"
        added = added.swapaxes(0, 1)[::-1]
    # A passage can turn out of the axial plane behind its entrance.
    # Include only newly enclosed spaces in 3D. Pre-existing holes, open
    # background and cavities extending through the ROI edges are excluded.
    enclosed = ndi.binary_fill_holes(body | added) & ~ndi.binary_fill_holes(body)
    added |= enclosed
    if kind == "nasal" and added[:lip_top + 2].any():
        return None, "opening extends below nasal region"
    # Smoothing can remove isolated edge voxels next to teeth or the
    # nasal rim. Restore only a sparse single layer touching measured tissue.
    # Limit recovery to 2% of the addition. These voxels are measured
    # tissue and cannot be counted as virtual Body or cavity air.
    neighbors = skin_neighborhood(spacing)
    tissue = added & (image > -150)
    if (tissue.sum() * 50 > added.sum()
            or (tissue.any() and (tissue & ~ndi.binary_dilation(
                old & (image > -150), structure=neighbors)).any())
            or not np.all(image[added & ~tissue] <= limit) or not np.any(image[added] <= -500)
            or view(support)[roi][added].any()):
        return None, "proposed closure intersects tissue, support or uncertain air"
    # Match the original spacing-aware shell at steps on a sloping cap.
    # Release only former skin completely surrounded by the expanded body.
    expanded = body | added
    eroded = ndi.binary_erosion(expanded, structure=neighbors)
    rim_skin = added & ~eroded
    virtual = rim_skin & ~tissue
    # A missed branch at a turn must not create a synthetic wall deep
    # inside the airway. Allow local steps at the one-layer sloped rim.
    cap = virtual[::-1].swapaxes(0, 1) if below else virtual
    row, depth, col = np.nonzero(cap)
    if np.any((target[row, col] - depth) * da > max(5, 2 * ds, 2 * da)):
        return None, "virtual boundary extends too far behind the rim"
    if ndi.label(virtual, structure=np.ones((3, 3, 3), bool))[1] != count:
        return None, "disconnected virtual boundary"
    released = old & ndi.binary_dilation(added, structure=neighbors) & eroded
    new_skin = (old & ~released) | rim_skin
    new_inside = expanded & ~new_skin
    cavity_air = (new_inside & ~inside) & (image <= limit)
    if not cavity_air.any() or (not below and not released.any()):
        return None, "no usable air space behind the proposed closure"
    if np.any(ndi.binary_dilation(new_inside) & ~expanded & ndi.binary_dilation(added)):
        return None, "incomplete facial boundary"

    # Return only the local masks in the original KJI storage order.
    region = [None] * 3
    for i, axis in enumerate(axes):
        region[axis] = (roi[i] if signs[i] > 0 else
                        slice(int(size[i]-hi[i]), int(size[i]-lo[i])))

    def native(mask):
        return np.ascontiguousarray(mask[flip].transpose(np.argsort(axes)))

    # Tight bounds keep nasal and oral updates independent, including rollback.
    change = native(released | added)
    bounds = ndi.find_objects(change, max_label=1)[0]
    region = tuple(slice(r.start + b.start, r.start + b.stop) for r, b in zip(region, bounds))
    masks = (native(m)[bounds].copy() for m in (virtual, cavity_air, new_skin, new_inside))
    return ClosurePatch(region, *masks, kind), None


def _mouth_target(anchors, face, ds, da):
    # A single class can wrap around the mouth corners. Find the two
    # margins independently along each sagittal profile, without splitting
    # the entire lip mask into assumed upper/lower connected components.
    target = face.copy()
    for r in np.flatnonzero(anchors.any(axis=0)):
        rows = np.flatnonzero(anchors[:, r])
        gaps = np.flatnonzero(np.diff(rows) > 1)
        # A dropout in the prediction on a flat cheek is not an opening.
        # Retain ambiguous *recesses* as a reason to stop for review.
        margins = [(rows[g], rows[g+1]) for g in gaps]
        margins = [(a, b) for a, b in margins
                   if face[a+1:b, r].min() < min(face[a, r], face[b, r])]
        if len(margins) > 1:
            return None, "ambiguous lip margins"
        if not margins:
            continue
        lower, upper = margins[0]
        if (upper - lower - 1) * ds > 40 or abs(face[upper, r] - face[lower, r]) * da > 18:
            return None, "lip separation exceeds closure limits"
        sl = slice(lower+1, upper)
        bridge = np.rint(np.linspace(face[lower, r], face[upper, r], upper - lower + 1)[1:-1])
        target[sl, r] = np.maximum(face[sl, r], bridge)
    return target, None

