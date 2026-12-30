"""Conservative lip-guided closure on the native CT grid, with no MRML writes."""

from typing import NamedTuple

import numpy as np
from scipy import ndimage as ndi
from .body import pack_body_envelope, skin_neighborhood, unpack_body_envelope


class MouthPatch(NamedTuple):
    region: tuple          # KJI slices into the original CT
    virtual: np.ndarray    # synthetic part of Body
    air: np.ndarray        # low-HU voxels released to Air
    skin: np.ndarray
    interior: np.ndarray

    def record(self):
        return dict(self.summary(), virtualBodyBits=pack_body_envelope(self.virtual),
                    mouthAirBits=pack_body_envelope(self.air))

    def summary(self):
        return {
            "version": 1, "status": "applied",
            "boundsKJI": [[int(s.start), int(s.stop)] for s in self.region],
            "virtualBodyVoxels": int(self.virtual.sum()),
            "mouthAirVoxels": int(self.air.sum()),
        }


def saved_air(record, skin, interior):
    """Recover only the validated local reference when rerunning Air."""
    bounds = record["boundsKJI"]
    if (record.get("version") != 1 or len(bounds) != 3 or
            any(not 0 <= a < b <= n for (a, b), n in zip(bounds, skin.shape))):
        raise ValueError("Invalid mouth closure reference grid.")
    region = tuple(slice(a, b) for a, b in bounds)
    shape = skin[region].shape
    if np.prod(shape) > 8_000_000:
        raise ValueError("Mouth closure reference exceeds the local region limit.")
    virtual = unpack_body_envelope(record["virtualBodyBits"], shape)
    air = unpack_body_envelope(record["mouthAirBits"], shape)
    if (virtual.sum() != record["virtualBodyVoxels"] or air.sum() != record["mouthAirVoxels"]
            or not skin[region][virtual].all() or not interior[region][air].all()):
        raise ValueError("Mouth closure no longer matches the saved Body.")
    return region, air


def propose_closure(labels, lip_code, ct, skin, interior, support, ijk_to_ras, air_hu):
    """Return a local change or a review reason. Never edit the input arrays.

    Distances below are conservative engineering guards in mm, not estimates
    of tissue thickness. A virtual surface only spans CT air bracketed by
    two supported lip margins. It cannot remove existing interior voxels.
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

    # find_objects does not allocate a full CT-sized mask per predicted ID.
    box = ndi.find_objects(view(labels), max_label=lip_code)[lip_code - 1]
    if box is None:
        return None, "no lip prediction"
    size = np.array(view(ct).shape)
    lo = np.array([s.start for s in box])
    hi = np.array([s.stop for s in box])
    if (lo < 2).any() or (hi > size - 2).any():
        return None, "lip prediction at scan boundary"
    if ((hi - lo) * spacing[axes] > (80, 60, 110)).any():
        return None, "lip prediction is too dispersed"
    lo -= [2, min(int(lo[1]), int(np.ceil(75 / da)) + 2), 2]
    hi = np.minimum(size, hi + [2, int(np.ceil(6 / da)) + 2, 2])
    if np.prod(hi - lo) > 8_000_000:
        return None, "mouth region exceeds working memory limit"
    roi = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    image = view(ct)[roi]
    old = view(skin)[roi]
    inside = view(interior)[roi]
    body = old | inside
    limit = min(float(air_hu), -150.0)
    lip = (view(labels)[roi] == lip_code) & body & (image > -150)
    if not lip.any():
        return None, "no tissue-supported lip margins"

    def front(mask):
        return np.where(mask.any(axis=1), mask.shape[1]-1-mask[:, ::-1].argmax(axis=1), -1)

    face, contact = front(body), front(lip)
    surface = np.take_along_axis(old, face[:, None, :], axis=1)[:, 0, :]
    anchors = (contact >= 0) & ((face - contact) * da <= 5) & surface & (face < old.shape[1]-1)
    # A single class can wrap around the mouth corners. Find the two
    # margins independently along each sagittal profile, without splitting
    # the entire lip mask into assumed upper/lower connected components.
    target = face.copy()
    for r in np.flatnonzero(anchors.any(axis=0)):
        rows = np.flatnonzero(anchors[:, r])
        gaps = np.flatnonzero(np.diff(rows) > 1)
        if len(gaps) > 1:
            return None, "ambiguous lip margins"
        if not len(gaps):
            continue
        lower, upper = rows[gaps[0]:gaps[0]+2]
        if (upper - lower - 1) * ds > 40 or abs(face[upper, r] - face[lower, r]) * da > 18:
            return None, "lip separation exceeds closure limits"
        sl = slice(lower+1, upper)
        bridge = np.rint(np.linspace(face[lower, r], face[upper, r], upper - lower + 1)[1:-1])
        target[sl, r] = np.maximum(face[sl, r], bridge)
    opening = target > face
    if not opening.any():
        return None, "no clear open gap between lip margins"
    if (opening.any(axis=0).sum()*dr < 3 or opening.sum() < 4 or
            ndi.label(opening)[1] != 1):
        return None, "small or fragmented mouth opening"
    if not surface[opening].all() or (face[opening] < 2).any() or ((target - face)[opening] * da > 70).any():
        return None, "no bounded posterior surface"
    # A gap that continues sideways or above/below the predicted lips
    # would leave an artificial deep side wall. Reject that whole proposal.
    for axis, step in ((0, ds), (1, dr)):
        for offset in (-1, 1):
            adjacent = np.roll(target, offset, axis=axis)
            if np.any((target - adjacent)[opening]*da > max(4, 2*step)):
                return None, "mouth opening extends beyond the supported margins"

    a = np.arange(body.shape[1])[None, :, None]
    added = (a > face[:, None, :]) & (a <= target[:, None, :])
    if (not np.all(image[added] <= limit) or not np.any(image[added] <= -500)
            or view(support)[roi][added].any()):
        return None, "proposed closure intersects tissue, support or uncertain air"
    # Match the original spacing-aware shell at steps on a sloping cap.
    # Release only former skin completely surrounded by the expanded body.
    expanded = body | added
    neighbors = skin_neighborhood(spacing)
    eroded = ndi.binary_erosion(expanded, structure=neighbors)
    virtual = added & ~eroded
    if ndi.label(virtual, structure=np.ones((3, 3, 3), bool))[1] != 1:
        return None, "disconnected virtual boundary"
    released = old & ndi.binary_dilation(added, structure=neighbors) & eroded
    new_skin = (old & ~released) | virtual
    new_inside = expanded & ~new_skin
    oral_air = (new_inside & ~inside) & (image <= air_hu)
    if not oral_air.any() or not released.any():
        return None, "no usable air space behind the proposed closure"
    if np.any(ndi.binary_dilation(new_inside) & ~expanded & ndi.binary_dilation(added)):
        return None, "incomplete mouth boundary"

    # Return only the local masks in the original KJI storage order.
    region = [None] * 3
    for i, axis in enumerate(axes):
        region[axis] = (roi[i] if signs[i] > 0 else
                        slice(int(size[i]-hi[i]), int(size[i]-lo[i])))

    def native(mask):
        return np.ascontiguousarray(mask[flip].transpose(np.argsort(axes)))

    return MouthPatch(tuple(region), native(virtual), native(oral_air),
                      native(new_skin), native(new_inside)), None

