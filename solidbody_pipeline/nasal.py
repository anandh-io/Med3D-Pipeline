"""Find paired nostril openings on a local superior/anterior/right CT grid."""

import numpy as np
from scipy import ndimage as ndi


NO_PAIR = "no clear pair of tissue-bounded nostril openings"


def nasal_target(face, surface, image, spacing, midline, lip_front, lip_top, air_hu, *, below=False):
    """Infer the outside profile only across two well-supported air passages.

    The limits in mm are conservative rejection rules for this virtual
    modelling surface. A bilateral crease alone is insufficient evidence.
    """
    # From below the search advances from the lip front toward the tip.
    # Depth then measures inferior position relative to the upper lip.
    ds, da, dr = spacing
    near, far = (-32, -2) if below else (-10, 40)
    if face.shape[0] < 6 or face.shape[1] < 7 or image.shape[1] < 5:
        return None, "nasal region is truncated"

    # A lateral closing is only a detector. Its flat profile must never
    # become the skin. Reconstruct the slope between the two actual rims.
    span = 2 * int(np.ceil(9 / dr)) + 1
    dips = ndi.grey_closing(face, size=(1, span), mode="nearest") - face
    components, _ = ndi.label(dips > 0, structure=np.ones((3, 3), bool))
    candidates = []
    for index, (rows, cols) in enumerate(ndi.find_objects(components), 1):
        if (rows.start <= lip_top or rows.stop > face.shape[0] - 2
                or cols.start < 2 or cols.stop > face.shape[1] - 2
                or rows.stop - rows.start < 2 or (rows.stop - rows.start) * ds > 20
                or not 2 <= (cols.stop - cols.start) * dr <= 22
                or not 2 <= (rows.start - lip_top) * ds <= 32):
            continue
        center = (cols.start + cols.stop - 1) / 2
        if abs(center - midline) * dr > 19:
            continue
        patch = components[rows, cols] == index
        depth = np.where(patch, dips[rows, cols], 0) * da
        if depth.max() < 3 or np.count_nonzero(depth.max(axis=1) >= 2) < 2:
            continue
        # Confirm tissue on both sides of the turn and continuing low HU
        # behind the proposed cap, including air already inside Body.
        profiles = {}
        deep_rows = []
        for k in range(rows.start, rows.stop):
            xs = np.flatnonzero(patch[k - rows.start]) + cols.start
            left, right = xs[0] - 1, xs[-1] + 1
            if len(xs) != right - left - 1 or len(xs) * dr > 18:
                break
            ends = face[k, [left, right]]
            if (not surface[k, [left, right]].all() or ends.min() < 2
                    or ends.max() >= image.shape[1] - 2
                    or abs(ends[1] - ends[0]) * da > 14
                    or (ends.min() - lip_front) * da < near or (ends.max() - lip_front) * da > far
                    or any(not (image[k, y-1:y+1, x] > -150).any()
                           for x, y in zip((left, right), ends))):
                break
            bridge = np.rint(np.linspace(*ends, len(xs) + 2)[1:-1]).astype(int)
            profiles[k] = (xs, bridge)
            # A skin fold may have low-HU air at the surface. Require a
            # continuous inward path in adjacent sections.
            samples = bridge[:, None] - np.arange(max(2, int(np.ceil(7 / da))))
            if samples.min() < 0:
                break
            through = (image[k, samples, xs[:, None]] <= min(-300, air_hu)).all(axis=1)
            if through.sum() * dr >= 1.5:
                deep_rows.append(k)
        else:
            if any(b == a + 1 for a, b in zip(deep_rows, deep_rows[1:])):
                candidates.append((center, profiles))

    pairs = []
    for first in candidates:
        for second in candidates:
            x1, a = first
            x2, b = second
            if (not x1 < midline < x2 or not 5 <= (x2 - x1) * dr <= 32
                    or abs((x1 + x2) / 2 - midline) * dr > 8
                    or abs(min(a) - min(b)) * ds > 7):
                continue
            common = a.keys() & b.keys()
            # Keep the tissue between the two entrances completely intact.
            if len(common) >= 2 and all(a[k][0][-1] + 1 < b[k][0][0] for k in common):
                pairs.append((a, b))
    if len(pairs) > 1:
        return None, "multiple possible pairs of nostril openings"
    if not pairs:
        return None, NO_PAIR

    target = face.copy()
    for profiles in pairs[0]:
        for k, (xs, bridge) in profiles.items():
            target[k, xs] = bridge
    return target, None

