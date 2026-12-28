# Outer-body methods

The UI lists Auto-v1, Auto-v2, Model-v1. Existing API values remain compatible: Auto-v1=0, Model-v1=1. Auto-v2=2. Default remains Auto-v1.

## Body and Air

All three methods reserve the outermost layer **inside** the detected body for
the Body segment. Set **Inner skin (voxels)** to 1 for the default. Increasing
it takes more layers from the interior. The old millimeter setting is retained
only for compatibility with saved settings.

After smoothing, the contour retracts through at most three exterior-connected
air-like voxels (at or below -150 HU) per axial slice. This leaves enclosed
cavities intact. Each inward layer uses face and edge neighbors to keep
sloping surfaces connected. Corner-only neighbors count only when the
distance from the voxel center to the shared corner is at most the smallest
voxel spacing. For example, 1.16 x 1.16 x 2.5 mm CT uses 18 neighbors while
1 mm isotropic CT uses 26. This reduces excess thickness on thick slices.
A sloping surface can still span several pixels in one axial view.

Fresh Body generation uses the CT spacing automatically. Resuming a saved
result preserves its existing skin and tissue masks. A thin tip can belong
entirely to Body. A scan boundary alone does not indicate skin, so
the first and last acquired slices remain usable when the anatomy continues
beyond the scan. Check the contour after smoothing, especially at the scalp,
mouth, nose and any cropped anatomy. Skin is a geometric boundary, not a
measurement of tissue thickness.

Air uses the unoccupied interior up to the configured height, with the CT
threshold and Trachea prediction. Air padding, Air closing and lateral margin
default to zero. Older saved settings may still enable them. Air closing only
applies with extra padding. The trachea-centered corridor only applies with a
positive lateral margin. Small-component cleanup and label priority still apply.

## Body settings

- Auto-v1 uses an HU threshold, posterior cut, opening, closing, Gaussian
  smoothing and external-envelope closure.
- Auto-v2 uses an HU threshold (default -500), posterior cut (145 mm), opening
  (3 mm), joint smoothing (0.50) and final 3D display smoothing (0.60).
  It fills enclosed cavities before and after joint smoothing.
- Model-v1 starts from the TotalSegmentator body prediction and applies opening,
  closing, Gaussian smoothing and external-envelope closure.

Example API configuration

    {"configuration":{"outer_body":2,"SKIN_LAYER_VOXELS":1}}

Deploy the API and pipeline together, then reload Med3D Pipeline. Generate Body
again to change the shell on an older result. Rebuild dependent labels together
on a fresh result to avoid conflicts with existing corrections. Resuming a
matching scene reuses its saved geometry. New results store the reduced
interior in SolidBody.SolidEnvelope and the separate skin in SolidBody.SkinEnvelope.
Their union is the original detected body.

When a BodyShell exists, every internal output class (including Bone and GTV) is clipped to its saved solid interior and excludes the preserved shell. Exterior artifacts in protected/manual outputs are removed, while their inside-domain voxels remain protected. Support is the sole diagnostic exception outside the domain. Source RTSTRUCT nodes are not modified. Explicit Bone/GTV-only runs without BodyShell remain unbounded because they have no body reference. The final audit uses the fixed saved interior + shell, never an expanded Bone/GTV domain.
