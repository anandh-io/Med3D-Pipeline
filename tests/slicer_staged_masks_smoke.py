"""Run in an empty Slicer with --no-main-window and --python-script."""
import json
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import numpy as np
import slicer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solidbody_pipeline import pipeline as p
from solidbody_pipeline.totalsegmentator import _MultilabelPrediction


def run():
    volume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "Synthetic")
    body = np.zeros((36, 120, 144), dtype=bool)
    body[3:-3, 40:80, 50:94] = True
    ct = np.where(body, 40, -1000).astype(np.int16)
    slicer.util.updateVolumeFromArray(volume, ct)
    volume.SetSpacing(1.25, 1.25, 2.5)
    general = np.zeros_like(ct, dtype=np.uint8)
    general[10:26, 43:60, 55:85] = 1
    general[12:24, 63:75, 53:68] = 2
    eyes = np.zeros_like(body)
    eyes[13:18, 66:70, 76:84] = True
    calls = []

    def predict(sl, vol, task, *args, queue=None, **kwargs):
        assert queue.crop and queue.crop[1][2] == ct.shape[0]
        assert queue.crop[1][0] < ct.shape[2]
        calls.append(task)
        if task == "total":
            return _MultilabelPrediction(general, {"brain": 1, "thyroid_gland": 2})
        assert task == "brain_structures"
        stem = np.zeros_like(general)
        stem[11:13, 44:50, 60:70] = 1
        return _MultilabelPrediction(stem, {"brainstem": 1})

    def specialist(sl, vol, data, total, update, label, add, **kwargs):
        add("EyeLens_L", eyes, (0.1, 0.2, 0.3))

    with patch.multiple(p, get_pipeline_ct=lambda *a, **kw: volume,
                        validate_original_ct=lambda *a, **kw: ct,
                        tasks=["body", "bone", "tissues"], BONE_TOOL="core",
                        HANSEG_CT=False, TS_BODY_CROP=True, TS_CPU_ONLY=True,
                        create_auto_v2_outer_body=lambda *a, **kw: (body, np.zeros_like(body), 0.0),
                        apply_segment_editor_effect=lambda *a, **kw: None,
                        confirm_continue_stop=lambda *a: True, _brainstem_available=lambda: True,
                        run_total_task=predict, create_bone_from_totalsegmentator=specialist), \
            patch.object(slicer.util, "infoDisplay"), \
            patch.object(slicer.util, "errorDisplay", side_effect=AssertionError):
        p.run_pipeline(outer_body=2)

    assert calls == ["total", "brain_structures"]
    node, = slicer.util.getNodesByClass("vtkMRMLSegmentationNode")
    seg = node.GetSegmentation()
    assert not seg.ContainsRepresentation("Closed surface")
    assert not node.GetDisplayNode().GetVisibility3D()
    audit = json.loads(node.GetAttribute("SolidBody.VoxelPartitionAudit"))
    assert audit["overlap_voxels"] == audit["outside_voxels"] == 0

    def read(name):
        sid = seg.GetSegmentIdBySegmentName(name)
        assert sid, name
        return slicer.util.arrayFromSegmentBinaryLabelmap(node, sid, volume).astype(bool)

    np.testing.assert_array_equal(read("EyeLens_L"), eyes)
    np.testing.assert_array_equal(read("Thyroid"), general == 2)
    assert read("Brainstem").sum() == 120
    np.testing.assert_array_equal(read("Brain"), (general == 1) & ~read("Brainstem"))
    assert not read("Oesophagus").any()
    np.testing.assert_array_equal(slicer.util.arrayFromVolume(volume), ct)
    assert node.CreateClosedSurfaceRepresentation()
    assert seg.ContainsRepresentation("Closed surface")
    np.testing.assert_array_equal(read("EyeLens_L"), eyes)


try:
    run()
    print("MED3D_STAGED_MASKS_PASSED", flush=True)
    slicer.app.exit(0)
except BaseException:
    traceback.print_exc()
    slicer.app.exit(1)
