"""Synthetic native Slicer workflow with fixed predictions. Run on an empty scene."""
import json
from pathlib import Path
import sys
import tempfile
import traceback
from unittest.mock import patch

import numpy as np
import slicer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solidbody_pipeline import pipeline as p
from solidbody_pipeline.totalsegmentator import _MultilabelPrediction


def run():
    ct = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "SyntheticMouth")
    domain = np.zeros((36, 112, 100), dtype=bool)
    domain[3:32, 8:94, 10:90] = True
    domain[13:18, 82:94, 44:56] = False
    domain[23:26, 76:94, 40:47] = False
    domain[23:26, 76:94, 53:60] = False
    image = np.where(domain, 20, -1000).astype(np.int16)
    image[7:12, 20:40, 20:40] = -950
    slicer.util.updateVolumeFromArray(ct, image)
    ct.SetSpacing(1, 1, 2.5)
    support_labels = np.zeros_like(image, np.uint8)
    support_labels[11:13, 90:94, 34:66] = 23
    support_labels[18:20, 90:94, 34:66] = 23
    support_labels[13:18, 78:90, 44:56] = 7
    support_labels[8, 12:14, 15:17] = 23  # remote fleck is visible only in the raw overlay
    bed = np.zeros_like(domain)
    bed[:, :2, :] = True
    general = np.zeros_like(support_labels)
    general[7:12, 20:40, 20:40] = 1

    def predict(*args, **kwargs):
        assert args[2] == "total"
        return _MultilabelPrediction(general.copy(), {"trachea": 1})

    def read(node, name):
        sid = node.GetSegmentation().GetSegmentIdBySegmentName(name)
        assert sid, name
        return slicer.util.arrayFromSegmentBinaryLabelmap(node, sid, ct).astype(bool)

    def main_node():
        main, = slicer.util.getNodesByClass("vtkMRMLSegmentationNode")
        assert not main.GetNodeReference("SolidBody.LipsReference")
        return main

    def check(node, references=False):
        assert node.GetID() == main_node().GetID()
        seg = node.GetSegmentation()
        for name in ("Support", "Lips"):
            sid = seg.GetSegmentIdBySegmentName(name)
            assert bool(sid) == references, name
            if references:
                assert node.GetDisplayNode().GetSegmentVisibility(sid)
                expected = support_labels == 23 if name == "Lips" else bed
                np.testing.assert_array_equal(read(node, name), expected)
                if name == "Lips":
                    assert node.GetAttribute("SolidBody.LipsReferenceID") == sid
        if not references:
            assert not node.GetAttribute("SolidBody.LipsReferenceID")
            stored = p.unpack_body_envelope(node.GetAttribute("SolidBody.SupportEnvelope"), image.shape)
            np.testing.assert_array_equal(stored, bed)
        record = json.loads(node.GetAttribute("SolidBody.MouthClosure"))
        skin, air = read(node, "Body"), read(node, "Air")
        interior = p.unpack_body_envelope(node.GetAttribute("SolidBody.SolidEnvelope"), image.shape)
        np.testing.assert_array_equal(skin, p.unpack_body_envelope(
            node.GetAttribute("SolidBody.SkinEnvelope"), image.shape))
        region, kept = p.mouth.saved_air(record, skin, interior)
        assert air[region][kept].all()
        assert skin[13:18, 93, 44:56].all()
        assert air[13:18, 82:93, 44:56].all()
        assert not skin[13:18, 81, 44:56].any()
        assert not (skin & air).any()
        assert not (air & read(node, "Cavity_Oral")).any()
        assert not air[:, 94:].any()
        assert record["virtualBodyVoxels"] == 60
        assert record["mouthAirVoxels"] == 660
        nose = json.loads(node.GetAttribute("SolidBody.NasalClosure"))
        assert nose["virtualBodyVoxels"] == 42 and nose["nasalAirVoxels"] == 714
        area, nasal = p.mouth.saved_air(nose, skin, interior, "nasal")
        assert air[area][nasal].all()
        assert not air[23:26, 76:94, 47:53].any()
        for xs in (slice(40, 47), slice(53, 60)):
            assert skin[23:26, 93, xs].all()
            assert air[23:26, 76:93, xs].all()
        np.testing.assert_array_equal(slicer.util.arrayFromVolume(ct), image)

    with patch.multiple(p, get_pipeline_ct=lambda *a, **kw: ct,
                        validate_original_ct=lambda *a, **kw: image,
                        tasks=["body", "tissues", "air"], BONE_TOOL="core",
                        HANSEG_CT=True, TS_CPU_ONLY=True, TS_BODY_CROP=False,
                        create_auto_v2_outer_body=lambda *a, **kw: (domain.copy(), bed.copy(), 0.0),
                        apply_segment_editor_effect=lambda *a, **kw: None,
                        confirm_continue_stop=lambda *a: True, _brainstem_available=lambda: False,
                        run_total_task=predict, create_bone_from_totalsegmentator=lambda *a, **kw: None), \
            patch.object(p.hanseg, "interpreter"), \
            patch.object(p.hanseg, "run", return_value=(support_labels, {"actions": {}, "warnings": []})) as model, \
            patch.object(slicer.util, "confirmYesNoDisplay", return_value=True), \
            patch.object(slicer.util, "infoDisplay"), \
            patch.object(slicer.util, "errorDisplay", side_effect=AssertionError):
        with patch.object(p, "AUTO_V2_MASK_SMOOTHING_MM", 2.5):
            p.run_pipeline(outer_body=2)
            check(main_node())
        slicer.mrmlScene.RemoveNode(main_node())
        model.reset_mock()
        model.return_value = (support_labels, {"actions": {}, "warnings": []})
        p.run_pipeline(outer_body=2)
        node = main_node()
        check(node)
        # An Air-only update must not use reference masks as voxel owners.
        with patch.object(p, "tasks", ["air"]), patch.object(p, "REFERENCE_LABELS", True):
            p.run_pipeline(outer_body=2)
            check(node, references=True)
            p.run_pipeline(outer_body=2)
            check(node, references=True)
        model.assert_called_once()
        with tempfile.TemporaryDirectory() as folder:
            bundle = str(Path(folder) / "synthetic.mrb")
            assert slicer.util.saveScene(bundle)
            slicer.mrmlScene.Clear(0)
            assert slicer.util.loadScene(bundle)
            node = main_node()
            ct, = [n for n in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
                   if n.GetName() == "SyntheticMouth"]
            check(node, references=True)
            with patch.object(p, "tasks", ["air"]):
                p.run_pipeline(outer_body=2)
                check(node)
            # Reload with both references absent, then restore them from
            # compact scene data without a second Support model run.
            assert slicer.util.saveScene(bundle)
            slicer.mrmlScene.Clear(0)
            assert slicer.util.loadScene(bundle)
            node = main_node()
            ct, = [n for n in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
                   if n.GetName() == "SyntheticMouth"]
            check(node)
            with patch.object(p, "tasks", ["air"]), patch.object(p, "REFERENCE_LABELS", True):
                p.run_pipeline(outer_body=2)
                check(node, references=True)
            # Migrate a scene with the previous separate Lips overlay.
            seg = node.GetSegmentation()
            seg.RemoveSegment(node.GetAttribute("SolidBody.LipsReferenceID"))
            node.SetAttribute("SolidBody.LipsReferenceID", None)
            legacy = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Lips (reference)")
            legacy.SetReferenceImageGeometryParameterFromVolumeNode(ct)
            legacy.CreateDefaultDisplayNodes()
            legacy.SetAttribute("SolidBody.ReferenceOnly", "Lips")
            node.SetNodeReferenceID("SolidBody.LipsReference", legacy.GetID())
            sid = legacy.GetSegmentation().AddEmptySegment("Lips", "Lips")
            slicer.util.updateSegmentBinaryLabelmapFromArray((support_labels == 23).astype(np.uint8), legacy, sid, ct)
            with patch.object(p, "tasks", ["air"]), patch.object(p, "REFERENCE_LABELS", True):
                p.run_pipeline(outer_body=2)
                check(node, references=True)
            model.assert_called_once()
        # A shortened Air extent must roll back the entire proposed patch.
        slicer.mrmlScene.Clear(0)
        ct = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "SyntheticMouth")
        slicer.util.updateVolumeFromArray(ct, image)
        ct.SetSpacing(1, 1, 2.5)
        model.return_value = (support_labels, {"actions": {}, "warnings": []})
        with patch.object(p, "AIR_LENGTH_FROM_TOP_MM", 8.0):
            p.run_pipeline(outer_body=2)
        node = main_node()
        assert not node.GetAttribute("SolidBody.MouthClosure")
        assert not node.GetAttribute("SolidBody.NasalClosure")
        review = json.loads(node.GetAttribute("SolidBody.HaNSegReview"))["mouthClosure"]
        assert review["status"] == "skipped" and "Air settings" in review["reason"], review
        interior = p.unpack_body_envelope(node.GetAttribute("SolidBody.SolidEnvelope"), image.shape)
        np.testing.assert_array_equal(domain, read(node, "Body") | interior)
        assert not read(node, "Air")[13:18, 82:94, 44:56].any()
        # A range covering only the nostrils keeps those closures and leaves the mouth alone.
        model.return_value = (support_labels, {"actions": {}, "warnings": []})
        with patch.object(p, "AIR_LENGTH_FROM_TOP_MM", 24.0):
            p.run_pipeline(outer_body=2)
        assert main_node().GetID() == node.GetID()
        assert not node.GetAttribute("SolidBody.MouthClosure")
        assert node.GetAttribute("SolidBody.NasalClosure")
        assert read(node, "Body")[23:26, 93, 40:47].all()
        assert not read(node, "Body")[13:18, 93, 44:56].any()
        assert read(node, "Air")[23:26, 76:93, 40:47].all()
        # A CT tissue obstruction on one side must reject the pair only.
        image[24, 83, 56] = 50
        slicer.util.updateVolumeFromArray(ct, image)
        model.return_value = (support_labels, {"actions": {}, "warnings": []})
        with patch.object(p, "REFERENCE_LABELS", True):
            p.run_pipeline(outer_body=2)
        np.testing.assert_array_equal(read(node, "Lips"), support_labels == 23)
        np.testing.assert_array_equal(read(node, "Support"), bed)
        assert node.GetAttribute("SolidBody.MouthClosure")
        assert not node.GetAttribute("SolidBody.NasalClosure")
        assert not read(node, "Body")[23:26, 93, 40:47].any()
        assert read(node, "Air")[13:18, 82:93, 44:56].all()
        np.testing.assert_array_equal(slicer.util.arrayFromVolume(ct), image)


try:
    run()
    print("MED3D_MOUTH_PASSED", flush=True)
    slicer.app.exit(0)
except BaseException:
    traceback.print_exc()
    slicer.app.exit(1)
