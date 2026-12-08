"""Regress the V1/V2 boundary on the existing station and policy entry points."""

import filecmp
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from simulation import versions
from simulation.options import arguments, prepare_args
from vial_learning.reinflow import read_policy
from vial_learning.train_reinflow import load_trials


def test_layout_selection_and_output_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, "OUTPUTS", tmp_path)
    selected = arguments(["--station-version", "v2"])
    versions.resolve_scene(selected, versions.SCENE)
    assert selected.scene == versions.SCENES["v2"]["open"]
    assert selected.layout == "open"
    for version, layout in (("v1", "baseline"), ("v2", "open"), ("v2", "placement")):
        namespace = f"{version}/{layout}"
        assert versions.artifact_path(Path("trial"), namespace, allow_name=True) == tmp_path / namespace / "campaigns/trial"
    wrong = tmp_path / "v1/baseline/weights"
    with pytest.raises(ValueError, match="Use a path under"):
        versions.artifact_path(wrong, "v2/open")
    with pytest.raises(ValueError, match="versioned artifact"):
        versions.artifact_path(wrong, "legacy-v1")
    (tmp_path / "v2/open").mkdir(parents=True)
    (tmp_path / "v2/open/link").symlink_to(tmp_path / "v1", target_is_directory=True)
    with pytest.raises(ValueError, match="Use a path under"):
        versions.artifact_path(tmp_path / "v2/open/link/baseline/run", "v2/open")


def test_conflicting_scene_and_empty_source_layout_fail_before_isaac():
    with pytest.raises(ValueError, match="disagrees"):
        prepare_args(arguments(["--station-version", "v1", "--scene", str(versions.SCENES["v2"]["open"])]))
    with pytest.raises(ValueError, match="empty source rack"):
        prepare_args(arguments(["--station-version", "v2", "--layout", "transport"]))
    detected = prepare_args(arguments(["--scene", str(versions.SCENES["v2"]["placement"])]))
    assert versions.environment_id(detected) == "v2/placement"
    current = prepare_args(arguments(["--station-version", "v2", "--layout", "open"]))
    for root in versions.ARCHIVED_V2:
        scene = str(root / "open/automatic_sorting_station.usda")
        archived = prepare_args(arguments(["--scene", scene]))
        assert prepare_args(arguments(versions.version_flags(archived))).scene == archived.scene
        with pytest.raises(ValueError, match="assets differ"):
            versions.check_receipt({"station_environment": "v2/open", "scene_binding": versions.scene_binding(archived)},
                                   "v2/open", versions.scene_binding(current))
        if root in (versions.SIDE_LAMP, versions.CAP_LIGHTING):
            replay = prepare_args(arguments(["--scene", scene, "--side-light-scale", "0"]))
            assert prepare_args(arguments(versions.version_flags(replay))).side_light_scale == 0
        else:
            with pytest.raises(ValueError, match="side-light-scale"):
                prepare_args(arguments(["--scene", scene, "--side-light-scale", "0"]))
    adjusted = prepare_args(arguments(["--station-version", "v2", "--side-light-scale", "0.5"]))
    assert prepare_args(arguments(versions.version_flags(adjusted))).side_light_scale == .5


@pytest.mark.parametrize("source", ["v1/baseline", "v2/placement", None])
def test_copied_data_and_weights_retain_their_environment(tmp_path, source):
    record = {"station_environment": source} if source else {}
    trial = tmp_path / "pick_113"
    (trial / "pick").mkdir(parents=True)
    np.savez(trial / "pick/transitions.npz", phase=[0])
    (trial / "report.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="environment mismatch"):
        load_trials([tmp_path], "pick", "bc", None, environment="v2/open")
    weights = tmp_path / "copied.pt"
    torch.save(record, weights)
    with pytest.raises(ValueError, match="environment mismatch"):
        read_policy(weights, "pick", "cpu", "v2/open")


def test_open_stage_geometry_and_derived_calibration():
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(versions.SCENES["v2"]["open"]))
    assert stage.GetDefaultPrim().GetPath().pathString == "/World"
    evidence = json.loads(versions.SCENES["v2"]["open"].with_name("v4_scene_evidence.json").read_text())
    root = "/World/Workstation"
    cache = UsdGeom.XformCache()
    def z(path):
        return cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root + path)).ExtractTranslation()[2]
    assert z("/RackFrame") == pytest.approx(z("/Rack_A/Slots/R01_C01"))
    assert z("/RackFrame") == pytest.approx(evidence["world_from_rack"][2][3])
    assert z("/RackFrame") == pytest.approx(.875)
    for name in ("Surface", "CenterHolder"):
        assert stage.GetPrimAtPath(f"{root}/Rack_A/Dock/{name}").HasAPI(UsdPhysics.CollisionAPI)
    assert stage.GetPrimAtPath(root + "/Rack_A/Dock/CenterTag").GetAttribute("aruco:id").Get() == 4


def test_scanned_vial_and_absolute_lighting_gain():
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics
    from simulation.lighting import apply_light_scale

    for layout, scene_path in versions.SCENES["v2"].items():
        stage = Usd.Stage.Open(str(scene_path))
        tubes = stage.GetPrimAtPath("/World/Tubes").GetChildren()
        assert len(tubes) == (53 if layout.startswith("transport") else 115)
        p = tubes[0]
        size = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(p).ComputeAlignedRange().GetSize()
        assert tuple(size) == pytest.approx((.0121, .0121, .0436), abs=1e-7)
        for name in ("Cap", "Body"):
            assert p.GetChild(name).HasAPI(UsdPhysics.CollisionAPI)
        assert p.GetAttribute("vial:bodyRadiusM").Get() == pytest.approx(.006)
        shaft = UsdGeom.Cylinder(p.GetChild("Body"))
        assert shaft.GetRadiusAttr().Get() * 2 == pytest.approx(.012)
        cap = np.asarray(UsdGeom.Mesh(p.GetChild("Cap")).GetPointsAttr().Get())
        assert np.ptp(cap[:, :2], axis=0) == pytest.approx([.0121, .0121], abs=1e-8)
        if layout in ("open", "placement"):
            evidence = json.loads(scene_path.with_name("v4_scene_evidence.json").read_text())
            assert evidence["vial_profile"]["body_radius_m"] == pytest.approx(.006)
        rig = "/World/Lighting/"
        attrs = [stage.GetAttributeAtPath(rig + name + ".inputs:intensity")
                 for name in ("Ambient", "SideLamp/Head/Emitter", "SideLamp/Head/RackBounce")]
        attrs.append(stage.GetAttributeAtPath("/World/Materials/LampDiffuser/Preview.inputs:emissiveColor"))
        nominal = [attr.Get() for attr in attrs]
        assert all(value > 0 for value in nominal[:3])
        for room, side in ((1., 0.), (0., 2.), (.5, 2.), (1., 1.)):
            apply_light_scale(stage, room, side)
            for attr, base, gain in zip(attrs, nominal, (room, room*side, room*side, room*side)):
                assert np.asarray(attr.Get()) == pytest.approx(np.asarray(base) * gain)
        assert not stage.GetRootLayer().dirty

    baseline = Usd.Stage.Open(str(versions.SCENES["v1"]["baseline"]))
    earlier = Usd.Stage.Open(str(versions.DERIVATIVE / "open/automatic_sorting_station.usda"))
    for stage in (baseline, earlier):
        assert not stage.GetPrimAtPath("/World/Lighting/Episode2TaskLight")
        old = stage.GetPrimAtPath("/World/Tubes").GetChildren()[0]
        size = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(old).ComputeAlignedRange().GetSize()
        assert size[0] == pytest.approx(.0106)


def test_cap_socket_optics_preserve_geometry_and_contact_material():
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdShade

    for layout, scene in versions.SCENES["v2"].items():
        current = Usd.Stage.Open(str(versions.CAP_LIGHTING / layout / scene.name))
        archived = Usd.Stage.Open(str(versions.SIDE_LAMP / layout / scene.name))
        tube = current.GetPrimAtPath("/World/Tubes").GetChildren()[0]
        cap = tube.GetChild("Cap")
        old_cap = archived.GetPrimAtPath(cap.GetPath())
        for name in ("points", "faceVertexIndices", "faceVertexCounts", "physics:approximation"):
            assert cap.GetAttribute(name).Get() == old_cap.GetAttribute(name).Get()
        cavity = UsdGeom.Subset(cap.GetChild("SocketInterior"))
        assert len(cavity.GetIndicesAttr().Get()) == 145
        binding = UsdShade.MaterialBindingAPI(cavity.GetPrim())
        assert binding.ComputeBoundMaterial()[0].GetPath() == tube.GetPath().AppendPath("Materials/SocketInterior")
        assert binding.ComputeBoundMaterial("physics")[0].GetPath() == UsdShade.MaterialBindingAPI(old_cap).ComputeBoundMaterial("physics")[0].GetPath()


def test_eight_lobe_socket_preserves_outer_cap_and_floor_depth():
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom

    for layout, scene in versions.SCENES["v2"].items():
        stage = Usd.Stage.Open(str(scene))
        parent = Usd.Stage.Open(str(versions.CAP_LIGHTING / layout / scene.name))
        for tube in stage.GetPrimAtPath("/World/Tubes").GetChildren():
            cap = UsdGeom.Mesh(tube.GetChild("Cap"))
            previous = UsdGeom.Mesh(parent.GetPrimAtPath(cap.GetPath()))
            points = np.array(cap.GetPointsAttr().Get())
            old = np.array(previous.GetPointsAttr().Get())
            np.testing.assert_array_equal(points[:-288], old[:-288])
            np.testing.assert_array_equal(points[:, 2], old[:, 2])
            assert cap.GetFaceVertexIndicesAttr().Get() == previous.GetFaceVertexIndicesAttr().Get()
            mouth, floor = points[-288:-144], points[-144:]
            radii = np.linalg.norm(mouth[:, :2], axis=1) * 1000
            peaks = (radii > np.roll(radii, -1)) & (radii > np.roll(radii, 1))
            assert np.count_nonzero(peaks) == 8
            assert (2*radii.max(), 2*radii.min()) == pytest.approx((7.0, 5.6), abs=1e-5)
            np.testing.assert_allclose(floor[:, :2], .91 * mouth[:, :2], atol=1e-9)
            np.testing.assert_allclose(mouth[:, 2] - floor[:, 2], .00095, atol=1e-8)


def test_table_and_scanner_in_all_four_layouts():
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics, UsdShade

    root = "/World/Workstation/"
    v1 = Usd.Stage.Open(str(versions.SCENES["v1"]["baseline"]))
    original = v1.GetPrimAtPath(root + "BarcodeScanner")
    for layout, path in versions.SCENES["v2"].items():
        stage = Usd.Stage.Open(str(path))
        table = stage.GetPrimAtPath(root + "WhiteTransferTable")
        assert table.IsActive()
        for name in ("Top", "BirchLeg_1", "BirchLeg_2", "BirchLeg_3", "BirchLeg_4"):
            solid = table.GetChild(name)
            assert solid.HasAPI(UsdPhysics.CollisionAPI)
            assert UsdShade.MaterialBindingAPI(solid).ComputeBoundMaterial()[0]
        if layout in ("open", "placement"):
            assert len(table.GetChildren()) == 5
        bounds = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(table.GetChild("Top")).ComputeAlignedRange()
        assert tuple(bounds.GetMax()) == pytest.approx((.875, .665, .85))
        assert tuple(bounds.GetMin()) == pytest.approx((.555, -.035, .836))
        scan = stage.GetPrimAtPath(root + "BarcodeScanner")
        assert {c.GetName() for c in scan.GetChildren()} == {c.GetName() for c in original.GetChildren()}
        cache = UsdGeom.XformCache()
        for name in ("EW3200Body", "ReadingView", "WhiteIllumination", "RedAimingLight"):
            src, dest = original.GetChild(name), scan.GetChild(name)
            baseline_specs, composed_specs = src.GetPrimStack(), dest.GetPrimStack()
            assert [s.path for s in baseline_specs] == [s.path for s in composed_specs]
            for a, b in zip(baseline_specs, composed_specs):
                assert filecmp.cmp(a.layer.realPath, b.layer.realPath, shallow=False)
            assert cache.GetLocalToWorldTransform(src) == cache.GetLocalToWorldTransform(dest)
