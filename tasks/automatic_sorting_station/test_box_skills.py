"""Checks for the visual box calibration and pre-release guards."""

from dataclasses import replace
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from box_skills import BoxMove, BoxStation, BoxTelemetry, HingeMotion
from box_vision import BoxCalibration, BoxVision, DockedRim, Support, Tag
from grip_residual import TABLE_SHAPE, GripResidual
from station_geometry import opposed_load, transform
from station_skills import Acceptance, Box, Job, Phase, StationError
from station_vision import Keyframe


def test_nearby_rim_requires_weight_to_leave_the_arms():
    from green_box_placement import rail_took_load

    weight = .5224083 * 9.81
    move = SimpleNamespace(min_airborne_load_n=.8 * weight, max_supported_load_n=.15 * weight)
    # At 1.1 mm above the rail the native wrists read 3.78 N both before and after stopping.
    assert not rail_took_load(3.78, 3.77, .0011, move)
    assert rail_took_load(3.78, 2.6, .0002, move)
    assert not rail_took_load(3.78, 2.6, .004, move)


def test_native_guide_moves_past_an_occlusion_without_reporting_a_box_pose(tmp_path, monkeypatch):
    import green_box_placement as placement
    from station_geometry import BoxPoseUnavailable
    from transfer_monitor import TransferMonitor

    support = Support("Dock_B", np.eye(4), .004, .003, 3.)
    commands, saved, unloaded = [], [], []
    drive = SimpleNamespace(moves={("GreenBox", "Dock_B"): SimpleNamespace(support=support)},
                            local_grips=[np.eye(4), np.eye(4)], measured_pads=np.zeros((2, 3)),
                            body_goal=np.eye(4), rail_grip_heights=[0., 0.], vision_torque=None,
                            transfer_monitor=TransferMonitor(tmp_path, {}, lambda: 1.),
                            save_grip_frames=saved.append,
                            unload_hands_at_support=lambda move, during: unloaded.append(during()[0]))
    monkeypatch.setattr(placement, "share_rail_load", lambda drive, command, heights: commands.append(command))
    targets = [transform(np.eye(3), [x, 0., .0008]) for x in (.0002, .0004)]
    measured = transform(np.eye(3), [.0003, 0., 0.])
    readings = iter((None, measured, measured))

    def observe():
        pose = next(readings)
        if pose is None:
            raise BoxPoseUnavailable("The hands cover the box walls.")
        return pose, 0.

    result = {"phases": []}
    placement.guide_from_rail(drive, targets, np.eye(4), observe, result)
    assert len(commands) == 2 and commands[-1][0, 3] == pytest.approx(.0004)
    assert saved == ["guide_occluded"] and result["missing_guide_views"] == 1
    np.testing.assert_array_equal(unloaded[0], measured)


def test_native_guide_recovers_measured_lateral_lag_before_leveling(tmp_path, monkeypatch):
    import green_box_placement as placement
    from transfer_monitor import TransferMonitor

    def at(x, angle):
        rotation = Rotation.from_euler("x", angle, degrees=True).as_matrix()
        return transform(rotation, np.array([x, 0., 0.]) - rotation @ placement.BOTTOM.mean(axis=0))

    start = at(-.006, 8.)
    support = Support("Dock_B", at(0., 0.), .004, .003, 3.)
    unloaded = []
    drive = SimpleNamespace(moves={("GreenBox", "Dock_B"): SimpleNamespace(support=support)},
                            local_grips=[np.eye(4), np.eye(4)], measured_pads=np.zeros((2, 3)),
                            body_goal=start.copy(), rail_grip_heights=[0., 0.], vision_torque=None,
                            transfer_monitor=TransferMonitor(tmp_path, {}, lambda: 1.),
                            unload_hands_at_support=lambda move, during: unloaded.append(during()[0]))
    monkeypatch.setattr(placement, "share_rail_load", lambda drive, command, heights: setattr(drive, "body_goal", command.copy()))

    def observe():
        seen = drive.body_goal.copy()
        seen[0, 3] -= .002
        return seen, 0.

    path = [at(-.002, 8.), at(-.001, 8.), at(0., 0.)]
    for waypoint in path:
        waypoint[2, 3] += .0008
    result = {"phases": []}
    placement.guide_from_rail(drive, path, start, observe, result)
    alignment = result["slot_alignment"]
    assert alignment["strokes"] > 0
    assert np.linalg.norm(alignment["initial_xy_error_m"]) > .001
    assert np.linalg.norm(alignment["final_xy_error_m"]) <= .00035
    np.testing.assert_allclose(placement.bottom_xy(unloaded[0]), placement.bottom_xy(support.world_from_body), atol=.00035)


def test_native_guide_adjusts_a_box_that_is_still_bridging_the_slot(tmp_path, monkeypatch):
    import green_box_placement as placement
    from transfer_monitor import TransferMonitor

    goal = np.eye(4)
    support = Support("Dock_B", goal, .004, .003, 3.)
    seen = transform(Rotation.from_euler("x", 7., degrees=True).as_matrix(), np.zeros(3))
    seen[:2, 3] += placement.bottom_xy(goal) + [0., .005] - placement.bottom_xy(seen)
    seen[2, 3] += -.05 - placement.apply(seen, placement.BOTTOM)[:, 2].min()
    result = {"phases": []}
    unloaded = []
    drive = SimpleNamespace(moves={("GreenBox", "Dock_B"): SimpleNamespace(support=support)},
                            local_grips=[np.eye(4), np.eye(4)], measured_pads=np.zeros((2, 3)),
                            body_goal=seen.copy(), rail_grip_heights=[0., 0.], vision_torque=None,
                            transfer_monitor=TransferMonitor(tmp_path, {}, lambda: 1.),
                            unload_hands_at_support=lambda move, during: unloaded.append(during()[0]))

    def advance(drive, command, heights):
        nonlocal seen
        if result["phases"][-1] == "adjust_at_slot":
            seen = command @ np.linalg.inv(drive.body_goal) @ seen
        drive.body_goal = command.copy()

    monkeypatch.setattr(placement, "share_rail_load", advance)
    last = goal.copy()
    last[2, 3] += .0008
    placement.guide_from_rail(drive, [last], seen.copy(), lambda: (seen.copy(), 0.), result)
    recovery = result["final_slot_adjustment"]
    assert max(recovery["before_corner_error_m"]) > .015
    assert recovery["strokes"] > 0
    np.testing.assert_allclose(recovery["after_corner_error_m"], 0., atol=1.e-9)
    np.testing.assert_allclose(unloaded[0], goal, atol=1.e-9)


def test_rail_side_grip_cancels_the_moment_from_unequal_contact_heights():
    from green_box_placement import rail_load_targets

    inward = np.array([0., 1., 0.])
    span = np.array([-.026, .126, -.0091])
    weight = .522408 * 9.81
    vertical = rail_load_targets(span, inward, 10., weight)
    assert sum(vertical) == pytest.approx(.68 * weight)
    assert 0. < vertical[0] < vertical[1]
    up = np.array([0., 0., 1.])
    moment = np.cross(span * .5, -10. * inward + vertical[1] * up)
    moment += np.cross(-span * .5, 10. * inward + vertical[0] * up)
    assert moment @ np.cross(inward, up) == pytest.approx(0.)
    assert rail_load_targets([0., .126, 0.], inward, 10., weight) == pytest.approx([.34 * weight] * 2)


def test_two_finger_wrench_resolves_extra_moments_only_when_the_arm_can_observe_them():
    linear = np.column_stack((.3 * np.eye(3), np.zeros((3, 3))))
    angular = np.column_stack((np.eye(3), np.eye(3)))
    inward = np.array([0., 1., 0.])
    effort = linear.T @ [1.1, 9., 2.6] + angular.T @ [.11, .07, -.02]
    np.testing.assert_allclose(opposed_load(linear, effort, inward, angular_jacobian=angular), [9., 2.6, -.02])
    angular[:2] = 0.
    reduced = opposed_load(linear, effort, inward, yaw_jacobian=angular[2])
    np.testing.assert_allclose(opposed_load(linear, effort, inward, angular_jacobian=angular), reduced)


@pytest.mark.parametrize("metric_depth", (True, False))
def test_box_body_pose_comes_from_a_calibrated_d435_marker(metric_depth):
    intrinsics = np.array([[605., 0., 320.], [0., 605., 240.], [0., 0., 1.]])
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    camera = SimpleNamespace(K=intrinsics, flange_from_camera=np.eye(4), markers=cv2.aruco.ArucoDetector(dictionary))
    tag = Tag(18, .08, transform(np.eye(3), [.01, .015, .0]))
    surface = np.array([[-.04, .04, 0.], [.04, .04, 0.], [.04, -.04, 0.], [-.04, -.04, 0.]])
    turn = Rotation.from_euler("xyz", [176., -18., 3.], degrees=True)
    center = np.array([.03, -.02, .44])
    pixels, _ = cv2.projectPoints(surface, turn.as_rotvec(), center, intrinsics, None)
    texture = cv2.aruco.generateImageMarker(dictionary, 18, 200)
    warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [199, 0], [199, 199], [0, 199]]),
                                       pixels[:, 0, :].astype(np.float32))
    mono = cv2.warpPerspective(texture, warp, (640, 480), flags=cv2.INTER_NEAREST, borderValue=255)
    if metric_depth:
        rows, columns = np.indices((480, 640))
        rays = np.stack((columns, rows, np.ones_like(rows)), axis=2) @ np.linalg.inv(intrinsics).T
        normal = turn.as_matrix()[:, 2]
        depth = (center @ normal) / (rays @ normal)
    else:
        depth = np.full((480, 640), .44)
    frame = Keyframe(cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR), depth, np.eye(4))
    vision = BoxVision(camera, {"GreenBox": SimpleNamespace(body_tags=(tag,))}, tag, np.eye(4))
    observed = vision.body_pose("GreenBox", frame)
    assert observed is not None
    estimated_tag = observed @ tag.object_from_tag
    assert np.linalg.norm(estimated_tag[:3, 3] - center) < (.001 if metric_depth else .006)
    angle = np.rad2deg(Rotation.from_matrix(estimated_tag[:3, :3].T @ turn.as_matrix()).magnitude())
    assert angle < (.15 if metric_depth else 3.0)


def test_hinge_approach_follows_rigid_arc():
    mechanism = HingeMotion(np.array([.1, 0., 0.]), np.array([1., 0., 0.]),
                            transform(np.eye(3), [.1, -.05, .02]), 125., 5.)
    poses = tuple(mechanism.arc(np.eye(4), 0., 125.))
    assert np.allclose(poses[0], mechanism.closed_flange_in_body)
    distances = [np.linalg.norm(pose[:3, 3] - mechanism.pivot_body_m) for pose in poses]
    assert np.ptp(distances) <= 1e-8
    angle = Rotation.from_matrix(poses[-1][:3, :3]).as_rotvec(degrees=True)
    assert np.allclose(angle, [125., 0., 0.])


def test_docked_body_can_be_located_from_metric_color_rim_when_side_tags_are_hidden():
    intrinsics = np.array([[605., 0., 320.], [0., 605., 240.], [0., 0., 1.]])
    camera = SimpleNamespace(K=intrinsics, flange_from_camera=np.eye(4))
    body = transform(np.eye(3), [0., 0., .46])
    support = Support("Dock_B", body, .004, .003, 3.)
    true_xform = transform(Rotation.from_euler("z", 1.1, degrees=True).as_matrix(), [.0012, -.0008, .46])
    local = np.array([[-.0625, -.0625, 0.], [.0625, -.0625, 0.], [.0625, .0625, 0.], [-.0625, .0625, 0.]])
    points = local @ true_xform[:3, :3].T + true_xform[:3, 3]
    pixels = points @ intrinsics.T
    polygon = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(np.int32)
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.polylines(image, [polygon], True, (10, 205, 222), thickness=3)
    frame = Keyframe(image, np.full((480, 640), .46), np.eye(4))
    rim = DockedRim((-.0625, -.0625), (.0625, .0625), 0., (16, 39))
    settings = BoxCalibration((), (), np.eye(4), np.array([0., 1., 0.]), np.eye(4), .012545, .015,
                              (support,), rim)
    tag = Tag(24, .045, np.eye(4))
    vision = BoxVision(camera, {"YellowBox": settings}, tag, np.eye(4))
    measured = vision.body_pose("YellowBox", frame, detections={})
    assert measured is not None
    assert np.linalg.norm(measured[:3, 3] - true_xform[:3, 3]) < .0008
    assert np.rad2deg(Rotation.from_matrix(measured[:3, :3].T @ true_xform[:3, :3]).magnitude()) < .5


class BoxDriveFixture:
    def __init__(self, fault):
        self.fault = fault
        self.xyz = np.array([.1, .2, .05])
        self.jaws = False
        self.slip = False
        self.attitude = np.eye(3)
        self.load = 0.0
        self.actions = []

    def box_telemetry(self, box):
        contact_in_body = np.array([.105, 0., 0.])
        contact = self.xyz + contact_in_body
        xform = transform(self.attitude, contact - self.attitude @ contact_in_body)
        gripper_xyz = contact - [0., 0., .01 if self.slip else 0.]
        grippers = (transform(np.eye(3), gripper_xyz), transform(np.eye(3), gripper_xyz))
        other_view = transform(self.attitude, self.xyz + [.01, 0., 0.]) if self.jaws and self.fault == "view_conflict" else None
        if self.jaws and self.fault == "view_pivot":
            attitude = Rotation.from_euler("z", 1.4, degrees=True).as_matrix()
            other_view = transform(attitude, contact - attitude @ contact_in_body)
        at_release = self.actions and self.actions[-1] == "settle"
        capture = .90 if at_release and self.fault == "stale_camera" else 1.0
        arm = .90 if at_release and self.fault == "stale_gripper" else 1.0
        frames = tuple(SimpleNamespace(pose=view, captured_at=capture) for view in (other_view, xform)
                       if view is not None)
        vertical = None
        if at_release and self.fault == "cancelled_load":
            vertical = (1.2, -1.2)
        elif at_release and self.fault == "small_individual_load":
            vertical = (.075, .025)
        elif at_release and self.fault == "invalid_individual_load":
            vertical = (0., np.nan)
        gap = (.0062, .005) if self.fault == "jaw_gap" and "lift" in self.actions else (.005, .005)
        return BoxTelemetry(frames, grippers, (4., 4.) if self.jaws else (0., 0.), gap,
                            self.load, arm, arm_vertical_forces_n=vertical)

    def grip_opposed_sides(self, box, start):
        self.jaws = True
        self.actions.append("grip")
        if self.fault == "grip":
            raise StationError("The opposed grip failed after making contact.")

    def lift_together(self, height, *, during):
        self.xyz += [0., 0., height]
        self.load = np.inf if self.fault == "load_feedback" else 4.0
        self.actions.append("lift")
        self.slip = self.fault == "slip"
        if self.fault == "contact_pivot":
            self.attitude = Rotation.from_euler("z", 1.4, degrees=True).as_matrix()
        during()

    def carry_together(self, start, goal, *, during):
        self.xyz = goal[:3, 3].copy()
        self.attitude = np.eye(3)
        self.load = {"unsupported": 4., "downward_load": -4., "cancelled_load": 0.}.get(self.fault, .1)
        self.actions.append("carry")
        during()

    def settle(self, seconds):
        self.actions.append("settle")

    def release_both(self):
        self.actions.append("release")

    def stop_arms(self):
        self.actions.append("stop")


@pytest.mark.parametrize("cameras", [("wrist",), ("wrist", "opposite", "side")])
def test_each_box_uses_its_settled_view_when_the_other_view_sees_it_in_passing(cameras):
    job = Job("Rack_A/F1", "Rack_B/H2", "Replace the box")
    old = Box(job.table, (.7, .1, .9), 0., True, True)
    new = Box(job.table, (.6, .2, .9), 0., True, True)
    pairs = {key: tuple(SimpleNamespace(view=key, captured_at=stamp + offset, camera_name=camera,
                                        jpeg=lambda: b"image") for offset in (0., .2) for camera in cameras)
             for key, stamp in ((None, 5.), (job.old_box, 6.), (job.new_box, 7.))}
    results = {
        None: ({}, True),
        job.old_box: ({job.old_box: old}, None),
        job.new_box: ({job.old_box: Box(stable=False), job.new_box: new}, None),
    }
    drive = SimpleNamespace(box_keyframes=lambda phase, move_to_observation: pairs)
    vision = SimpleNamespace(inspect=lambda readings, contents_for: results[readings[0].view])
    vials = SimpleNamespace(pick_vial=None, place_vial=None, evidence=lambda *_: None,
                            seating_frames=lambda *_: None, grip=SimpleNamespace(held=lambda _: False),
                            drive=SimpleNamespace(insertion_feedback=lambda: None))
    station = BoxStation(vials, drive, vision, job, None, {}, {}, clock=lambda: 8.)
    observed = station.observe(Phase.INSTALL)
    assert observed.boxes == {job.old_box: old, job.new_box: new}
    assert observed.dock_empty is True
    assert len(observed.frames_jpeg) == 6 * len(cameras)
    directed = [(f"{target} / wrist", epoch * len(cameras))
                for target, epoch in zip((job.dock, job.old_box, job.new_box), (1, 3, 5), strict=True)]
    auxiliary = [(camera, 5 * len(cameras) + i) for i, camera in enumerate(cameras) if i]
    assert list(observed.planner_views) == directed + auxiliary
    assert observed.captured_at == 5.


@pytest.mark.parametrize("fault,direct_force,record_excursion", [
    (fault, direct, False)
    for direct in (True, False)
    for fault in (None, "contact_pivot", "slip", "jaw_gap", "unsupported", "downward_load", "grip",
                  "load_feedback", "view_conflict", "view_pivot", "stale_camera", "stale_gripper",
                  "cancelled_load", "small_individual_load", "invalid_individual_load")
] + [(fault, False, True) for fault in ("slip", "jaw_gap", "unsupported", "cancelled_load", "stale_camera")])
def test_bimanual_trial_lift_and_supported_release(fault, direct_force, record_excursion, tmp_path):
    goal = Support("Dock_B", transform(np.eye(3), [.4, .1, .05]), .0015, .001, 2.)
    job = Job("Rack_A/F1", "Rack_B/H2", "Replace the box")
    acceptance = Acceptance(.047, .027, .002, 2., 70.)
    vials = SimpleNamespace(pick_vial=None, place_vial=None)
    drive = BoxDriveFixture(fault)
    if record_excursion:
        from transfer_monitor import TransferMonitor

        drive.transfer_monitor = TransferMonitor(tmp_path, {}, lambda: 1.01)
    if not direct_force:
        read = drive.box_telemetry

        def effort_feedback(box):
            sample = read(box)
            vertical = sample.arm_vertical_forces_n
            if vertical is None:
                vertical = (.5 * sample.arm_supported_load_n,) * 2
            return replace(sample, grip_force_n=None, arm_vertical_forces_n=vertical)

        drive.box_telemetry = effort_feedback
    start = Support(job.table, transform(np.eye(3), drive.xyz), .0015, .001, 2.)
    vision = SimpleNamespace(body_pose=lambda box, frame: frame.pose,
                             calibration={job.new_box: SimpleNamespace(supports=(start,),
                                                                       center_in_body=np.array([.105, 0., 0.]))})
    move = BoxMove(goal, .03, (2., 2.) if direct_force else None, .001, 2., 2.5, .4)
    station = BoxStation(vials, drive, vision, job, acceptance, {}, {(job.new_box, job.dock): move},
                         clock=lambda: 1.01, motion_sample_max_age_s=.04)
    if fault in (None, "contact_pivot", "view_pivot", "small_individual_load"):
        result = station.move_box_bimanual(job.new_box, job.dock)
        assert result.grip_stable and result.stable_at_goal_before_release
        assert drive.actions == ["grip", "lift", "carry", "settle", "release"]
    elif record_excursion and fault in ("slip", "jaw_gap", "unsupported", "downward_load", "cancelled_load", "stale_camera"):
        result = station.move_box_bimanual(job.new_box, job.dock)
        assert drive.actions[-1] == "release"
        assert result.grip_stable == (fault not in ("slip", "jaw_gap"))
        if fault == "slip":
            events = [json.loads(row) for row in (tmp_path / "transfer_events.jsonl").read_text().splitlines()]
            assert any(record["kind"] == "grasp_slip" and record["slip_m"] == pytest.approx(.01) for record in events)
        if fault == "stale_camera":
            assert not result.stable_at_goal_before_release
            assert drive.transfer_monitor.counts["release_visibility"] == 1
    else:
        message = "jaw gap changed 1.200 mm" if fault == "jaw_gap" else "slipped|settle|grip failed|uncertain"
        with pytest.raises(StationError, match=message):
            station.move_box_bimanual(job.new_box, job.dock)
        assert drive.actions[-1] == "stop" and "release" not in drive.actions


def test_opposed_load_projects_gravity_compensated_effort_and_rejects_rank_loss():
    jacobian = np.array([[.4, .2, 0., 0., .1, 0.], [.1, -.3, .2, .1, 0., 0.], [.1, .2, -.2, 0., .3, 0.]])
    inward = np.array([0., -1., 0.])
    expected = np.array([9.2, -1.3])
    effort = jacobian.T @ (expected[0] * inward + np.array([0., 0., expected[1]]))
    np.testing.assert_allclose(opposed_load(jacobian, effort, inward), expected)
    yaw_jacobian = np.array([0., 0., 0., 0., 0., 1.])
    yaw_moment_nm = -.18
    np.testing.assert_allclose(opposed_load(jacobian, effort + yaw_moment_nm * yaw_jacobian, inward,
                                           yaw_jacobian=yaw_jacobian), [*expected, yaw_moment_nm])
    with pytest.raises(StationError, match="cannot resolve"):
        opposed_load(np.zeros_like(jacobian), effort, inward)


def test_final_press_checks_the_low_corner_and_the_high_corner_of_the_box():
    from green_box_placement import CENTER, floor_errors
    from markerless_box_vision import PLANE_FIT_TOLERANCE_M

    goal = Support("Dock_B", np.eye(4), .004, .003, 3.)
    proud = transform(np.eye(3), [0., 0., .002])
    assert goal.contains(proud)
    np.testing.assert_allclose(floor_errors(proud, goal, after_press=False, tolerance=PLANE_FIT_TOLERANCE_M), .002)
    with pytest.raises(StationError, match="bottom corner"):
        floor_errors(proud, goal, after_press=True, tolerance=PLANE_FIT_TOLERANCE_M)
    rotation = Rotation.from_euler("y", 2., degrees=True).as_matrix()
    tilted = transform(rotation, CENTER - rotation @ CENTER)
    assert goal.contains(tilted)
    with pytest.raises(StationError, match="bottom corner"):
        floor_errors(tilted, goal, after_press=True, tolerance=PLANE_FIT_TOLERANCE_M)
    np.testing.assert_allclose(floor_errors(np.eye(4), goal, after_press=True, tolerance=PLANE_FIT_TOLERANCE_M), 0.)


@pytest.mark.parametrize("fault", (None, "unsupported", "moves_during_swap", "slips_after_swap", "press_fails"))
def test_regrasp_requires_support_and_only_a_verified_press_permits_opening(fault):
    job = Job("Rack_A/F1", "Rack_B/H2", "Install the full green box")
    drive = BoxDriveFixture(None)
    source = Support(job.table, transform(np.eye(3), drive.xyz.copy()), .004, .003, 2.)
    goal = replace(source, name=job.dock, world_from_body=transform(np.eye(3), [.4, .1, .05]))
    rim = replace(goal, name="dock rail", world_from_body=transform(np.eye(3), [.41, .17, .065]))
    move = BoxMove(goal, .03, None, .001, 2., 2.5, .4)
    acceptance = Acceptance(.047, .027, .002, 2., 70.)
    vision = SimpleNamespace(body_pose=lambda box, frame: frame.pose,
                             calibration={job.new_box: SimpleNamespace(supports=(source, goal),
                                                                       center_in_body=np.array([.105, 0., 0.]))})
    station = BoxStation(SimpleNamespace(pick_vial=None, place_vial=None), drive, vision, job, acceptance, {},
                         {(job.new_box, job.dock): move}, clock=lambda: 1.01, motion_sample_max_age_s=.04)
    read = drive.box_telemetry
    wrist_shift = np.zeros(3)

    def sample(box):
        obs = read(box)
        grippers = [g.copy() for g in obs.world_from_grippers]
        for gripper in grippers:
            gripper[:3, 3] += wrist_shift
        return replace(obs, grip_force_n=None, arm_vertical_forces_n=(.5 * drive.load,) * 2,
                       world_from_grippers=grippers)

    def staged(lifted, dock, *, during, regrasp):
        drive.xyz = rim.world_from_body[:3, 3].copy()
        drive.load = 3. if fault == "unsupported" else .1
        during()

        def swap(check):
            drive.actions.append("swap")
            wrist_shift[1] = .025
            if fault == "moves_during_swap":
                drive.xyz[0] += .003
            check()

        regrasp(rim, swap)
        if fault == "slips_after_swap":
            wrist_shift[2] += .003
        drive.xyz = dock[:3, 3].copy()
        during()

    def press(lid_closed_deg):
        assert drive.actions[-1] == "release"
        drive.actions.append("press")
        if fault == "press_fails":
            raise StationError("press failed")

    drive.box_telemetry = sample
    drive.carry_with_supported_regrasp = staged
    drive.press_and_verify_seat = press
    with pytest.raises(StationError, match="verified seating press"):
        station.open_lid(job.new_box)
    if fault is None:
        result = station.move_box_bimanual(job.new_box, job.dock)
        assert result.grip_stable and drive.actions[-2:] == ["release", "press"]
        station.follow_hinge = lambda box, opening: drive.actions.append("open")
        station.open_lid(job.new_box)
        assert drive.actions[-1] == "open"
    else:
        with pytest.raises(StationError):
            station.move_box_bimanual(job.new_box, job.dock)
        assert "swap" not in drive.actions if fault == "unsupported" else "swap" in drive.actions
        assert ("release" in drive.actions) == (fault == "press_fails")
        with pytest.raises(StationError, match="verified seating press"):
            station.open_lid(job.new_box)


@pytest.mark.parametrize("hard_slip", (False, True))
def test_residual_requests_force_only_during_carry_and_preserves_stop(hard_slip):
    class DriftDrive(BoxDriveFixture):
        def __init__(self):
            super().__init__(None)
            self.stamp = 1.
            self.drift_m = 0.
            self.offsets = []

        def box_telemetry(self, box):
            sample = super().box_telemetry(box)
            frames = tuple(SimpleNamespace(pose=frame.pose, captured_at=self.stamp) for frame in sample.frames)
            grippers = tuple(frame.copy() for frame in sample.world_from_grippers)
            for frame in grippers:
                frame[2, 3] += self.drift_m
            return replace(sample, frames=frames, world_from_grippers=grippers, arm_sampled_at=self.stamp)

        def carry_together(self, start, goal, *, during):
            self.actions.append("carry")
            during()
            self.stamp += .10
            self.drift_m = .0007
            during()
            self.stamp += .10
            self.drift_m = .0022 if hard_slip else .0007
            during()
            self.xyz = goal[:3, 3].copy()
            self.load = .10

        def set_grip_force_offset(self, value):
            self.offsets.append((self.actions[-1] if self.actions else "start", value))

    drive = DriftDrive()
    job = Job("Rack_A/F1", "Rack_B/H2", "Replace the box")
    support = Support(job.table, transform(np.eye(3), drive.xyz), .0015, .001, 2.)
    goal = Support(job.dock, transform(np.eye(3), [.4, .1, .05]), .0015, .001, 2.)
    vision = SimpleNamespace(body_pose=lambda box, frame: frame.pose, calibration={
        job.new_box: SimpleNamespace(supports=(support,), center_in_body=np.zeros(3))})
    q_values = np.zeros(TABLE_SHAPE)
    q_values[..., -1] = 1.
    station = BoxStation(SimpleNamespace(pick_vial=None, place_vial=None), drive, vision, job,
                         Acceptance(.047, .027, .002, 2., 70.), {},
                         {(job.new_box, job.dock): BoxMove(goal, .03, (2., 2.), .001, 2., 2.5, .4)},
                         clock=lambda: drive.stamp + .01, motion_sample_max_age_s=.04,
                         grip_residual=GripResidual(q_values))
    if hard_slip:
        with pytest.raises(StationError, match="slipped 2.20 mm"):
            station.move_box_bimanual(job.new_box, job.dock)
        assert drive.actions[-1] == "stop" and "release" not in drive.actions
    else:
        assert station.move_box_bimanual(job.new_box, job.dock).stable_at_goal_before_release
    assert [stage for stage, value in drive.offsets if value > 0.] == (["carry"] if hard_slip else ["carry", "carry"])
    assert drive.offsets[-1][1] == 0.
