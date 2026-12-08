"""Regression tests for local motion authority and the Responses contract."""

from contextlib import contextmanager
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import station_vision
from piper_v4_drive import ArmSample, PiperV4Drive, RgbdCapture, V4Calibration
from place_vial import (
    Feedback, GripCalibration, InsertionCalibration, InsertionMonitor, InsertionTrip, align_vial_bottom, place_vial,
)
from responses_selector import MODEL, NAMESPACE, ResponsesSelector
from station_geometry import transform
from station_skills import (
    Acceptance, Box, CarryCheck, Job, LiftCheck, Observation, Obstructed, Phase, Slot,
    StationController, StationError, ToolCall, schema,
)
from station_vision import Keyframe, StationVision, held_vial_bottom, inspect_held_opening
from v4_skills import VialStation


ACCEPTANCE = Acceptance(.047, .027, .002, 2.0, 70.0)
ROUTE = ("Rack_A/F1", "Rack_B/H2")
DETENTS = ("A1", "A2")
ALL_SKILLS = ["pick_vial", "place_vial", "close_lid", "move_box_bimanual", "move_box_bimanual", "open_lid"]


def first_call(tools):
    tool = tools[0]
    return ToolCall(tool["name"], {key: value["enum"][0] for key, value in tool["parameters"]["properties"].items()})


class FirstOffered:
    def __init__(self):
        self.offers = []
        self.results = []

    def select(self, instruction, observation, tools):
        self.offers.append([tool["name"] for tool in tools])
        return first_call(tools)

    def result(self, result):
        self.results.append(result)


class StationFixture:
    def __init__(self, *, obstruct=False, seated=True, contents=DETENTS):
        self.nonce = 0
        self.now = 0.0
        self.moves = []
        self.block_once = obstruct
        self.recovery_checks = []
        self.lifted = self.released = self.cover_closed = self.removed = self.installed = self.cover_opened = False
        self.seated = seated
        self.contents = contents

    def observe(self, phase, *, retry_alignment=False):
        self.nonce += 1
        self.recovery_checks.append(retry_alignment)
        source = Slot("empty" if self.lifted else "occupied")
        target = Slot("occupied", top_error_m=.0009, xy_error_m=.001129, top_stable=True,
                      vial_in_opening=self.seated) if self.released else Slot("empty")
        boxes = {
            "YellowBox": Box("WhiteTable" if self.removed else "Dock_B", (0., 0., 0.),
                             0.0 if self.cover_closed else 125.0, True, True),
            "GreenBox": Box("Dock_B" if self.installed else "WhiteTable", (0., 0., 0.),
                            125.0 if self.cover_opened else 0.0, True, True,
                            self.contents if self.cover_opened else None),
        }
        return Observation(f"obs_{self.nonce:03d}", self.now, (b"frame",), dict(zip(ROUTE, (source, target))),
                           boxes, self.lifted and not self.released, self.removed and not self.installed,
                           retry_alignment)

    def pick_vial(self, source_slot):
        self.moves.append("pick_vial")
        self.lifted = True
        return LiftCheck(.0496, True)

    def place_vial(self, target_slot):
        self.moves.append("place_vial")
        if self.block_once:
            self.block_once = False
            raise Obstructed({"held_after_retreat": True})
        self.released = True

    def close_lid(self, box):
        self.moves.append("close_lid")
        self.cover_closed = True

    def move_box_bimanual(self, box, destination):
        self.moves.append("move_box_bimanual")
        if box == "YellowBox":
            assert destination == "WhiteTable"
            self.removed = True
        else:
            assert destination == "Dock_B"
            self.installed = True
        return CarryCheck(.035, .0006, True, True)

    def open_lid(self, box):
        self.moves.append("open_lid")
        self.cover_opened = True


def controller(fixture, **kwargs):
    job = Job(*ROUTE, "Transfer and replace", new_box_load=frozenset(DETENTS), **kwargs)
    return StationController(fixture, job, ACCEPTANCE, clock=lambda: fixture.now)


def test_archived_pose_limits_are_discarded_when_reading_a_contract():
    current = asdict(ACCEPTANCE)
    archived = {**current, "vial_xy_error_m": .00105, "vial_height_error_m": .00055}
    assert asdict(Acceptance(**archived)) == current
    assert set(current).isdisjoint({"vial_xy_error_m", "vial_height_error_m"})


@pytest.mark.parametrize("arrived,contents,terminal", [(True, DETENTS, Phase.DONE), (True, DETENTS[:1], Phase.PAUSED),
                                                       (False, DETENTS, Phase.PAUSED)])
def test_native_recovered_slip_can_open_and_still_requires_the_payload(tmp_path, arrived, contents, terminal):
    from transfer_monitor import TransferMonitor

    fixture = StationFixture(contents=contents)
    fixture.removed = fixture.cover_closed = True

    def recovered(box, destination):
        fixture.installed = arrived
        return CarryCheck(.021, .0063, False, False)

    fixture.move_box_bimanual = recovered
    gate = controller(fixture)
    gate.phase = Phase.INSTALL
    gate.transfer_monitor = TransferMonitor(tmp_path, {}, lambda: fixture.now)
    selector = FirstOffered()
    assert gate.run(selector) is terminal
    assert selector.results[0].details["historical_grasp_checks_passed"] is False
    assert selector.results[0].details["trial_lift_check_passed"] is False
    assert fixture.cover_opened == arrived


def test_six_verified_skills_with_obstruction_and_fresh_optical_retry():
    fixture = StationFixture(obstruct=True)
    selected = FirstOffered()
    gate = controller(fixture)
    assert gate.run(selected) is Phase.DONE
    assert fixture.moves == ["pick_vial", "place_vial", *ALL_SKILLS[1:]]
    assert selected.offers == [["pick_vial"], ["place_vial"], ["reobserve", "pause"],
                               *[[name] for name in ALL_SKILLS[1:]]]
    assert [item.status for item in selected.results] == [
        "verified", "obstructed", "observed", *["verified"] * 5,
    ]
    assert selected.results[2].details["retry_alignment_clear"] is True


def test_unseated_vial_cannot_advance_to_lid_or_create_placement_record():
    fixture = StationFixture(seated=False)
    gate = controller(fixture)
    assert gate.run(FirstOffered()) is Phase.PAUSED
    assert gate.placement is None
    assert fixture.moves == ALL_SKILLS[:2]


@pytest.mark.parametrize("held,source,target_state,inserted,stable,floor_supported,ok", [
    (False, "empty", "occupied", True, True, True, True),
    (True, "empty", "occupied", True, True, True, False),
    (False, "occupied", "occupied", True, True, True, False),
    (False, "empty", "empty", False, False, False, False),    # Fell elsewhere.
    (False, "empty", "occupied", True, True, False, False),   # Jammed above the slot floor.
    (False, "empty", "occupied", True, False, True, False),   # Still moving.
    (False, "empty", "unknown", None, False, True, False),   # Occluded.
    (False, "empty", "occupied", None, True, True, False),   # No evidence of insertion.
])
def test_only_a_confirmed_placement_updates_inventory(held, source, target_state, inserted, stable,
                                                     floor_supported, ok):
    fixture = StationFixture()
    gate = controller(fixture, transfer_only=True)
    gate.phase = Phase.PLACE
    gate.simulation_placement_check = lambda: floor_supported
    target = Slot(target_state, xy_error_m=.001129, top_error_m=.0009, top_stable=stable, vial_in_opening=inserted)
    fixture.observe = lambda phase, **kw: Observation("post_release", 0., (b"frame",),
                                                       dict(zip(ROUTE, (Slot(source), target))), held=held)
    result = gate.perform(ToolCall("place_vial", {"target_slot": ROUTE[1]}))
    expected = "verification_inconclusive" if inserted is None else "verification_failed"
    assert result.status == ("verified" if ok else expected)
    assert gate.phase is (Phase.DONE if ok else Phase.PAUSED)
    assert bool(gate.placement) == ok


def test_commissioning_stops_after_verified_closure():
    fixture = StationFixture()
    selected = FirstOffered()
    assert controller(fixture).run(selected, until_phase=Phase.REMOVE) is Phase.REMOVE
    assert fixture.moves == ALL_SKILLS[:3]
    assert [result.status for result in selected.results] == ["verified"] * 3


def test_failed_live_observation_reports_pause_before_moving():
    class InterruptedCamera(StationFixture):
        def observe(self, phase, *, retry_alignment=False):
            if self.nonce == 1:
                raise StationError("D435 live observation failed.")
            return super().observe(phase, retry_alignment=retry_alignment)

    fixture, selected = InterruptedCamera(), FirstOffered()
    assert controller(fixture).run(selected) is Phase.PAUSED
    assert not fixture.moves
    assert [(item.skill, item.status, item.details["reason"]) for item in selected.results] == [
        ("pick_vial", "paused", "D435 live observation failed.")
    ]


def test_v4_pickup_requires_a_visible_shaft_after_the_lift():
    frame = Keyframe(np.zeros((64, 64, 3), dtype=np.uint8), np.zeros((64, 64)), np.eye(4))
    recorded = []
    drive = SimpleNamespace(keyframe=lambda: frame, settle=lambda _: None, pickup=lambda _: LiftCheck(.05, True))
    camera = SimpleNamespace(K=np.eye(3), flange_from_camera=np.eye(4))
    station = VialStation(drive, camera, Job(*ROUTE, "Transfer"), GripCalibration(.12, .004, .009), None,
                          tip_in_flange=[0., 0., .11], vial_radius_m=.0046,
                          seating_frames=lambda name, frames: recorded.append((name, len(frames))))
    with pytest.raises(StationError, match="shaft"):
        station.pick_vial(ROUTE[0])
    assert recorded == [("obs_000_held_lift", 3)]


def test_changed_new_box_contents_fails_open_verification():
    fixture = StationFixture(contents=DETENTS[:1])
    selected = FirstOffered()
    assert controller(fixture).run(selected) is Phase.PAUSED
    assert selected.results[-1].status == "verification_failed"
    assert fixture.moves == ALL_SKILLS


def test_expired_or_altered_observation_cannot_trigger_motion():
    fixture = StationFixture()
    gate = controller(fixture)
    observed = gate.observe()
    call = first_call(gate.offered(observed))
    fixture.now += 21
    assert gate.execute(call, observed).status == "stale_observation"
    with pytest.raises(StationError, match="current"):
        gate.execute(call, observed)
    observed = gate.observe()
    fixture.released = True
    assert gate.execute(first_call(gate.offered(observed)), observed).status == "precondition_changed"
    assert not fixture.moves


def test_expired_camera_bundle_is_reacquired_before_selection():
    class SlowCamera(StationFixture):
        def observe(self, phase, *, retry_alignment=False):
            observation = super().observe(phase, retry_alignment=retry_alignment)
            if self.nonce == 1:
                return replace(observation, captured_at=self.now - 21.)
            return observation

    fixture, selector = SlowCamera(), FirstOffered()
    gate = controller(fixture)
    events = []
    gate.event = lambda name, fields: events.append((name, fields))
    assert gate.run(selector, until_phase=Phase.PLACE) is Phase.PLACE
    assert events[0] == ("observation_expired", {"observation_id": "obs_001"})
    assert [data["arguments"]["observation_id"] for name, data in events if name == "call"] == ["obs_002"]
    assert fixture.moves == ["pick_vial"]


class FakeResponseItem(SimpleNamespace):
    def model_dump(self, **kwargs):
        return vars(self)


def response(index, skill, arguments, *, namespace=None):
    item = FakeResponseItem(type="function_call", name=skill, arguments=arguments, namespace=namespace,
                            status="completed", call_id=f"call_{index}")
    return SimpleNamespace(id=f"resp_{index}", model=MODEL, status="completed", output=[item])


def test_responses_contract_forwards_actual_result_with_the_next_fresh_frame():
    requests = []

    def create(**request):
        requests.append(request)
        number = len(requests)
        fn = request["tools"][0]
        args = {name: p["enum"][0] for name, p in fn["parameters"]["properties"].items()}
        return response(number, fn["name"], json.dumps(args))

    selector = ResponsesSelector(SimpleNamespace(responses=SimpleNamespace(create=create)))
    fixture = StationFixture()
    assert controller(fixture, transfer_only=True).run(selector) is Phase.DONE
    initial, after_pick = requests
    assert initial["model"] == MODEL and initial["reasoning"] == {"effort": "medium"}
    assert initial["parallel_tool_calls"] is False and initial["store"] is False
    assert initial["tool_choice"] == "required" and len(initial["tools"]) == 1
    assert initial["tools"][0]["strict"] and not initial["tools"][0]["parameters"]["additionalProperties"]
    assert initial["input"][-1]["content"][-1]["type"] == "input_image"
    previous_result = after_pick["input"][-2]
    assert previous_result["type"] == "function_call_output" and previous_result["call_id"] == "call_1"
    assert json.loads(previous_result["output"])["details"]["lifted_m"] == .0496
    assert after_pick["tools"][0]["name"] == "place_vial"


@pytest.mark.parametrize("arguments", ['{"observation_id":"obs_001","observation_id":"obs_001"}',
                                        '{"observation_id":"obs_002"}'])
def test_invalid_model_arguments_fail_closed(arguments):
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: response(1, "reobserve", arguments)))
    selector = ResponsesSelector(client)
    obs = Observation("obs_001", 0.0, (b"jpg",))
    with pytest.raises(StationError):
        selector.select("Inspect", obs, [schema("reobserve", obs, {})])


def test_chatgpt_plan_requires_completed_stream_with_namespaced_skill():
    calls = []
    completed = response(1, "reobserve", '{"observation_id":"obs_001"}', namespace=NAMESPACE)

    @contextmanager
    def create(**request):
        calls.append(request)
        yield iter((SimpleNamespace(type="response.output_item.done", item=completed.output[0]),
                    SimpleNamespace(type="response.completed", response=completed)))

    @contextmanager
    def client():
        yield SimpleNamespace(responses=SimpleNamespace(create=create))

    selector = ResponsesSelector(object())
    selector.oauth = SimpleNamespace(openai_client=client)
    obs = Observation("obs_001", 0.0, (b"jpg",))
    call = selector.select("Inspect", obs, [schema("reobserve", obs, {})])
    assert call == ToolCall("reobserve", {"observation_id": "obs_001"})
    request, = calls
    assert request["stream"] is True and request["store"] is False
    assert request["tools"][0]["name"] == NAMESPACE
    assert request["tools"][0]["tools"][0]["strict"] is True


class DriveFixture:
    def __init__(self, blocked):
        self.world_from_base = np.eye(4)
        self.xyz = np.array([.1, .2, .25])
        self.t = 0.0
        self.blocked = blocked
        self.actions = []

    def flange(self):
        return transform(np.eye(3), self.xyz)

    @staticmethod
    def height(point, height):
        return np.r_[point[:2], height]

    def insertion_feedback(self):
        contact = self.blocked and .07 <= self.t <= .12
        return Feedback(self.t, .25 + (self.t - .06) * 35 * contact, .45 - .16 * contact, .006)

    def move_l(self, point, attitude, *, speed_m_s=None, during=None):
        start = self.xyz.copy()
        if during is None:
            self.actions.append("retract")
            self.xyz = point
        else:
            assert speed_m_s == .005
            self.actions.append("descend")
            for progress in np.linspace(.05, 1.0, 20):
                self.t += .006
                self.xyz = start + progress * (point - start)
                during()

    def insertion_mode(self, mode):
        self.actions.append(mode)

    def stop_descent(self):
        self.actions.append("stop")

    def release_vial(self):
        self.actions.append("release_vial")


def test_dual_signal_stops_and_retracts_vertically_without_releasing():
    drive = DriveFixture(blocked=True)
    grip = GripCalibration(.12, .004, .009)
    guard = InsertionCalibration(.06, .012, 6.0, .08, .005)
    with pytest.raises(Obstructed) as outcome:
        place_vial(drive, transform(np.eye(3), [.1, .2, .193]), calibration=guard, grip=grip)
    assert drive.actions == ["insert", "descend", "stop", "recover", "retract", "hold"]
    evidence = outcome.value.evidence
    assert evidence["held_after_retreat"] and evidence["cause"] == "j2_current_and_jaw_force"
    assert evidence["stop_xyz_m"][:2] == evidence["retreat_xyz_m"][:2]
    assert .193 < evidence["stop_xyz_m"][2] < evidence["retreat_xyz_m"][2] == .25


def test_vial_alignment_uses_calibrated_release_height_with_tilted_base():
    angle = .022
    c, s = np.cos(angle), np.sin(angle)
    base = transform(np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]]), [.15, -.4, .77])
    base_from_world = np.linalg.inv(base)
    attitude = base[:3, :3] @ np.diag([1., -1., -1.])
    tube_bottom = np.array([-.006, .001, .150])
    center = np.array([.281, -.081, .830])
    moves = []

    def height(point, z):
        local = base_from_world @ np.r_[point, 1.]
        local[2] = z
        return (base @ local)[:3]

    def flange():
        position = moves[-1] if moves else height(center - attitude @ tube_bottom, .250)
        return transform(attitude, position)

    drive = SimpleNamespace(base_from_world=base_from_world, world_from_base=base, height=height, flange=flange,
                            move_l=lambda point, _: moves.append(point))
    calibration = InsertionCalibration(.07, .015, .65, .04, .005, release_height_m=.188)
    end = align_vial_bottom(drive, center, tube_bottom, attitude, calibration.release_height_m)
    assert (base_from_world @ end)[2, 3] == pytest.approx(.188)
    assert (end @ np.r_[tube_bottom, 1.])[:2] == pytest.approx(center[:2])
    assert moves[0] - end[:3, 3] == pytest.approx(.062 * base[:3, 2])


def test_piper_transport_reuses_the_guarded_placement_and_holds_its_jaws():
    servo = DriveFixture(blocked=True)

    def sample():
        return ArmSample(servo.insertion_feedback(), np.zeros(6), servo.t)

    def move_linear(xyz, attitude, *, speed_m_s, touch, on_sample):
        during = None if on_sample is None else lambda: on_sample(sample())
        servo.move_l(xyz, attitude, speed_m_s=speed_m_s, during=during)

    io = SimpleNamespace(arm_sample=sample, forward_kinematics=lambda _: servo.flange(),
                         move_linear=move_linear, stop_arm_hold_jaws=servo.stop_descent)
    v4 = V4Calibration(np.eye(4), np.eye(3), np.zeros(3), np.zeros(6), np.zeros(6), .83, 1., .02, .1, .0049)
    drive = PiperV4Drive(io, v4, None, ROUTE[0], clock=lambda: servo.t)
    grip = GripCalibration(.12, .004, .009)
    guard = InsertionCalibration(.06, .012, 6.0, .08, .005, coincidence_window_s=.20)

    with pytest.raises(Obstructed) as outcome:
        drive.guarded_place(transform(np.eye(3), [.1, .2, .193]), guard, grip)

    assert servo.actions == ["descend", "stop", "retract"]
    assert outcome.value.evidence["held_after_retreat"]
    assert np.allclose(servo.flange()[:3, 3], [.1, .2, .25])


def test_piper_stale_callback_halts_before_transport_returns():
    servo = DriveFixture(blocked=False)
    servo.t = 1.0

    def move_linear(xyz, attitude, *, speed_m_s, touch, on_sample):
        servo.actions.append("descend")
        frame = ArmSample(Feedback(1.006, .25, .45, .006), np.zeros(6), .50)
        try:
            on_sample(frame)
        except StationError:
            assert servo.actions == ["descend", "stop"]
        servo.actions.append("transport_returned")

    def sample():
        return ArmSample(servo.insertion_feedback(), np.zeros(6), servo.t)

    io = SimpleNamespace(arm_sample=sample, forward_kinematics=lambda _: servo.flange(),
                         move_linear=move_linear, stop_arm_hold_jaws=servo.stop_descent)
    config = V4Calibration(np.eye(4), np.eye(3), np.zeros(3), np.zeros(6), np.zeros(6), .83, 1., .02, .1, .0049)
    drive = PiperV4Drive(io, config, None, ROUTE[0], clock=lambda: servo.t)
    grip = GripCalibration(.12, .004, .009)
    guard = InsertionCalibration(.06, .012, 6.0, .08, .005)

    with pytest.raises(StationError, match="encoder sample is stale"):
        drive.guarded_place(transform(np.eye(3), [.1, .2, .193]), guard, grip)
    assert servo.actions == ["descend", "stop", "transport_returned"]


@pytest.mark.parametrize("samples_during_move", [0, 15])
def test_descent_without_live_feedback_through_completion_cannot_release(samples_during_move):
    class IncompleteFeedback(DriveFixture):
        def move_l(self, point, attitude, *, speed_m_s=None, during=None):
            if during is None:
                return super().move_l(point, attitude, speed_m_s=speed_m_s)
            self.actions.append("descend")
            for _ in range(samples_during_move):
                self.t += .006
                during()
            self.t += .030
            self.xyz = point

    drive = IncompleteFeedback(blocked=False)
    grip = GripCalibration(.12, .004, .009)
    guard = InsertionCalibration(.06, .012, 6.0, .08, .005)
    with pytest.raises(StationError, match="live insertion feedback|telemetry is stale"):
        place_vial(drive, transform(np.eye(3), [.1, .2, .193]), calibration=guard, grip=grip)
    assert drive.actions == ["insert", "descend", "stop", "recover", "retract", "hold"]


def test_motion_transport_cannot_clear_an_insertion_trip_by_returning_success():
    class SuppressingTransport(DriveFixture):
        def move_l(self, point, attitude, *, speed_m_s=None, during=None):
            try:
                super().move_l(point, attitude, speed_m_s=speed_m_s, during=during)
            except InsertionTrip:
                assert self.actions[-1] == "stop"

    drive = SuppressingTransport(blocked=True)
    grip = GripCalibration(.12, .004, .009)
    guard = InsertionCalibration(.06, .012, 6.0, .08, .005)
    with pytest.raises(Obstructed) as outcome:
        place_vial(drive, transform(np.eye(3), [.1, .2, .193]), calibration=guard, grip=grip)
    assert outcome.value.evidence["cause"] == "j2_current_and_jaw_force"
    assert drive.actions == ["insert", "descend", "stop", "recover", "retract", "hold"]


@pytest.mark.parametrize("jaw_change_tick, obstruction", [(24, True), (40, False)])
def test_insertion_correlates_j2_transient_with_delayed_grip_change(jaw_change_tick, obstruction):
    grip = GripCalibration(.12, .004, .009)
    calibration = InsertionCalibration(.07, .015, .65, .04, .005, coincidence_window_s=.20)
    monitor = InsertionMonitor(calibration, grip, Feedback(0., 0., .55, .006))

    for tick in range(1, jaw_change_tick):
        current = .10 if tick >= 8 else 0.
        monitor.check(Feedback(tick / 100, current, .55, .006))

    jaw_change = Feedback(jaw_change_tick / 100, .10, .60, .006)
    if obstruction:
        with pytest.raises(InsertionTrip) as outcome:
            monitor.check(jaw_change)
        evidence = outcome.value.evidence
        assert evidence["cause"] == "j2_current_and_jaw_force"
        assert evidence["j2_slope_observed_at_s"] < evidence["jaw_force_observed_at_s"] == jaw_change.time_s
    else:
        monitor.check(jaw_change)


def test_numpy_encoder_feedback_confirms_grip_as_a_boolean():
    calibration = GripCalibration(.12, .004, .009)
    assert calibration.held(Feedback(0., .001, .42, np.float64(.0058))) is True


def test_hardware_d435_cannot_reuse_stale_encoder_measurements():
    sample = ArmSample(Feedback(0., 0., 0., .03), np.zeros(6), 1.0)
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    depth = np.full((24, 32), .45)
    io = SimpleNamespace(synchronized_rgbd=lambda: (image, depth, sample), forward_kinematics=lambda q: np.eye(4))
    calibration = V4Calibration(np.eye(4), np.eye(3), np.zeros(3), np.zeros(6), np.zeros(6), .83, 1., .02, .1, .0049)
    clock = [1.01]
    drive = PiperV4Drive(io, calibration, None, ROUTE[0], clock=lambda: clock[0])
    frame = drive.keyframe()
    assert frame.depth_m is depth and frame.captured_at == 1.0
    clock[0] = 1.25
    with pytest.raises(StationError, match="stale"):
        drive.keyframe()


@pytest.mark.parametrize("captured_at, failure", [(0.995, None), (0.80, "stale"), (0.96, "synchronized")])
def test_hardware_keyframe_uses_the_explicit_d435_capture_time(captured_at, failure):
    sample = ArmSample(Feedback(0., 0., 0., .03), np.zeros(6), 1.0)
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    depth = np.full((24, 32), .45)
    capture = RgbdCapture(image, depth, sample, captured_at)
    io = SimpleNamespace(synchronized_rgbd=lambda: capture, forward_kinematics=lambda q: np.eye(4))
    calibration = V4Calibration(np.eye(4), np.eye(3), np.zeros(3), np.zeros(6), np.zeros(6), .83, 1., .02,
                                .1, .0049, rgbd_encoder_max_skew_s=.02)
    drive = PiperV4Drive(io, calibration, None, ROUTE[0], clock=lambda: 1.01)
    if failure:
        with pytest.raises(StationError, match=failure):
            drive.keyframe()
    else:
        assert drive.keyframe().captured_at == captured_at


@pytest.mark.parametrize("depth,expected", [(.225, "empty"), (.18, "unknown"), (np.nan, "unknown")])
def test_destination_with_no_red_cap_requires_depth_inside_the_opening(monkeypatch, depth, expected):
    vision = StationVision.__new__(StationVision)
    vision.K = np.array([[400., 0., 24.], [0., 400., 24.], [0., 0., 1.]])
    vision.inv_intrinsics = np.linalg.inv(vision.K)
    vision.flange_from_camera = transform(np.diag([1., -1., -1.]), np.array([0., 0., .20]))
    vision.rack = {"clear_width_m": .012095}
    occupancy = {ROUTE[0]: {"state": "occupied", "review": False}, ROUTE[1]: {"state": "empty", "review": False}}
    vision.locate_slots = lambda frame: (np.eye(4), occupancy)
    monkeypatch.setattr(station_vision, "slot_center", lambda *args: np.zeros(3))
    frame = Keyframe(np.zeros((48, 48, 3), np.uint8), np.full((48, 48), depth), np.eye(4))
    _, readings = vision.inspect([frame], *ROUTE, measure_top=False)
    assert readings[ROUTE[1]].state == expected


@pytest.mark.parametrize("cap_offset, height, depth_repeat, color_error, expected_xy, stable, inserted", [
    (.00025, .0152, .0002, .0001, .00025, True, True),
    (.00130, .0162, 0., 0., .00130, True, True),
    (.012545, .0152, 0., 0., .012545, True, False),   # Cap over the neighboring opening.
    (.00025, .041, 0., 0., .00025, True, False),       # Vial bottom above the divider.
    (.00025, .0152, .0010, 0., .00025, False, True),
    (.00025, .0152, 0., .0022, None, False, None),
    (.00025, .0152, 0., (.0030, .0002), .00025, True, True),
])
def test_seating_measures_each_cap_against_its_observed_dividers(
        monkeypatch, cap_offset, height, depth_repeat, color_error, expected_xy, stable, inserted):
    vision = StationVision.__new__(StationVision)
    vision.rack = {"tube_top_m": .015, "clear_width_m": .012095, "pitch_m": .012545}
    vision.vial_length_m = .040
    occupancy = {ROUTE[0]: {"state": "empty", "review": False}, ROUTE[1]: {"state": "occupied", "review": False}}
    vision.locate_slots = lambda frame: (np.eye(4), occupancy)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    frames = tuple(Keyframe(image, np.zeros(image.shape[:2]), np.eye(4), stamp) for stamp in (0., 1.))
    offset = np.array([.0002, -.00135, 0.])
    monkeypatch.setattr(station_vision, "slot_center", lambda *args: np.zeros(3))
    monkeypatch.setattr(station_vision, "metric_opening",
                        lambda vision, frame, center, axes: offset + [frame.captured_at * depth_repeat, 0., 0.])
    def opening_center(*args, **kwargs):
        errors = color_error if isinstance(color_error, tuple) else (color_error, color_error)
        return offset + [0., errors["strip_half_width_m" in kwargs], 0.], None

    vision.opening_center = opening_center
    vision.vial_top = lambda frame, opening, axes: opening + [cap_offset, 0., height]

    _, readings = vision.inspect(frames, *ROUTE, measure_top=True)
    target = readings[ROUTE[1]]
    assert target.state == "occupied" and target.top_stable is stable
    assert target.vial_in_opening is inserted
    if expected_xy is None:
        assert target.xy_error_m is None and target.top_error_m is None
    else:
        assert target.xy_error_m == pytest.approx(expected_xy)
        assert target.top_error_m == pytest.approx(height - .015)


def test_close_empty_cell_survey_uses_the_commissioning_camera_calibration():
    from real_visual import CommissioningVision

    hand_eye = transform(np.diag([1., -1., -1.]), [0., 0., .100])
    vision = CommissioningVision({"rack": {"clear_width_m": .012},
        "d435": {"image_wh": [64, 64], "intrinsics_px": [[100., 0., 32.], [0., 100., 32.], [0., 0., 1.]],
                 "sdk_flange_from_color_optical": hand_eye}})
    for depth, empty in ((.106, True), (.098, False)):
        frame = Keyframe(np.zeros((64, 64, 3), np.uint8), np.full((64, 64), depth), np.eye(4))
        assert station_vision.visible_slot_interior(vision, frame, np.zeros(3), np.eye(3)[:, :2]) is empty


def test_held_vial_fit_tracks_lateral_offset_and_tilt_from_depth():
    k = np.array([[605., 0., 320.], [0., 605., 240.], [0., 0., 1.]])
    camera_pose = transform(np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]), [0., -.16, .132])
    vision = SimpleNamespace(K=k, flange_from_camera=camera_pose)
    pixels_v, pixels_u = np.indices((480, 640))
    camera_rays = np.stack((pixels_u, pixels_v, np.ones_like(pixels_u)), axis=-1) @ np.linalg.inv(k).T
    rays = camera_rays @ camera_pose[:3, :3].T
    origin = camera_pose[:3, 3]
    radius = .0049
    tip = np.array([-.0065, .0012, .113])
    reference_z = .134
    offset = np.array([.0008, -.0006])
    slope = np.array([.027, -.020])
    radial_origin = origin[:2] - tip[:2] - offset - slope * (origin[2] - reference_z)
    radial_ray = rays[:, :, :2] - rays[:, :, 2, None] * slope
    a = np.sum(radial_ray * radial_ray, axis=-1)
    b = 2.0 * (radial_ray @ radial_origin)
    c = radial_origin @ radial_origin - radius**2
    disc = b * b - 4 * a * c
    depth = np.full((480, 640), np.inf)
    valid = disc > 0
    depth[valid] = (-b[valid] - np.sqrt(disc[valid])) / (2 * a[valid])
    frame = Keyframe(np.zeros((480, 640, 3), dtype=np.uint8), depth, np.eye(4))
    found = held_vial_bottom(vision, frame, tip, radius)
    expected_z = .150
    expected_xy = tip[:2] + offset + (expected_z - reference_z) * slope
    assert np.linalg.norm(found - np.r_[expected_xy, expected_z]) < .00015


@pytest.mark.parametrize("needs_lateral_view", [False, True])
def test_held_opening_uses_the_visible_ends_of_an_occluded_divider(monkeypatch, needs_lateral_view):
    pitch = .012545
    vision = StationVision.__new__(StationVision)
    vision.rack = {"pitch_m": pitch}
    clear = np.zeros((241, 241, 3), dtype=np.uint8)
    for boundary in (57, 183):
        cv2.line(clear, (boundary, 0), (boundary, 240), (180, 180, 180), 2)
        cv2.line(clear, (0, boundary), (240, boundary), (180, 180, 180), 2)
    cv2.circle(clear, (57, 120), 51, (10, 12, 232), -1)
    shifts = []
    axes = np.eye(3)[:, :2]
    nominal = np.array([.28, -.08, .83])
    bottom = np.array([-.006, .001, .15])
    vision.patch = lambda image, *args, **kwargs: (image, .0001, axes)

    def capture():
        image = np.zeros_like(clear) if needs_lateral_view and not shifts else clear
        return Keyframe(image, np.zeros(image.shape[:2]), np.eye(4))

    with pytest.raises(StationError, match="pair of grid dividers"):
        vision.opening_center(clear, np.eye(4), nominal, axes, check_occupancy=False)
    monkeypatch.setattr(station_vision, "metric_opening", lambda *args: nominal)
    monkeypatch.setattr(station_vision, "held_vial_bottom", lambda *args: bottom)
    opening, found, _ = inspect_held_opening(vision, capture, nominal, axes, bottom, .0049,
                                            revisit=shifts.append)
    assert np.array_equal(opening, nominal) and np.array_equal(found, bottom)
    assert len(shifts) == int(needs_lateral_view)
    if needs_lateral_view:
        assert shifts[0] == pytest.approx([.002, 0., 0.])
