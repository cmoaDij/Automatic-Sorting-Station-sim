import numpy as np
from markerless_box_vision import Cloud, MarkerlessBoxVision
from side_d455 import OpticalCamera
from station_geometry import transform
from station_vision import Keyframe


def profile():
    return {
        "boxes": {
            "GreenBox": {
                "docked_rim": {"xy_min_m": [-.002, -.002], "xy_max_m": [.127, .127], "z_m": 0., "hue": [39, 88]},
                "support_poses": {"Dock_B": np.eye(4).tolist()},
                "body_bounds_m": [[-.002, -.002, -.05], [.127, .127, 0.]],
                "lid_bounds_m": [[-.004, -.004, -.026], [.129, .129, .002]],
                "body_from_closed_lid": transform(np.eye(3), [0., 0., .0264]).tolist(),
                "opening_axis_body": [0., 1., 0.],
                "hinge_pivot_body_m": [-.0085, .0625, .007],
                "body_from_slot_grid": np.eye(4).tolist(),
                "pitch_m": .0125,
                "seated_top_m": -.01,
            },
        },
        "dock_floor_center_m": [0., 0., 0.],
        "dock_floor_half_width_m": .043,
    }


def test_complementary_rgbd_surfaces_estimate_body_and_reject_a_duplicate_view():
    camera = OpticalCamera(np.eye(3), np.eye(4))
    vision = MarkerlessBoxVision.configured(camera, {}, profile())
    span = np.linspace(.022, .108, 18)
    z = np.linspace(-.043, -.010, 16)
    position = np.array([.002, -.003, .001])

    def evidence(xyz, axis, name):
        points = np.asarray(xyz) + position
        return Cloud(points, np.tile(np.eye(3)[axis], (len(points), 1)), np.full(len(points), 60), name)

    views = [
        evidence([[-.002, y, h] for y in span for h in z], 0, "wrist"),
        evidence([[x, .127, h] for x in span for h in z], 1, "opposite"),
        evidence([[x, y, .0284] for x in span for y in span], 2, "side"),
    ]
    body = vision.estimate("GreenBox", views, [np.eye(4)], minimum_views=2)
    np.testing.assert_allclose(body[:3, 3], position, atol=.00005)
    assert vision.estimate("GreenBox", views[:1] * 3, [np.eye(4)], minimum_views=2) is None
    duplicated = [Cloud(c.points, c.normals, c.hue, "wrist") for c in views]
    assert vision.estimate("GreenBox", duplicated, [np.eye(4)], minimum_views=2) is None


def test_dock_vacancy_needs_measured_floor_and_rejects_small_obstruction():
    k = [[800., 0., 75.], [0., 800., 75.], [0., 0., 1.]]
    camera = OpticalCamera(np.asarray(k), np.eye(4))
    vision = MarkerlessBoxVision.configured(camera, {}, profile())
    downward = transform(np.diag([1., -1., -1.]), [0., 0., 1.])
    rgb = np.zeros((151, 151, 3), dtype=np.uint8)
    depth = np.ones((151, 151), dtype=np.float32)
    assert vision.dock_floor_visible(Keyframe(rgb, depth, downward))
    depth[53:56, 53:56] = .96
    assert not vision.dock_floor_visible(Keyframe(rgb, depth, downward))
    assert not vision.dock_floor_visible(Keyframe(rgb, np.full_like(depth, np.inf), downward))
