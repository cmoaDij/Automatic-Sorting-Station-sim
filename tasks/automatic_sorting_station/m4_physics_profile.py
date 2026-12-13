"""Apply a single qualified pickup perturbation to live PhysX replicas."""

PROFILES = {
    "nominal": (1.0, 1.0),
    "pd-low": (0.75, 1.0),
    "pd-high": (1.25, 1.0),
    "friction-low": (1.0, 0.75),
    "friction-high": (1.0, 1.25),
}


def apply_profile(station, name):
    import torch
    from isaacsim.core.prims import RigidPrim

    gain, friction = PROFILES[name]
    arm = station.arms["primary"]
    axes = station.axes["primary"]
    kp, kd = arm.get_gains(joint_indices=axes)
    expected_kp, expected_kd = kp * gain, kd * gain
    if gain != 1.0:
        arm.set_gains(kps=expected_kp, kds=expected_kd, joint_indices=axes)
    observed_kp, observed_kd = arm.get_gains(joint_indices=axes)
    if not (torch.allclose(observed_kp, expected_kp) and torch.allclose(observed_kd, expected_kd)):
        raise RuntimeError("The PhysX drive gain readback differs from the M4 pickup profile")

    fingers = {}
    for finger in ("gripper_link1", "gripper_link2"):
        view = RigidPrim(
            f"/World/envs/env_.*/Workstation/Robot/{finger}",
            name=f"m4_friction_{finger}",
            reset_xform_properties=False,
        )
        view.initialize()
        physics = view._physics_view
        materials = physics.get_material_properties().clone()
        materials[:, :, :2] *= friction
        if friction != 1.0:
            physics.set_material_properties(
                materials, torch.arange(len(materials), device=materials.device, dtype=torch.int32)
            )
        observed = physics.get_material_properties()
        if not torch.allclose(observed, materials):
            raise RuntimeError(f"The PhysX material readback differs from the M4 profile on {finger}")
        fingers[finger] = {
            "paths": list(physics.prim_paths), "static_dynamic_restitution": observed.tolist(),
        }
    return {
        "name": name, "pd_scale": gain, "finger_friction_scale": friction,
        "arm_drive_kp": observed_kp.tolist(), "arm_drive_kd": observed_kd.tolist(),
        "finger_materials": fingers,
    }
