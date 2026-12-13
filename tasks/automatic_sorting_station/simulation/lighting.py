"""Adjust the composed station lights in the active USD session layer."""

import math


def apply_light_scale(stage, gain, side_gain=1., *, root="/World"):
    """Set an absolute gain relative to the authored preset, including after a blackout."""
    from pxr import Usd, UsdLux

    if not math.isfinite(gain) or gain < 0.:
        raise ValueError("Lighting gain must be finite and nonnegative.")
    if not math.isfinite(side_gain) or side_gain < 0.:
        raise ValueError("Side lamp gain must be finite and nonnegative.")
    rig = stage.GetPrimAtPath(root + "/Lighting")
    session = stage.GetSessionLayer()
    lights = {}
    with Usd.EditContext(stage, session):
        def scaled(attr, multiplier=gain):
            value = next(spec.default for spec in attr.GetPropertyStack()
                         if spec.layer != session and spec.HasDefaultValue())
            attr.Set(value * multiplier)
            return attr.Get()

        environment_lamps = list(rig.GetChildren())
        red_box_fill = stage.GetPrimAtPath(root + "/RedBoxGraspFill")
        if red_box_fill:
            environment_lamps.append(red_box_fill)
        for prim in environment_lamps:
            if prim.HasAPI(UsdLux.LightAPI):
                lights[str(prim.GetPath())] = scaled(UsdLux.LightAPI(prim).GetIntensityAttr())
        head = stage.GetPrimAtPath(root + "/Lighting/SideLamp/Head")
        if head:
            for prim in head.GetChildren():
                if prim.HasAPI(UsdLux.LightAPI):
                    lights[str(prim.GetPath())] = scaled(UsdLux.LightAPI(prim).GetIntensityAttr(), gain * side_gain)
            diffuser = stage.GetAttributeAtPath(root + "/Materials/LampDiffuser/Preview.inputs:emissiveColor")
            scaled(diffuser, gain * side_gain)
        for parameter in ("scale", "bias"):
            response = stage.GetAttributeAtPath(f"{root}/Materials/Episode2Divider/TransmittedLight.inputs:{parameter}")
            if response:
                scaled(response)
    result = {"profile": rig.GetCustomDataByKey("stationLightProfile"), "scale": gain, "intensities": lights}
    if head:
        result["side_light_scale"] = side_gain
    return result
