"""Cap-frame depth of hard bearing surfaces. Never used for control."""

import numpy as np


def snapshot(s, mesh, mj):
    d = s.data
    cap_axis = d.xmat[s.target, 2::3]
    top = d.xpos[s.target] + cap_axis * s.height
    mouth, rot = s.mouth(s.src)
    tips = np.vstack(
        [
            d.xpos[body] + mesh[f"v{j}"] @ d.xmat[body].reshape(3, 3).T
            for j, body in enumerate(s.fingers, 1)
        ]
    )
    points = []
    totals = np.zeros(2)
    force = np.empty(6)
    c = s.contacts
    a, b = d.contact.geom.T
    for i in np.flatnonzero(c.payload[a] | c.payload[b]):
        g = b[i] if c.payload[a[i]] else a[i]
        jaw = c.pad[g]
        if not jaw:
            continue
        face = int(c.names[g].split("_")[-1])
        mj.mj_contactForce(s.model, d, i, force)
        pos = d.contact.pos[i]
        points.append([jaw, face, force[0], 1e3 * ((top - pos) @ cap_axis)])
        totals[jaw - 1] += force[0]
    np.testing.assert_allclose(totals, c.loads, rtol=1.0e-9, atol=1.0e-10)
    return dict(
        tip_mm=1.0e3 * ((top - tips) @ cap_axis).max(),
        above_mouth_mm=1.0e3 * ((tips - mouth) @ rot[:, 2]).min(),
        points=points,
    )


def layers(points):
    stats = {}
    for name, which in (("upper", (1, 2)), ("lower", (3, 4))):
        band = [(j, p, f, z) for j, p, f, z in points if p in which and f > 0]
        normal = sum(r[2] for r in band)
        stats[name + "_count"] = len({(j, p) for j, p, f, z in band})
        stats[name + "_N"] = normal
        stats[name + "_center_mm"] = (
            sum(f * z for j, p, f, z in band) / normal if normal else None
        )
        stats[name + "_deepest_mm"] = max((r[-1] for r in band), default=None)
    u, l = (stats[name + "_center_mm"] for name in ("upper", "lower"))
    stats["span_mm"] = l - u if u is not None and l is not None else None
    return stats
