"""Static checks for the printed V9 jaw geometry. Dimensions in mm, N and MPa.
One rigidly fixed mounting face, a homogeneous isotropic body and a centred
rigid cap. The sweep reports discrete combinations of assumptions.
"""

import csv
from itertools import product
import json
from math import hypot, sqrt

import gmsh
import numpy as np
from cvxopt import cholmod, matrix, spmatrix
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from scipy.spatial.transform import Rotation
from skfem import Basis, ElementTetP1, ElementVector, MeshTet, asm
from skfem.models.elasticity import lame_parameters, linear_elasticity

from common import ROOT, sha


def mesh_of(path, refine):
    gmsh.initialize()
    m = gmsh.model
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        m.occ.importShapes(str(path))
        m.occ.synchronize()
        assert len(m.getEntities(3)) == 1
        for _, i in m.getEntities(0):
            z = m.getValue(0, i, [])[2]
            h = 0.39 if z < 10 else (1.25 if z < 37 else 1.7)
            m.mesh.setSize([(0, i)], h / refine)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.18 / refine)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 2.0 / refine)
        m.mesh.generate(3)
        ids, vertices, _ = m.mesh.getNodes()
        idx = np.zeros(max(ids) + 1, dtype=int)
        idx[ids] = np.arange(len(ids))
        tet = idx[m.mesh.getElementsByType(4)[1]].reshape(-1, 4)
    finally:
        gmsh.finalize()
    return MeshTet(
        np.ascontiguousarray(vertices.reshape(-1, 3).T), np.ascontiguousarray(tet.T)
    )


def loads(path, j, spec, refine):
    end, bands = spec["end_z_mm"], spec["bands"]
    m = mesh_of(path, refine)
    print(path.name, refine, m.nvertices, m.nelements, flush=True)
    b = Basis(m, ElementVector(ElementTetP1()), intorder=1)
    lam, mu = lame_parameters(2000.0, 0.36)
    k = asm(linear_elasticity(lam, mu), b)
    fixed = np.isclose(m.p[2], 54.0, atol=1e-6, rtol=0) & (abs(m.p[1]) < 8.651)
    assert fixed.sum() > 10
    free = np.where(np.repeat(~fixed, 3))[0]
    h = k[free][:, free].tocoo()
    a = spmatrix(h.data, h.row.astype(np.int64), h.col.astype(np.int64), size=h.shape)
    del h
    work = Rotation.from_euler("x", (3 - 2 * j) * 17.0, degrees=True)
    tri = m.facets[:, m.boundary_facets()].T
    pts = work.apply(m.p.T)
    vt = pts[tri]
    area = (
        np.linalg.norm(np.cross(vt[:, 1] - vt[:, 0], vt[:, 2] - vt[:, 0]), axis=1) / 2
    )
    x, y, z = vt.mean(1).T
    vectors, areas = [], []

    def load(mask, direction):
        q = np.zeros(m.nvertices)
        np.add.at(q, tri[mask], area[mask, None] / 3)
        assert q.sum() > 0
        areas.append(float(q.sum()))
        d = work.inv().apply(np.array(direction) / np.linalg.norm(direction))
        vectors.append(((q / q.sum())[:, None] * d).ravel())

    for sign in (1, -1):
        for band in bands:
            slope = band["slope"]
            d = (vt[:, :, 0] + spec["inset_mm"] + sign * vt[:, :, 1]) / sqrt(
                2
            ) + slope * vt[:, :, 2]
            mask = np.max(abs(d - band["r"]), axis=1) < 1.0e-5
            length = band["hi"] - band["lo"]
            target = spec["width_mm"] * length * hypot(1, slope)
            assert abs(area[mask].sum() - target) < 1.0e-4
            load(mask, [1.0, sign, sqrt(2) * slope])
    tip = np.max(abs(vt[:, :, 2] - end), axis=1) < 1e-5
    load(tip & (y > 0), [1.0, 0.0, 0.0])
    for sign in (1, -1):
        load(tip & (y * sign > 0), [0.0, 0.0, 1.0])
        assert abs(areas[-1] - spec["land_area_mm2"]) < 1e-5
    f = np.array(vectors).T
    rhs = matrix(f[free])
    cholmod.linsolve(a, rhs)
    u = np.zeros_like(f)
    u[free] = np.asarray(rhs)
    residual = float(np.max(abs((k @ u - f)[free])))
    assert residual < 1e-6
    del k, a
    vol = b.dx.sum(1)
    centers = pts[m.t.T].mean(1)
    summary = dict(
        step=sha(path),
        gmsh=gmsh.__version__,
        compliance_mm_N=(f.T @ u).tolist(),
        E_MPa=2000,
        nu=0.36,
        nodes=m.nvertices,
        elements=m.nelements,
        volume=vol.sum(),
        areas=areas,
        residual=residual,
    )

    def p99(stress, region):
        i = np.where(region)[0]
        i = i[np.argsort(stress[i])]
        return stress[i][np.searchsorted(vol[i].cumsum(), 0.99 * vol[i].sum())]

    cases = dict(
        split=[2, 2, 2, 2, 0],
        one=[0, 6, 0, 0, 0],
        strike=[0, 0, 0, 0, 3],
        low=[0, 4, 0, 4, 0],
    )
    cases["press"] = [0, 0, 0, 0, 0, 0.5, 0.5]
    cases["press_one"] = [0, 0, 0, 0, 0, 1.0, 0]
    for case, forces in cases.items():
        disp = u[:, : len(forces)] @ forces
        grad = b.interpolate(disp).grad[:, :, :, 0].transpose(2, 0, 1)
        e = (grad + grad.transpose(0, 2, 1)) * 0.5
        dev = e - np.trace(e, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3.0
        vm = 2 * mu * np.sqrt(1.5 * (dev**2).sum((1, 2)))
        tip_disp = work.apply(disp.reshape(-1, 3)[pts[:, 2] < end + 0.05])
        summary[case] = dict(
            max_x_mm=abs(tip_disp[:, 0]).max(),
            max_z_mm=abs(tip_disp[:, 2]).max(),
            peak_MPa=vm.max(),
            peak_pos=centers[vm.argmax()].tolist(),
            toe_p99_MPa=p99(vm, centers[:, 2] < 0.1),
            fork_p99_MPa=p99(vm, centers[:, 2] < 6),
        )

    return summary


def condense(p, j, spec, refine, strip, include_upper=False):
    m = mesh_of(p, refine)
    b = Basis(m, ElementVector(ElementTetP1()), intorder=1)
    lam, mu = lame_parameters(2000.0, 0.36)
    K = asm(linear_elasticity(lam, mu), b)
    fixed = np.isclose(m.p[2], 54.0, atol=1.0e-6, rtol=0) & (abs(m.p[1]) < 8.651)
    assert fixed.sum() > 10
    free = np.flatnonzero(np.repeat(~fixed, 3))
    h = K[free][:, free].tocoo()
    A = spmatrix(h.data, h.row.astype(np.int64), h.col.astype(np.int64), size=h.shape)
    del h
    work = Rotation.from_euler("x", (3 - 2 * j) * 17.0, degrees=True)
    tri = m.facets[:, m.boundary_facets()].T
    verts = work.apply(m.p.T)[tri]
    area = (
        np.linalg.norm(
            np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0]), axis=1
        )
        / 2
    )
    x, y, z = verts.mean(1).T
    columns = []
    cells = []
    red, shaft = spec["bands"]
    bottom, top = shaft["hi"], red["lo"]
    shoulder = (shaft["r"] - (red["r"] - red["slope"] * top)) / (top - bottom)
    flare = dict(lo=bottom, hi=top, r=shaft["r"] + shoulder * bottom, slope=shoulder)
    for side, sign in enumerate((1, -1)):
        t = (x + spec["inset_mm"] - sign * y) / sqrt(2)
        for i, band in ((0, red), (1, flare), (1, shaft)):
            slope = band["slope"]
            dist = (
                (verts[:, :, 0] + spec["inset_mm"] + sign * verts[:, :, 1]) / sqrt(2)
                + slope * verts[:, :, 2]
                - band["r"]
            )
            face = (np.max(abs(dist), axis=1) < 1e-5) & (
                abs(t - spec["tangent_center_mm"]) < 0.45
            )
            lo, hi = band["lo"], band["hi"]
            edges = np.linspace(lo, hi, 1 + max(1, round((hi - lo) / strip)))
            for start, end in zip(edges, edges[1:]):
                mask = face & (start <= z) & (z < end)
                a = area[mask]
                assert len(a) > 0, (j, start, end)
                pos = float(a @ z[mask] / a.sum())
                load = np.zeros(m.nvertices)
                np.add.at(load, tri[mask], a[:, None] / 3)
                direction = work.inv().apply([1.0, sign, sqrt(2.0) * slope])
                columns.append(
                    (
                        np.outer(
                            load / load.sum(), direction / np.linalg.norm(direction)
                        )
                    ).ravel()
                )
                cells.append(
                    [2 * side + i, pos, band["r"] - slope * pos, slope, float(a.sum())]
                )
        if include_upper:
            # Include the lead-in and the exposed solid all the way up to the
            # cap top. Select actual inward-facing boundary triangles,
            # including the curved change of section inherited from V8.
            n = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
            adjacent = m.f2t[0, m.boundary_facets()]
            inward = work.apply(m.p.T[m.t[:, adjacent].T].mean(1)) - verts.mean(1)
            n *= np.sign(np.sum(n * inward, axis=1))[:, None]
            nr = (n[:, 0] + sign * n[:, 1]) / sqrt(2.0)
            radius = (x + spec["inset_mm"] + sign * y) / sqrt(2.0)
            front = (
                (nr > 0) & (abs(t - spec["tangent_center_mm"]) < 0.45) & (y * sign > 0)
            )
            edges = np.linspace(red["hi"], 3.70, 1 + round((3.70 - red["hi"]) / strip))
            for start, end in zip(edges, edges[1:]):
                mask = front & (start <= z) & (z < end)
                a = area[mask]
                assert len(a) > 0, (j, start, end)
                slope = n[mask, 2].sum() / nr[mask].sum()
                pos = float(a @ z[mask] / a.sum())
                d = float(a @ radius[mask] / a.sum())
                load = np.zeros(m.nvertices)
                np.add.at(load, tri[mask], a[:, None] / 3)
                direction = work.inv().apply([1.0, sign, sqrt(2.0) * slope])
                columns.append(
                    np.outer(
                        load / load.sum(), direction / np.linalg.norm(direction)
                    ).ravel()
                )
                cells.append([4 + side, pos, d, slope, float(a.sum())])
    F = np.array(columns).T
    rhs = matrix(F[free])
    cholmod.linsolve(A, rhs)
    u = np.zeros_like(F)
    u[free] = np.asarray(rhs)
    error = float(np.max(np.abs((K @ u - F)[free])))
    assert error < 1.0e-6
    C = F.T @ u
    np.testing.assert_allclose(C.T, C, atol=1.0e-10)
    assert np.linalg.eigvalsh(C).min() > 0.0
    return dict(
        sha256=sha(p),
        nodes=int(m.nvertices),
        tetrahedra=int(m.nelements),
        refine=refine,
        strip_mm=strip,
        j=j,
        residual_N=error,
        sections=cells,
        compliance_mm_N=C.tolist(),
    )


def contacts(doc, E, z, errors):
    idx, x, r, s, area = np.asarray(doc["sections"]).T
    height = 3.7 - (x + z)
    shell = np.interp(
        height,
        [0.0, 0.65, 0.95, 4.4, 5.2, 11.6, 12.1, 12.75, 13.1],
        [4.5, 4.86, 4.872, 5.01, 5.78, 6.05, 6.05, 5.93, 5.56],
        left=0.0,
        right=0.0,
    )
    neck = np.interp(height, [12.50, 13.15], [5.55, 5.90], left=0.0)
    cap = np.maximum(shell, neck)
    slope_scale = np.hypot(1.0, s)
    a = 1 / np.sqrt(2.0) / slope_scale
    # Single-sided force feedback from the original slide position servo.
    C = np.asarray(doc["compliance_mm_N"]) * 2000.0 / E + np.outer(a, a) / 18.0
    d = 0.7 * a - (r + errors[:, idx.astype(int)] - cap) / slope_scale
    L = cholesky(C, lower=True)
    y = solve_triangular(L, d.T, lower=True)
    load = np.array([nnls(L.T, b)[0] for b in y.T])
    residual = load @ C.T - d
    assert np.min(residual) > -1.0e-8 and np.max(abs(load * residual)) < 1.0e-8
    assert np.max(load @ a) < 6.0, "servo saturation requires a constrained solution"
    low = idx % 2 == 1
    force = load.sum(1)
    depth = 3.7 - (x + z)
    deep = load[:, low].sum(1)
    return dict(
        normal=force,
        low=deep,
        servo=load @ a,
        side1=load[:, idx < 2].sum(1),
        side2=load[:, idx >= 2].sum(1),
        center=np.divide(
            load @ depth, force, out=np.zeros(len(force)), where=force > 0
        ),
        low_center=np.divide(
            load[:, low] @ depth[low], deep, out=np.zeros(len(force)), where=deep > 0
        ),
        vertical=load @ ((0.2 - s) / slope_scale),
    )


def sweep(docs):
    grid = np.array(list(product((0.0, -1.0, 1.0), repeat=4)))
    rows = []
    for doc, E, z, delta in product(
        docs, (1500, 2000, 2500, 3000), (0.0, 1.10, 2.20), (0.0, 0.02, 0.05, 0.10)
    ):
        errors = grid * delta if delta else grid[:1]
        res = contacts(doc, E, z, errors)
        lo = res["low"] > 1.0e-8
        twin = (res["side1"] > 1.0e-8) & (res["side2"] > 1.0e-8)
        row = dict(
            jaw=doc["j"],
            E_MPa=E,
            z_mm=z,
            radial_mm=delta,
            n=len(lo),
            active_lower=int(lo.sum()),
            two_flanks=int(twin.sum()),
            min_lower_depth_mm=res["low_center"][lo].min() if lo.any() else None,
        )
        for key, v in res.items():
            row[key + "_min"] = v.min()
            row[key + "_max"] = v.max()
        rows.append(row)
    return rows


def main():
    spec = json.loads((ROOT / "design.json").read_bytes())
    out = ROOT / "work/fea"
    out.mkdir(parents=True, exist_ok=True)
    # The structural and contact calculations solve different load matrices.
    for refine, strip in ((1.0, 0.5), (1.4, 0.35)):
        docs = []
        for j in (1, 2):
            path = ROOT / "parts/hard" / f"V9_J{j}.step"
            sim = loads(path, j, spec, refine)
            (out / f"fea_J{j}_{refine}.json").write_text(
                json.dumps(sim, indent=2, default=lambda v: v.item()) + "\n",
                encoding="utf8",
                newline="\n",
            )
            print(
                "3 N lateral deflection (mm)",
                j,
                refine,
                sim["strike"]["max_x_mm"],
                flush=True,
            )
            docs.append(condense(path, j, spec, refine, strip))
            (out / f"strip_{refine}_{strip}_J{j}.json").write_text(
                json.dumps(docs[-1], indent=2) + "\n", encoding="utf8", newline="\n"
            )
        rows = sweep(docs)
        with (out / f"strip_{refine}_{strip}.csv").open(
            "w", encoding="utf8", newline=""
        ) as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        for delta, z in product((0.02, 0.05, 0.1), (0.0, 1.1, 2.2)):
            subset = [r for r in rows if (r["radial_mm"], r["z_mm"]) == (delta, z)]
            print(
                "refine, radial error, axial offset, two flanks / total",
                refine,
                delta,
                z,
                sum(r["two_flanks"] for r in subset),
                "/",
                sum(r["n"] for r in subset),
            )


if __name__ == "__main__":
    main()
