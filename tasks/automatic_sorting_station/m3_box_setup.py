"""Author the M3 payloads and the passive box handle in a derivative stage."""

import numpy as np
from m2_layout import ROOT, ROWS, slot_path


OLD_BOX = ROOT + "/Box_B"
SPARE_BOX = ROOT + "/SpareBox"
CARRY_BOXES = (OLD_BOX, SPARE_BOX)
HANDLE_PATH = "/CarryHandle"
HANDLE_CENTER_M = (0.073, 0.0625, 0.226)
HANDLE_OPEN_M = 0.055
HANDLE_CLOSE_M = 0.022
# The 28 mm octagon spans 25.869 mm across flats. The two independent
# 18 kN/m sliders each reach their 6 N limit after 0.333 mm compression.
CENTERED_SPARE_CLOSE_M = .0252
# Grasp closer to the existing shoulder so its rear edge can carry part of the load.
# Horizontal motion toward the fingertips and elevation, in metres.
SHOULDER_GRIPS = {"raised": (0., .004), "inset": (.004, .00075)}
HANDLE_DENSITY_KG_M3 = 1150.0
CASES = ("empty", "partial", "asymmetric", "full")


def set_world_pose(stage, path, world_from_body):
    from motion import pose
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath(path)
    parent_from_body = np.linalg.solve(pose(stage, prim.GetParent().GetPath()), world_from_body)
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(*parent_from_body.T.ravel()))


def load_cells(case, count=None):
    """Keep the two 50-vial cases equal in mass and vary their distribution."""
    if case not in CASES:
        raise ValueError(f"Unknown exchange load {case!r}")
    if count is not None and (case not in ("partial", "asymmetric") or not 2 <= count <= 50 or count % 2):
        raise ValueError("A load between 2 and 50 vials in pairs can be specified for a partial or asymmetric trial.")
    cells = [(r, c) for r in range(10) for c in range(10)]
    if case == "full":
        return cells
    if case == "empty":
        return []
    pairs = (count if count is not None else 50) // 2
    if case == "partial":
        half = [cell for cell in cells[:50] if sum(cell) % 2 == 0]
        half.sort(key=lambda cell: sum((value - 4.5) ** 2 for value in cell))
        chosen = half[:pairs]
        return sorted(chosen + [(9 - r, 9 - c) for r, c in chosen])
    half = [(r, c) for r, c in cells[:50] if c < 5]
    chosen = half[:pairs]
    return sorted(chosen + [(r, 9 - c) for r, c in chosen])


def install_load(stage, case, count=None):
    """Resolve each cargo body to its box and nominal CAD cell before reset."""
    from motion import pose

    cells = load_cells(case, count)
    tubes = "/World/Tubes"
    source = tubes + "/Rack_A_R01_C01"
    relative = np.linalg.solve(pose(stage, slot_path("A", 0, 0)), pose(stage, source))
    chosen = {f"Rack_B_R{r + 1:02d}_C{c + 1:02d}" for r, c in cells}
    for prim in stage.GetPrimAtPath(tubes).GetChildren():
        if prim.GetName().startswith("Rack_B_") and prim.GetName() not in chosen:
            prim.SetActive(False)

    stock = {}
    for prefix, box in zip(("B", "Spare"), CARRY_BOXES, strict=True):
        stock[box] = {}
        for r, c in cells:
            suffix = f"R{r + 1:02d}_C{c + 1:02d}"
            path = f"{tubes}/Rack_{prefix}_{suffix}"
            if not stage.GetPrimAtPath(path):
                prim = stage.DefinePrim(path, "Xform")
                prim.GetReferences().AddInternalReference(source)
                set_world_pose(stage, path, pose(stage, f"{box}/Slots/{suffix}") @ relative)
            stock[box][ROWS[r] + str(c + 1)] = path
    return stock


def add_carry_handle(stage, box):
    """Mount a cantilever above the hinge with a shouldered lifting pin."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    base = box + HANDLE_PATH
    stage.DefinePrim(base, "Xform")
    shell = stage.GetPrimAtPath(box + "/HandlingCollisions/XHigh")
    material, _ = UsdShade.MaterialBindingAPI(shell).ComputeBoundMaterial("physics")

    def bind(prim):
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, "weakerThanDescendants", "physics")
        prim.AddAppliedSchema("PhysxCollisionAPI")
        for attr in ("physxCollision:contactOffset", "physxCollision:restOffset"):
            prim.CreateAttribute(attr, Sdf.ValueTypeNames.Float, custom=False).Set(shell.GetAttribute(attr).Get())

    x, y, z = HANDLE_CENTER_M
    # The mounting plate reaches the shell above the dock rail. The beam and
    # post clear the cover sweep, including when the box is on its original dock.
    shoulder_angle = np.deg2rad(20.)
    shoulder_center = (x + .013 * np.cos(shoulder_angle), y + .013 * np.sin(shoulder_angle), z + .018)
    parts = (
        ("SideMount", (x, -0.007, 0.044), (0.035, 0.015, 0.021)),
        ("Post", (x, -0.017, 0.126), (0.014, 0.012, 0.164)),
        ("Beam", (x, 0.028, 0.208), (0.013, 0.102, 0.012)),
        ("Shoulder", shoulder_center, (0.050, 0.020, 0.005)),
    )
    for name, center, dimensions in parts:
        cube = UsdGeom.Cube.Define(stage, base + "/" + name)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        if name == "Shoulder":
            cube.AddRotateZOp().Set(-70.)
        cube.AddScaleOp().Set(Gf.Vec3f(*dimensions))
        bind(cube.GetPrim())

    # The fingers enter open around the pin. On lift their upper surfaces bear
    # on the cap's lower shoulder, directly above the box's center of mass.
    centers = [center for _, center, _ in parts]
    volumes = [np.prod(dimensions) for _, _, dimensions in parts]
    sides = 8
    radius, low, high = .014, .214, shoulder_center[2] - .0025
    angles = 2 * np.pi * np.arange(sides) / sides
    faces = [list(range(sides - 1, -1, -1)), list(range(sides, 2 * sides))]
    for i in range(sides):
        j = (i + 1) % sides
        faces.append([i, j, j + sides, i + sides])
    lug = UsdGeom.Mesh.Define(stage, base + "/Pin")
    lug.CreatePointsAttr([(x + radius * np.cos(angle), y + radius * np.sin(angle), height)
                          for height in (low, high) for angle in angles])
    lug.CreateFaceVertexCountsAttr([len(face) for face in faces])
    lug.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    lug.CreateSubdivisionSchemeAttr("none")
    bind(lug.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(lug.GetPrim()).CreateApproximationAttr("convexHull")
    centers.append((x, y, (low + high) * .5))
    volumes.append(sides * .5 * np.sin(2 * np.pi / sides) * radius ** 2 * (high - low))
    weights = HANDLE_DENSITY_KG_M3 * np.asarray(volumes)
    mass = UsdPhysics.MassAPI(stage.GetPrimAtPath(box))
    original_kg = mass.GetMassAttr().Get()
    total_kg = float(original_kg + weights.sum())
    center = (original_kg * np.array(mass.GetCenterOfMassAttr().Get()) + weights @ centers) / total_kg
    # The source uses native inertia calculation. Keep it for the compound box.
    mass.GetMassAttr().Set(total_kg)
    mass.GetCenterOfMassAttr().Set(Gf.Vec3f(*center))
    return float(weights.sum())
