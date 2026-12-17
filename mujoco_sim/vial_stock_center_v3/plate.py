"""Build a 24 by 12 perforated plate from the registered 24 by 36 mesh."""
from copy import deepcopy
from hashlib import sha256

import numpy as np


def extension(scene, tree):
    old = tree.find("worldbody/geom[@name='PerforatedPlate']")
    asset = tree.find("asset/mesh[@name='%s']" % old.get("mesh"))
    with (scene/asset.get("file")).open("rb") as f:
        nv, nn, nt, nf = np.fromfile(f,"<i4",4)
        if nn or nt:
            raise ValueError("Expected the registered untextured plate")
        vertices = np.fromfile(f,"<f4",3*nv).reshape(-1,3)
        faces = np.fromfile(f,"<i4",3*nf).reshape(-1,3)

    # The registered mesh has edge loops at +/-300 mm. Retain both ends,
    # remove the middle 24 rows and weld the coincident edges at y = 0.
    y = vertices[faces,1]
    faces = faces[(y.min(1) >= .300) | (y.max(1) <= -.300)]
    points = vertices[faces.ravel()]
    points[:,1] -= np.sign(points[:,1]) * np.float32(.300)
    vertices, indices = np.unique(points, axis=0, return_inverse=True)
    faces = indices.reshape(-1,3).astype("<i4")
    edges = np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    assert (np.unique(edges,axis=0,return_counts=True)[1] == 2).all()
    np.testing.assert_allclose(np.ptp(vertices,axis=0),[.602,.302,.013],atol=1e-7)
    mesh = np.array([len(vertices),0,0,len(faces)],dtype="<i4").tobytes()
    mesh += vertices.astype("<f4").tobytes() + faces.tobytes()
    key = sha256(mesh).hexdigest()[:20]
    (scene/(key+".msh")).write_bytes(mesh)
    new_asset = deepcopy(asset)
    new_asset.attrib.update(name=key,file=key+".msh")
    tree.find("asset").append(new_asset)

    # Table top Z=760 mm. The common edge is at Y=-187 mm.
    plate = deepcopy(old)
    plate.attrib.update(name="ArmSidePlate", mesh=key, pos="0.244 -0.338 0.760")
    tree.find("worldbody").append(plate)
    return dict(name="ArmSidePlate", mesh=key, size_mm=[602,302,13],
                grid=[24,12],pitch_mm=25,origin_m=[.244,-.338,.760],
                assumption="Inferred footprint and pitch. Thickness from the user.")
