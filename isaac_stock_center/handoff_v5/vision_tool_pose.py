"""An orientation choice in the calibrated, open-lid setup. No simulation state."""
import numpy as np
from scipy.spatial.transform import Rotation


def yaw_for(pair):
    """Use one calibrated gripper orientation across both central fields."""
    if len(pair)!=2 or any(len(k)!=3 or k[0] not in 'AB' or k[1] not in 'BCDEFGHJ'
                           or k[2] not in '23456789' for k in pair) or pair[0][0]==pair[1][0]:
        raise ValueError("Expected a central cross-rack order")
    # In this setup the shortest transfer projection along the sliding
    # fingers is on the row axis. The rear lid also clears this orientation.
    return -90


def pose_at(xy, tip, u, yaw_deg, *, placement=False, seat_bias_mm=0.):
    """Pick residuals follow the jaws. Insertion corrections are in station axes.

    The lateral arm deflection in transit is in station coordinates even
    when the wrist turns. Rotating its correction with the jaw displaces
    the shaft across the adjacent wall on insertion.
    """
    x,y,z,rx,ry=u[:5]
    yaw=Rotation.from_euler("z",yaw_deg,degrees=True).as_matrix()
    z=z+seat_bias_mm*np.clip((36.-z)/30.,0.,1.)
    pose=np.eye(4)
    delta=Rotation.from_rotvec([rx*.001,ry*.001,0.]).as_matrix()
    pose[:3,:3]=(delta@yaw if placement else yaw@delta)@np.diag([1.,-1.,-1.])
    residual=np.array([x,y]) if placement else yaw[:2,:2]@[x,y]
    pinch=np.r_[np.asarray(xy)+residual,882.+z]*.001
    pose[:3,3]=pinch-pose[:3,:3]@tip
    return pose
