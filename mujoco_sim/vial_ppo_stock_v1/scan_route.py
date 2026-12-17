"""Physical reader presentation, instrumented with the same stock transfer judge."""
import numpy as np

from mj_station.station import Stop
from vial_task.motion import Motion

from .episode import Episode
from .motion import VERTICAL,SPAN

# Reference camera from the registered EW-3200 fixture and distance from ew3200.json.
CAMERA = np.array([.5455,-.171,.888])
DISTANCE = .070
CLEARANCE = .932
AIM = CAMERA[2] + .0356 - .0172  # center of the band 18.4 mm below nominal pinch
RATE = 1.8  # rad/s peak for a cubic J6 turn, below the 5 rad/s drive limit
SCANNING = ("present","turn","expose","restore","depart")


PLACEMENT_SPAN = SPAN * [1.,1.,1.,4.,4.]


def post_scan_pose(action,step):
    """Give the Place actor tilt authority for the longer loaded transit.

    Blend lateral and angular actions over the first 0.3 s so the initial
    move cannot kick the vial. The stock drive, speeds and jaw stay unchanged.
    """
    u = PLACEMENT_SPAN*action[:5]
    t = min((step+1)/9.,1.)
    u[[0,1,3,4]] *= t*t*(3.-2.*t)
    return u


class ScanEpisode(Episode):
    def monitor(self):
        super().monitor()
        if self.phase in SCANNING:
            self.checks.retained(self.phase)

    def position(self, phase, height, feed):
        """Center the wrist axis on the reading ray. Keep the tip eccentricity."""
        m = self.plan
        target = np.eye(4)
        target[:3,:3] = VERTICAL
        target[:3,3] = (CAMERA[0]-DISTANCE, CAMERA[1], height+m.tip[2])
        path = m.arm.cartesian(m.q,target,feed=feed)
        m.q = path[-1].copy()
        m.flange = target
        self.drive(phase,((q,m.u[5]*.001) for q in Motion.samples(path)))
        self.wait(phase,8)

    def present(self):
        self.route = self.plan.travel()
        phase,cmd = next(self.route)
        self.drive(phase,cmd)
        self.wait("brake",16)
        self.position("present",CLEARANCE,.18)
        self.position("present",AIM,.08)
        self.neutral = self.plan.q.copy()
        self.result["reader_entry"] = self.s.ticks

    def turn(self, relative_deg, phase="turn"):
        """Absolute offset from the initial J6 command. J1-J5 remain fixed."""
        start = self.plan.q.copy()
        end = self.neutral.copy()
        end[5] += np.deg2rad(relative_deg)
        lo,hi = self.plan.arm.limits[:,5]
        if not lo <= end[5] <= hi:
            raise Stop("scan_out_of_range")
        # Full turns coast at bounded speed. Short turns retain a ramp.
        n = max(24,int(np.ceil(abs(end[5]-start[5])*120*1.5/RATE)))
        t = np.linspace(0,1,n+1)[1:,None]
        commands = start+(end-start)*t*t*(3-2*t)
        self.plan.q = end
        self.plan.flange = self.plan.arm.fk(end)
        self.drive(phase,((q,self.plan.u[5]*.001) for q in commands))
        self.wait("expose",8)

    def depart(self):
        if self.plan.q[5] != self.neutral[5]:
            self.turn(0.,"restore")
        self.position("depart",CLEARANCE,.08)
        # Continue the original motion generator at the cross-rack command.
        for phase,cmd in self.route:
            self.drive(phase,cmd)
            self.wait("brake",16)
        s = self.s
        p,_ = s.relative(s.dst)
        self.result["arrival_mm"] = p*1000
        if abs(p[:2]).max() >= s.half or p[2] <= 0 or s.contacts.floor:
            raise Stop("not_above_destination")
        self.result.update(carry=True,place_start=s.ticks)
        self.plan.local_pose = post_scan_pose
