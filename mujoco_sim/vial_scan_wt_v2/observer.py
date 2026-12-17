"""External camera layout for the recorded A/G3 to B/G3 inspection."""
import numpy as np


def ramp(t,lo,hi):
    u = np.clip((t-lo)/(hi-lo),0.,1.)
    return float(u*u*u*(10.+u*(-15.+6.*u)))


def station():
    return np.array([.292,-.183,1.02]),17.,22.,1.205,34.


def detail(t,base,axis):
    # Move the detail camera only during transport. Stay still above each rack.
    lift = ramp(t,1.6,3.6)
    leave = ramp(t,3.8,9.9)
    return_rack = ramp(t,25.65,29.2)
    end = ramp(t,29.,32.5)
    show_reader = ramp(t,20.3,22.18)-ramp(t,24.98,26.66)
    transit = leave-return_rack
    display = ramp(t,10.4,12.9)-ramp(t,20.1,22.1)
    above = np.asarray([.1036+.19*return_rack,-.06885,.887])
    watch = (base+axis*.028)*(1.-show_reader)+np.array([.515,-.174,.905])*show_reader
    blend = lift-end
    look = above+(watch-above)*blend
    az = 59.-182.*transit-14.*show_reader
    el = 30.-2.*transit-2.*display+1.*show_reader
    dist = .248
    fov = 39.-7.*blend-14.*display-2.*show_reader
    return look,az,el,dist,fov
