"""Agent proposals tested against independent contact and hold evidence."""
import numpy as np

TERMS = ("empty", "late", "blocked", "brake", "overshoot", "pose", "settle")


def extra(env, pieces, action, lift, offset, win):
    grip = env.j[:,1]
    if env.objective == "control":
        pieces[:,15] = -.12*np.clip(offset[:,2]/2.,0,1)*(1-grip)
        return
    empty = np.clip((offset[:,2]-env.heights*1000)/2,0,1)*(1-grip)
    # One charge per new empty-lift excursion. No repeated cost for returning to the same point.
    pieces[:,15] = -np.maximum(0,empty-env.max_empty)
    env.max_empty = np.maximum(env.max_empty,empty)
    pieces[:,16] = -.025*(1-grip*np.clip(lift/36.,0,1))
    pieces[:,17] = -.1*np.abs(env.blocked)/.00165
    # Penalize requests during hold, including momentum hidden by clipping.
    held = env.j[:,2]>0
    pieces[:,18] = -held.astype(float)*(.35*np.abs(action[:,2])+1.25*np.abs(env.velocity))
    pieces[:,19] = -.12*grip*np.maximum(0,env.u[:,2]*1000-36.)
    pieces[:,20] = -.015*(1-grip)*np.minimum(2.,np.linalg.norm(offset[:,:2],axis=1)/.10)
    if env.objective in ("bounded","stationary","hybrid"):
        # The aggressive pilot could make a timeout preferable to a moving hold.
        # Cap the total hold costs below the guaranteed completion credit.
        pieces[:,18] = np.maximum(-.20,.25*pieces[:,18])
        pieces[:,19] = np.maximum(-.10,.15*pieces[:,19])
        pieces[:,16] *= 1.6
        pieces[:,17] *= 2
    if env.objective == "hybrid":
        # Repeat the ungripped height cost during approach. Bound its lifetime
        # charge below one hard fault and settle the remaining cost on failure.
        remaining = np.maximum(0,4.+env.credit[:,15])
        cost = .12*np.clip(offset[:,2]/2.,0,1)*(1-grip)
        pieces[:,15] = -np.where(env.j[:,5]>0,remaining,np.minimum(cost,remaining))
        pieces[:,16] = 0
        pieces[:,20] = 0
    # The native verdict remains independent. Withhold reward for traversing the hold.
    pieces[:,7] = 0
    for i in np.flatnonzero(win):
        end = int(env.j[i,4])
        span = np.ptp(env.trace[i,end-360:end,4])
        pieces[i,21] = 10*np.exp(-span/env.cfg[i,3]) if not env.upper_hits[i] else 0.
        if env.objective in ("bounded","stationary","hybrid"):
            pieces[i,21] = 5 + .5*pieces[i,21]
