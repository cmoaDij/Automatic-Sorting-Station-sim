"""EW-3200 optical proxy. Decoding is a function of RGB only."""
import cv2
import numpy as np

from mj_station.station import Stop

MIN_CONTRAST = 0.20


def read_rgb(rgb, detector):
    """Use native pixels, then the station's cubic center retry and contrast rule."""
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    payload,points,_ = detector.detectAndDecode(gray)
    mode = "native"
    if not payload:
        h,w = gray.shape
        y,x = h//5,w//5
        central = cv2.resize(gray[y:h-y,x:w-x],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        payload,points,_ = detector.detectAndDecode(central)
        if not payload:
            return {"decoded": None}
        points = points/3 + [x,y]
        mode = "center"
    corners = points.reshape(4,2).astype(np.float32)
    dst = np.array([[0,0],[83,0],[83,83],[0,83]],np.float32)
    matrix = cv2.getPerspectiveTransform(corners,dst)
    black,white = np.percentile(cv2.warpPerspective(gray,matrix,(84,84)),[10,90])
    contrast = (white-black)/max(white,1.)
    return dict(decoded=payload if contrast>=MIN_CONTRAST else None,contrast=contrast,
                corners=corners,method=mode)


BINS = 24


def profile(rgb):
    """Describe dark ink across the tube. Use only image pixels and optical calibration."""
    # Bracket the printed band with two rows of bare white plastic. A black
    # background, red cap or colored case has a low minimum color channel.
    border = rgb[[149,331]].min(axis=(0,2))
    _,bright = cv2.threshold(border[:,None],0,1,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    edge = np.diff(np.r_[0,bright[:,0].astype(int),0])
    left = np.flatnonzero(edge>0)
    right = np.flatnonzero(edge<0)
    if len(left)==0 or max(right-left)<BINS:
        raise Stop("reader_shaft_not_visible")
    j = np.argmax(right-left)
    a,b = left[j]+2,right[j]-2
    # Exclude the silhouette edge. Map a varying visible diameter to a
    # fixed-width horizontal ink histogram before passing it to the actor.
    band = cv2.cvtColor(rgb[172:308,a:b],cv2.COLOR_RGB2GRAY)
    light = np.percentile(band,90,axis=0)
    ink = ((light-band) >= light*MIN_CONTRAST) & (light>0)
    density = cv2.resize(ink.mean(0).astype(np.float32)[None],(BINS,1),
                         interpolation=cv2.INTER_AREA)[0]
    mass = density.sum()
    center = 0. if mass==0 else density @ np.linspace(-1+1/BINS,1-1/BINS,BINS)/mass
    return np.array([center,mass,(a+b-640)/(b-a),*density],np.float32)
