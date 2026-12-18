"""Shared non-colliding ink for the stock rack and lid. Local dimensions in metres."""
import numpy as np

# A compact stroke font for the physical slot indexes, with row I omitted.
# The same print is used on both racks in every episode.
# Outline coordinates use the left edge as zero and the top edge as one.
STROKES={
    "0":[[(1,0),(0,0),(0,1),(1,1),(1,0)]],
    "1":[[(.1,.74),(.53,1),(.53,0)],[(.1,0),(.96,0)]],
    "2":[[(0,1),(1,1),(1,.56),(0,.4),(0,0),(1,0)]],
    "3":[[(0,1),(1,1),(1,0),(0,0)],[(.23,.5),(1,.5)]],
    "4":[[(0,1),(0,.42),(1,.42)],[(.82,1),(.82,0)]],
    "5":[[(1,1),(0,1),(0,.53),(1,.53),(1,0),(0,0)]],
    "6":[[(1,1),(0,1),(0,0),(1,0),(1,.5),(0,.5)]],
    "7":[[(0,1),(1,1),(.23,0)]],
    "8":[[(1,0),(0,0),(0,1),(1,1),(1,0)],[(0,.5),(1,.5)]],
    "9":[[(1,.49),(0,.49),(0,1),(1,1),(1,0),(0,0)]],
    "A":[[(0,0),(.5,1),(1,0)],[(.2,.4),(.8,.4)]],
    "B":[[(0,0),(0,1),(.8,1),(1,.86),(1,.65),(.8,.5),(1,.35),(1,.13),(.8,0),(0,0)],
         [(0,.5),(.8,.5)]],
    "C":[[(1,1),(0,1),(0,0),(1,0)]],
    "D":[[(0,0),(0,1),(.68,1),(1,.76),(1,.24),(.68,0),(0,0)]],
    "E":[[(1,1),(0,1),(0,0),(1,0)],[(0,.5),(.76,.5)]],
    "F":[[(1,1),(0,1),(0,0)],[(0,.5),(.76,.5)]],
    "G":[[(1,1),(0,1),(0,0),(1,0),(1,.5),(.6,.5)]],
    "H":[[(0,0),(0,1)],[(0,.5),(1,.5)],[(1,0),(1,1)]],
    "J":[[(1,1),(1,.18),(.72,0),(.21,0),(0,.2)]],
    "K":[[(0,0),(0,1)],[(1,1),(0,.48),(1,0)]],
}


class Ink:
    def __init__(self):
        self.vertices=[]
        self.faces=[]

    def line(self,start,end,normal,width):
        a,b,n=map(np.asarray,(start,end,normal))
        x=(b-a)/np.linalg.norm(b-a)
        y=np.cross(n,x)
        self.quad([a-y*width/2,b-y*width/2,b+y*width/2,a+y*width/2],n)

    def quad(self,quad,normal):
        offset=len(self.vertices)
        self.vertices.extend(quad)
        self.vertices.extend(np.array(quad)-.00003*np.array(normal))
        for face in ((0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)):
            a,b,c,d=np.array(face)+offset
            self.faces.extend([[a,b,c],[a,c,d]])

    def text(self,label,at,right,up,h):
        right,up=map(np.array,(right,up))
        n=np.cross(right,up)
        w=h*.60
        for i,c in enumerate(label):
            origin=np.array(at)-h*.5*up+((i-(len(label)-1)/2)*1.38-.5)*w*right
            for path in STROKES[c]:
                points=[origin+x*w*right+y*h*up for x,y in path]
                for a,b in zip(points,points[1:]):
                    self.line(a,b,n,h*.087)

    def mesh(self):
        return np.array(self.vertices),np.array(self.faces,dtype=int)


def body_text():
    ink=Ink()
    for i,row in enumerate("ABCDEFGHJK"):
        s=.0060475+i*.012545
        ink.text(str(i+1),[.12709,s,.0524],[0,1,0],[0,0,1],.005)
        ink.text(str(i+1),[.00008,s,.0524],[0,1,0],[0,0,1],.005)
        ink.text(row,[s,.12709,.0524],[-1,0,0],[0,0,1],.005)
        ink.text(row,[s,-.00209,.0524],[1,0,0],[0,0,1],.005)
    ink.line([.12709,0,.046],[.12709,.125,.046],[1,0,0],.00043)
    return ink.mesh()


def lid_text():
    ink=Ink()
    z=.00209
    for i in range(1,10):
        d=.0125*i
        ink.line([d,0,z],[d,.125,z],[0,0,1],.00037)
        ink.line([0,d,z],[.125,d,z],[0,0,1],.00037)
    for i,row in enumerate("ABCDEFGHJK"):
        for j in range(10):
            ink.text(row+str(j+1),[(i+.5)*.0125,(j+.5)*.0125,z],[0,1,0],[-1,0,0],.00265)
    # Blank identity sticker only. No invented serial or barcode.
    ink.quad([[.12909,.077,-.020],[.12909,.113,-.020],
              [.12909,.113,-.006],[.12909,.077,-.006]],[1,0,0])
    return ink.mesh()


def tube_label():
    ink=Ink()
    # Pale vertical label edge visible on the dark side of the shaft.
    for a,b in zip(np.linspace(-1.79,-1.43,7)[:-1],np.linspace(-1.79,-1.43,7)[1:]):
        pos=lambda t,z:[.00594*np.cos(t),.00594*np.sin(t),z]
        ink.quad([pos(a,.0077),pos(b,.0077),pos(b,.0288),pos(a,.0288)],
                 [np.cos((a+b)*.5),np.sin((a+b)*.5),0.])
    return ink.mesh()


def graphics():
    return {"RimNumbers":body_text(),"LidGrid":lid_text(),"LabelEdge":tube_label()}
