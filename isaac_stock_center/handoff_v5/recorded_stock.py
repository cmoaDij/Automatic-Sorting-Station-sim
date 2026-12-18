"""Resolve only the actors from the photographed occupancy. No vacancy permutations."""
from pxr import UsdPhysics
import station
from recorded_config import EMPTY, COUNT, SIGNATURE


def inventories(stage,reference,prefixes,pairs):
    from stock import Inventory,path_at
    data=reference.GetRootLayer().customLayerData
    if data.get("take")!="A" or data.get("layout_sha256")!=SIGNATURE:
        raise ValueError("Expected the matching open recorded scene")
    slots={a:k for a,k,_ in station.addresses()}
    paths={a:p for a,_,p in station.addresses() if a not in EMPTY}
    actors=reference.GetPrimAtPath(station.TUBES).GetChildren()
    if len(paths)!=COUNT or set(paths.values())!={str(p.GetPath()) for p in actors}:
        raise ValueError("Unexpected recorded vial inventory")
    for a,path in paths.items():
        p=reference.GetPrimAtPath(path)
        body=UsdPhysics.RigidBodyAPI(p)
        if not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
            raise ValueError("Vial must be independent and dynamic")
        if list(map(str,p.GetRelationship("tube:initialSlot").GetTargets()))!=[slots[a]]:
            raise ValueError(f"Wrong initial slot at {a}")
    result=[]
    for ns,(src,dst) in zip(prefixes,pairs,strict=True):
        station.order(src,dst)
        if src not in paths or dst not in EMPTY:
            raise ValueError("Selected order is inconsistent with the observed occupancy")
        labels=[src,*[a for a in paths if a!=src]]
        for a in labels:
            if not stage.GetPrimAtPath(path_at(ns,paths[a])).IsActive():
                raise ValueError(f"Missing live vial {a}")
        result.append(Inventory(src,dst,labels,[paths[a] for a in labels]))
    return result
