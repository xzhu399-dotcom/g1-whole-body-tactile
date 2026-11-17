"""Exact directional support of compiled robot collision geometry.

Convex hull vertex reduction preserves every linear extremum. This is internal
robot shape, not scene perception; evaluators use actual pose while navigation
may only call it with a proprioceptively reconstructed shadow pose.
"""
import hashlib
import mujoco
import numpy as np
from scipy.spatial import ConvexHull,QhullError

_CLOUDS={}


class RobotCollisionExtents:
    def __init__(self,model):
        self.model=model
        self.ids=np.flatnonzero((model.geom_bodyid>0)&((model.geom_contype!=0)|(model.geom_conaffinity!=0)))
        key=hashlib.sha256(model.mesh_vert.tobytes()+model.mesh_vertadr.tobytes()+model.mesh_vertnum.tobytes()).hexdigest()
        if key not in _CLOUDS:
            clouds={}
            for mesh in set(int(model.geom_dataid[gid]) for gid in self.ids if model.geom_type[gid]==mujoco.mjtGeom.mjGEOM_MESH):
                start=int(model.mesh_vertadr[mesh]);end=start+int(model.mesh_vertnum[mesh]);points=np.asarray(model.mesh_vert[start:end],dtype=float)
                try:points=points[ConvexHull(points).vertices]
                except QhullError:pass
                clouds[mesh]=points
            _CLOUDS[key]=clouds
        self.clouds=_CLOUDS[key]
    def bounds(self,data,axis):
        axis=np.asarray(axis,dtype=float)
        if abs(np.linalg.norm(axis)-1)>1e-8:raise ValueError('Projection axis must be unit length')
        minima=[];maxima=[]
        for gid in self.ids:
            kind=int(self.model.geom_type[gid]);size=self.model.geom_size[gid]
            local=axis@data.geom_xmat[gid].reshape(3,3);center=float(axis@data.geom_xpos[gid])
            if kind==mujoco.mjtGeom.mjGEOM_MESH:
                values=self.clouds[int(self.model.geom_dataid[gid])]@local
                minima.append(center+float(values.min()));maxima.append(center+float(values.max()));continue
            if kind==mujoco.mjtGeom.mjGEOM_SPHERE:extent=size[0]
            elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:extent=size[0]+abs(local[2])*size[1]
            elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:extent=size[0]*np.linalg.norm(local[:2])+abs(local[2])*size[1]
            elif kind==mujoco.mjtGeom.mjGEOM_BOX:extent=abs(local)@size
            elif kind==mujoco.mjtGeom.mjGEOM_ELLIPSOID:extent=np.linalg.norm(local*size)
            else:raise ValueError(f'Unsupported robot collision geometry {kind}')
            minima.append(center-float(extent));maxima.append(center+float(extent))
        return min(minima),max(maxima)
