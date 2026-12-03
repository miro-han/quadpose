"""Evaluate a frozen vision mesh against a STEP solid in mm. Gmsh is evaluation-only."""
import argparse
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

import cv2
import numpy as np

from rig.common import load_json, write_json


def cad_mesh(path):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal',0)
        gmsh.option.setString('Geometry.OCCTargetUnit','MM')
        gmsh.model.occ.importShapes(str(path.resolve()))
        gmsh.model.occ.synchronize()
        solids = gmsh.model.getEntities(3)
        if len(solids)!=1:
            raise ValueError('Select a STEP containing one solid')
        volume = gmsh.model.occ.getMass(*solids[0])
        gmsh.option.setNumber('Mesh.MeshSizeMax',max(volume**(1/3)/20,.01))
        gmsh.model.mesh.generate(2)
        ids, coords, _ = gmsh.model.mesh.getNodes()
        vertices = np.asarray(coords).reshape(-1,3)
        lookup = np.zeros(int(max(ids))+1,int)
        lookup[ids] = np.arange(len(ids))
        _, nodes = gmsh.model.mesh.getElementsByType(2)
        return vertices[lookup[np.asarray(nodes).reshape(-1,3)]], volume
    finally:
        gmsh.finalize()


def sample(triangles, count, rng):
    a,b,c = triangles.transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a),axis=1)
    indices = rng.choice(len(a), size=count, p=area/area.sum())
    uv = rng.random((count,2))
    uv[uv.sum(1)>1] = 1-uv[uv.sum(1)>1]
    return a[indices]+uv[:,:1]*(b-a)[indices]+uv[:,1:]*(c-a)[indices]


def tree(points):
    return cv2.flann_Index(np.float32(points),dict(algorithm=1,trees=4))


def nearest(index, points):
    ids, sqdist = index.knnSearch(np.ascontiguousarray(points,dtype=np.float32),1,params=dict(checks=64))
    return ids[:,0],np.sqrt(sqdist[:,0])


def rigid(a,b):
    u,_,v = np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)))
    u[:,-1] *= np.sign(np.linalg.det(u@v))
    return u@v


def align(a,b):
    # PCA axes have unknown signs and ordering. Score proper rotations only;
    # fit registration on one sample set and score a denser independent set.
    va = np.linalg.svd(a-a.mean(0),full_matrices=False)[2]
    vb = np.linalg.svd(b-b.mean(0),full_matrices=False)[2]
    index = tree(b)
    seeds = []
    for order in permutations(range(3)):
        for signs in product((-1,1),repeat=3):
            r = va.T@(np.array(signs)[:,None]*vb[list(order)])
            if np.linalg.det(r)<0:
                continue
            t = b.mean(0)-a.mean(0)@r
            _,dist = nearest(index,a@r+t)
            seeds.append((float(dist.mean()),r,t))
    results = []
    for _,r,t in sorted(seeds,key=lambda s:s[0])[:8]:
        for _ in range(55):
            ids,_ = nearest(index,a@r+t)
            target = b[ids]
            next_r = rigid(a,target)
            next_t = target.mean(0)-a.mean(0)@next_r
            converged = np.linalg.norm(next_t-t)<.005 and np.linalg.norm(r-next_r)<.0001
            r,t = next_r,next_t
            if converged:
                break
        current = a@r+t
        loss = nearest(index,current)[1].mean()+nearest(tree(current),b)[1].mean()
        results.append((loss,r,t))
    return min(results,key=lambda s:s[0])[1:]


def grade(shape_path, cad_path):
    shape = load_json(shape_path)
    vertices = np.array(shape['vertices_mm'])
    mesh = vertices[[[face[0],face[i],face[i+1]] for face in shape['faces'] for i in range(1,len(face)-1)]]
    cad, volume = cad_mesh(cad_path)
    rng = np.random.default_rng(19)
    r,t = align(sample(mesh,3000,rng),sample(cad,6000,rng))
    predicted, truth = sample(mesh,30000,rng)@r+t,sample(cad,30000,rng)
    ab,ba = nearest(tree(truth),predicted)[1],nearest(tree(predicted),truth)[1]
    a,b,c = mesh.transpose(1,0,2)
    measured_volume = float(abs(np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6))
    return dict(shape_sha256=sha256(shape_path.read_bytes()).hexdigest(),
                step_sha256=sha256(cad_path.read_bytes()).hexdigest(),cad_volume_mm3=volume,
                mesh_volume_mm3=measured_volume,volume_error_percent=100*(measured_volume/volume-1),
                symmetric_mean_distance_mm=float((ab.mean()+ba.mean())/2),
                vision_to_cad_p95_mm=float(np.percentile(ab,95)),cad_to_vision_p95_mm=float(np.percentile(ba,95)),
                vision_to_cad_rotation_row=r.tolist(),vision_to_cad_translation_mm=t.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('shape','step','output'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    result = grade(args.shape,args.step)
    write_json(args.output,result)
    print({k:v for k,v in result.items() if isinstance(v,float)})
