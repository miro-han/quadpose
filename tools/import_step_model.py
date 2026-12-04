"""Bake a millimetre STEP solid into the fixed mesh consumed by Studio."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np


def convert(source, output):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setString('Geometry.OCCTargetUnit', 'MM')
        gmsh.model.occ.importShapes(str(source.resolve()))
        gmsh.model.occ.synchronize()
        solids = gmsh.model.getEntities(3)
        if len(solids) != 1:
            raise ValueError('A single solid is required')
        center = gmsh.model.occ.getCenterOfMass(*solids[0])
        volume = gmsh.model.occ.getMass(*solids[0])
        gmsh.option.setNumber('Mesh.MinimumCircleNodes', 64)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 40)
        gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
        gmsh.option.setNumber('Mesh.MeshSizeMax', volume**(1/3)/2)
        gmsh.model.mesh.generate(2)
        ids, coords, _ = gmsh.model.mesh.getNodes()
        vertices = np.asarray(coords).reshape(-1,3)
        lookup = np.zeros(int(max(ids))+1,int)
        lookup[ids] = np.arange(len(ids))
        patches = [lookup[gmsh.model.mesh.getElementsByType(2,tag)[1].reshape(-1,3)]
                   for _,tag in gmsh.model.getEntities(2)]
        faces = np.concatenate(patches)
        patch_ids = np.repeat(np.arange(len(patches)), [len(patch) for patch in patches])
        vertices, indices = np.unique(np.round(vertices[faces]-center, 7).reshape(-1,3),
                                      axis=0, return_inverse=True)
        faces = indices.reshape(-1,3)
        a,b,c = vertices[faces].transpose(1,0,2)
        signed_volume = np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6
        if abs(abs(signed_volume)/volume-1) > .001:
            raise ValueError(f'Check STEP unit or mesh tessellation: {signed_volume} vs {volume} mm³')
        if signed_volume < 0:
            faces = faces[:,::-1]
        np.savez_compressed(output, vertices_mm=vertices, faces=faces.astype('int32'),
                            patch_ids=patch_ids.astype('int16'), center_mm=center,
                            volume_mm3=volume, source_sha256=sha256(source.read_bytes()).hexdigest())
        print(f'{len(vertices)} vertices, {len(faces)} triangles, {volume:.3f} mm³')
    finally:
        gmsh.finalize()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
