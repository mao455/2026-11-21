"""Local, finite contact surfaces from public RGB occupancy.

The coarse convex envelope remains a localization prior. Candidate rays and
finite-face IK use this boundary instead, so a lower shoulder cannot replace
an upper sidewall by a fictitious sloping convex-hull face.
"""
import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull


def voxel_boundary(points, pitch, erosion=0.):
    points=np.asarray(points,float)
    lower=points.min(0)-pitch
    ids=np.rint((points-lower)/pitch).astype(int)
    shape=tuple(ids.max(0)+2)
    solid=np.zeros(shape,bool);solid[tuple(ids.T)]=True
    if erosion:
        solid &= distance_transform_edt(solid)*pitch > erosion
    occupied=np.argwhere(solid)
    vertices=[];faces=[]
    # Squares at the actual boundary, never a hull connecting different levels.
    for axis in range(3):
        others=[i for i in range(3)if i!=axis]
        for sign in (-1,1):
            neighbor=occupied.copy();neighbor[:,axis]+=sign
            exposed=occupied[~solid[tuple(neighbor.T)]]
            for index in exposed:
                center=lower+index*pitch;center[axis]+=sign*pitch/2
                square=np.tile(center,(4,1))
                square[:,others]+=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*pitch/2
                normal=np.cross(square[1]-square[0],square[2]-square[0])
                if normal[axis]*sign<0:square=square[::-1]
                start=len(vertices);vertices.extend(square);faces.extend([[start,start+1,start+2],[start,start+2,start+3]])
    mesh=trimesh.Trimesh(vertices,faces,process=True)
    return mesh


class LocalSurface:
    def __init__(self, vertices, faces):
        self.mesh=trimesh.Trimesh(vertices,faces,process=True)
        self.normals=np.asarray(self.mesh.face_normals)
        self.groups={}
        for group in self.mesh.facets:
            for face in group:self.groups[int(face)]=group
        self.cache={}

    def patch(self,face):
        face=int(face)
        if face not in self.cache:
            ids=self.groups.get(face,np.array([face]));vertices=np.unique(self.mesh.triangles[ids].reshape(-1,3),axis=0)
            n=self.normals[face];origin=vertices.mean(0)
            u=np.eye(3)[np.argmin(abs(n))];u-=n*(u@n);u/=np.linalg.norm(u);v=np.cross(n,u)
            xy=(vertices-origin)@np.array([u,v]).T;h=ConvexHull(xy)
            polygon=vertices[h.vertices]
            # Only merge convex coplanar connected patches. Otherwise keep the
            # source triangle, avoiding the same hole-filling error locally.
            if abs(h.volume-self.mesh.area_faces[ids].sum())>max(1e-12,h.volume*1e-5):
                polygon=self.mesh.triangles[face]
            self.cache[face]=(polygon,n)
        return self.cache[face]

    def hit(self,origin,direction):
        direction=np.asarray(direction,float);direction/=np.linalg.norm(direction)
        # Start outside the complete assembly and keep the first facing hit.
        reach=float(np.linalg.norm(self.mesh.extents)+np.linalg.norm(origin-self.mesh.centroid))+.001
        start=np.asarray(origin)+direction*reach
        p,ray,faces=self.mesh.ray.intersects_location([start],[-direction],multiple_hits=True)
        eligible=[i for i,f in enumerate(faces)if self.normals[f]@direction>1e-7]
        if not eligible:return None
        k=min(eligible,key=lambda i:np.linalg.norm(p[i]-start))
        patch,n=self.patch(faces[k])
        return dict(point=p[k],normal=n,vertices=patch,face=int(faces[k]))

    def nearest_patch(self,target,normal):
        # A normal match alone can select a remote shoulder. Anchor the same
        # local surface by distance as well as orientation.
        normal=np.asarray(normal);target=np.asarray(target)-normal*.0003
        centers=self.mesh.triangles_center
        scores=np.linalg.norm(centers-target,axis=1)+.01*(1-self.normals@normal)
        ids=np.argsort(scores)[:16]
        closest,dist,face=trimesh.proximity.closest_point(self.mesh,[target])
        if self.normals[face[0]]@normal>.85:return self.patch(face[0])
        return self.patch(ids[0])


_CACHE={}

def model(info):
    value=info.get('contact_surface')
    if value is None:return None
    key=id(value)
    if key not in _CACHE:
        if len(_CACHE)>=16:_CACHE.pop(next(iter(_CACHE)))
        _CACHE[key]=(value,LocalSurface(np.asarray(value['vertices']),np.asarray(value['faces'])))
    return _CACHE[key][1]


def bind_occupancy(info,points,pitch):
    boundary=voxel_boundary(points,pitch)
    return dict(info,contact_surface=dict(vertices=boundary.vertices.tolist(),faces=boundary.faces.tolist(),
        source='public measured-exposure RGB occupancy; unconvexified boundary',pitch_m=float(pitch)))


def local_facet(info,target,normal):
    from rgb_local import hit
    measured=hit(info,np.asarray(target),np.asarray(normal))
    if measured is not None and np.linalg.norm(measured['point']-target)<.002:
        return measured['vertices'],measured['normal']
    surface=model(info)
    return None if surface is None else surface.nearest_patch(target,normal)


def contact_sets(info,count,axes=None,heights=None,max_sets=96):
    """Observe local sections at ordinary proposal heights, without part labels."""
    surface=model(info);lower,upper=surface.mesh.bounds
    directions=[np.asarray(x,float)for x in (axes or [np.array([1.,0,0]),np.array([0.,1.,0])])]
    directions += [np.cross([0.,0.,1.],a)for a in directions[:]]
    rows=[]
    # Opposing, independently supported local RGB planes introduce their own
    # contact height and gap. A shoulder or hull cannot supply an unseen side.
    patches=info.get('rgb_local_patches',[])
    if count==2:
        from rgb_local import hit
        for i,first in enumerate(patches):
            for second in patches[i+1:]:
                n=np.asarray(first['normal']);other=np.asarray(second['normal'])
                if n@other>-.8:continue
                v0=np.asarray(first['vertices']);v1=np.asarray(second['vertices'])
                lo=max(v0[:,2].min(),v1[:,2].min());hi=min(v0[:,2].max(),v1[:,2].max())
                if hi-lo<.0003:continue
                origin=(np.asarray(first['origin'])+np.asarray(second['origin']))/2
                origin[2]=(lo+hi)/2
                hits=[hit(info,origin,d)for d in (n,-n)]
                if any(h is None for h in hits):continue
                rows.append(dict(points=np.array([h['point']for h in hits]),
                    outward_normals=np.array([h['normal']for h in hits]),
                    height_fractions=[float((origin[2]-info['table_z'])/(upper[2]-info['table_z']))]*2,
                    facet_indices=[-1,-1],provenance=dict(family='raw_RGB_local_planes',
                    source='multi-exposure corners, >=3 reprojection views',
                    measured_point_indices=[h['point_indices']for h in hits],part_labels_used=False)))
    for h in (heights or (.85,.6,.4)):
        z=info['table_z']+h*(upper[2]-info['table_z']);origin=np.asarray(info['center']).copy();origin[2]=max(.004,z)
        for axis in directions:
            t=np.cross([0.,0.,1.],axis)
            ds=[-axis,axis]if count==2 else [-axis,np.cos(.45)*axis-np.sin(.45)*t,np.cos(.45)*axis+np.sin(.45)*t]
            hits=[surface.hit(origin,d)for d in ds]
            if any(hit is None for hit in hits):continue
            p=np.array([hit['point']for hit in hits]);n=np.array([hit['normal']for hit in hits])
            rows.append(dict(points=p,outward_normals=n,height_fractions=[float(h)]*count,facet_indices=[hit['face']for hit in hits],
                provenance=dict(family='local_RGB_sections',source='unconvexified observed surface',part_labels_used=False)))
    return rows[:max_sets]
