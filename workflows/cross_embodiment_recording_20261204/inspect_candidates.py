import pathlib,json,numpy as np,trimesh
from concurrent.futures import ThreadPoolExecutor
ROOT=pathlib.Path(__file__).resolve().parent
ASSETS=pathlib.Path('/home/CNS2025331827/docs/grasp_small_obj/FingerEyeLab/assets/objects/manifest_native_obj')
def analyze(p):
 try:
  mesh=trimesh.load(p,force='mesh',process=False)
  ext=mesh.extents
  if min(ext)<1e-6 or max(ext)/min(ext)>3.5 or max(ext[:2])/min(ext[:2])>1.7 or len(mesh.faces)>12000:return
  volume=abs(float(mesh.volume)); hull=mesh.convex_hull
  fill=volume/max(abs(float(hull.volume)),1e-20)
  boxfill=volume/np.prod(ext)
  if not mesh.is_watertight or fill<.15 or boxfill>.78:return
  return dict(id=p.stem,path=str(p),extents_m=ext.tolist(),faces=len(mesh.faces),euler=int(mesh.euler_number),hull_fill=float(fill),box_fill=float(boxfill),area_ratio=float(mesh.area/hull.area))
 except Exception:return
paths=sorted(ASSETS.glob('*.obj'))
with ThreadPoolExecutor(max_workers=4) as pool: rows=[r for r in pool.map(analyze,paths) if r]
rows.sort(key=lambda d:(d['euler']<=0, d['area_ratio']*(1-d['hull_fill'])),reverse=True)
(ROOT/'candidate_metrics.json').write_text(json.dumps(rows,indent=2))
print('assets',len(paths),'eligible',len(rows),flush=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
for sheet in range(2):
 fig=plt.figure(figsize=(18,15),facecolor='#e9edf1')
 for i,row in enumerate(rows[sheet*30:(sheet+1)*30]):
  mesh=trimesh.load(row['path'],force='mesh',process=False);v=mesh.vertices;v=(v-mesh.bounds.mean(axis=0))/max(mesh.extents)
  ax=fig.add_subplot(5,6,i+1,projection='3d');ax.set_facecolor('#e9edf1')
  normals=mesh.face_normals;light=np.maximum(0,normals@np.array([.3,-.4,.86])); colors=np.column_stack([.68+.25*light,.36+.3*light,.1+.15*light,np.ones(len(light))])
  ax.add_collection3d(Poly3DCollection(v[mesh.faces],facecolor=colors,linewidth=0))
  ax.set(xlim=(-.55,.55),ylim=(-.55,.55),zlim=(-.55,.55));ax.set_box_aspect([1,1,1]);ax.view_init(25,-55);ax.set_axis_off()
  ax.set_title(f"{sheet*30+i+1}. {row['id'].replace('abc_','').replace('_native','')}\nfill {row['hull_fill']:.2f} / topology {row['euler']}",fontsize=11)
 fig.tight_layout();fig.savefig(ROOT/f'candidates_{sheet+1}.jpg',dpi=100);plt.close(fig)
print('galleries ready',flush=True)
