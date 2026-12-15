"""Shape bounds for planar antennas that fit in the same sphere (radius a), against Chu.

RWG method of moments (src/emwavesim/mom/rwg.py); the bound is the lowest Q any current on
the shape can have (current optimisation, dual bound). Run:
PYTHONPATH=src python3 demo_mom_plates.py   (about 30 s)
"""
import time

import numpy as np
from emwavesim.mom import rwg, thinwire as T
F=T.C0
def meander(n):
    m=np.zeros((n,n),bool)
    for r in range(0,n,2): m[r,:]=True
    for i,r in enumerate(range(1,n,2)): m[r, -1 if i%2==0 else 0]=True
    return m
for ka in (0.3,0.5):
    a=ka/(2*np.pi); chu=1/ka**3+1/ka
    shapes={}
    s=2*a/np.sqrt(2)
    shapes['strip 2a x 2a/50']=rwg.rectangle_mesh(2*a*0.999,2*a/50,50,1)
    shapes['square plate']=rwg.rectangle_mesh(s*0.999,s*0.999,14,14)
    n=21; shapes['meander in square']=rwg.build_mesh(rwg.grid_mesh(meander(n),1.0).points*(s*0.999/n),rwg.grid_mesh(meander(n),1.0).tris)
    shapes['disk']=rwg.disk_mesh(a*0.999,8)
    for name,m in shapes.items():
        t=time.time(); Z,Xe,Xm,R=rwg.matrices(m,F); qb,nu=rwg.q_lower_bound(Xe,Xm,R,51)
        print(f'ka {ka} {name:20s} nb {m.n_basis:4d} r/a {m.radius()/a:.3f} Qlb {qb:8.2f} Chu {chu:7.2f} ratio {qb/chu:6.2f} nu {nu:.2f} {time.time()-t:.1f}s')
