"""Compute the phase-specific O1 and O3 strains on measured quadrilateral cells."""
import math

import numpy as np

METRICS = ("angular_index", "normal_parallel", "normal_perpendicular")


def measure_basis(polys):
    """Input TL,TR,BR,BL in image x/right,y/down; physical y is upward."""
    p=np.asarray(polys,dtype=float).copy();p[:,:,1]*=-1
    a=p[:,2]-p[:,3];b=p[:,0]-p[:,3]
    length=np.linalg.norm(a,axis=1);unit=a/length[:,None]
    parallel=np.sum(b*unit,axis=1)
    height=unit[:,0]*b[:,1]-unit[:,1]*b[:,0]
    if np.any(length<=0) or np.any(height<=0):raise ValueError('Invalid local layer basis')
    theta=np.arctan2(height,parallel)
    return dict(a=a,b=b,layer_unit=unit,length=length,b_parallel=parallel,height=height,
                b_length=np.linalg.norm(b,axis=1),theta_raw=theta)


def requested_angular_index(theta,reference,mirrored):
    theta=np.asarray(theta,dtype=float);reference=np.asarray(reference,dtype=float);mirrored=np.asarray(mirrored,bool)
    result=(theta-reference)/reference
    if np.any(np.abs((np.pi-reference)[mirrored])<1e-12):raise ValueError('O3r reference angle is zero')
    result[mirrored]=(theta[mirrored]-(np.pi-reference[mirrored]))/(np.pi-reference[mirrored])
    return result


def compute_strains(polys,phases,angular_mode='user_rule'):
    phases=np.asarray(phases);m=measure_basis(polys)
    o3=m['b_parallel'][phases=='O3'];vote=int(np.sum(np.sign(o3)))
    # Majority of signed local tangential components; tie resolved by signed sum.
    canonical_sign=1 if vote>0 or (vote==0 and o3.sum()>=0) else -1
    aligned=m['b_parallel'].copy();mirrored=(phases=='O3')&(aligned*canonical_sign<0)
    aligned[phases=='O3']=canonical_sign*np.abs(aligned[phases=='O3'])
    theta_aligned=np.arctan2(m['height'],aligned)
    refs=[];theta0=np.empty(len(phases));l0=np.empty(len(phases));h0=np.empty(len(phases))
    for phase in sorted(set(phases)):
        if phase not in ('O1','O3'):raise ValueError(f'No requested reference rule for phase {phase}')
        mask=phases==phase;am=float(m['length'][mask].mean());bx=float(aligned[mask].mean());by=float(m['height'][mask].mean())
        angle=math.atan2(by,bx);theta0[mask]=angle;l0[mask]=am;h0[mask]=by
        refs.append(dict(reference_phase=phase,n_quads=int(mask.sum()),a0_parallel_px=am,a0_normal_px=0.,
                         b0_parallel_px=bx,b0_normal_px=by,theta0_deg=math.degrees(angle),theta0_rad=angle,
                         parallel_length_reference_px=am,height_reference_px=by,
                         mean_individual_angle_deg=float(np.degrees(theta_aligned[mask]).mean()),
                         n_mirrored=int(mirrored[mask].sum()),canonical_tilt_sign=canonical_sign if phase=='O3' else 0))
    theta0_original=np.where(mirrored,np.pi-theta0,theta0)
    canonical=(theta_aligned-theta0)/theta0
    original=(m['theta_raw']-theta0_original)/theta0_original
    user_rule=requested_angular_index(m['theta_raw'],theta0,mirrored)
    m.update(b_parallel_aligned=aligned,theta_aligned=theta_aligned,mirrored=mirrored,
             theta0=theta0,theta0_original=theta0_original,l0=l0,h0=h0,
             angular_index_canonical=canonical,angular_index_original=original,
             angular_index_user_rule=user_rule,
             angular_index={'canonical':canonical,'original':original,'user_rule':user_rule}[angular_mode],
             normal_parallel=m['length']/l0-1,normal_perpendicular=m['height']/h0-1)
    return m,refs
