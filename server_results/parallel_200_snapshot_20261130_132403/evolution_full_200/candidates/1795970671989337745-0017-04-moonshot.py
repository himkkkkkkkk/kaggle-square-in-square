import json, math, os, signal, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree
from evaluator import evaluate_layout

INCUMBENTS=Path(__file__).with_name("incumbents.json")
RESULT=Path(__file__).with_name("result.json")
STATS_PATH=Path(__file__).with_name("stats.json")
STATS={"phases":{},"exceptions":[],"valid_seeds":0,"accepted_improvements":0}
PROCESS_START=time.time()
WALL_BUDGET=6.80
HARD_BUDGET=8.35

def time_left(): return WALL_BUDGET-(time.time()-PROCESS_START)
def phase_stats(name): return STATS["phases"].setdefault(name,{"calls":0,"valid":0,"accepted":0,"seconds":0.0})
def record_exception(phase,error):
    if len(STATS["exceptions"])<80:
        STATS["exceptions"].append({"phase":phase,"type":type(error).__name__,"message":str(error)[:240]})

def tracked_phase(name):
    def deco(fn):
        def wrapper(*args,**kwargs):
            started=time.time(); stat=phase_stats(name); stat["calls"]+=1
            try:
                out=fn(*args,**kwargs)
                if out is not None: stat["valid"]+=1
                return out
            except Exception as error:
                record_exception(name,error)
                return None
            finally:
                stat["seconds"]+=time.time()-started
        wrapper.__name__=name
        return wrapper
    return deco

def geo_bounds(a):
    xy=a[:,:2]; th=a[:,2]
    h=0.5*(np.abs(np.cos(th))+np.abs(np.sin(th)))
    return float(np.min(xy[:,0]-h)),float(np.max(xy[:,0]+h)),float(np.min(xy[:,1]-h)),float(np.max(xy[:,1]+h))

def layout_side(layout):
    try: a=np.asarray(layout,dtype=float)
    except Exception: return 0.0
    if a.ndim!=2 or a.shape[1]<3 or len(a)==0: return 0.0
    mnx,mxx,mny,mxy=geo_bounds(a)
    return float(max(mxx-mnx,mxy-mny))

def center_layout(layout):
    a=np.asarray(layout,dtype=float).copy()
    if a.ndim!=2 or len(a)==0: return a
    mnx,mxx,mny,mxy=geo_bounds(a)
    a[:,0]-=0.5*(mnx+mxx); a[:,1]-=0.5*(mny+mxy)
    return a

def wrap_angles(layout):
    a=np.asarray(layout,dtype=float).copy()
    if len(a): a[:,2]=(a[:,2]+np.pi/4.0)%(np.pi/2.0)-np.pi/4.0
    return a

def rotate_layout(layout,angle):
    a=np.asarray(layout,dtype=float).copy()
    if len(a) and abs(angle)>1e-15:
        c,s=math.cos(angle),math.sin(angle)
        x,y=a[:,0].copy(),a[:,1].copy()
        a[:,0]=c*x-s*y; a[:,1]=s*x+c*y; a[:,2]+=angle
    return wrap_angles(center_layout(a))

def rotated_side(a,angle):
    c,s=math.cos(angle),math.sin(angle)
    xr=c*a[:,0]-s*a[:,1]; yr=s*a[:,0]+c*a[:,1]
    th=a[:,2]+angle
    h=0.5*(np.abs(np.cos(th))+np.abs(np.sin(th)))
    return float(max(np.max(xr+h)-np.min(xr-h),np.max(yr+h)-np.min(yr-h)))

@tracked_phase("best_global_rotation")
def best_global_rotation(layout,coarse=64,fine=18):
    arr=center_layout(np.asarray(layout,dtype=float))
    if len(arr)<=1: return arr
    cnum=max(12,int(coarse))
    angles=np.linspace(0.0,math.pi/2.0,cnum,endpoint=False)
    sides=np.array([rotated_side(arr,float(a)) for a in angles])
    order=np.argsort(sides); imin=int(order[0])
    minima=[i for i in range(cnum) if sides[i]<=sides[(i-1)%cnum]+1e-12 and sides[i]<=sides[(i+1)%cnum]+1e-12]
    minima=sorted(minima or [imin],key=lambda i:sides[i])
    span=math.pi/(2.0*cnum)
    best_angle,best_val=float(angles[imin]),float(sides[imin])
    for idx in minima[:min(len(minima),8)]:
        a0=float(angles[idx])
        try:
            res=minimize_scalar(lambda aa: rotated_side(arr,float(aa)),bounds=(a0-span,a0+span),method="bounded",options={"xatol":1e-13,"maxiter":40})
            a_ref,s_ref=float(res.x),float(res.fun)
        except Exception:
            a_ref,s_ref=a0,float(sides[idx])
        for a_test,s_test in ((a_ref,s_ref),(a0,float(sides[idx]))):
            if s_test<best_val-1e-13: best_val,best_angle=s_test,a_test
    for a_test in np.linspace(best_angle-span,best_angle+span,max(4,int(fine)),endpoint=True):
        s_test=rotated_side(arr,float(a_test))
        if s_test<best_val-1e-13: best_val,best_angle=s_test,float(a_test)
    return rotate_layout(arr,best_angle)

def grid_layout(n):
    if n<=0: return np.zeros((0,3),dtype=float)
    w=math.isqrt(n-1)+1
    return center_layout(np.array([[i%w+0.5,i//w+0.5,0.0] for i in range(n)],dtype=float))

def neighbor_pairs(layout,radius=1.55,max_pairs=250000):
    a=np.asarray(layout,dtype=float); n=len(a)
    if n<=1: return np.array([],dtype=int),np.array([],dtype=int)
    try: pairs=cKDTree(np.ascontiguousarray(a[:,:2])).query_pairs(r=float(radius),output_type="ndarray")
    except Exception: pairs=None
    if pairs is None or len(pairs)==0: return np.array([],dtype=int),np.array([],dtype=int)
    pairs=np.asarray(pairs,dtype=int).reshape(-1,2)
    if len(pairs)>max_pairs:
        d=a[pairs[:,0],:2]-a[pairs[:,1],:2]
        dd=d[:,0]*d[:,0]+d[:,1]*d[:,1]
        pairs=pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:,0]),np.ascontiguousarray(pairs[:,1])

def pair_data(a,first,second):
    P=len(first)
    if P==0:
        return np.zeros((0,4),dtype=float),np.zeros((0,4,2),dtype=float),np.zeros((0,4),dtype=float),np.zeros((0,4),dtype=float)
    x,y,th=a[:,0],a[:,1],a[:,2]
    c=np.cos(th); s=np.sin(th); axes=np.empty((P,4,2),dtype=float)
    axes[:,0,0]=c[first]; axes[:,0,1]=s[first]
    axes[:,1,0]=-s[first]; axes[:,1,1]=c[first]
    axes[:,2,0]=c[second]; axes[:,2,1]=s[second]
    axes[:,3,0]=-s[second]; axes[:,3,1]=c[second]
    dui=axes[:,:,0]*c[first,None]+axes[:,:,1]*s[first,None]
    dvi=axes[:,:,0]*(-s[first,None])+axes[:,:,1]*c[first,None]
    duj=axes[:,:,0]*c[second,None]+axes[:,:,1]*s[second,None]
    dvj=axes[:,:,0]*(-s[second,None])+axes[:,:,1]*c[second,None]
    H=0.5*(np.abs(dui)+np.abs(dvi)+np.abs(duj)+np.abs(dvj))
    delta=np.stack((x[first]-x[second],y[first]-y[second]),axis=1)
    dot_d=np.sum(axes*delta[:,None,:],axis=2)
    return np.abs(dot_d)-H,axes,dot_d,H

def max_overlap_layout(layout):
    a=np.asarray(layout,dtype=float); n=len(a)
    if n<=1: return -1.0
    if n<=260: first,second=np.triu_indices(n,1)
    else:
        first,second=neighbor_pairs(a,radius=1.75,max_pairs=300000)
        if len(first)==0: first,second=np.triu_indices(n,1)
    sep,_,_,_=pair_data(a,first,second)
    if sep.size==0: return -1.0
    max_sep=np.max(sep,axis=1)
    overlap=np.maximum(0.0,-max_sep)
    return float(np.max(overlap)) if len(overlap) else -1.0

def is_overlap_free(layout,tol=1e-7): return max_overlap_layout(layout)<=tol

def certify_candidate(n,cand):
    try: arr=center_layout(wrap_angles(np.asarray(cand,dtype=float)))
    except Exception: return None
    if arr.ndim!=2 or arr.shape[1]!=3 or len(arr)!=n or not np.all(np.isfinite(arr)): return None
    if not is_overlap_free(arr,tol=1e-7): return None
    try: er=evaluate_layout(n,arr.tolist())
    except Exception: return None
    if not getattr(er,"valid",False): return None
    return arr,float(er.side_length),er

def _batch_sep(cx,cy,cth,a):
    if len(a)==0: return np.zeros((len(cx),0),dtype=float)
    cj=np.cos(a[:,2])[None,:]; sj=np.sin(a[:,2])[None,:]
    ujx,ujy=cj,sj; vjx,vjy=-sj,cj
    ci=np.cos(cth)[:,None]; si=np.sin(cth)[:,None]
    uix,uiy=ci,si; vix,viy=-si,ci
    dx=cx[:,None]-a[None,:,0]; dy=cy[:,None]-a[None,:,1]
    t1=np.abs(dx*uix+dy*uiy)-(0.5+0.5*(np.abs(ujx*uix+ujy*uiy)+np.abs(vjx*uix+vjy*uiy)))
    t2=np.abs(dx*vix+dy*viy)-(0.5+0.5*(np.abs(ujx*vix+ujy*viy)+np.abs(vjx*vix+vjy*viy)))
    t3=np.abs(dx*ujx+dy*ujy)-(0.5+0.5*(np.abs(uix*ujx+uiy*ujy)+np.abs(vix*ujx+viy*ujy)))
    t4=np.abs(dx*vjx+dy*vjy)-(0.5+0.5*(np.abs(uix*vjx+uiy*vjy)+np.abs(vix*vjx+viy*vjy)))
    return np.maximum(np.maximum(t1,t2),np.maximum(t3,t4))

def make_hole_cells(K,q,kind,rng):
    if q<=0: return []
    cells=[(i,j) for i in range(K) for j in range(K)]
    if q>=K*K: return cells
    c=0.5*(K-1.0)
    keyed=[]
    for i,j in cells:
        rv=float(rng.random())
        if kind==0: key=(max(i,j),i+j,rv)
        elif kind==1: key=(max(abs(i-c),abs(j-c)),abs(i-c)+abs(j-c),rv)
        elif kind==2: key=(abs(i-c)+abs(j-c),max(abs(i-c),abs(j-c)),rv)
        elif kind==3: key=(min(i+j,(K-1-i)+(K-1-j)),rv)
        elif kind==4: key=(min(abs(i-c),abs(j-c)),abs(i-c)+abs(j-c),rv)
        else: key=(rv,)
        keyed.append((key,(i,j)))
    keyed.sort(key=lambda t:t[0])
    return [ij for _,ij in keyed[:q]]

@tracked_phase("structural_generate")
def structural_seeds(n,rng,deadline,max_out=20):
    out=[]
    if n<=1: return out
    K0=math.isqrt(n-1)+1
    Ks=[K0]
    if n<=100: Ks.append(K0+1)
    r_choices=[0,4,5,6,7,8,9,10,12,14,16,18,20,24]
    if n<=36: r_choices.extend([n-1,n])
    r_choices=[int(r) for r in r_choices if 0<=int(r)<=n]
    hole_kinds=[0,1,2,3,4,5]
    thetas=[0.0,math.pi/4.0,-math.pi/4.0,0.785,0.964,0.666,1.0,-0.864]
    phases=[(0.0,0.0),(0.5,0.0),(0.0,0.5),(0.5,0.5),(0.25,0.25),(0.35,0.65)]
    tried=0
    while time.time()<deadline and len(out)<max_out and tried<70:
        tried+=1
        K=int(Ks[int(rng.integers(len(Ks)))])
        r=int(r_choices[int(rng.integers(len(r_choices)))])
        q=K*K+r-n
        if q<0 or q>K*K or r>n: continue
        kind=int(hole_kinds[int(rng.integers(len(hole_kinds)))])
        removed=make_hole_cells(K,q,kind,rng)
        if len(removed)!=q: continue
        removed_set=set(removed)
        kept_cells=[(i,j) for i in range(K) for j in range(K) if (i,j) not in removed_set]
        if len(kept_cells)!=n-r: continue
        kept_axis=np.array([[i+0.5,j+0.5,0.0] for i,j in kept_cells],dtype=float)
        if removed:
            hx=float(np.mean([i+0.5 for i,j in removed]))
            hy=float(np.mean([j+0.5 for i,j in removed]))
        else:
            hx=hy=0.5*K
        best_patch=None; best_fit=float("inf")
        trials=4 if n>120 else 6
        for _ in range(trials):
            if time.time()>deadline: break
            th=float(thetas[int(rng.integers(len(thetas)))])
            px,py=phases[int(rng.integers(len(phases)))]
            if rng.random()<0.55:
                px=float(rng.uniform(-0.45,0.45)); py=float(rng.uniform(-0.45,0.45))
            ux,uy=math.cos(th),math.sin(th); vx,vy=-uy,ux
            R=K+4
            ii=np.arange(-R,R+1); jj=np.arange(-R,R+1)
            I,J=np.meshgrid(ii,jj,indexing="ij")
            cx=hx+px+I.ravel()*ux+J.ravel()*vx
            cy=hy+py+I.ravel()*uy+J.ravel()*vy
            hh=0.5*(abs(ux)+abs(uy))
            feas=(cx>=hh-1e-9)&(cx<=K-hh+1e-9)&(cy>=hh-1e-9)&(cy<=K-hh+1e-9)
            if not np.any(feas): continue
            cx=cx[feas]; cy=cy[feas]
            if len(kept_axis):
                sep=_batch_sep(cx,cy,np.full(len(cx),th,dtype=float),kept_axis)
                ok=np.min(sep,axis=1)>=-1e-7
                cx=cx[ok]; cy=cy[ok]
            if len(cx)<r: continue
            dist=(cx-hx)**2+(cy-hy)**2+1e-3*(cx-0.5*K)**2+1e-3*(cy-0.5*K)**2
            order=np.argsort(dist)[:r]
            selx=cx[order]; sely=cy[order]
            fit=float(np.sum((selx-hx)**2+(sely-hy)**2))
            if fit<best_fit:
                best_fit=fit; best_patch=(selx,sely,th)
        if best_patch is None: continue
        selx,sely,th=best_patch
        rot_pts=np.column_stack([selx,sely,np.full(r,th)])
        arr=np.vstack([kept_axis,rot_pts]) if r>0 else kept_axis.copy()
        if len(arr)!=n: continue
        arr=center_layout(wrap_angles(arr))
        if max_overlap_layout(arr)>1e-6: continue
        out.append((layout_side(arr),arr))
    out.sort(key=lambda item:item[0])
    return out[:max_out]

@tracked_phase("greedy_contact")
def greedy_contact_pack(n,rng,deadline,init=None,mode=0):
    if n<=0: return np.zeros((0,3),dtype=float)
    if init is not None and len(init)>0:
        arr=center_layout(wrap_angles(np.asarray(init,dtype=float))).copy()
        if len(arr)>n: arr=arr[:n]
        if len(arr)==0:
            arr=np.array([[0.0,0.0,0.0]])
    else:
        ang=float(rng.choice(np.array([0.0,math.pi/4.0,-math.pi/4.0,rng.uniform(-math.pi/4.0,math.pi/4.0)])))
        arr=np.array([[0.0,0.0,ang]])
    while len(arr)<n:
        if time.time()>deadline: return None
        m=len(arr)
        if m<=28: anchors=np.arange(m)
        else: anchors=np.unique(rng.choice(m,size=28,replace=False))
        cxs=[]; cys=[]; cts=[]
        for j in anchors:
            j=int(j); cjx=float(arr[j,0]); cjy=float(arr[j,1]); cjt=float(arr[j,2])
            ux,uy=math.cos(cjt),math.sin(cjt); vx,vy=-uy,ux
            angs=[cjt,0.0,math.pi/4.0,-math.pi/4.0,cjt+math.pi/4.0,cjt-math.pi/4.0]
            if mode%2==0: angs.append(float(rng.uniform(-math.pi/4.0,math.pi/4.0)))
            for th in angs:
                ct,st=math.cos(th),math.sin(th)
                hu=0.5*(abs(ct*ux+st*uy)+abs(-st*ux+ct*uy))
                hv=0.5*(abs(ct*vx+st*vy)+abs(-st*vx+ct*vy))
                d1=0.5+hu; d2=0.5+hv
                cxs.extend((cjx+ux*d1,cjx-ux*d1,cjx+vx*d2,cjx-vx*d2))
                cys.extend((cjy+uy*d1,cjy-uy*d1,cjy+vy*d2,cjy-vy*d2))
                cts.extend((th,th,th,th))
        mnx,mxx,mny,mxy=geo_bounds(arr)
        for th in (0.0,math.pi/4.0,-math.pi/4.0,float(rng.uniform(-math.pi/4.0,math.pi/4.0))):
            h=0.5*(abs(math.cos(th))+abs(math.sin(th)))
            cxs.extend((mxx+h+1e-9,mnx-h-1e-9,0.5*(mnx+mxx),0.5*(mnx+mxx)))
            cys.extend((0.5*(mny+mxy),0.5*(mny+mxy),mxy+h+1e-9,mny-h-1e-9))
            cts.extend((th,th,th,th))
        cx=np.asarray(cxs,dtype=float); cy=np.asarray(cys,dtype=float); ct=np.asarray(cts,dtype=float)
        sep=_batch_sep(cx,cy,ct,arr)
        if sep.size: feas=np.min(sep,axis=1)>=-1e-7
        else: feas=np.ones(len(cx),dtype=bool)
        cx=cx[feas]; cy=cy[feas]; ct=ct[feas]
        if len(cx)==0: return None
        h=0.5*(np.abs(np.cos(ct))+np.abs(np.sin(ct)))
        nx0=np.minimum(mnx,cx-h); nx1=np.maximum(mxx,cx+h)
        ny0=np.minimum(mny,cy-h); ny1=np.maximum(mxy,cy+h)
        side=np.maximum(nx1-nx0,ny1-ny0)
        if mode%3==0: score=side
        elif mode%3==1: score=side+0.015*(np.abs(cx)+np.abs(cy))
        else: score=side+rng.normal(0.0,0.020,size=len(cx))
        order=np.argsort(score)
        if mode>=4 and len(order)>1: sel=int(order[int(rng.integers(min(4,len(order))))])
        elif mode%2==1 and len(order)>1: sel=int(order[int(rng.integers(min(3,len(order))))])
        else: sel=int(order[0])
        arr=np.vstack([arr,[cx[sel],cy[sel],ct[sel]]])
    return center_layout(wrap_angles(arr))

def pair_list(a,n,radius=1.90,max_pairs=120000):
    if n<=70: return np.triu_indices(n,1)
    f,s=neighbor_pairs(a,radius=radius,max_pairs=max_pairs)
    if len(f)==0 and n<=160: return np.triu_indices(n,1)
    return f,s

def pack_penalty_grad(z,n,first,second,rho_fit,rho_ov,L):
    x=z[0:3*n:3]; y=z[1:3*n:3]; th=z[2:3*n:3]
    c=np.cos(th); s=np.sin(th)
    h=0.5*(np.abs(c)+np.abs(s))
    dh=0.5*(-np.sign(c)*s+np.sign(s)*c)
    half_L=0.5*float(L)
    v1=np.maximum(0.0,h+x-half_L); v2=np.maximum(0.0,h-x-half_L)
    v3=np.maximum(0.0,h+y-half_L); v4=np.maximum(0.0,h-y-half_L)
    F=rho_fit*float((v1*v1+v2*v2+v3*v3+v4*v4).sum())
    gx=rho_fit*2.0*(v1-v2); gy=rho_fit*2.0*(v3-v4)
    gth=rho_fit*2.0*(v1+v2+v3+v4)*dh
    P=len(first)
    if P>0:
        ci=c[first]; si=s[first]; cj=c[second]; sj=s[second]
        dx=x[first]-x[second]; dy=y[first]-y[second]
        uix,uiy=ci,si; vix,viy=-si,ci
        ujx,ujy=cj,sj; vjx,vjy=-sj,cj
        pr0=dx*uix+dy*uiy; pr1=dx*vix+dy*viy
        pr2=dx*ujx+dy*ujy; pr3=dx*vjx+dy*vjy
        cij=ci*cj+si*sj; sij=si*cj-ci*sj
        dui=np.stack([np.ones(P),np.zeros(P),cij,sij],axis=1)
        dvi=np.stack([np.zeros(P),np.ones(P),-sij,cij],axis=1)
        duj=np.stack([cij,-sij,np.ones(P),np.zeros(P)],axis=1)
        dvj=np.stack([sij,cij,np.zeros(P),np.ones(P)],axis=1)
        pr=np.stack([pr0,pr1,pr2,pr3],axis=1)
        H=0.5*(np.abs(dui)+np.abs(dvi)+np.abs(duj)+np.abs(dvj))
        sep=np.abs(pr)-H
        kmax=np.argmax(sep,axis=1); row=np.arange(P)
        prbest=pr[row,kmax]; sepmax=sep[row,kmax]; spm=np.sign(prbest)
        ax_x=np.stack([uix,vix,ujx,vjx],axis=1)
        ax_y=np.stack([uiy,viy,ujy,vjy],axis=1)
        uk_x=ax_x[row,kmax]; uk_y=ax_y[row,kmax]
        e=np.maximum(0.0,-sepmax)
        coeff=-2.0*e*rho_ov
        gxi=coeff*spm*uk_x; gyi=coeff*spm*uk_y
        dproj_dth_i=np.where(kmax==0,dx*vix+dy*viy,np.where(kmax==1,-(dx*uix+dy*uiy),0.0))
        dproj_dth_j=np.where(kmax==2,dx*vjx+dy*vjy,np.where(kmax==3,-(dx*ujx+dy*ujy),0.0))
        G=0.5*(np.sign(sij)*cij-np.sign(cij)*sij)
        gthi=coeff*(spm*dproj_dth_i-G)
        gthj=coeff*(spm*dproj_dth_j+G)
        F+=rho_ov*float(np.sum(e*e))
        gx=gx+np.bincount(first,weights=gxi,minlength=n)+np.bincount(second,weights=-gxi,minlength=n)
        gy=gy+np.bincount(first,weights=gyi,minlength=n)+np.bincount(second,weights=-gyi,minlength=n)
        gth=gth+np.bincount(first,weights=gthi,minlength=n)+np.bincount(second,weights=gthj,minlength=n)
    g=np.empty_like(z)
    g[0:3*n:3]=gx; g[1:3*n:3]=gy; g[2:3*n:3]=gth
    return F,g

@tracked_phase("penalty_compact")
def penalty_compact(seed,n,rng,target,max_iter=36,stop_at=None):
    if stop_at is not None and time.time()>stop_at: return None
    a=center_layout(wrap_angles(np.asarray(seed,dtype=float)))
    if a.ndim!=2 or a.shape!=(n,3) or not np.all(np.isfinite(a)): return None
    if target<1.41421356237 and n>1: return None
    hmax=0.5*float(np.max(np.abs(np.cos(a[:,2]))+np.abs(np.sin(a[:,2]))))
    if target<2.0*hmax+1e-7: return None
    cur_side=layout_side(a)
    if cur_side<=1e-15: return None
    if cur_side>target:
        a[:,:2]*=float(target)/cur_side
        a=center_layout(wrap_angles(a))
        hvec=0.5*(np.abs(np.cos(a[:,2]))+np.abs(np.sin(a[:,2])))
        if np.any(hvec>0.5*target+1e-9): return None
    first,second=pair_list(a,n)
    if len(first)==0 and n>1: first,second=np.triu_indices(n,1)
    z=np.empty(3*n,dtype=float)
    z[0::3]=a[:,0]; z[1::3]=a[:,1]; z[2::3]=a[:,2]
    lb=np.full(3*n,-float(target)/2.0); ub=np.full(3*n,float(target)/2.0)
    lb[2::3]=-math.pi/4.0; ub[2::3]=math.pi/4.0
    bounds_list=list(zip(lb,ub))
    for rho in (60.0,600.0,6000.0):
        if time_left()<0.05: return None
        if stop_at is not None and time.time()>stop_at: return None
        iters=int(max_iter)
        if rho>1000.0: iters=max(12,iters//2)
        try:
            z=minimize(pack_penalty_grad,z,args=(n,first,second,18.0*rho,rho,float(target)),
                       method="L-BFGS-B",jac=True,bounds=bounds_list,
                       options={"maxiter":iters,"maxfun":3*iters,"ftol":1e-12,"gtol":1e-8}).x
        except Exception as error:
            record_exception("penalty_lbfgs",error)
            return None
    new=np.empty((n,3),dtype=float)
    new[:,0]=z[0::3]; new[:,1]=z[1::3]; new[:,2]=z[2::3]
    new=center_layout(wrap_angles(new))
    if not np.all(np.isfinite(new)): return None
    if max_overlap_layout(new)>5e-7: return None
    if layout_side(new)>float(target)+2e-4: return None
    return new

@tracked_phase("lbfgsb_search")
def lbfgsb_search(seed,n,rng,stop_at=None):
    a=center_layout(wrap_angles(np.asarray(seed,dtype=float)))
    if len(a)!=n or not np.all(np.isfinite(a)): return None
    best=None; best_side=float("inf")
    if is_overlap_free(a,tol=1e-6): best=a.copy(); best_side=layout_side(a)
    cur=a.copy(); cur_side=best_side if best is not None else layout_side(a)
    n_outer=3 if n<=60 else 2 if n<=150 else 1
    for _ in range(n_outer):
        if time_left()<0.50 or (stop_at is not None and time.time()>stop_at): break
        found=False
        if n<=60: fracs=(0.90,0.94,0.97,0.985,0.993,0.997)
        elif n<=150: fracs=(0.95,0.975,0.988,0.995,0.998)
        else: fracs=(0.975,0.990,0.996)
        for frac in fracs:
            if time_left()<0.45 or (stop_at is not None and time.time()>stop_at): break
            target=cur_side*frac
            cand=penalty_compact(cur,n,rng,target,max_iter=(60 if n<=60 else 44 if n<=150 else 30),stop_at=stop_at)
            if cand is None: continue
            sd=layout_side(cand)
            if sd<cur_side-1e-9 and is_overlap_free(cand,tol=5e-7):
                cur=cand; cur_side=sd
                if sd<best_side-1e-9: best=cand.copy(); best_side=sd
                found=True; break
        if not found: break
    return best

def clamp_to_square(a,L):
    a=np.asarray(a,dtype=float).copy()
    if len(a)==0: return a
    th=a[:,2]; h=0.5*(np.abs(np.cos(th))+np.abs(np.sin(th))); half=0.5*float(L)
    if np.any(h>half+1e-12): return None
    lo=-half+h; hi=half-h
    np.clip(a[:,0],lo,hi,out=a[:,0]); np.clip(a[:,1],lo,hi,out=a[:,1])
    return a

@tracked_phase("shrink_relax")
def shrink_relax(base,target,rng,max_iter=80,heat=0.0,stop_at=None):
    if stop_at is not None and time.time()>stop_at: return None
    a=center_layout(np.asarray(base,dtype=float))
    if len(a)==0: return None
    cur=layout_side(a)
    if cur<=1e-15 or target<=0.0: return None
    if target<cur-1e-13:
        a[:,:2]*=target/cur; a=center_layout(a)
    for it in range(int(max_iter)):
        if time_left()<0.04 or (stop_at is not None and time.time()>stop_at): return None
        a=clamp_to_square(a,target)
        if a is None: return None
        if heat>0.0 and it%4==0:
            k=max(1,min(len(a)//20,len(a)))
            idx=rng.choice(len(a),size=k,replace=False)
            decay=max(0.0,1.0-it/float(max_iter))
            a[idx,2]+=rng.normal(0.0,heat*decay,size=len(idx))
            a=wrap_angles(a)
        first,second=neighbor_pairs(a,radius=1.55,max_pairs=250000)
        if len(first)==0:
            if is_overlap_free(a,tol=5e-7): return center_layout(wrap_angles(a))
            continue
        sep,axes,dot_d,_=pair_data(a,first,second)
        kaxis=np.argmax(sep,axis=1)
        max_sep=sep[np.arange(len(first)),kaxis]
        ov=max_sep<-1e-10
        if not np.any(ov):
            if is_overlap_free(a,tol=5e-7): return center_layout(wrap_angles(a))
            continue
        ids=np.nonzero(ov)[0]
        axis=axes[ids,kaxis[ids]]; dot=dot_d[ids,kaxis[ids]]
        sgn=np.where(dot>=0.0,1.0,-1.0); v=axis*sgn[:,None]
        delta=np.minimum(-max_sep[ids],1.5)
        f1=first[ids]; f2=second[ids]
        disp=np.zeros((len(a),2),dtype=float)
        for d in range(2):
            disp[:,d]=np.bincount(f1,weights=0.5*delta*v[:,d],minlength=len(a))-np.bincount(f2,weights=0.5*delta*v[:,d],minlength=len(a))
        deg=np.bincount(f1,minlength=len(a))+np.bincount(f2,minlength=len(a))
        disp/=np.maximum(deg,1)[:,None]
        step=0.65+0.20*rng.random()
        a[:,:2]+=step*disp
        if it%10==0:
            a[:,0]+=rng.normal(0.0,0.0015,size=len(a))
            a[:,1]+=rng.normal(0.0,0.0015,size=len(a))
    a=clamp_to_square(a,target)
    if a is not None and is_overlap_free(a,tol=5e-7): return center_layout(wrap_angles(a))
    return None

def perturb_layout(layout,rng,strength=0.10):
    a=center_layout(wrap_angles(np.asarray(layout,dtype=float))).copy()
    n=len(a)
    if n==0: return a
    k=max(1,min(n,max(1,int(0.12*n))))
    idx=rng.choice(n,size=k,replace=False)
    a[idx,2]+=rng.normal(0.0,strength,size=len(idx))
    if n>1:
        k2=max(1,min(n,max(1,int(0.06*n))))
        idx2=rng.choice(n,size=k2,replace=False)
        a[idx2,0]+=rng.normal(0.0,strength*0.035,size=len(idx2))
        a[idx2,1]+=rng.normal(0.0,strength*0.035,size=len(idx2))
    return wrap_angles(center_layout(a))

def load_incumbents():
    try:
        if INCUMBENTS.exists():
            loaded=json.loads(INCUMBENTS.read_text())
            if isinstance(loaded,dict): return loaded
    except Exception as error:
        record_exception("load_incumbents",error)
    return {}

def _dump_json(path,obj):
    try: text=json.dumps(obj,separators=(",",":"))
    except Exception as error:
        record_exception("dump_json_encode",error); return
    tmp=path.with_name(path.name+".tmp")
    try:
        tmp.write_text(text); os.replace(tmp,path)
    except Exception as error:
        record_exception("dump_json_write",error)
        try: path.write_text(text)
        except Exception as error2: record_exception("dump_json_fallback",error2)

def write_state(nv,layout,cache):
    key=str(nv); changed=False; arr=None
    try: arr=center_layout(wrap_angles(np.asarray(layout,dtype=float)))
    except Exception as error: record_exception("write_state_prepare",error)
    res=certify_candidate(nv,arr) if arr is not None else None
    if res is not None:
        arr,side,_=res
        old=cache.get(key)
        old_res=certify_candidate(nv,old) if isinstance(old,list) else None
        if old_res is not None and old_res[1]<=side+1e-12:
            out_val=old
        else:
            out_val=center_layout(arr).tolist()
            cache[key]=out_val; changed=True
    else:
        old=cache.get(key)
        old_res=certify_candidate(nv,old) if isinstance(old,list) else None
        if old_res is not None:
            out_val=center_layout(old_res[0]).tolist()
        else:
            try:
                g=center_layout(grid_layout(nv))
                gr=certify_candidate(nv,g)
                out_val=center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            except Exception as error:
                record_exception("write_state_grid",error); out_val=[]
            cache[key]=out_val; changed=True
    if changed: _dump_json(INCUMBENTS,cache)
    _dump_json(RESULT,{key:out_val})
    try: best=layout_side(out_val) if out_val else None
    except Exception: best=None
    STATS.update({"n":nv,"seed":int(os.environ.get("SEARCH_SEED","0")),
                  "cold_start":os.environ.get("SEARCH_COLD_START")=="1",
                  "best_side":best,"final_best_side":best,
                  "valid_seeds":int(STATS.get("valid_seeds",0)),
                  "accepted_improvements":int(STATS.get("accepted_improvements",0)),
                  "elapsed":time.time()-PROCESS_START})
    _dump_json(STATS_PATH,STATS)

def run_algorithm():
    if len(sys.argv)<=1: return
    n=int(sys.argv[1]); key=str(n)
    cache=load_incumbents()
    rng=np.random.default_rng(int(os.environ.get("SEARCH_SEED","0")))
    cold=os.environ.get("SEARCH_COLD_START")=="1"
    STATS["n"]=n; STATS["valid_seeds"]=0; STATS["accepted_improvements"]=0
    best_layout=None; best_side=float("inf")
    if (not cold) and key in cache:
        res=certify_candidate(n,cache[key])
        if res is not None:
            best_layout,best_side=res[0],res[1]
    if best_layout is None:
        g=center_layout(grid_layout(n))
        res=certify_candidate(n,g)
        if res is not None: best_layout,best_side=res[0],res[1]
        else: best_layout,best_side=g,layout_side(g)
    if n<=1:
        write_state(n,best_layout if len(best_layout)==n else grid_layout(n),cache)
        return
    root=math.isqrt(n)
    if root*root==n:
        g=center_layout(grid_layout(n))
        res=certify_candidate(n,g)
        if res is not None: best_layout,best_side=res[0],res[1]
        write_state(n,best_layout,cache); return

    def _watchdog(signum,frame):
        try: signal.setitimer(signal.ITIMER_REAL,0.0)
        except Exception: pass
        try: write_state(n,best_layout if best_layout is not None else grid_layout(n),cache)
        except Exception as error: record_exception("watchdog",error)
        os._exit(0)
    try:
        signal.signal(signal.SIGALRM,_watchdog)
        remaining=HARD_BUDGET-(time.time()-PROCESS_START)
        if remaining>0.05: signal.setitimer(signal.ITIMER_REAL,float(remaining))
    except Exception as error:
        record_exception("set_alarm",error)

    def accept(cand):
        nonlocal best_layout,best_side
        stat=phase_stats("accept"); stat["calls"]+=1
        if cand is None: return False
        try: arr=center_layout(wrap_angles(np.asarray(cand,dtype=float)))
        except Exception: return False
        if arr.ndim!=2 or arr.shape!=(n,3) or not np.all(np.isfinite(arr)): return False
        if layout_side(arr)>=best_side-1e-10: return False
        res=certify_candidate(n,arr)
        if res is None: return False
        if res[1]<best_side-1e-12:
            best_layout,best_side=res[0],res[1]
            stat["accepted"]+=1
            STATS["accepted_improvements"]=int(STATS.get("accepted_improvements",0))+1
            return True
        return False

    seed_pool=[]; diverse=[]
    def ingest_seed(s,novel=True):
        try: arr=center_layout(wrap_angles(np.asarray(s,dtype=float)))
        except Exception: return None
        if arr.ndim!=2 or arr.shape!=(n,3) or not np.all(np.isfinite(arr)): return None
        if novel:
            st=phase_stats("novel_seed"); st["calls"]+=1
            if is_overlap_free(arr,tol=1e-6):
                st["valid"]+=1
                STATS["valid_seeds"]=int(STATS.get("valid_seeds",0))+1
        if len(diverse)<28: diverse.append(arr.copy())
        if is_overlap_free(arr,tol=1e-6) and layout_side(arr)<best_side-1e-9: accept(arr)
        if len(seed_pool)<160: seed_pool.append(arr.copy())
        return arr

    try:
        if time_left()>1.2:
            rot=best_global_rotation(best_layout,coarse=64 if n<=160 else 42,fine=18 if n<=160 else 12)
            if layout_side(rot)<best_side-1e-12: accept(rot)
    except Exception as error:
        record_exception("initial_rotation",error)

    new_deadline=PROCESS_START+0.53*WALL_BUDGET
    ingest_seed(best_layout,novel=False)
    ingest_seed(center_layout(grid_layout(n)),novel=False)

    try:
        max_struct=18 if n<=80 else 12 if n<=160 else 8
        struct_deadline=min(new_deadline-0.55,time.time()+1.35)
        ss=structural_seeds(n,rng,max(0.05,struct_deadline-time.time()),max_out=max_struct)
        if ss:
            for _,arr in ss: ingest_seed(arr,novel=True)
    except Exception as error:
        record_exception("structural_phase",error)

    try:
        if n<=32: restarts=22
        elif n<=80: restarts=14
        elif n<=140: restarts=8
        else: restarts=5
        attempts=0
        while attempts<restarts and time.time()<new_deadline-0.30:
            attempts+=1
            dl=min(new_deadline,time.time()+max(0.22,min(0.55,0.38+0.02*(restarts-attempts))))
            g=greedy_contact_pack(n,rng,dl,mode=(attempts*3+int(rng.integers(5)))%6)
            if g is not None:
                ingest_seed(g,novel=True)
                if n<=70 and layout_side(g)<best_side*1.28 and time.time()<new_deadline-0.45:
                    try:
                        rotg=best_global_rotation(g,coarse=28,fine=6)
                        ingest_seed(rotg,novel=False)
                    except Exception as error:
                        record_exception("greedy_rotation",error)
    except Exception as error:
        record_exception("greedy_phase",error)

    try:
        if n<=60 and time.time()<new_deadline-0.25:
            extra=4 if n<=24 else 2
            for _ in range(extra):
                if time.time()>=new_deadline-0.20: break
                init=None
                if diverse and rng.random()<0.55:
                    init=diverse[int(rng.integers(len(diverse)))]
                g=greedy_contact_pack(n,rng,min(new_deadline,time.time()+0.32),init=init,mode=int(rng.integers(6)))
                if g is not None: ingest_seed(g,novel=True)
    except Exception as error:
        record_exception("small_greedy_phase",error)

    try: seed_pool.sort(key=lambda s:layout_side(s))
    except Exception: pass

    try:
        if time_left()>0.55:
            rot=best_global_rotation(best_layout,coarse=64 if n<=160 else 40,fine=16 if n<=160 else 10)
            if layout_side(rot)<best_side-1e-12: accept(rot)
    except Exception as error:
        record_exception("mid_rotation",error)

    max_lbfgs=4 if n<=70 else 3 if n<=140 else 2
    lbfgs_seeds=[]
    for s in seed_pool:
        if len(lbfgs_seeds)>=max_lbfgs: break
        if is_overlap_free(s,tol=1e-6) and layout_side(s)<best_side*1.45+1.0:
            lbfgs_seeds.append(s)
    if not lbfgs_seeds: lbfgs_seeds=[best_layout.copy()]
    for si,seed in enumerate(lbfgs_seeds):
        if time_left()<1.05: break
        remain=max(1,len(lbfgs_seeds)-si)
        per=max(0.30,min(0.95,(time_left()-0.75)/remain))
        stop_at=time.time()+per
        cand=lbfgsb_search(seed,n,rng,stop_at=stop_at)
        if cand is None: continue
        if n<=180 and time_left()>0.55:
            try:
                cand_rot=best_global_rotation(cand,coarse=24 if n<=110 else 18,fine=6)
                if layout_side(cand_rot)<layout_side(cand)-1e-12: cand=cand_rot
            except Exception as error:
                record_exception("lbfgs_rotation",error)
        if is_overlap_free(cand,tol=1e-7): accept(cand)

    fracs=[0.05,0.09,0.14,0.20,0.27,0.35,0.44,0.54,0.64,0.74,0.84,0.93]
    max_attempts=70 if n<=80 else 55 if n<=140 else 40
    attempt=0
    while time_left()>0.80 and attempt<max_attempts:
        attempt+=1
        low=math.sqrt(n)*1.0001
        gap_total=max(0.0,best_side-low)
        frac=fracs[attempt%len(fracs)]
        target=best_side-gap_total*frac if gap_total>1e-10 else best_side*0.9996
        if target<=low: target=low+1e-7
        if target>=best_side-1e-10: target=best_side*0.9996
        if diverse and attempt%5==0:
            base=diverse[int(rng.integers(len(diverse)))].copy()
            target=max(low,layout_side(base)*0.995)
        elif attempt%3==0:
            base=perturb_layout(best_layout,rng,0.04+0.10*rng.random())
        else:
            base=best_layout.copy()
        stop_at=time.time()+max(0.24,min(0.70,time_left()*0.32))
        heat=0.008 if (n<=80 and attempt%2==0) else 0.004 if (n<=80 and attempt%3==0) else 0.0
        iters=92 if n<=120 else 66 if n<=160 else 48
        cand=shrink_relax(base,target,rng,max_iter=iters,heat=heat,stop_at=stop_at)
        if cand is None and time_left()>1.0:
            cand=penalty_compact(base,n,rng,target,max_iter=(44 if n<=90 else 32 if n<=155 else 22),stop_at=min(stop_at+0.18,time.time()+0.48))
        if cand is None: continue
        if not is_overlap_free(cand,tol=5e-7): continue
        if n<=175 and time_left()>0.40:
            try:
                cand_rot=best_global_rotation(cand,coarse=22 if n<=120 else 16,fine=6)
                if layout_side(cand_rot)<layout_side(cand)-1e-12: cand=cand_rot
            except Exception as error:
                record_exception("attempt_rotation",error)
        accept(cand)
        if time_left()<0.62: break

    try:
        if time_left()>0.28:
            rot=best_global_rotation(best_layout,coarse=128 if n<=180 else 64,fine=32 if n<=180 else 14)
            if layout_side(rot)<best_side-1e-12: accept(rot)
    except Exception as error:
        record_exception("final_rotation",error)

    try: signal.setitimer(signal.ITIMER_REAL,0.0)
    except Exception: pass
    final=center_layout(wrap_angles(np.asarray(best_layout,dtype=float)))
    res=certify_candidate(n,final)
    if res is None: res=certify_candidate(n,best_layout)
    if res is None:
        g=center_layout(grid_layout(n)); res=certify_candidate(n,g)
        final=center_layout(res[0]) if res is not None else g
    else:
        final=center_layout(res[0])
    write_state(n,final,cache)

def main():
    try:
        run_algorithm()
    except Exception as error:
        record_exception("run_algorithm",error)
        try:
            n=int(sys.argv[1]); cache=load_incumbents(); key=str(n)
            old=cache.get(key)
            old_res=certify_candidate(n,old) if isinstance(old,list) else None
            if old_res is not None:
                final=center_layout(old_res[0])
            else:
                g=center_layout(grid_layout(n))
                gr=certify_candidate(n,g)
                final=center_layout(gr[0]) if gr is not None else g
            write_state(n,final,cache)
        except Exception as error2:
            record_exception("main_fallback",error2)

if __name__=="__main__":
    main()
