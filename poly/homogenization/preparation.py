"""Bounded-memory 2D preparation equivalent to poly.train.prepare_graph_data.

Only training/validation sufficient statistics are retained. Feature and anchor
matrices are rebuilt on small realization subsets; inference should still use
the upstream graph feature builders, apply_feature_stats, and predict_test.
"""
from __future__ import annotations
import numpy as np


def _chunks(n, size):
    for lo in range(0, n, size):
        yield np.arange(lo, min(lo + size, n), dtype=np.int64)


class _Moments:
    def __init__(self, width):
        self.width=int(width)
        self.n=0; self.mean=np.zeros(self.width,dtype=np.float64); self.m2=np.zeros(self.width,dtype=np.float64)
    def add(self,x):
        x=np.asarray(x,dtype=np.float64).reshape(-1,self.width)
        if not len(x): return
        n=len(x); mean=x.mean(0); m2=((x-mean)**2).sum(0)
        if self.n==0: self.n=n; self.mean=mean; self.m2=m2; return
        d=mean-self.mean; total=self.n+n
        self.m2 += m2+d*d*(self.n*n/total); self.mean += d*(n/total); self.n=total
    def result(self):
        if not self.n: raise ValueError('empty fit population')
        sd=np.sqrt(np.maximum(self.m2/self.n,0.)); sd[sd==0]=1.
        return self.mean.copy(),sd


def _chunk_data(c, ids, fit_real, target, flags, subset_cache, build_graph_features, build_feats=True):
    from poly.features import Geometry, energy_features_meanfield, dissip_features, interface_base_features
    sub=subset_cache(c,ids); local_fit=np.asarray(fit_real)[ids]
    gmask=local_fit[sub.rep_idx()]; emask=local_fit[sub.edge_rep_idx()]
    feats=(build_graph_features(sub,target,flags['ablate_orientation'],flags['ablate_boundary'],
        flags['canonical'],flags['labframe'],dataset=flags['dataset']) if build_feats else None)
    if target=='energy':
        X,_=energy_features_meanfield(sub); y=np.asarray(sub.energy,dtype=np.float64); mask=gmask
    elif target=='dissip':
        X,_=dissip_features(sub,1); y=np.log(np.asarray(sub.dissip,dtype=np.float64)); mask=gmask
    elif target=='edge_dissip':
        X=interface_base_features(sub,Geometry(sub))[0][:,:3]
        de=np.asarray(sub.edge_dissip,dtype=np.float64); pos=de>0
        y=np.log(np.where(pos,de,1.)); mask=emask&pos
    else: raise ValueError(target)
    return sub,feats,X,y,mask,gmask,emask


def prepare_2d_bounded(c,target,*,dataset='cubic',ablate_orientation=False,ablate_boundary=False,
                       canonical=False,parity=False,labframe=False,chunk_realizations=64):
    """Return (minimal prepare_graph_data-like dict, fitted anchor, builder).

    The moment and normal-equation accumulation follows StandardizedOLS and
    prepare_graph_data, using canonical train|validation masks and preserving
    edge zero masking, parity signed-column scaling, and energy area residuals.
    """
    if dataset != 'cubic': raise ValueError('bounded path is for the 2D cubic dataset')
    if chunk_realizations<1: raise ValueError('chunk_realizations must be positive')
    from poly import data as dataio
    from poly.features import StandardizedOLS, Geometry, energy_features_meanfield, dissip_features, interface_base_features
    from poly.train import build_graph_features
    from equivariance.equiv_action import subset_cache
    train,val,test=dataio.make_split(c.Nr); fit=train|val
    flags={'dataset':dataset,'ablate_orientation':ablate_orientation,'ablate_boundary':ablate_boundary,
           'canonical':canonical,'labframe':labframe}
    moments={}; signs=None; mirror=None; names=None; widths=None
    total_chunks=(c.Nr+chunk_realizations-1)//chunk_realizations
    def progress(label,index):
        step=max(1,total_chunks//10)
        if index==0 or index+1==total_chunks or (index+1)%step==0:
            rss='unknown'
            try:
                with open('/proc/self/status') as status:
                    for line in status:
                        if line.startswith('VmRSS:'):
                            rss=f'{int(line.split()[1])/1024/1024:.2f} GiB'; break
            except OSError: pass
            print(f'[bounded prep] {label}: {index+1}/{total_chunks} chunks; RSS {rss}',flush=True)
    def anchor_features(cc):
        if target=='energy': return energy_features_meanfield(cc)[0]
        if target=='dissip': return dissip_features(cc,1)[0]
        return interface_base_features(cc,Geometry(cc))[0][:,:3]
    # Pass 1: feature moments and anchor input moments.
    print(f'[bounded prep] pass 1/3: feature and anchor moments, {total_chunks} chunks',flush=True)
    xsum=xss=None
    for ci,ids in enumerate(_chunks(c.Nr,chunk_realizations)):
        sub,f,X,y,amask,gm,em=_chunk_data(c,ids,fit,target,flags,subset_cache,build_graph_features)
        if signs is None:
            signs=f['edge_sign'].copy(); mirror={k:v.copy() for k,v in f['mirror_sign'].items()}
            names=f['names']; widths={k:f[f'{k}_raw'].shape[1] for k in ('node','glob','edge')}
            moments={k:_Moments(widths[k]) for k in widths}
        local_fit=fit[ids]
        gm=local_fit[sub.rep_idx()]; em=local_fit[sub.edge_rep_idx()]
        for key,raw,mask in (('node',f['node_raw'],gm),('glob',f['glob_raw'],local_fit),('edge',f['edge_raw'],em)):
            if not np.isfinite(raw).all(): raise FloatingPointError(f'nonfinite {key} raw features in preparation chunk {ci}')
            moments[key].add(raw[mask])
        # Anchor features/targets are retained only as small sufficient statistics.
        if xsum is None:
            k=X.shape[1]; xsum=np.zeros(k); xss=np.zeros(k); an=0
        xm=X[amask]
        xsum+=xm.sum(0); xss+=(xm*xm).sum(0); an+=len(xm)
        progress('pass 1/3',ci)
        # Solve normal equations in a second pass after anchor scaling is known.
    if an==0: raise ValueError('empty anchor fit set')
    xmean=xsum/an; xstd=np.sqrt(np.maximum(xss/an-xmean*xmean,0)); xstd[xstd==0]=1.
    ols=StandardizedOLS(); ols.mean_=xmean; ols.std_=xstd
    k=len(xmean); xtx=np.zeros((k+1,k+1)); xty=np.zeros(k+1)
    print(f'[bounded prep] pass 2/3: anchor normal equations, {total_chunks} chunks',flush=True)
    for ci,ids in enumerate(_chunks(c.Nr,chunk_realizations)):
        _,_,X,y,amask,_,_=_chunk_data(c,ids,fit,target,flags,subset_cache,build_graph_features,build_feats=False)
        xb=(X[amask]-xmean)/xstd; yb=np.asarray(y,dtype=np.float64)[amask]
        if not len(xb): continue
        xb=np.column_stack([xb,np.ones(len(xb))]); xtx+=xb.T@xb; xty+=xb.T@yb
        progress('pass 2/3',ci)
    ols.coef_=np.linalg.lstsq(xtx,xty,rcond=None)[0]
    if not np.isfinite(ols.coef_).all(): raise FloatingPointError('nonfinite streamed anchor coefficients')
    # Feature stats: the signed-centering rules of poly.train (odd features keep zero mean).
    stats={}
    for key in ('node','glob','edge'):
        mean,std=moments[key].result()
        odd=(mirror[key]<0) if parity else np.zeros(len(std),bool)
        if key=='edge': odd=odd|(signs<0)
        mean[odd]=0.
        if not np.isfinite(mean).all() or not np.isfinite(std).all(): raise FloatingPointError(f'nonfinite {key} feature statistics')
        stats[key]=(mean,std)
    # Residual scale: same train|val population and energy density convention.
    rm=_Moments(1)
    print(f'[bounded prep] pass 3/3: residual scale, {total_chunks} chunks',flush=True)
    for ci,ids in enumerate(_chunks(c.Nr,chunk_realizations)):
        sub,_,_,y,amask,gm,em=_chunk_data(c,ids,fit,target,flags,subset_cache,build_graph_features,build_feats=False)
        base=ols.predict(anchor_features(sub))
        resid=np.asarray(y,dtype=np.float64)-base
        if target=='energy': resid=resid/np.asarray(sub.area,dtype=np.float64)
        elif target=='edge_dissip': resid=np.where(np.asarray(sub.edge_dissip)>0,resid,0.)
        rm.add(resid[amask])
        progress('pass 3/3',ci)
    resid_std=float(np.sqrt(rm.m2[0]/rm.n))
    if not np.isfinite(resid_std) or resid_std<=0: raise FloatingPointError(f'invalid residual scale {resid_std}')
    # Shapes/sign metadata suffice for build_model_for; no full-dataset feature matrices are allocated.
    data={'target':target,'level':'edge' if target=='edge_dissip' else 'node','dataset':dataset,
          'stats':stats,'resid_std':resid_std,'splits':(train,val,test),'mirror_sign':mirror,
          'layout':None,'names':names,'node_x':np.empty((0,widths['node']),np.float32),
          'glob_x':np.empty((0,widths['glob']),np.float32),'edge_f':np.empty((0,widths['edge']),np.float32),
          'baseline':None}
    return data,ols,anchor_features


def predict_native_test_2d(model,c,target,cfg,device,torch,stats,resid_std,anchor,anchor_features,
                           batch_nodes=50000,chunk_realizations=64):
    """Predict the 2D test split with the poly.train feature builders and predict_test in chunks.

    Returns (y_test, y_pred, baseline, realization_sizes, realization_ids) in
    the same item order as poly.evaluate.evaluate_model. For edge_dissip, all
    test edges are included in the returned arrays, including exact-zero labels.
    """
    from poly import data as dataio
    from poly.train import Batcher,apply_feature_stats,build_graph_features,to_device
    from poly.evaluate import predict_test
    from equivariance.equiv_action import subset_cache
    train,val,test=dataio.make_split(c.Nr); ids=np.where(test)[0]
    if chunk_realizations<1: raise ValueError('chunk_realizations must be positive')
    level='edge' if target=='edge_dissip' else 'node'; ys=[]; preds=[]; bases=[]; sizes=[]
    flags={k:cfg.get(k,False) for k in ('ablate_orientation','ablate_boundary','canonical','labframe')}
    for start in range(0,len(ids),chunk_realizations):
        part=ids[start:start+chunk_realizations]; sub=subset_cache(c,part)
        feats=build_graph_features(sub,target,flags['ablate_orientation'],flags['ablate_boundary'],
            flags['canonical'],flags['labframe'],dataset=cfg['dataset'])
        x=apply_feature_stats(feats,stats,odd_scaled=cfg.get('parity',False))
        base=anchor.predict(anchor_features(sub)); n=sub.E if level=='edge' else sub.G
        scale=np.asarray(sub.area,dtype=np.float64) if target=='energy' else np.ones(n)
        d=dict(x,level=level,edge_sign=feats['edge_sign'],deg=feats['deg'],
            target_z=np.zeros(n,np.float32),loss_mask=np.ones(n,np.float32),baseline=base,
            scale=scale,resid_std=float(resid_std),
            splits=(np.zeros(sub.Nr,bool),np.zeros(sub.Nr,bool),np.ones(sub.Nr,bool)))
        pred=predict_test(model,sub,d,device,torch,batch_nodes)
        if target=='energy': y=np.asarray(sub.energy,dtype=np.float64)
        elif target=='dissip': y=np.log(np.asarray(sub.dissip,dtype=np.float64))
        else:
            de=np.asarray(sub.edge_dissip,dtype=np.float64); y=np.log(np.where(de>0,de,1.))
        sizes.append(np.asarray(sub.nedges if level=='edge' else sub.ngrains,dtype=np.int64))
        ys.append(y); preds.append(pred); bases.append(base)
    return np.concatenate(ys),np.concatenate(preds),np.concatenate(bases),np.concatenate(sizes),ids
