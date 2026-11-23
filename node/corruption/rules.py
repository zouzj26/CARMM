"""Input-local perturbations. Node labels, context membership and self loops stay fixed."""
import math
import numpy as np
import torch
from utils import seed_for

def count(rate,total):return min(total,int(math.floor(rate*total+.5)))

def perturb(record,features,donors,dataset,split_seed,condition,directed):
    n=record['subset'].numel();e=record['edge_index'];f=condition['family'];p=condition['rate']
    seed=seed_for('node-corruption-v1',dataset,split_seed,f,format(p,'.8f'),condition['replica'],int(record['node']))
    rng=np.random.default_rng(seed)
    mask=torch.empty(0,dtype=torch.long);replace=mask;donor=mask
    stats=dict(nodes=n,selected_nodes=0,edges_before=0,edges_changed=0)
    if p==0:return e,mask,replace,donor,stats
    if f in ['node_mask','feature_replace']:
        idx=torch.tensor(rng.choice(n,size=count(p,n),replace=False),dtype=torch.long)
        stats['selected_nodes']=len(idx)
        if f=='node_mask':mask=idx
        else:
            replace=idx
            donor=donors[torch.tensor(rng.integers(len(donors),size=len(idx)),dtype=torch.long)].clone()
            # A replacement is a real empirical feature row, not an argmax class.
            original=features[record['subset'][idx]]
            for attempt in range(64):
                same=(features[donor]==original).all(dim=1)
                if not bool(same.any()):break
                donor[same]=donors[torch.tensor(rng.integers(len(donors),size=int(same.sum())),dtype=torch.long)]
            for j in torch.where((features[donor]==original).all(dim=1))[0].tolist():
                valid=donors[(features[donors]!=original[j]).any(dim=1)]
                if not len(valid):raise ValueError('No distinct training-context feature for replacement')
                donor[j]=valid[int(rng.integers(len(valid)))]
    else:
        a=e.numpy();u,v=a;nonloop=u!=v
        keys=u*n+v if directed else np.minimum(u,v)*n+np.maximum(u,v)
        existing=np.unique(keys[nonloop]);m=len(existing);k=count(p,m)
        stats['edges_before']=m
        if f=='edge_delete':
            chosen=rng.choice(existing,size=k,replace=False)
            keep=~nonloop|~np.isin(keys,chosen)
            e=e[:,torch.from_numpy(keep)]
        elif f=='edge_add':
            possible=n*(n-1)//(1 if directed else 2);k=min(k,possible-m)
            selected=set();existing_set=set(existing.tolist())
            for _ in range(100):
                if len(selected)>=k:break
                size=max(32,3*(k-len(selected)))
                uu=rng.integers(n,size=size);vv=rng.integers(n,size=size)
                for x,y in zip(uu.tolist(),vv.tolist()):
                    if x==y:continue
                    if not directed:x,y=min(x,y),max(x,y)
                    z=x*n+y
                    if z not in existing_set:selected.add(z)
                    if len(selected)==k:break
            if len(selected)<k:
                # Dense tiny contexts need an exact finite fallback.
                missing=[x*n+y for x in range(n) for y in range(n)
                         if x!=y and (directed or x<y) and x*n+y not in existing_set and x*n+y not in selected]
                selected.update(rng.choice(missing,size=k-len(selected),replace=False).tolist())
            chosen=np.asarray(sorted(selected),dtype=np.int64)
            added=np.stack([chosen//n,chosen%n])
            if not directed:added=np.concatenate([added,added[::-1]],axis=1)
            e=torch.cat([e,torch.from_numpy(added)],dim=1)
        else:raise ValueError(f)
        stats['edges_changed']=k
    return e,mask,replace,donor,stats
