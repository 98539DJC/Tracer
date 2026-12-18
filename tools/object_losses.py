"""Training objectives and augmentation for cached, aligned MSVD clips."""
import random
import torch
from torch.nn import functional as F

from .object_first_frame import partition_loss
from .object_trajectory_search import box


def first_loss(m, a, i):
    """i indexes a batch of training clips in a."""
    b = len(i)
    D = a["X"].device
    grid = torch.arange(729, device=D)
    xy = torch.stack((grid % 27, grid // 27), -1)
    t=torch.randint(0,16,(b,),device=D)
    t=torch.where(torch.rand(b,device=D)<.68,0,t)
    v=a['ok'][i]
    gt=a['mask'][i,:,t,:]&a['fg'][i,:,None]
    gt=torch.where(t[:,None,None]==0,a['actors'][i],F.pad(gt,(0,0,0,a['actors'].shape[1]-gt.shape[1])))
    fg=gt.any(1);gt=gt.float()
    with torch.autocast(device_type=D.type, enabled=D.type=='cuda',dtype=torch.bfloat16):
        im=a['X'][i,t];clr=a['lab'][i,t]
        flip=torch.rand(b,1,device=D)<.5
        ids=torch.arange(729,device=D);reverse=ids.view(27,27).flip(-1).reshape(-1)
        perm=torch.where(flip,reverse,ids)
        ind=torch.arange(b,device=D)[:,None]
        gt=gt.transpose(1,2)[ind,perm].transpose(1,2)
        fg=fg[ind,perm];v=v[ind,perm]
        im=im[ind,perm];clr=clr[ind,perm]
        # Patch-space copy-paste within training batches, never used at inference.
        # Consistent random translation with background padding and aligned validity.
        shifts=torch.randint(-3,4,(b,2),device=D)
        loc=xy.long()[None]+shifts[:,None]
        valid=((loc>=0)&(loc<27)).all(-1)
        ix=(loc[...,0]+27*loc[...,1]).clamp(0,728)
        v=v[ind,ix]&valid
        im=im[ind,ix]*v[...,None];clr=clr[ind,ix]*v[...,None]
        gt=gt.transpose(1,2)[ind,ix].transpose(1,2)*v[:,None]
        fg=gt.bool().any(1)
        if random.random()<.65:
            src=gt.roll(1,0)
            counts=src.sum(-1)
            rank=torch.rand_like(counts)/(counts+4).sqrt()*(counts>=3)
            new=src[torch.arange(b,device=D),rank.argmax(1)]*v
            inside=new[...,None]>.5
            im=torch.where(inside,im.roll(1,0),im)
            clr=torch.where(inside,clr.roll(1,0),clr)
            gt=torch.cat([gt*(1-new[:,None]),new[:,None]],1)
            fg=gt.bool().any(1)
        logits = m(im, clr, v)
    return partition_loss(logits, gt, v)


def tracker_loss(model, a, idx):
    """Use CUDA bf16 autocast around this function during GPU training."""
    flip = torch.arange(729, device=a["X"].device).view(27,27).flip(1).flatten()
    x,valid,masks,lab=[a[k][idx] for k in ('X','ok','mask','lab')]
    if random.random()<.5:
        x,valid,masks,lab=x[:,:,flip],valid[:,flip],masks[:,:,:,flip],lab[:,:,flip]
    truth=masks.float()
    out=model(x,valid,truth[:,:,0],lab)
    y=truth[:,:,1:]
    p=out.logits.sigmoid()
    active=(a['ids'][idx]>0)[:,:,None]&masks[:,:,0].any(-1,keepdim=True)
    # Inaccessible pixels incur a miss, but cannot leak into the state or into
    # reachable pixels. The position head is supervised even after a search miss.
    dice=1-(2*(p*y).sum(-1)+1)/((p+y).sum(-1)+1)
    bce=F.binary_cross_entropy_with_logits(out.logits,y,reduction='none').mean(-1)
    seg=((dice+3*bce)*active).sum()/active.expand_as(dice).sum().clamp_min(1)
    target,_=box(masks[:,:,2:],model.xy)
    keep=active & masks[:,:,2:].any(-1)
    error=F.smooth_l1_loss(out.next_center[:,:,:-1],target,beta=1.,reduction='none').mean(-1)
    pos=(error*keep).sum()/keep.sum().clamp_min(1)
    return seg + .05 * pos
