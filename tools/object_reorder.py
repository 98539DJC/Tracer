"""Offline object routing. A permutation maps destination slots to source patches."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ix=np.arange(729);xy=np.column_stack((ix%27,ix//27))
d2=cdist(xy,xy,'sqeuclidean')
def assign(first,prob,center):
    # Global competition: highest remaining score wins, every object keeps its first-frame count.
    valid=first!=255
    n=prob.shape[0]
    counts=np.bincount(first[valid],minlength=n+1)[1:]
    active=np.flatnonzero(counts)
    pick=np.where(valid,0,255).astype(np.uint8)
    if not len(active):return pick
    todo=counts.sum()
    pos=np.flatnonzero(valid)
    score=prob[active][:,pos]
    distance=cdist(center[active],xy[pos],'sqeuclidean')
    ranked=np.lexsort((distance.ravel(),-score.ravel()))
    for o in ranked:
        g=active[o//len(pos)]
        if counts[g]==0:continue
        p=pos[o%len(pos)]
        if pick[p]:continue
        pick[p]=g+1
        counts[g]-=1
        todo-=1
        if not todo:break
    assert todo==0
    return pick
def slot_order(groups,labels):
    # Slots are indexed in first-frame coordinates. Use a bijection inside each object.
    perm=ix.copy()
    for k in np.unique(groups):
        if k==255:continue
        left=np.flatnonzero(groups==k);right=np.flatnonzero(labels==k)
        assert len(left)==len(right)
        if k==0:
            left,right=left[labels[left]!=k],right[groups[right]!=k]
        if not len(left):continue
        r,c=linear_sum_assignment(d2[np.ix_(left,right)])
        perm[left[r]]=right[c]
    assert np.array_equal(labels[perm],groups) and (perm[groups==255]==ix[groups==255]).all()
    return perm


def permutation(first, priority, centers, valid):
    """One clip, first [G,729], priority [G,T-1,729], centers [G,T-1,2]."""
    if first.dtype != bool or valid.dtype != bool or first.shape[0] >= 255:
        raise ValueError("Expected boolean masks and fewer than 255 groups")
    if (first.sum(0) > 1).any() or first[:, ~valid].any():
        raise ValueError("Foreground groups must be disjoint and valid")
    if not np.isfinite(priority).all() or not np.isfinite(centers).all():
        raise ValueError("Non-finite tracking output")
    ids = np.where(valid, 0, 255).astype(np.uint8)
    for g, mask in enumerate(first):
        ids[mask] = g + 1
    orders = [ix]
    for t in range(priority.shape[1]):
        labels = assign(ids, priority[:, t], centers[:, t])
        orders.append(slot_order(ids, labels))
    return np.stack(orders)


@torch.inference_mode()
def route(group_model, tracker, x, lab, valid):
    """Return [B,T,729] source indices for aligned clips of at least two frames."""
    if tracker.training or group_model.training or x.size(1) < 2:
        raise ValueError("Use eval mode and at least two frames")
    first = group_model.groups(x[:, 0], lab[:, 0], valid)
    trace = tracker(x, valid, first.float(), lab, assignment=True)
    arrays = [v.cpu().numpy() for v in (first, trace.priority, trace.center, valid)]
    orders = np.stack([permutation(*args) for args in zip(*arrays)])
    return torch.as_tensor(orders, device=x.device, dtype=torch.long)


def reorder(features, order):
    """Apply cached permutations to original [B,T,729,C] features before STC."""
    if features.shape[:-1] != order.shape or order.shape[-1] != 729:
        raise ValueError("Mismatched features and order")
    order = order.to(device=features.device, dtype=torch.long)
    if not torch.all(order.sort(-1).values == torch.arange(729, device=order.device)):
        raise ValueError("Each frame must contain all 729 source patches exactly once")
    return features.gather(-2, order.unsqueeze(-1).expand_as(features))
