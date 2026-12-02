"""Single-frame RGB-aligned depth filtering without invented transparent surfaces.

Keep the raw missing-pixel mask separate from rejected noise: a filter-created
hole is not evidence of glass. No temporal reuse while the camera is moving.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class FilteredDepth:
    depth_m: np.ndarray
    measured: np.ndarray
    raw_missing: np.ndarray
    report: dict


def filter_depth(depth_m, options=None):
    options=options or {};z=np.asarray(depth_m,np.float32)
    if z.ndim!=2:raise ValueError('Depth phải là ảnh 2D theo mét.')
    raw_valid=np.isfinite(z)&(z>0)
    in_range=raw_valid&(z>=options.get('min_m',.1))&(z<=options.get('max_m',3.))
    padded=np.pad(np.where(in_range,z,np.inf),1,constant_values=np.inf)
    h,w=z.shape
    neighbours=np.stack([padded[y:y+h,x:x+w] for y in range(3) for x in range(3)])
    ordered=np.sort(neighbours,axis=0);count=np.isfinite(neighbours).sum(0)
    median=np.take_along_axis(ordered,np.maximum(0,(count-1)//2)[None],axis=0)[0]
    with np.errstate(invalid='ignore'):
        consistent=np.abs(z-median)<=options.get('absolute_outlier_m',.003)+options.get('relative_outlier',.005)*z
    valid=in_range&consistent&(count>=options.get('min_neighbours',3))
    result=np.where(valid,z,0).astype(np.float32)
    if options.get('smooth',True):
        # Bilateral weights on actual measured neighbours only. A range jump
        # never contributes an interpolated surface between glass and floor.
        spatial=np.array([1,2,1,2,4,2,1,2,1],np.float32)[:,None,None]
        finite=np.isfinite(neighbours)
        delta=np.where(finite,neighbours,0)-z[None]
        sigma=float(options.get('range_sigma_m',.003))
        if sigma<=0:raise ValueError('range_sigma_m phải dương.')
        weights=np.exp(-.5*(delta/sigma)**2)*finite*spatial
        average=(weights*np.where(finite,neighbours,0)).sum(0)/np.maximum(weights.sum(0),1e-12)
        result[valid]=average[valid]
    report={'method':'valid_only_local_outlier_rejection_and_bilateral_range_filter',
            'raw_measured_pixels':int(raw_valid.sum()),'retained_pixels':int(valid.sum()),
            'rejected_pixels':int((raw_valid&~valid).sum()),'missing_pixels_filled':0,
            'temporal_reuse':False,'raw_depth_modified':False,
            'note':'Filtering reduces local noise; it cannot recover true depth behind refraction.'}
    return FilteredDepth(result,valid,~raw_valid,report)
