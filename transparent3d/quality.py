"""Acquisition geometry diagnostics, not a claim of reconstruction accuracy."""
import numpy as np
from transparent3d.geometry import validate_pose


def capture_quality(poses, height):
    if not poses: return {'views':0,'recommended_views':50}
    poses = [validate_pose(p) for p in poses]
    centers = np.array([-p[:3,:3].T@p[:3,3] for p in poses])
    relative = centers-np.array([0.,0.,height*.5])
    azimuth = np.sort(np.degrees(np.arctan2(relative[:,1],relative[:,0]))%360)
    gaps = np.diff(np.r_[azimuth,azimuth[0]+360]); index = np.argmax(gaps)
    elevation = np.degrees(np.arctan2(relative[:,2],np.linalg.norm(relative[:,:2],axis=1)))
    return {'views':len(poses),'recommended_views':50,'max_azimuth_gap_deg':float(gaps[index]),
            'suggested_next_azimuth_deg':float((azimuth[index]+gaps[index]/2)%360),
            'elevation_range_deg':[float(elevation.min()),float(elevation.max())],
            'distance_to_volume_center_m':[float(v) for v in [np.linalg.norm(relative,axis=1).min(),np.linalg.norm(relative,axis=1).max()]],
            'multiple_elevations':bool(np.ptp(elevation)>=15),
            'azimuth_coverage_adequate':bool(len(poses)>=12 and gaps[index]<=45),
            'note':'Capture coverage is not metric accuracy. Use multiple heights and revisit the first view.'}
