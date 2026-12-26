"""Persistent opaque-background references; never follow the glass to move ROI.

World points inherited from an accepted correspondence keep their original XYZ.
Reference selection/pruning preserves angular coverage instead of a FIFO trail.
All thresholds are rejection heuristics, not a metric accuracy certificate.
"""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from transparent3d.geotrans_geometry import camera_pixels


class ReferenceIndex:
    """Bounded descriptor retrieval only; every result still needs metric PnP.

    LSH avoids matching every current feature against every bank image. Votes
    propose references, never supply a pose or move any world landmark.
    """
    def __init__(self):self.signature=None;self.matcher=None;self.owners=None

    def rank(self,keys,descriptors,count=3):
        if descriptors is None or not len(keys):return []
        signature=tuple(id(k) for k in keys)
        if signature!=self.signature:
            parts=[];owners=[]
            for i,key in enumerate(keys):
                ids=np.linspace(0,len(key.descriptors)-1,min(256,len(key.descriptors))).astype(int)
                parts.append(key.descriptors[ids]);owners.extend([i]*len(ids))
            if not owners:return []
            self.owners=np.asarray(owners)
            self.matcher=cv2.FlannBasedMatcher(dict(algorithm=6,table_number=6,key_size=12,multi_probe_level=1),dict(checks=32))
            self.matcher.add([np.ascontiguousarray(np.vstack(parts),dtype=np.uint8)]);self.matcher.train()
            self.signature=signature
        votes=np.zeros(len(keys))
        for matches in self.matcher.knnMatch(np.ascontiguousarray(descriptors),k=2):
            seen=set()
            for match in matches:
                owner=int(self.owners[match.trainIdx])
                if match.distance<=52 and owner not in seen:
                    votes[owner]+=1./(1.+match.distance/20.);seen.add(owner)
        return [int(i) for i in np.argsort(-votes,kind='stable')[:count] if votes[i]>=4.]


def reference_order(keys, pose, nearby=4, recent=2):
    count=len(keys)
    if not count:return []
    if pose is None:return list(range(count))[:max(1,nearby)]
    poses=np.asarray([k.pose for k in keys])
    centers=-np.einsum('nji,nj->ni',poses[:,:3,:3],poses[:,:3,3])
    center=-pose[:3,:3].T@pose[:3,3]
    angles=Rotation.from_matrix(poses[:,:3,:3]@pose[:3,:3].T).magnitude()
    distance=np.linalg.norm(centers-center,axis=1)/.10+angles/np.radians(20.)
    closest=np.argsort(distance,kind='stable')[:max(1,int(nearby))]
    return list(dict.fromkeys([0,*map(int,closest),*range(max(1,count-int(recent)),count)]))


def prune_reference(keys, limit, fixed_count=0):
    """Remove a redundant mutable view, never the origin or frozen empty bank."""
    if len(keys)<=limit:return
    candidates=list(range(max(1,fixed_count),len(keys)-1))
    if not candidates:return
    poses=np.asarray([k.pose for k in keys])
    centers=-np.einsum('nji,nj->ni',poses[:,:3,:3],poses[:,:3,3])
    scores=[]
    for i in candidates:
        angle=Rotation.from_matrix(poses[:,:3,:3]@poses[i,:3,:3].T).magnitude()
        delta=np.linalg.norm(centers-centers[i],axis=1)/.04+angle/np.radians(10.)
        delta[i]=np.inf
        scores.append(float(delta.min()))
    del keys[candidates[int(np.argmin(scores))]]


def inherit_landmarks(world, pixels, known_world, known_pixels, allow_new=True):
    world=np.asarray(world).copy();pixels=np.asarray(pixels)
    inherited=np.zeros(len(world),bool);keep=np.ones(len(world),bool)
    if len(known_world):
        known_world=np.asarray(known_world);known_pixels=np.asarray(known_pixels)
        distance=np.sum((pixels[:,None,:]-known_pixels[None,:,:])**2,axis=2)
        nearest=np.argmin(distance,axis=1)
        matched=distance[np.arange(len(pixels)),nearest]<=1.5**2
        consistent=np.linalg.norm(world-known_world[nearest],axis=1)<=.02
        # Do not silently regenerate a conflicting old landmark at a new XYZ.
        keep[matched&~consistent]=False
        inherited=matched&consistent
        world[inherited]=known_world[nearest[inherited]]
    if not allow_new:keep &= inherited
    return world,keep,inherited


def roi_pose_disagreement(first, second, K, radius, height, distortion=None,
                          distortion_model='brown_conrady'):
    """Pixel discrepancy between two poses of the SAME current RGB frame."""
    angle=np.linspace(0,2*np.pi,12,endpoint=False)
    ring=np.c_[radius*np.cos(angle),radius*np.sin(angle),np.zeros(12)]
    points=np.concatenate((ring,ring+[0,0,height],[[0,0,height/2]]))
    projections=[]
    for pose in (first,second):
        camera=points@pose[:3,:3].T+pose[:3,3]
        if (camera[:,2]<=.02).any():return float('inf')
        projections.append(camera_pixels(camera,K,distortion,distortion_model))
    return float(np.max(np.linalg.norm(projections[0]-projections[1],axis=1)))


def pooled_correspondences(tracks):
    """Keep earliest fixed XYZ for repeated pixels; discard conflicting matches."""
    chosen={};conflicted=set()
    for world,pixels in tracks:
        for point,pixel in zip(world,pixels):
            key=tuple(np.rint(np.asarray(pixel)*2).astype(int))
            if key in conflicted:continue
            if key in chosen:
                if np.linalg.norm(chosen[key][0]-point)>.015:
                    del chosen[key];conflicted.add(key)
            else:chosen[key]=(point,pixel)
    if not chosen:return np.empty((0,3)),np.empty((0,2))
    world,pixels=zip(*chosen.values())
    return np.asarray(world),np.asarray(pixels)
