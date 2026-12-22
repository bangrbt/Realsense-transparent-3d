"""Procedural sensor fixtures. Analytic ray hits supply training targets only."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from transparent3d.geometry import orbit_pose
from transparent3d.geometric_features import feature_maps


def protocol(seed=24601, counts=(32, 4, 6), views=8, size=144):
    if min(counts) < 1 or views < 4 or size < 64:
        raise ValueError('Need three nonempty groups, >=4 views and >=64 px')
    rows = []
    for split, count in zip(('train','val','blind'), counts):
        for _ in range(count):
            n = len(rows)
            rows.append(dict(split=split, session=f's{n:03}', object_id=seed+2*n, background=seed+2*n+1))
    return dict(source='analytic_v1', sessions=rows, views=views, size=size)


def lock(root):
    path = Path(root)/'split.json'
    spec = json.loads(path.read_text())
    counts = tuple(sum(r['split']==s for r in spec['sessions']) for s in ('train','val','blind'))
    if spec != protocol(spec['sessions'][0]['object_id'], counts, spec['views'], spec['size']):
        raise ValueError('Overlapping or invalid object/session split')
    return spec, hashlib.sha256(path.read_bytes()).hexdigest()


def render(row, i, views, size):
    """Intersect rays with a union of closed cylinders and boxes. Units are m."""
    seed = row['object_id']
    shape = np.random.default_rng(seed)
    rng = np.random.default_rng([seed, i, 37])
    bg = np.random.default_rng(row['background'])
    r, h = shape.uniform(.024,.042), shape.uniform(.08,.137)
    x0, y0 = shape.uniform(-.024,.024,2)
    angle = shape.uniform(0,6.28) + 2*np.pi*i/views
    pose = orbit_pose(angle, rng.uniform(.35,.46), rng.uniform(.15,.29), .061)
    R, t = pose[:3,:3], pose[:3,3]
    eye = -R.T @ t
    f = size*1.75
    K = np.array([[f,0,size/2],[0,f,size/2],[0,0,1.]])
    y,x = np.indices((size,size),dtype=np.float32)
    ray = np.stack(((x-size/2)/f,(y-size/2)/f,np.ones_like(x)),-1) @ R.astype('f')
    table = np.float32(-eye[2]/np.minimum(ray[...,2],-1e-4))
    z = table.copy()
    kind = np.zeros_like(x, np.uint8)
    normal = np.zeros_like(ray)

    def solid(center, dims, material=1, axis=2, box=False):
        # Work in cyclic coordinates with local z along the cylinder axis.
        axes = [(axis+1)%3,(axis+2)%3,axis]
        o = (eye-np.array(center))[axes].astype('f')
        d = ray[...,axes]
        a,b,c = dims
        inv = 1/np.where(abs(d)>1e-8,d,1e-8)
        ends = (-c-o[2])*inv[...,2], (c-o[2])*inv[...,2]
        bottom, top = np.minimum(*ends), np.maximum(*ends)
        if box:
            limits = np.float32(dims)
            start, stop = (-limits-o)*inv, (limits-o)*inv
            near = np.minimum(start,stop)
            hit = near.max(-1)
            good = hit <= np.maximum(start,stop).min(-1)
            n = -np.sign(d)*np.eye(3,dtype='f')[near.argmax(-1)]
        else:
            A = d[...,0]**2+d[...,1]**2
            B = o[0]*d[...,0]+o[1]*d[...,1]
            delta = B*B-A*(o[0]**2+o[1]**2-a*a)
            q = np.sqrt(np.maximum(delta,0))
            start = (-B-q)/np.maximum(A,1e-10)
            hit = np.maximum(start,bottom)
            good = (delta>=0)&(hit<=np.minimum(top,(-B+q)/np.maximum(A,1e-10)))
            n = (o+hit[...,None]*d)/a
            n[...,2] = 0
            cap = bottom>start
            n[cap] = 0
            n[...,2][cap] = -np.sign(d[...,2][cap])
        use = good & (hit>0) & (hit<z)
        z[use],kind[use] = hit[use],material
        normal[use] = n[use][:,np.argsort(axes)] @ R.T

    # Narrow base recess, concentric steps and rim, off-axis spout, open handle.
    for low, high, width in ((0,.06,1.02),(.06,.09,.91),(.09,.14,1.05),(.14,.9,1),
                              (.9,.94,1.04),(.94,1,.96),(1,1.04,.72),(1.04,1.08,.53)):
        solid((x0,y0,h*(high+low)/2),(width*r,width*r,h*(high-low)/2))
    solid((x0+.36*r,y0,h*1.13),(.004,.004,h*.075))
    if seed%3:
        for level in (.25,.78):
            solid((x0-1.26*r,y0,h*level),(.0035,.0035,.34*r),axis=0)
        solid((x0-1.56*r,y0,h*.52),(.0035,.0035,.29*h))
    else:
        solid((x0-.63*r,y0,h*1.12),(.0035,.0035,h*.12))
    # Opaque ceramic, painted box or wood, composited by the same depth test.
    style = (seed//2)%3
    solid((x0+r+.024+shape.uniform(.002,.015), y0, .035),(.024,.026,.035),2,box=style!=0)
    uv = eye[:2] + ray[...,:2]*table[...,None]
    u,v = (uv/bg.uniform(.013,.055)).transpose(2,0,1)
    pattern = (seed//2)%4
    tex = ((np.floor(u)+np.floor(v))%2, np.floor(u)%2,
           ((u%1<.09)|(v%1<.09)), .25+.08*np.sin(u*2))[pattern]
    color = bg.uniform(20,85,3)
    background = np.float32(color+tex[...,None]*(bg.uniform(175,245,3)-color))
    background = cv2.GaussianBlur(background,(3,3),.7)
    glass, neg = kind==1, kind==2
    image = background.copy()
    opaque = ([225,225,218],bg.uniform(15,220,3),[67,127,182])[style]
    image[neg] = np.float32(opaque)*(.57+.39*abs(normal[...,2][neg,None]))
    if style==2:
        image[neg] += 14*np.sin((y[neg]+x[neg]*.12)*2)[:,None]
    shift = rng.uniform(.02,.12)*size
    bent = cv2.remap(background,x+shift*normal[...,0],y+shift*normal[...,1],
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    light = np.float32([.52,-.24,-.82])
    specular = np.clip(normal @ light,0,1)**28
    reflection = (1-abs(normal[...,2]))**2
    inside = .79*bent+.21*background + (100*reflection+175*specular)[...,None]
    image[glass] = inside[glass]
    contours = cv2.morphologyEx(np.uint8(glass),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
    image[contours] = .55*image[contours]+.45*rng.choice([10,250])
    depth = z.copy()
    depth[glass] = table[glass]+rng.normal(0,.014,glass.sum())
    dropout = cv2.resize(rng.random((20,20)).astype('f'),(size,size))
    depth[glass & (dropout<rng.uniform(.22,.72))] = 0
    depth[(rng.random(x.shape)<.025)|(specular>.65)] = 0
    depth += np.float32((depth>0)*rng.normal(0,.001,x.shape))
    # Pose noise affects only sensor-derived cues, never target alignment.
    pose[:3,3] += rng.normal(0,.00065,3)
    image = np.uint8(np.clip(image+rng.normal(0,3,image.shape),0,255))
    return image,depth,pose,K,glass,neg,normal.transpose(2,0,1)


def generate(out, spec):
    out.mkdir(parents=True,exist_ok=False)
    (out/'split.json').write_text(json.dumps(spec,indent=2))
    lock(out)
    for row in spec['sessions']:
        folder = out/row['session']
        folder.mkdir()
        frames = [render(row,i,spec['views'],spec['size']) for i in range(spec['views'])]
        for i,(image, depth, pose, K, truth, opaque, normal) in enumerate(frames):
            neighbors = [dict(image=im,pose=P) for im,_,P,*_ in frames]
            maps,_ = feature_maps(image,depth,K,pose,neighbors)
            np.savez(folder/f'{i}.npz',image=image,pose=pose,K=K,maps=maps[4:])
            np.savez_compressed(folder/f'{i}_target.npz',truth=truth,opaque=opaque,normal=normal)
        print(row['session'],flush=True)


def sessions(root, split):
    spec,_ = lock(root)
    for row in spec['sessions']:
        if row['split']==split:
            yield [root/row['session']/f'{i}.npz' for i in range(spec['views'])]


def sensor(path):
    with np.load(path) as data:
        image = data['image']
        maps = np.zeros((7,*image.shape[:2]),np.float32)
        maps[4:] = data['maps']
        return dict(image=image,maps=maps,pose=data['pose'],K=data['K'],name=path.parent.name+'_'+path.stem)


def targets(path):
    with np.load(path.with_name(path.stem+'_target.npz')) as data:
        return dict(data)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    cv2.setNumThreads(1)
    generate(parser.parse_args().out,protocol())
