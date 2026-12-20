"""Standalone Blender Cycles generator; no downloaded assets or weights.

blender --background --python scripts/generate_blender_glass.py -- \
  --output outputs/experiments/blender_glass --scenes 8 --views 8 --size 128

RGB is path-traced glass. Targets are first-hit geometric surfaces; simulated
IR holes/pass-through remain separate from geometric depth ground truth.
"""
import argparse
import json
from pathlib import Path
import sys
import math
import numpy as np
import bpy
from mathutils import Vector


def lathe(profile,sides=64):
    vertices=[];layers=[];faces=[]
    for radius,z in profile:
        layer=[]
        for a in (np.arange(sides)*2*np.pi/sides if radius else [0.]):
            layer.append(len(vertices));vertices.append((radius*np.cos(a),radius*np.sin(a),z))
        layers.append(layer)
    for first,second in zip(layers,layers[1:]):
        for j in range(sides):
            k=(j+1)%sides
            if len(first)==1:faces.append((first[0],second[k],second[j]))
            elif len(second)==1:faces.append((first[j],first[k],second[0]))
            else:faces.extend(((first[j],second[k],second[j]),(first[j],first[k],second[k])))
    mesh=bpy.data.meshes.new('own_hollow_glass');mesh.from_pydata(vertices,[],faces);mesh.update()
    obj=bpy.data.objects.new('glass',mesh);bpy.context.collection.objects.link(obj);obj['transparent3d_glass']=True
    return obj,vertices,faces


def write_ply(path,vertices,faces):
    with path.open('w') as stream:
        stream.write(f'ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        for vertex in vertices:stream.write(' '.join(map(str,vertex))+'\n')
        for face in faces:stream.write('3 '+' '.join(map(str,face))+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scenes',type=int,default=8);parser.add_argument('--views',type=int,default=8)
    parser.add_argument('--size',type=int,default=128);parser.add_argument('--seed',type=int,default=17)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    if args.scenes<2 or args.views<3 or args.size<32:raise ValueError('Need ≥2 scenes, ≥3 views, size ≥32.')
    if (args.output/'blender_manifest.json').exists():raise ValueError('Output already exists; select a new directory.')
    args.output.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(args.seed);manifest=[]
    for scene_id in range(args.scenes):
        bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
        scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.samples=32
        scene.cycles.seed=args.seed+scene_id;scene.cycles.max_bounces=12;scene.cycles.transmission_bounces=8
        scene.render.resolution_x=scene.render.resolution_y=args.size;scene.render.resolution_percentage=100
        scene.render.image_settings.file_format='PNG';scene.render.film_transparent=False
        scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(*rng.uniform(.15,.5,3),1)
        radius=float(rng.uniform(.03,.055));height=float(rng.uniform(.07,.15));wall=float(rng.uniform(.002,.005))
        kind=('cup','bottle','bowl','jar')[scene_id%4]
        top=radius*(.45 if kind=='bottle' else 1.3 if kind=='bowl' else .8 if kind=='jar' else 1.)
        obj,vertices,faces=lathe([(0,0),(.8*radius,0),(radius,.01),(radius,.7*height),(top,height),
                                  (top-wall,height),(radius-wall,.65*height),(.7*radius,wall),(0,wall)])
        material=bpy.data.materials.new('glass_from_scratch');material.use_nodes=True
        shader=material.node_tree.nodes.get('Principled BSDF');shader.inputs['Base Color'].default_value=(*rng.uniform(.85,1,3),1)
        ior=float(rng.uniform(1.40,1.55));shader.inputs['IOR'].default_value=ior
        shader.inputs['Roughness'].default_value=float(rng.uniform(.01,.1))
        transmission=shader.inputs.get('Transmission Weight')
        if transmission is None:transmission=shader.inputs.get('Transmission')
        transmission.default_value=1.;obj.data.materials.append(material)
        for polygon in obj.data.polygons:polygon.use_smooth=True
        bpy.ops.mesh.primitive_plane_add(size=4,location=(0,0,0));table=bpy.context.object
        material=bpy.data.materials.new('procedural_table');material.use_nodes=True
        nodes=material.node_tree.nodes;links=material.node_tree.links;noise=nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value=float(rng.uniform(10,80));noise.inputs['Detail'].default_value=3
        ramp=nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(*rng.uniform(.02,.3,3),1)
        ramp.color_ramp.elements[1].color=(*rng.uniform(.5,.9,3),1)
        links.new(noise.outputs['Fac'],ramp.inputs[0]);links.new(ramp.outputs[0],nodes['Principled BSDF'].inputs['Base Color'])
        table.data.materials.append(material)
        for _ in range(3):
            bpy.ops.object.light_add(type='AREA',location=tuple(rng.uniform([-1,-1,.5],[1,1,1.5])))
            lamp=bpy.context.object;lamp.data.energy=float(rng.uniform(50,200));lamp.data.shape='DISK';lamp.data.size=float(rng.uniform(.15,.7))
            lamp.rotation_euler=(Vector((0,0,height/2))-lamp.location).to_track_quat('-Z','Y').to_euler()
        bpy.ops.object.camera_add();camera=bpy.context.object;scene.camera=camera
        camera.data.sensor_fit='HORIZONTAL';camera.data.sensor_width=36;camera.data.lens=45
        root=args.output/f'scenes/{scene_id:04d}';(root/'color').mkdir(parents=True,exist_ok=True);(root/'targets').mkdir(exist_ok=True)
        K=np.array([[args.size*1.25,0,(args.size-1)/2],[0,args.size*1.25,(args.size-1)/2],[0,0,1.]])
        records=[]
        for i in range(args.views):
            angle=2*np.pi*i/args.views;camera.location=(.4*np.cos(angle),.4*np.sin(angle),.15+.4*(i%3)/2)
            camera.rotation_euler=(Vector((0,0,height*.45))-camera.location).to_track_quat('-Z','Y').to_euler()
            bpy.context.view_layer.update();pose=np.diag([1.,-1.,-1.,1.])@np.linalg.inv(np.array(camera.matrix_world))
            name=f'{i:04d}';scene.render.filepath=str(root/'color'/f'{name}.png');bpy.ops.render.render(write_still=True)
            mask=np.zeros((args.size,args.size),bool);normal=np.zeros((3,args.size,args.size),np.float32)
            depth=np.zeros(mask.shape,np.float32);measured=np.zeros_like(depth);origin=np.array(camera.location)
            depsgraph=bpy.context.evaluated_depsgraph_get()
            for y in range(args.size):
                for x in range(args.size):
                    ray=np.array([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],1.]);direction=pose[:3,:3].T@ray
                    found,point,n,_,hit_obj,_=scene.ray_cast(depsgraph,Vector(origin),Vector(direction).normalized())
                    if found:
                        point=np.array(point);z=float((pose[:3,:3]@point+pose[:3,3])[2]);measured[y,x]=z
                        if hit_obj.get('transparent3d_glass',False):
                            mask[y,x]=True;depth[y,x]=z;normal[:,y,x]=pose[:3,:3]@np.array(n)
                            # IR on glass either drops out or passes to the table.
                            measured[y,x]=0 if rng.random()<.55 else float(-origin[2]/direction[2]) if direction[2]<0 else 0
            measured=np.maximum(0,measured+np.where(measured>0,rng.normal(0,.001,mask.shape),0))
            padded=np.pad(mask,1);neighbors=[padded[dy:dy+args.size,dx:dx+args.size] for dy in range(3) for dx in range(3)]
            boundary=np.logical_or.reduce(neighbors)^np.logical_and.reduce(neighbors)
            np.savez_compressed(root/'targets'/f'{name}.npz',mask=mask,normal=normal,boundary=boundary,
                                depth_gt_m=depth,depth_measured_m=measured.astype(np.float32),normal_valid=mask)
            records.append(dict(stem=name,T_cam_from_world=pose.tolist(),pose_source='synthetic_ground_truth',pose_valid=True))
        write_ply(root/'reference.ply',vertices,faces)
        (root/'frames.json').write_text(json.dumps(records,indent=2))
        (root/'intrinsics.json').write_text(json.dumps(dict(width=args.size,height=args.size,fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2],depth_scale=.001,coeffs=[0.]*5)))
        manifest.append(dict(path=f'scenes/{scene_id:04d}',scene_id=scene_id,shape=kind,ior=ior,wall_thickness_m=wall))
    (args.output/'blender_manifest.json').write_text(json.dumps(dict(seed=args.seed,scenes=manifest,
        source='own_Blender_Cycles',normal_frame='OpenCV_camera',depth_gt_separate_from_simulated_IR=True),indent=2))


if __name__=='__main__':main()
