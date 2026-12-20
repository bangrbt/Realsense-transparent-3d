"""One-object admission, real camera conventions and measured-plane units."""
from pathlib import Path
from tempfile import TemporaryDirectory
import io
import unittest
import zipfile
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from transparent3d.btoge import single_object,camera_records,measured_table
from transparent3d.geometry import orbit_pose
from transparent3d.annotations import prediction_bundle_files
from transparent3d.public_data import extract_members


class BTOGETests(unittest.TestCase):
    def test_admission_requires_exactly_one_source_object_and_explicit_units(self):
        library=[dict(id='glass',mesh='glass/scan.ply',scale=.001)]
        annotation=dict(id='glass',pose=np.eye(4).reshape(-1).tolist())
        obj,pose=single_object(library,[annotation]);self.assertEqual(obj['scale'],.001);np.testing.assert_array_equal(pose,np.eye(4))
        for rows in ([],[annotation,annotation]):
            with self.assertRaisesRegex(ValueError,'đúng một'):single_object(library,rows)
        with self.assertRaises(ValueError):single_object([dict(library[0],mesh='../outside.ply')],[annotation])
        with self.assertRaises(ValueError):single_object([dict(library[0],scale=float('nan'))],[annotation])

    def test_TUM_camera_to_world_is_inverted_without_assuming_filename_padding(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'groundtruth_handeye.txt';q=Rotation.from_euler('z',90,degrees=True).as_quat()
            path.write_text('123 1 2 3 '+' '.join(map(str,q))+'\n')
            pose=camera_records(path)[123]
            point=np.r_[np.array([1,2,3])+Rotation.from_quat(q).apply([.2,.1,1]),1]
            np.testing.assert_allclose((pose@point)[:3],[.2,.1,1],atol=1e-10)
            path.write_text(path.read_text()*2)
            with self.assertRaisesRegex(ValueError,'duy nhất'):camera_records(path)
            path.write_text('1 0 0 0 0 0 0 2\n')
            with self.assertRaisesRegex(ValueError,'Quaternion'):camera_records(path)

    def test_table_comes_only_from_metric_raw_depth_and_given_camera_poses(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'depth').mkdir();K=np.array([[180.,0,96],[0,180.,72],[0,0,1.]])
            yy,xx=np.indices((144,192));rays=np.stack(((xx-96)/180,(yy-72)/180,np.ones_like(xx)),-1);poses={}
            for i,a in enumerate(np.linspace(0,2*np.pi,4,endpoint=False),1):
                pose=orbit_pose(a,.45,.4,.04);poses[i]=pose;origin=-pose[:3,:3].T@pose[:3,3]
                direction=rays@pose[:3,:3];z=(.04-origin[2])/direction[:,:,2]
                depth=np.uint16(np.rint(np.where((z>0)&(z<2),z,0)*1000));cv2.imwrite(str(folder/'depth'/f'{i:06d}.png'),depth)
            plane=measured_table(folder,poses,K)
            self.assertTrue(plane['no_GT_mask_or_mesh_used']);self.assertGreater(plane['normal_world'][2],.999)
            self.assertAlmostEqual(plane['offset_world_m'],-.04,delta=.002);self.assertGreaterEqual(len(plane['measured_views']),3)

    def test_YAML_data_is_allowed_but_external_weights_and_code_are_not(self):
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w') as archive:
            for name in ('scene/camera.yaml','network.pt','script.py'):archive.writestr(name,b'data')
        with TemporaryDirectory() as tmp,zipfile.ZipFile(buffer) as archive:
            self.assertEqual(len(extract_members(archive,['scene/camera.yaml'],tmp)),1)
            for name in ('network.pt','script.py'):
                with self.assertRaises(ValueError):extract_members(archive,[name],tmp)

    def test_prepared_bundle_detects_pose_depth_or_aux_changes(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('frames.json','intrinsics.json','workspace.json','predictions.json'):(root/name).write_bytes(b'{}')
            for name in ('color','depth_raw','roi','predictions'):(root/name).mkdir()
            depth=root/'depth_raw/000001.png';aux=root/'predictions/000001.npz';depth.write_bytes(b'raw');aux.write_bytes(b'normal')
            original=prediction_bundle_files(root)
            for path in (depth,aux,root/'frames.json'):
                old=path.read_bytes();path.write_bytes(old+b'changed')
                self.assertNotEqual(prediction_bundle_files(root),original);path.write_bytes(old)
            self.assertEqual(prediction_bundle_files(root),original)

    def test_import_preserves_sources_and_reference_shape_cannot_change_cameras_or_ROI(self):
        import hashlib
        import open3d as o3d
        import yaml
        from transparent3d.btoge import import_single,PREFIX
        from transparent3d.scene import write_json,read_json
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';base=source/PREFIX;scene=base/'scenes/j_002'
            for name in ('rgb','depth'):(scene/name).mkdir(parents=True)
            (base/'objects/glass').mkdir(parents=True)
            K=np.array([[180.,0,96],[0,180.,72],[0,0,1.]])
            yy,xx=np.indices((144,192));rays=np.stack(((xx-96)/180,(yy-72)/180,np.ones_like(xx)),-1);lines=[]
            for i,a in enumerate(np.linspace(0,2*np.pi,4,endpoint=False),1):
                pose=orbit_pose(a,.45,.4,.04);world=np.linalg.inv(pose);direction=rays@pose[:3,:3]
                z=-world[2,3]/direction[:,:,2];raw=np.uint16(np.rint(np.where((z>0)&(z<2),z,0)*1000))
                cv2.imwrite(str(scene/'depth'/f'{i:06d}.png'),raw)
                image=np.full((144,192,3),120,np.uint8);image[40:85,80:110]=190
                cv2.imwrite(str(scene/'rgb'/f'{i:06d}.png'),image)
                lines.append(' '.join(map(str,[i,*world[:3,3],*Rotation.from_matrix(world[:3,:3]).as_quat()])))
            (scene/'groundtruth_handeye.txt').write_text('\n'.join(lines))
            (scene/'camera_d435.yaml').write_text(yaml.safe_dump(dict(image_width=192,image_height=144,camera_matrix=K.reshape(-1).tolist())))
            (scene/'poses.yaml').write_text(yaml.safe_dump([dict(id='glass',pose=np.eye(4).reshape(-1).tolist())]))
            (base/'objects/object_library.yaml').write_text(yaml.safe_dump([dict(id='glass',mesh='glass/scan.ply',scale=1.)]))
            mesh_path=base/'objects/glass/scan.ply';o3d.io.write_triangle_mesh(str(mesh_path),o3d.geometry.TriangleMesh.create_box(.025,.025,.08))
            write_json(source/'provenance.json',dict(scene='j_002'))
            original={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
            first=root/'first';second=root/'second';import_single(source,first)
            self.assertTrue(all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in original.items()))
            for src in (scene/'rgb').glob('*.png'):self.assertEqual(src.read_bytes(),(first/'color'/src.name).read_bytes())
            for row in read_json(first/'labels.json').values():
                self.assertFalse(row['human_reviewed']);self.assertFalse(row['independent_manual_mask'])
            o3d.io.write_triangle_mesh(str(mesh_path),o3d.geometry.TriangleMesh.create_sphere(.015))
            import_single(source,second)
            for name in ('frames.json','workspace.json','intrinsics.json'):
                self.assertEqual((first/name).read_bytes(),(second/name).read_bytes())
            for path in (first/'roi').glob('*.png'):self.assertEqual(path.read_bytes(),(second/'roi'/path.name).read_bytes())
            with self.assertRaises(ValueError):import_single(source,first)


if __name__=='__main__':unittest.main()
