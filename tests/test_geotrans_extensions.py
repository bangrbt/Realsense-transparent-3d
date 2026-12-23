"""Fiducial geometry, memory transactions and training data isolation."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch

from transparent3d.geometry import orbit_pose
from transparent3d.scene import write_json, write_image, read_json
from transparent3d.fiducial_pose import ArucoBoardPose
from transparent3d.geotrans_geometry import camera_pixels, soft_carve, validated_observation
from transparent3d.geotrans_memory import snapshot_state, restore_state, memory_gate
from transparent3d.geotrans_training import read_training_manifest, masked_losses
from transparent3d.geotrans_adapter import GeoTransAdapter, FORMAT, load_adapter


def board_fixture(root):
    markers=[]
    for identity, (x,y) in enumerate(((-.12,.10),(.04,.10),(-.12,-.06),(.04,-.06))):
        markers.append(dict(id=identity,world_corners_mm=(np.array([[x,y,0],[x+.06,y,0],[x+.06,y-.06,0],[x,y-.06,0]])*1000).tolist()))
    path=root/'board.json'
    write_json(path,dict(schema='transparent3d_print_aruco_v1', dictionary='DICT_4X4_50',markers=markers))
    intr=dict(fx=800.,fy=805.,cx=480.,cy=360.,coeffs=[-.04,.01,.0002,-.0003,0.],distortion_model='inverse_brown_conrady')
    return path,intr


class FiducialTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        path,self.intr=board_fixture(self.root)
        self.tracker=ArucoBoardPose(path,self.intr)
        self.pose=orbit_pose(.7,radius=.24,elevation=.52,target_z=0)
        self.corners={identity:camera_pixels(points@self.pose[:3,:3].T+self.pose[:3,3],self.tracker.K,
                        self.tracker.distortion,self.tracker.model) for identity,points in self.tracker.points.items()}
    def tearDown(self):self.temp.cleanup()

    def test_pose_in_metres_inverse_brown_and_cross_marker_residual(self):
        noisy={key:value+np.random.default_rng(key).normal(0,.08,value.shape) for key,value in self.corners.items()}
        pose,quality=self.tracker.solve(noisy)
        self.assertLess(np.linalg.norm(pose[:3,3]-self.pose[:3,3]),.001)
        self.assertLess(quality['held_marker_reprojection_rms_px'],1.)
        self.assertFalse(quality['metric_accuracy_independently_verified'])
        self.assertEqual(quality['pose_source'],'fiducial_board_estimated')

    def test_one_marker_outlier_is_not_admitted_as_other_corners(self):
        corrupted=copy.deepcopy(self.corners)
        corrupted[3]+=40
        pose,quality=self.tracker.solve(corrupted)
        self.assertNotIn(3,quality['marker_ids'])
        self.assertIn(3,quality['rejected_marker_ids'])
        np.testing.assert_allclose(pose,self.pose,atol=1e-5)

    def test_missing_markers_raises_and_does_not_reuse_pose(self):
        with self.assertRaisesRegex(ValueError,'marker'):
            self.tracker.solve({0:self.corners[0],1:self.corners[1]})
        with self.assertRaises(ValueError):
            self.tracker.track(np.full((720,960,3),255,np.uint8))

    def test_image_detector_decodes_board_and_recovers_pose(self):
        # Render the exact printed layout using pinhole here; detection includes
        # the actual ArUco corner decoder, while the prior test covers distortion.
        intr=dict(self.intr,coeffs=[0.]*5)
        tracker=ArucoBoardPose(self.root/'board.json',intr)
        image=np.full((720,960),255,np.uint8)
        dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for identity,points in tracker.points.items():
            marker=cv2.aruco.generateImageMarker(dictionary,identity,180)
            corners=camera_pixels(points@self.pose[:3,:3].T+self.pose[:3,3],tracker.K)
            warp=cv2.getPerspectiveTransform(np.float32([[0,0],[179,0],[179,179],[0,179]]),corners.astype(np.float32))
            raster=cv2.warpPerspective(marker,warp,(960,720),flags=cv2.INTER_NEAREST,borderValue=255)
            image=np.minimum(image,raster)
        estimated,quality=tracker.track(cv2.cvtColor(image,cv2.COLOR_GRAY2BGR))
        self.assertEqual(len(quality['marker_ids']),4)
        self.assertLess(np.linalg.norm(estimated[:3,3]-self.pose[:3,3]),.003)


class MemoryTests(unittest.TestCase):
    def test_soft_carving_large_lattice_and_conflicting_donors_abstain(self):
        K=np.array([[100.,0,20.],[0,100.,20.],[0,0,1.]])
        p=np.full((40,40),.99,np.float32)
        views=[validated_observation(str(i),p,np.ones_like(p,bool),np.eye(4)) for i in range(4)]
        points=np.tile([[0,0,1.]],(40000,1))
        score,count,confidence=soft_carve(points,views,K)
        self.assertTrue(np.all(count==4))
        np.testing.assert_allclose(score,.99,atol=1e-6)
        self.assertTrue(np.all(confidence>.99))
        for view in views[2:]:view.probability[:]=.01
        score,_,confidence=soft_carve(points,views,K)
        np.testing.assert_allclose(score,.5,atol=1e-6)
        self.assertTrue(np.all(confidence<.05))

    def test_rollback_removes_pointer_features_and_tracking_history(self):
        old_tensor=torch.ones(1)
        session=SimpleNamespace(output_dict_per_obj={0:{'cond_frame_outputs':{0:{'object_pointer':old_tensor}},'non_cond_frame_outputs':{}}},
            frames_tracked_per_obj={0:{}},obj_with_new_inputs=[])
        saved=snapshot_state(session)
        session.output_dict_per_obj[0]['non_cond_frame_outputs'][1]={'object_pointer':torch.zeros(1),'maskmem_features':torch.zeros(4)}
        session.frames_tracked_per_obj[0][1]={'reverse':False}
        restore_state(session,saved)
        self.assertNotIn(1,session.output_dict_per_obj[0]['non_cond_frame_outputs'])
        self.assertNotIn(1,session.frames_tracked_per_obj[0])
        self.assertIs(session.output_dict_per_obj[0]['cond_frame_outputs'][0]['object_pointer'],old_tensor)

    def test_pointer_cosine_normalized_and_bad_geometry_cannot_be_overruled(self):
        p=np.full((16,16),.99,np.float32);g=np.zeros_like(p);c=np.ones_like(p)
        rejected=memory_gate(p,g,c,np.ones(3),np.ones(3))
        self.assertFalse(rejected['accepted'])
        self.assertEqual(rejected['pointer_similarity_0_1'],1.)
        accepted=memory_gate(p,np.ones_like(g),c,np.ones(3),np.ones(3))
        self.assertTrue(accepted['accepted'])
        forced=memory_gate(p,np.ones_like(g),c,np.ones(3),np.ones(3),forced_reject=True)
        self.assertFalse(forced['accepted'])
        self.assertTrue(forced['forced_reject_heldout'])


class TrainingBoundaryTests(unittest.TestCase):
    def test_geometry_training_requires_independent_hashed_matching_bundle(self):
        import hashlib
        with TemporaryDirectory() as folder:
            root=Path(folder);items=[]
            for index,split in enumerate(('train','validation')):
                source=root/split
                write_image(source/'color/0000.png',np.full((16,20,3),90+index,np.uint8))
                write_image(source/'mask.png',np.full((16,20),255,np.uint8))
                run=source/'derived';run.mkdir()
                np.savez_compressed(run/'0000.npz',geometry=np.ones((16,20),np.float32),
                    geometry_confidence=np.ones((16,20),np.float32))
                write_json(run/'run.json',dict(source=str(source),human_labels_used_for_inference=False))
                metadata={'auxiliary_path':'0000.npz','auxiliary_sha256':hashlib.sha256((run/'0000.npz').read_bytes()).hexdigest(),
                    'geotrans':{'geometry':dict(status='available',self_excluded=True,heldout_donors_used=False,
                        donor_state='immutable_initial_predictions',donors=['1','2','3'])}}
                write_json(run/'predictions.json',{'0000':metadata})
                items.append(dict(split=split,object_id=split,stem='0000',image=str(source/'color/0000.png'),
                    mask=str(source/'mask.png'),label_role='synthetic_ground_truth',geometry_run=str(run)))
            path=root/'manifest.json'
            write_json(path,dict(format='transparent3d-geotrans-training-v1',items=items))
            _,rows,_,_=read_training_manifest(path)
            self.assertTrue(all('geometry_auxiliary' in row for row in rows))
            damaged=read_json(root/'train/derived/predictions.json')
            damaged['0000']['geotrans']['geometry']['donors'].append('0000')
            write_json(root/'train/derived/predictions.json',damaged)
            with self.assertRaisesRegex(ValueError,'LOVO'):read_training_manifest(path)

    def test_unconfirmed_label_role_cannot_be_promoted_by_manifest(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);items=[]
            for i,split in enumerate(('train','validation')):
                write_image(root/f'{split}.png',np.full((16,16,3),50+i,np.uint8))
                write_image(root/f'{split}_mask.png',np.ones((16,16),np.uint8)*255)
                write_json(root/f'{split}_labels.json',{split:dict(source='automatic_prediction',human_reviewed=False,path=f'{split}_mask.png')})
                items.append(dict(split=split,object_id=split,stem=split,label_role='human_reviewed',
                    label_index=f'{split}_labels.json',image=f'{split}.png',mask=f'{split}_mask.png'))
            path=root/'manifest.json'
            write_json(path,dict(format='transparent3d-geotrans-training-v1',items=items))
            with self.assertRaisesRegex(ValueError,'chưa xác nhận'):read_training_manifest(path)

    def test_split_rejects_same_object_and_never_opens_test_data(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            items=[]
            for index,split in enumerate(('train','validation')):
                write_image(root/f'{split}.png',np.full((16,16,3),60+index,np.uint8))
                write_image(root/f'{split}_mask.png',np.ones((16,16),np.uint8)*255)
                write_json(root/f'{split}_labels.json',{split:{'source':'manual','human_reviewed':True,'path':f'{split}_mask.png'}})
                items.append(dict(object_id=split,split=split,image=f'{split}.png',mask=f'{split}_mask.png',label_role='human_reviewed',
                                  label_index=f'{split}_labels.json',stem=split))
            items.append(dict(object_id='test',split='test',image='MUST_NOT_READ.png',mask='MUST_NOT_READ_GT.png'))
            path=root/'manifest.json'
            write_json(path,dict(format='transparent3d-geotrans-training-v1',items=items))
            _,rows,groups,_=read_training_manifest(path)
            self.assertEqual(len(rows),2)
            self.assertEqual(groups['test'],['test'])
            items[1]['object_id']='train'
            write_json(path,dict(format='transparent3d-geotrans-training-v1',items=items))
            with self.assertRaises(ValueError):read_training_manifest(path)

    def test_checkpoint_cannot_load_untrained_wrong_base_or_unvalidated_silently(self):
        with TemporaryDirectory() as folder:
            model=GeoTransAdapter(width=8,cue_size=128)
            state=dict(format=FORMAT,state_dict=model.state_dict(),architecture=model.architecture,
                base_signature='official-pinned',trained_steps=1,contains_external_backbone_weights=False,
                validation={'registered_for_inference':False},protocol={})
            path=Path(folder)/'transparent3d_geotrans_adapter.pt'
            torch.save(state,path)
            with self.assertRaises(ValueError):load_adapter(path,'wrong')
            with self.assertRaises(ValueError):load_adapter(path,'official-pinned')
            loaded,meta=load_adapter(path,'official-pinned',allow_unvalidated=True)
            self.assertEqual(meta['trained_steps'],1)
            self.assertIsInstance(loaded,GeoTransAdapter)

    def test_masked_losses_do_not_train_unknown_pixels_and_reach_both_cues(self):
        rgb=torch.rand(1,3,16,20)
        y=torch.zeros(1,1,16,20);y[:,:,5:10,5:12]=1
        z=torch.zeros_like(y,requires_grad=True)
        edge=torch.zeros_like(y,requires_grad=True)
        reflection=torch.zeros_like(y,requires_grad=True)
        valid=torch.ones_like(y);valid[:,:,:,15:]=0
        loss,_=masked_losses(z,y,edge,reflection,rgb,valid)
        loss.backward()
        self.assertFalse(bool(z.grad[:,:,:,15:].any()))
        self.assertTrue(bool(edge.grad.abs().sum()>0))
        self.assertTrue(bool(reflection.grad.abs().sum()>0))


if __name__=='__main__':unittest.main()
