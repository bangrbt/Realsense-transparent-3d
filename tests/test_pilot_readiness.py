"""Pilot guardrails tested without personal scans, weights, GPU or hardware."""
import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch  # Import before Qt on Python 3.10.
import yaml
from transparent3d.config import ROOT,load_config,FitConfig
from transparent3d.scene import write_json,read_json
from transparent3d.capture_metadata import validate_record,manifest
from transparent3d.reconstruction_service import input_digest,run_reconstruction
from transparent3d.glass_pilot import validate_split,prepare,execute


class PilotReadinessTests(unittest.TestCase):
    def test_explicit_reviewed_geometry_keeps_accepted_background_plane_constraints(self):
        from test_annotations import annotation_fixture
        from transparent3d.geometry_router import load_sensor_scene
        with TemporaryDirectory() as d:
            root=Path(d);source=root/'scan';source.mkdir();records=annotation_fixture(source)
            masks=root/'provided';masks.mkdir();out=root/'result'
            for row in records:
                raster=np.zeros((120,160),'uint8');raster[40:85,65:95]=255
                cv2.imwrite(str(masks/(row['stem']+'.png')),raster)
            pose_file=root/'poses/refined_frames.json'
            write_json(pose_file,records)
            support=dict(accepted=True,support_plane_constraints=True,support_plane_views=4)
            write_json(pose_file.parent/'report.json',support)
            cfg=load_config();cfg['reconstruction']['allow_interior_depth']=False
            scene=load_sensor_scene(source,out,None,cfg,masks_dir=masks,pose_file=pose_file,reviewed=True)
            self.assertEqual(scene.pose_refinement,support)
            self.assertTrue(all(v.provenance['method']=='explicit_reviewed_mask' for v in scene.views))

    def test_disjoint_capture_plan_has_52_cells_and_legacy_stays_72(self):
        from transparent3d.quality import capture_plan
        cfg=load_config(ROOT/'configs/glass01_pilot.yaml')
        self.assertEqual(capture_plan([],.2,cfg['capture'])['target_cells'],52)
        self.assertEqual(capture_plan([],.2)['target_cells'],72)
        poses=[]
        from transparent3d.geometry import orbit_pose
        for angle,n in zip((15,37.5,62.5,80),(16,16,16,4)):
            for az in np.arange(n)*2*np.pi/n:
                poses.append(orbit_pose(az,.5,.5*np.tan(np.radians(angle)),0.))
        plan=capture_plan(poses,.2,cfg['capture'])
        self.assertTrue(plan['complete'],plan)

    def test_invalid_pose_sync_domain_and_tracking_are_explicit(self):
        from transparent3d.geometry import orbit_pose
        row=dict(T_cam_from_world=orbit_pose(0).tolist(),rgb_timestamp_ms=100.,depth_timestamp_ms=101.,
                 rgb_timestamp_domain='hardware',depth_timestamp_domain='hardware',tracking_status='tracked')
        self.assertEqual(validate_record(row)['status'],'measured')
        broken=copy.deepcopy(row);broken['depth_timestamp_ms']=150
        self.assertIn('rgb_depth_timestamp_mismatch',validate_record(broken)['errors'])
        broken=copy.deepcopy(row);broken['T_cam_from_world'][0][0]=float('nan')
        self.assertIn('invalid_pose',validate_record(broken)['errors'])
        broken=dict(row,depth_timestamp_domain='system')
        self.assertIsNone(validate_record(broken)['sync_skew_ms'])
        self.assertEqual(validate_record(broken)['status'],'unknown')
        self.assertEqual(validate_record(dict(T_cam_from_world=row['T_cam_from_world']))['status'],'unknown')
        self.assertIn('tracking_lost',validate_record(dict(row,tracking_status='lost'))['errors'])

    def test_metadata_has_physical_ids_and_no_fabricated_ground_truth(self):
        m=manifest('glass01','scene01','session01','table01','light01',{})
        self.assertEqual(m['coordinate_units'],'meters');self.assertEqual(m['label_role'],'unlabeled')
        with self.assertRaises(ValueError):manifest('','s','s','b','l',{})

    def test_unknown_signed_targets_are_ignored_in_dice_fp_and_boundary(self):
        from transparent3d.mask_benchmark import metrics
        truth=np.zeros((40,40),np.int8);truth[10:30,10:30]=1;truth[15:20,15:20]=-1
        pred=np.uint8(truth>0);a=metrics(pred,truth);pred[15:20,15:20]=1;b=metrics(pred,truth)
        self.assertEqual(a,b);self.assertEqual(a['dice'],1.)
        self.assertGreater(a['unknown_coverage'],0)

    def test_missing_camera_is_actionable_without_starting_a_pipeline(self):
        from transparent3d.camera import RealSenseCamera
        with patch('transparent3d.camera.devices',return_value=[]):
            with self.assertRaisesRegex(RuntimeError,'Không thấy RealSense'):RealSenseCamera({}).start()

    def test_sensor_masks_confidence_checkpoint_and_configuration_invalidate_digest(self):
        with TemporaryDirectory() as d:
            root=Path(d);write_json(root/'frames.json',[]);checkpoint=root/'own.pt';checkpoint.write_bytes(b'own')
            masks=root/'masks';masks.mkdir();(masks/'a.png').write_bytes(b'mask')
            np.savez(root/'a_confidence.npz',confidence=np.ones((3,3)))
            a=input_digest(root,{},checkpoint,masks)
            np.savez(root/'a_confidence.npz',confidence=np.zeros((3,3)))
            b=input_digest(root,{},checkpoint,masks);self.assertNotEqual(a,b)
            write_json(root/'session.json',dict(confidence_mapping='changed'))
            self.assertNotEqual(b,input_digest(root,{},checkpoint,masks))
            checkpoint.write_bytes(b'changed');self.assertNotEqual(b,input_digest(root,{},checkpoint,masks))
            self.assertNotEqual(input_digest(root,{},checkpoint,masks),input_digest(root,{'seed':2},checkpoint,masks))

    def test_split_leaks_duplicates_and_pseudo_role_are_rejected(self):
        plan=read_json(ROOT/'configs/glass_pilot_split.json');self.assertTrue(validate_split(plan))
        plan['splits']['blind'].append('glass01')
        with self.assertRaisesRegex(ValueError,'leakage'):validate_split(plan)
        plan=read_json(ROOT/'configs/glass_pilot_split.json');plan['pseudo_labels_are_ground_truth']=True
        with self.assertRaisesRegex(ValueError,'role'):validate_split(plan)

    def test_missing_pilot_artifacts_prepare_but_never_launch_training_or_fit(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            p=prepare(root/'not_captured',root/'plan',load_config(ROOT/'configs/glass01_pilot.yaml'))
            self.assertEqual(p['status'],'insufficient_data');self.assertFalse(p['training_launched'])
            with patch('transparent3d.glass_pilot.run_reconstruction',side_effect=AssertionError('Must not fit')):
                with self.assertRaisesRegex(ValueError,'insufficient_data'):execute(root/'plan/protocol.json','R1')

    def test_cli_and_studio_use_same_service_settings_masks_and_split(self):
        from test_annotations import annotation_fixture
        from PySide6.QtWidgets import QApplication
        from transparent3d.studio import ReconstructionThread
        from transparent3d.cli import main
        app=QApplication.instance() or QApplication([])
        with TemporaryDirectory() as d:
            root=Path(d);source=root/'scan';source.mkdir();annotation_fixture(source)
            cfg=load_config();cfg['segmentation']['automatic_checkpoint']=None
            conf=root/'config.yaml';conf.write_text(yaml.safe_dump(cfg));calls=[]
            def routed(scene,fit,device,out,*a,**kw):
                calls.append((fit.to_dict(),[v.name for v in scene.views],
                    [hashlib.sha256(v.mask.tobytes()).hexdigest() for v in scene.views],
                    [v.geometry_holdout for v in scene.views],kw))
                return None,dict(quality=dict(status='needs_review'))
            with patch('transparent3d.geometry_router.reconstruct_routed',side_effect=routed):
                self.assertEqual(main(['reconstruct',str(source),'--out',str(root/'cli'),'--config',str(conf),'--device','cpu']),0)
                worker=ReconstructionThread(source,cfg,'cpu',root/'studio',None);errors=[]
                worker.failed.connect(errors.append);worker.run();self.assertFalse(errors)
            self.assertEqual(len(calls),2);self.assertEqual(calls[0],calls[1])
            self.assertEqual(calls[0][-1]['mode'],'learned_sdf');self.assertTrue(calls[0][-1]['resolved_config'])
            a=read_json(root/'cli/service.json');b=read_json(root/'studio/service.json')
            self.assertEqual(a['input_sha256'],b['input_sha256'])

    def test_router_honors_resolved_settings_and_excludes_heldout_from_gate(self):
        from transparent3d.engineering_fixtures import geometry_fixture
        from transparent3d.geometry_router import reconstruct_routed,inspect_support
        scene=geometry_fixture();a,_,_=inspect_support(scene)
        for view in scene.views:
            if view.geometry_holdout:view.mask=None
        b,_,_=inspect_support(scene);self.assertEqual(a,b)
        fit=FitConfig(iterations=2,grid_resolution=12,depth_weight=.07,allow_interior_depth=True)
        with TemporaryDirectory() as d,patch('transparent3d.reconstruction.reconstruct',return_value=(None,{})) as backend:
            reconstruct_routed(scene,fit,'cpu',Path(d),mode='learned_sdf',resolved_config=True)
            self.assertIs(backend.call_args.args[1],fit)
            self.assertEqual(backend.call_args.args[1].iterations,2)

    def test_qc_writes_unknown_and_detects_bad_sync_without_reading_labels(self):
        from test_annotations import annotation_fixture
        from transparent3d.capture_report import audit_capture
        with TemporaryDirectory() as d:
            root=Path(d);source=root/'scan';source.mkdir();rows=annotation_fixture(source)
            rows[0].update(rgb_timestamp_ms=0.,depth_timestamp_ms=90.,rgb_timestamp_domain='hardware',depth_timestamp_domain='hardware')
            write_json(source/'frames.json',rows);(source/'labels.json').write_text('do not read')
            report=audit_capture(source,root/'qc',load_config(ROOT/'configs/glass01_pilot.yaml'))
            self.assertEqual(report['status'],'recapture_required');self.assertIn('loop_closure',report['unknown_metrics'])
            self.assertTrue((root/'qc/overview.jpg').exists());self.assertTrue((root/'qc/capture_report.md').exists())

    def test_native_depth_and_each_sensor_timestamp_survive_alignment(self):
        from transparent3d.camera import RealSenseCamera
        class Frame:
            def __init__(self,array,timestamp):self.array=array;self.timestamp=timestamp
            def get_data(self):return self.array
            def get_timestamp(self):return self.timestamp
            def get_frame_number(self):return 3
            def get_frame_timestamp_domain(self):return 'hardware_clock'
        class Frames:
            def __init__(self,color,depth):self.color=color;self.depth=depth
            def get_color_frame(self):return self.color
            def get_depth_frame(self):return self.depth
        class Pipeline:
            def wait_for_frames(self,timeout):return native
        class Align:
            def process(self,frames):return aligned
        color=Frame(np.zeros((4,4,3),'uint8'),101.)
        raw=np.arange(6,dtype='uint16').reshape(2,3)
        native=Frames(color,Frame(raw,100.))
        aligned=Frames(color,Frame(np.zeros((4,4),'uint16'),999.))
        camera=RealSenseCamera({});camera.pipeline=Pipeline();camera.align=Align()
        result=camera.read()
        np.testing.assert_array_equal(result['depth_native_raw'],raw)
        self.assertEqual(result['depth'].shape,(4,4));self.assertFalse(result['depth'].any())
        self.assertEqual(result['depth_timestamp_ms'],100.);self.assertEqual(result['rgb_timestamp_ms'],101.)
        result['depth_native_raw'][0,0]=42;self.assertEqual(raw[0,0],0)

    def test_subtraction_exports_separate_unknown_and_registration_evidence(self):
        from transparent3d.engineering_fixtures import table_fixture
        from transparent3d.table_dataset import session
        from transparent3d.scene import write_image
        image,reference,roi,_=table_fixture()
        with TemporaryDirectory() as d:
            root=Path(d)
            for folder,im in (('object',image),('empty',reference)):
                write_image(root/folder/'color/a.png',im);write_image(root/folder/'roi/a.png',roi)
                write_json(root/folder/'frames.json',[dict(stem='a',pose_valid=False)])
                write_json(root/folder/'intrinsics.json',dict(fx=300,fy=300,cx=image.shape[1]/2,cy=image.shape[0]/2))
            result=session(root/'object',root/'empty',root/'out','glass01','train',[0,0,image.shape[1],image.shape[0]],suppress_table_light=True)
            self.assertEqual(result['accepted'],1)
            with np.load(root/'out/a_confidence.npz') as maps:
                for key in ('foreground','background','unknown','registration_valid','shadow_caustic_suspect'):self.assertIn(key,maps.files)
                self.assertTrue(np.all(maps['foreground']|maps['background']|maps['unknown']))
                self.assertFalse(np.any(maps['foreground']&maps['background']))
                self.assertFalse(np.any(maps['confidence'][maps['unknown']]>=.6))
                self.assertFalse(np.any(maps['background'][roi>0]))

    def test_same_rgb_cannot_cross_physical_object_splits(self):
        with TemporaryDirectory() as d:
            root=Path(d);plan=read_json(ROOT/'configs/glass_pilot_split.json')
            for name,split in (('glass01','train'),('glass05','val')):
                path=root/name;write_json(path/'capture_manifest.json',dict(object_id=name))
                write_json(path/'frames.json',[dict(stem='a')])
                (path/'color').mkdir();(path/'color/a.png').write_bytes(b'identical sensor raster')
                plan['sessions'].append(dict(object_id=name,split=split,path=str(path)))
            with self.assertRaisesRegex(ValueError,'Duplicate RGB'):validate_split(plan)

    def test_sensor_calibration_has_finite_metric_rigid_extrinsics(self):
        from transparent3d.capture_metadata import validate_sensor_metadata
        intr=dict(depth_scale=.001,depth_alignment='color',
            native_depth_intrinsics=dict(width=640,height=480,fx=300.,fy=300.,cx=320.,cy=240.),
            depth_to_color_extrinsics=dict(rotation_column_major=np.eye(3).ravel(order='F').tolist(),translation_m=[.01,0.,0.]))
        self.assertEqual(validate_sensor_metadata(intr)['status'],'measured')
        intr['depth_to_color_extrinsics']['rotation_column_major'][0]=2.
        self.assertIn('invalid_depth_to_color_extrinsics',validate_sensor_metadata(intr)['errors'])
        self.assertEqual(validate_sensor_metadata({})['status'],'unknown')

    def test_all_unknown_foreground_cannot_fit_a_plausible_prior_mesh(self):
        from test_annotations import annotation_fixture
        from transparent3d.scene import write_image
        from transparent3d.table_dataset import digest
        with TemporaryDirectory() as d:
            root=Path(d);source=root/'scan';source.mkdir();rows=annotation_fixture(source);accepted={}
            for row in rows:
                name=row['stem'];mask=np.zeros((120,160),'uint8');mask[40:85,65:95]=255
                write_image(root/'pseudo/masks'/(name+'.png'),mask)
                path=root/'pseudo'/(name+'_confidence.npz');np.savez(path,confidence=np.zeros(mask.shape,'f'))
                accepted[name]=dict(confidence=path.name,confidence_sha256=digest(path))
            write_json(root/'pseudo/session.json',dict(format='transparent3d-table-labels-v1',accepted=accepted))
            with patch('transparent3d.geometry_router.reconstruct_routed',side_effect=AssertionError('Cannot optimize unknown foreground')):
                with self.assertRaisesRegex(ValueError,'no observed foreground'):
                    run_reconstruction(source,load_config(),'cpu',root/'out',masks_dir=root/'pseudo/masks')
            self.assertFalse((root/'out/mesh.ply').exists())
