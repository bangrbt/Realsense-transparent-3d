import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from transparent3d.engineering_fixtures import geometry_fixture,table_fixture
from transparent3d.geometry_router import inspect_support,RoutingPolicy,reconstruct_routed
from transparent3d.contour_field import consensus,sector_field
from transparent3d.table_dataset import evidence
from transparent3d.pipeline_handoff import disk_guard,preflight
from transparent3d.mask_benchmark import metrics
from transparent3d.training_distractors import distractors
from transparent3d.quality import geometry_view_split


class EngineeringPassTests(unittest.TestCase):
    def test_sector_clean_spouts_concavity_and_fragmented_body(self):
        for kind in ('spouted','concave','ring'):
            clean=geometry_fixture(kind);train,_=geometry_view_split(clean.views,5)
            views=[clean.views[i] for i in train]
            # Probe both genuine solid and concave/through-hole free space.
            points=([0,.012,.018],[0],[.05,.07,.101])
            axes=[np.array(a,dtype='f') for a in points]
            a=consensus(axes,views,clean.K,mode='rank_trim')
            b=consensus(axes,views,clean.K,mode='sector_agreement')
            if kind=='spouted':
                self.assertLess(b[0,0,0],0);self.assertLess(b[1,0,2],0)
            elif kind=='concave':self.assertGreater(b[2,0,1],0)
            else:self.assertGreater(b[0,0,0],0)
            if kind=='spouted':
                bad=geometry_fixture(kind,True);idx,_=geometry_view_split(bad.views,5)
                corrupted=[bad.views[i] for i in idx]
                legacy=consensus(axes,corrupted,bad.K)
                robust=consensus(axes,corrupted,bad.K,mode='sector_agreement')
                self.assertGreater(legacy[0,0,0],0);self.assertLess(robust[0,0,0],0)

    def test_auto_gate_clean_vs_fragmented_and_holdout_is_unused(self):
        scene=geometry_fixture()
        clean,_,_=inspect_support(scene)
        self.assertTrue(clean['passed'],clean)
        for v in scene.views:
            if v.geometry_holdout:v.mask=None
        again,_,_=inspect_support(scene)
        self.assertEqual(clean,again)
        bad,_,_=inspect_support(geometry_fixture(fragmented=True))
        self.assertFalse(bad['passed']);self.assertTrue(bad['reasons'])

    def test_table_shift_white_base_shadow_caustic_and_static_bar(self):
        image,empty,roi,truth=table_fixture()
        masks=[]
        for enabled in (False,True):
            m,c,q=evidence(image,empty,roi,np.full(roi.shape,255,'uint8'),True,enabled)
            masks.append(m>0)
            if enabled:
                self.assertGreater((m[truth['base']]>0).mean(),.9)
                self.assertGreater((m[truth['glass']]>0).mean(),.8)
                self.assertFalse((c[(roi>0)&(m==0)]>=.6).any())
                self.assertLess((m[truth['bar']]>0).mean(),.1)
        for name in ('shadow','caustic'):
            before=masks[0][truth[name]].mean();after=masks[1][truth[name]].mean()
            self.assertGreater(before,.2);self.assertLess(after,before*.4,(name,before,after))

    def test_distractors_do_not_change_any_synthetic_foreground_or_labels(self):
        im=np.zeros((96,96,3),'uint8');mask=np.zeros((96,96),'uint8');mask[20:85,35:65]=1;im[mask>0]=140
        changed,target=distractors(im,mask,np.random.default_rng(7),True,True)
        np.testing.assert_array_equal(changed[mask>0],im[mask>0]);np.testing.assert_array_equal(target,mask)
        self.assertTrue(np.any(changed[mask==0]!=im[mask==0]))

    def test_precision_and_base_bloom_penalise_recall_inflation(self):
        target=np.zeros((60,60),'uint8');target[10:45,20:40]=1
        a=metrics(target,target);b=target.copy();b[40:50,10:50]=1;bloated=metrics(b,target)
        self.assertEqual(a['recall'],bloated['recall']);self.assertLess(bloated['precision'],a['precision'])
        self.assertGreater(bloated['base_fp'],a['base_fp']);self.assertGreater(bloated['background_fp_pct'],0)

    def test_disk_and_missing_ids_block_before_any_pipeline_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'new'
            with patch('transparent3d.pipeline_handoff.available',return_value=4*2**30):
                with self.assertRaisesRegex(ValueError,'SPACE BLOCKED'):preflight(root,out,execute=True)
            self.assertFalse(out.exists())
            with patch('transparent3d.pipeline_handoff.available',return_value=100*2**30):
                with self.assertRaisesRegex(ValueError,'DATA BLOCKED'):preflight(root,out,execute=True)
            self.assertFalse(out.exists())

    def test_same_volume_reserves_cannot_double_count_available_space(self):
        with patch('transparent3d.pipeline_handoff.available',return_value=12*2**30), \
             patch('transparent3d.pipeline_handoff.storage_device',return_value=7):
            with self.assertRaisesRegex(ValueError,'combined reserve'):disk_guard('/tmp/a','/tmp/b')

    def test_clean_contour_does_not_invoke_round_stabilizer(self):
        from transparent3d.geometry_router import contour_surface
        scene=geometry_fixture(views=32);train,_=geometry_view_split(scene.views,5)
        with patch('transparent3d.geometry_router.stabilize_round_sections',side_effect=AssertionError('Must opt in')):
            mesh,info=contour_surface(scene,train,policy=RoutingPolicy(fine_step_m=.0016))
        self.assertFalse(info['contour_stabilization']);self.assertTrue(mesh.has_triangles())

    def test_static_background_bar_has_zero_foreground(self):
        image,reference,roi,truth=table_fixture(shift=False,light=False)
        mask,_,_=evidence(image,reference,roi,np.full(roi.shape,255,'uint8'),False,True)
        self.assertFalse(mask[truth['bar']].any())

    def test_auto_cli_does_not_open_manual_targets_or_write_source_scan(self):
        from transparent3d.cli import main
        from transparent3d.scene import write_json,write_image
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'scan';predicted=root/'predictions';out=root/'result'
            K=dict(fx=100,fy=100,cx=20,cy=20,width=40,height=40)
            write_json(source/'intrinsics.json',K);write_json(source/'workspace.json',dict(radius_m=.04,height_m=.1))
            pose=np.eye(4);pose[2,3]=.4
            write_json(source/'frames.json',[dict(stem='a',pose_valid=True,pose_source='calibrated',T_cam_from_world=pose.tolist())])
            write_json(source/'labels.json',dict(a=dict(source='manual',path='labels/DO_NOT_READ.png')))
            write_image(source/'color/a.png',np.zeros((40,40,3),'uint8'));write_image(source/'roi/a.png',np.full((40,40),255,'uint8'))
            write_image(predicted/'a.png',np.full((40,40),255,'uint8'))
            before={str(p):p.stat().st_mtime_ns for p in source.rglob('*') if p.is_file()};reader=cv2.imread
            def guarded(path,*a,**kw):
                self.assertNotIn('labels',Path(path).parts)
                return reader(str(path),*a,**kw)
            with patch('cv2.imread',side_effect=guarded),patch('transparent3d.geometry_router.reconstruct_routed',return_value=(None,dict(routing=dict(selected='learned_sdf')))):
                result=main(['reconstruct',str(source),'--masks-dir',str(predicted),'--out',str(out),'--device','cpu'])
            self.assertEqual(result,0)
            self.assertEqual(before,{str(p):p.stat().st_mtime_ns for p in source.rglob('*') if p.is_file()})

    def test_unknown_pseudo_boundary_is_reported_and_not_rewarded(self):
        from transparent3d.train_multi_id import aggregate_validation
        value=aggregate_validation({'glass_val':[dict(iou=.9,bf2=None,bf4=None)]},['glass_val'])
        self.assertAlmostEqual(value['equal_group_score'],.3)
        self.assertEqual(value['unavailable_boundary_metrics'],['glass_val'])

    def test_pseudo_confidence_reaches_geometry_valid_mask(self):
        from transparent3d.table_dataset import apply_pseudo_confidence,digest
        from transparent3d.scene import Scene,View,write_json
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);confidence=np.ones((20,20),'f');confidence[5:15,5:15]=.5
            np.savez(root/'a_confidence.npz',confidence=confidence)
            write_json(root/'session.json',dict(format='transparent3d-table-labels-v1',accepted=dict(a=dict(confidence='a_confidence.npz',confidence_sha256=digest(root/'a_confidence.npz')))))
            view=View('a',None,np.ones((20,20),'uint8'),np.eye(4),{})
            scene=Scene(np.eye(3),[view],.04,.1)
            apply_pseudo_confidence(scene,root/'masks',dict(fx=100,fy=100,cx=10,cy=10))
            self.assertFalse(view.valid_mask[5:15,5:15].any());self.assertTrue(view.valid_mask[0].all())
