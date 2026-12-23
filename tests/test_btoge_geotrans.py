"""Reference isolation and fixed geometry protocol for the BTOGE GeoTrans run."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from scripts import test_btoge_geotrans as run
from transparent3d.scene import write_json,read_json
from transparent3d.config import ROOT,load_config


class BTOGEGeoTransTests(unittest.TestCase):
    def test_preparation_keeps_reference_and_labels_outside_inference_session(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source';source.mkdir();out=root/'run'
            for name in ('color','depth_raw','roi'):(source/name).mkdir()
            write_json(source/'frames.json',[dict(stem=f'{i:06d}',sequence_index=i-1) for i in range(1,105)])
            write_json(source/'intrinsics.json',dict(fx=900,fy=900,cx=640,cy=360))
            write_json(source/'workspace.json',dict(radius_m=.06,height_m=.2))
            (source/'reference.ply').write_bytes(b'Never parse this in prepare or inference')
            (source/'labels.json').write_bytes(b'Not parseable deliberately')
            with patch.object(run,'SOURCE',source),patch.object(run,'protected',return_value={}):run.prepare(out)
            self.assertFalse((out/'session/labels.json').exists());self.assertFalse((out/'session/reference.ply').exists())
            rows=read_json(out/'session/frames.json');protocol=read_json(out/'protocol.json')
            self.assertEqual(len(rows),104);self.assertEqual(sum(r['geometry_holdout'] for r in rows),20)
            self.assertEqual(len(protocol['geometry_holdout']),20)
            self.assertFalse(protocol['D455_adapter_used']);self.assertFalse(protocol['reference_used_for_selection'])
            self.assertTrue((out/'session/color').is_symlink())
            self.assertNotIn('geometry_holdout',read_json(source/'frames.json')[0])

    def test_config_disables_unreviewed_adapter_and_estimated_pose_fitting(self):
        cfg=load_config(ROOT/'configs/geotrans_btoge.yaml')
        self.assertIsNone(cfg['segmentation']['geotrans']['adapter_checkpoint'])
        self.assertFalse(cfg['allow_estimated_poses']);self.assertTrue(cfg['ignore_manual_labels'])
        self.assertFalse(cfg['reconstruction']['optimise_estimated_poses'])
        self.assertEqual(cfg['reconstruction']['depth_weight'],0)

    def test_missing_views_cannot_silently_be_dropped_before_fit(self):
        with TemporaryDirectory() as folder:
            out=Path(folder)
            write_json(out/'protocol.json',{})
            write_json(out/'segmentation/predictions.json',{'one':{}})
            with self.assertRaisesRegex(ValueError,'all 104'):
                run.scene_for(out)


if __name__=='__main__':unittest.main()
