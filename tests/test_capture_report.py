import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np
from transparent3d.capture_report import audit_capture
from transparent3d.scene import write_json
from transparent3d.geometry import orbit_pose
from transparent3d.config import load_config


class CaptureReportTests(unittest.TestCase):
    def test_audit_preserves_source_and_does_not_require_or_read_labels(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);scene=root/'scan';(scene/'color').mkdir(parents=True);(scene/'depth_raw').mkdir()
            write_json(scene/'intrinsics.json',{'fx':180.,'fy':180.,'cx':80.,'cy':60.})
            write_json(scene/'workspace.json',{'radius_m':.08,'height_m':.15})
            records=[{'stem':str(i),'pose_valid':True,'T_cam_from_world':orbit_pose(i*.3,.5,.35,.07).tolist()} for i in range(3)]
            write_json(scene/'frames.json',records)
            # Deliberately malformed labels: a capture audit must not consult them.
            (scene/'labels.json').write_text('must not be read as JSON')
            for i in range(3):
                cv2.imwrite(str(scene/f'color/{i}.png'),np.full((120,160,3),110,np.uint8))
                if i!=2:cv2.imwrite(str(scene/f'depth_raw/{i}.png'),np.full((120,160),600,np.uint16))
            before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in scene.rglob('*') if p.is_file()}
            report=audit_capture(scene,root/'report',load_config())
            self.assertFalse(report['images_depth_poses_labels_modified'])
            self.assertIn('2',report['missing_depth_or_background_views'])
            self.assertTrue((root/'report/capture_plan.png').is_file())
            self.assertTrue(all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in before.items()))
            with self.assertRaises(ValueError):audit_capture(scene,scene/'unsafe_output',load_config())
