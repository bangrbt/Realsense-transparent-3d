"""Geometry prompts repair a bad mask without a reference image or label file."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import cv2,numpy as np,torch
from torch.nn import functional as F
from scripts import reprompt_btoge_sam2 as reprompt
from transparent3d.scene import write_json,write_image,read_json
from transparent3d.foundation_segmentation import file_digest
from transparent3d.geotrans_crop import crop_bounds


class GuidedPromptTests(unittest.TestCase):
    def exercise(self,empty=False):
        with TemporaryDirectory() as folder:
            root=Path(folder);out=root/'guided';parent=root/'parent';name='000001'
            guide=np.zeros((720,1280),np.uint8)
            if not empty:guide[200:400,500:600]=255
            old=np.zeros_like(guide);old[350:400,500:600]=255
            rgb=np.full((720,1280,3),180,np.uint8);roi=np.full(guide.shape,255,np.uint8)
            write_image(out/'session/color'/(name+'.png'),rgb);write_image(out/'session/roi'/(name+'.png'),roi)
            write_image(parent/'segmentation/masks'/(name+'.png'),old);write_image(out/'guides'/(name+'.png'),guide)
            write_json(out/'session/frames.json',[dict(stem=name)])
            mesh=parent/'mesh.ply';mesh.write_bytes(b'Hash-only guide mesh; no reference exists')
            write_json(out/'protocol.json',dict(configuration={'segmentation':{'foundation':{}}},guide_mesh=str(mesh),guide_mesh_sha256=file_digest(mesh)))
            write_json(parent/'segmentation/predictions.json',{name:dict(source='automatic_prediction',human_reviewed=False,reference_used=False,D455_adapter_used=False)})
            calls=[]
            class Processor:
                def __call__(self,**kwargs):
                    calls.append(kwargs)
                    return dict(pixel_values=torch.zeros(1,3,1,1))
            class SAM:
                def __call__(self,**kwargs):
                    box=[496,196,604,404];x0,y0,x1,y1=crop_bounds(box,guide.shape,.3)
                    exact=torch.from_numpy(np.where(guide[y0:y1,x0:x1]>0,8.,-8.).astype(np.float32))[None,None]
                    exact=F.interpolate(exact,(256,256),mode='bilinear',align_corners=False)[0,0]
                    planes=torch.stack([torch.full_like(exact,-8),exact,torch.full_like(exact,8)])[None,None]
                    return SimpleNamespace(pred_masks=planes,iou_scores=torch.tensor([[[.9,.95,.99]]]))
            base=SimpleNamespace(load=lambda:None,activate=lambda stage:None,sam_processor=Processor(),sam=SAM())
            with patch.object(reprompt,'FoundationSegmenter',return_value=base):
                reprompt.run(out,parent,'cpu',0,1)
            row=read_json(out/'segmentation/predictions.json')[name];result=cv2.imread(str(out/'segmentation/masks'/(name+'.png')),0)>0
            if empty:
                self.assertFalse(calls);self.assertFalse(row['geometry_prompt']['accepted']);np.testing.assert_array_equal(result,old>0)
            else:
                self.assertTrue(row['geometry_prompt']['accepted']);self.assertEqual(row['geometry_prompt']['chosen']['candidate'],1)
                self.assertGreater(reprompt.iou(result,guide>0),.97)
                self.assertEqual(len(calls[0]['input_points'][0][0]),3)
                self.assertFalse(row['reference_used']);self.assertFalse(row['human_reviewed'])
                self.assertFalse(row['geometry_prompt']['policy']['strict_LOVO'])
                self.assertFalse(row['geometry_prompt']['policy']['geometry_heldout_masks_used'])

    def test_points_and_geometry_can_reject_high_scoring_background_candidate(self):self.exercise()
    def test_missing_geometry_keeps_original_instead_of_hallucinating_a_mask(self):self.exercise(empty=True)


if __name__=='__main__':unittest.main()
