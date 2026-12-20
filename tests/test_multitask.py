from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch
from transparent3d.networks import Transparent3DMaskNet,mask_model_from_state
from transparent3d.zero_label import multitask_loss,generate_dataset,train_multitask,reference_mask


class MultitaskTests(unittest.TestCase):
    def test_forward_backward_normals_missing_supervision_and_legacy_roundtrip(self):
        for multi,channels in ((False,5),(True,7)):
            model=Transparent3DMaskNet(channels,multi);x=torch.rand(2,channels,33,35)
            out=model(x)
            if multi:
                self.assertEqual(out['boundary'].shape,(2,1,33,35))
                torch.testing.assert_close(out['normal'].norm(dim=1),torch.ones(2,33,35),atol=1e-5,rtol=1e-5)
                target=dict(mask=torch.ones(2,1,33,35),boundary=torch.ones(2,1,33,35),
                            normal=torch.zeros(2,3,33,35),normal_valid=torch.zeros(2,1,33,35))
                loss=multitask_loss(out,target)['total']
            else:loss=out.square().mean()
            loss.backward();self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(model.head.weight.grad).all())
            state=dict(format=model.format_name,state_dict=model.state_dict(),pretrained_weights_used=False)
            clone=mask_model_from_state(state)
            self.assertEqual(clone.input_channels,channels)
            for key,value in model.state_dict().items():torch.testing.assert_close(value,clone.state_dict()[key])

    def test_synthetic_generator_and_training_smoke_are_from_scratch(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);report=generate_dataset(root/'data',scenes=2,views=3,size=32)
            self.assertFalse(report['manual_labels_used']);self.assertEqual(len(report['samples']),6)
            row=next(iter(report['samples'].values()))
            with np.load(root/'data'/row['path']) as sample:
                self.assertEqual(sample['features'].shape,(7,32,32))
                self.assertTrue(np.isfinite(sample['normal']).all())
            result=train_multitask(root/'data',root/'transparent3d_mask_smoke.pt',epochs=1,batch_size=2)
            self.assertFalse(result['automatically_registered']);self.assertTrue((root/'transparent3d_mask_smoke.pt').exists())

    def test_fixed_reference_masks_are_pseudo_labels(self):
        a=np.full((64,64,3),100,np.uint8);b=a.copy();a[20:45,20:45]=220
        mask,confidence,meta=reference_mask(a,b,np.ones((64,64),np.uint8)*255)
        self.assertTrue(mask[30,30]);self.assertFalse(mask[5,5]);self.assertFalse(meta['independent_ground_truth'])


if __name__=='__main__':unittest.main()
