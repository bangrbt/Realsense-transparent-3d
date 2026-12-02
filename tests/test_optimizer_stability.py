import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from transparent3d.config import load_config,FitConfig
from transparent3d.reconstruction import decay_learning_rate,mask_mse


class OptimizerStabilityTests(unittest.TestCase):
    def test_decay_preserves_prior_backtracking_reduction(self):
        value=torch.nn.Parameter(torch.tensor(1.));optimizer=torch.optim.SGD([value],lr=.001)
        optimizer.param_groups[0]['lr']/=4  # A prior feasibility retry reduced the step.
        decay_learning_rate(optimizer,1.,.5);decay_learning_rate(optimizer,.5,.1)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'],.001/4*.1)

    def test_unknown_occluded_pixels_have_no_mask_loss_gradient(self):
        prediction=torch.tensor([[.8,.7],[.6,.5]],requires_grad=True);target=torch.ones_like(prediction)
        valid=torch.tensor([[1.,0.],[1.,0.]])
        mask_mse(prediction,target,1.,valid).backward()
        self.assertEqual(float(prediction.grad[:,1].abs().sum()),0.)
        self.assertGreater(float(prediction.grad[:,0].abs().sum()),0.)

    def test_quality_preset_and_inheritance_cycle(self):
        cfg=load_config('configs/quality.yaml');fit=FitConfig.from_dict(cfg['reconstruction'])
        self.assertEqual(fit.fine_grid_resolution,96);self.assertTrue(cfg['capture']['prefer_coverage_cells'])
        with TemporaryDirectory() as folder:
            p=Path(folder)/'cycle.yaml';p.write_text('base_config: cycle.yaml\n')
            with self.assertRaises(ValueError):load_config(p)
