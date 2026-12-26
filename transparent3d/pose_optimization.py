"""Bounded pose corrections with metric priors; no silhouette is ground truth pose."""
import math
import torch
from torch import nn


class PoseCorrections(nn.Module):
    def __init__(self, poses, device, translation_limit=.03, rotation_limit_deg=3., lock_support_plane=False):
        super().__init__()
        self.register_buffer('original', torch.as_tensor(poses, dtype=torch.float32, device=device))
        self.offsets = nn.Parameter(torch.zeros(len(poses), 6, device=device))
        self.translation_limit = translation_limit
        self.rotation_limit = math.radians(rotation_limit_deg)
        self.lock_support_plane=bool(lock_support_plane)

    def deltas(self):
        # The first captured camera fixes the gauge; its correction stays zero.
        gate = torch.ones_like(self.offsets); gate[0] = 0
        if self.lock_support_plane:
            gate[:,:2]=0;gate[:,5]=0  # only world yaw and horizontal camera shifts
        values = self.offsets.tanh() * gate
        return values[:, :3]*self.rotation_limit, values[:, 3:]*self.translation_limit

    def pose(self, index):
        rotation, shift = self.deltas()
        x, y, z = rotation[index].unbind()
        zero = x*0
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
        R = (self.original[index, :3, :3] @ torch.matrix_exp(skew) if self.lock_support_plane else
             torch.matrix_exp(skew) @ self.original[index, :3, :3])
        old = self.original[index]
        center = -old[:3, :3].T @ old[:3, 3] + shift[index]
        upper = torch.cat((R, (-R@center)[:, None]), dim=1)
        return torch.cat((upper, old[3:4]), dim=0)

    def poses(self):
        """All corrected poses at once; the same algebra as ``pose``."""
        rotation, shift = self.deltas()
        x, y, z = rotation.unbind(-1); zero = x*0
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
        old = self.original
        R = (old[:, :3, :3] @ torch.matrix_exp(skew) if self.lock_support_plane else torch.matrix_exp(skew) @ old[:, :3, :3])
        center = -(old[:, :3, :3].transpose(1, 2) @ old[:, :3, 3:])[..., 0] + shift
        return torch.cat((torch.cat((R, -(R @ center[..., None])), 2), old[:, 3:4]), 1)

    def regularizer(self):
        rotation, shift = self.deltas()
        normalised = torch.cat((rotation/math.radians(1.), shift/.01), dim=1)
        prior = normalised.square().mean()
        # Neighbouring capture corrections vary gradually. Held-out masks never
        # enter fitting: their poses receive only this prior/sequence constraint.
        smooth = (normalised[1:]-normalised[:-1]).square().mean()
        return prior + smooth

    @torch.no_grad()
    def report(self, names):
        rotation, shift = self.deltas()
        return {'method': 'bounded_joint_silhouette_pose_correction',
                'support_plane_locked':self.lock_support_plane,
                'rotation_vector_frame':'table_world' if self.lock_support_plane else 'camera',
                'anchor': names[0], 'translation_limit_per_axis_m': self.translation_limit,
                'rotation_vector_limit_per_axis_deg': math.degrees(self.rotation_limit),
                'per_view': {name: {'translation_mm': (t*1000).tolist(),
                                    'rotation_vector_deg': torch.rad2deg(r).tolist()}
                             for name, r, t in zip(names, rotation, shift)},
                'metric_accuracy_verified': False,
                'note': 'Mask-informed estimates, with fixed first camera, metric priors and temporal smoothness. Only training silhouettes supply image gradients.'}
