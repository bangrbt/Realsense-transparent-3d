"""Ground-truth metric poses, noisy/outlier measurements, loss and relocalisation."""
import time
import unittest
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from transparent3d.calibration import table_frame, robot_camera_pose, calibrate_hand_eye, ur_pose_to_matrix
from transparent3d.geometry import orbit_pose, project
from transparent3d.tracking import BackgroundTracker, solve_background_pose, read_robot_packet


def transform(vector, translation):
    t = np.eye(4); t[:3,:3] = Rotation.from_rotvec(vector).as_matrix(); t[:3,3] = translation; return t


def textured_table(pose, K, texture):
    h,w = 360,480; yy,xx = np.indices((h,w)); rays = np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones((h,w))),-1)
    rays_world = rays@pose[:3,:3]; camera = -pose[:3,:3].T@pose[:3,3]
    z = -camera[2]/np.minimum(rays_world[:,:,2],-1e-6)
    points = camera+rays_world*z[:,:,None]
    mx = ((points[:,:,0]+1)*500).astype(np.float32); my = ((points[:,:,1]+1)*500).astype(np.float32)
    image = cv2.remap(texture,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    depth = np.rint(z/.001).clip(0,65535).astype(np.uint16)
    return image,depth


class TrackingTests(unittest.TestCase):
    def test_table_frame_recovers_metric_origin_and_rejects_nonempty_center(self):
        K = np.array([[400.,0,240],[0,400.,180],[0,0,1.]])
        pose = orbit_pose(.5,.5,.45,0)
        texture = np.zeros((1000,1000,3),np.uint8); _,depth = textured_table(pose,K,texture)
        estimate,report = table_frame(depth,K,.001,(240,180))
        np.testing.assert_allclose(estimate[:3,3],pose[:3,3],atol=.001)
        np.testing.assert_allclose(estimate[:3,2],pose[:3,2],atol=.002)
        self.assertLess(report['plane_rms_mm'],1)
        depth[170:190,230:250] -= 60
        with self.assertRaises(ValueError): table_frame(depth,K,.001,(240,180))
        with self.assertRaises(ValueError): table_frame(np.zeros_like(depth),K,.001,(240,180))

    def test_pnp_handles_outliers_and_rejects_poor_background(self):
        rng = np.random.default_rng(8); K = np.array([[400.,0,240],[0,400.,180],[0,0,1.]])
        truth = orbit_pose(.5,.5,.45,0)
        world = rng.uniform([-.3,-.3,0],[.3,.3,.15],(150,3)); uv,z = project(world,truth,K)
        inside = (uv[:,0]>0)&(uv[:,0]<480)&(uv[:,1]>0)&(uv[:,1]<360)
        world = world[inside]; uv = uv[inside]+rng.normal(0,.2,(inside.sum(),2)); uv[:15] = rng.uniform([0,0],[480,360],(15,2))
        estimate,report = solve_background_pose(world,uv,K,np.zeros(5),(360,480))
        np.testing.assert_allclose(estimate,truth,atol=.003)
        self.assertGreater(report['inliers'],60)
        with self.assertRaises(ValueError): solve_background_pose(world[:5],uv[:5],K,np.zeros(5),(360,480))

    def test_real_orb_depth_tracking_loses_and_relocalizes_to_anchor(self):
        rng = np.random.default_rng(17); texture = rng.integers(0,256,(1000,1000,3),dtype=np.uint8)
        texture = cv2.GaussianBlur(texture,(3,3),.6)
        K = np.array([[400.,0,240],[0,400.,180],[0,0,1.]])
        first = orbit_pose(.4,.5,.45,0); second = orbit_pose(.44,.5,.45,0)
        a,da = textured_table(first,K,texture); b,db = textured_table(second,K,texture)
        tracker = BackgroundTracker(K,np.zeros(5),.001,.06,.15); tracker.initialise(a,da,first)
        result,report = tracker.track(b,db)
        np.testing.assert_allclose(result,second,atol=.006)
        self.assertTrue(report['anchor_relocalized'])
        with self.assertRaises(ValueError): tracker.track(np.zeros_like(a),db)
        result,report = tracker.track(a,da)
        np.testing.assert_allclose(result,first,atol=.003)
        self.assertTrue(report['anchor_relocalized'])
        # Landmarks must lie outside the full projected object volume.
        self.assertGreater(len(tracker.keyframes[0].world),40)


    def test_full_camera_orbit_rejects_bad_anchor_and_closes_on_first_frame(self):
        rng = np.random.default_rng(17)
        texture = cv2.GaussianBlur(rng.integers(0,256,(1000,1000,3),dtype=np.uint8),(3,3),.6)
        K = np.array([[400.,0,240],[0,400.,180],[0,0,1.]])
        first = orbit_pose(.4,.5,.45,0); image,depth = textured_table(first,K,texture)
        tracker = BackgroundTracker(K,np.zeros(5),.001,.06,.15); tracker.initialise(image,depth,first)
        for angle in np.linspace(.4,.4+2*np.pi,49)[1:]:
            truth = orbit_pose(angle,.5,.45,0); image,depth = textured_table(truth,K,texture)
            estimate,quality = tracker.track(image,depth)
            from transparent3d.tracking import pose_distance
            metres,degrees = pose_distance(estimate,truth)
            self.assertLess(metres,.02)
            self.assertLess(degrees,2.)
        self.assertTrue(quality['anchor_relocalized'])
        np.testing.assert_allclose(estimate,first,atol=.001)

    def test_eye_in_hand_recovers_transform_and_rejects_unexcited_motion(self):
        rng = np.random.default_rng(5)
        X = transform([.1,-.2,.05],[.035,.01,.08]); world_target = transform([.05,.02,-.1],[.3,.2,.1])
        samples = []
        for _ in range(16):
            tcp = transform(rng.uniform(-.8,.8,3),rng.uniform(-.3,.3,3))
            target = np.linalg.inv(tcp@X)@world_target
            samples.append({'T_base_from_tcp':tcp.tolist(),'T_camera_from_target':target.tolist()})
        solved = calibrate_hand_eye(samples)
        np.testing.assert_allclose(solved['T_tcp_from_camera'],X,atol=1e-8)
        cam = robot_camera_pose(samples[0]['T_base_from_tcp'],X,world_target)
        np.testing.assert_allclose(cam,samples[0]['T_camera_from_target'],atol=1e-8)
        with self.assertRaises(ValueError): calibrate_hand_eye([samples[0]]*10)

    def test_ur_packet_rotation_vector_tcp_and_freshness(self):
        pose = [.2,.1,.3,0,0,np.pi/2]; tcp = ur_pose_to_matrix(pose)
        np.testing.assert_allclose(tcp[:3,:3]@np.array([1,0,0]),[0,1,0],atol=1e-8)
        calibration = {'format':'transparent3d-eye-in-hand-v1','tcp_frame':'tool0',
                       'T_tcp_from_camera':np.eye(4).tolist(),'T_base_from_world':np.eye(4).tolist()}
        now = time.time(); packet = {'timestamp_unix':now,'stationary':True,'tcp_frame':'tool0','actual_TCP_pose':pose}
        result,report = read_robot_packet(packet,calibration,now)
        np.testing.assert_allclose(result,np.linalg.inv(tcp),atol=1e-8)
        for change in ({'timestamp_unix':now-10},{'stationary':False},{'tcp_frame':'different'}):
            with self.assertRaises(ValueError): read_robot_packet(dict(packet,**change),calibration,now)

    def test_ur_bridge_requires_stopped_dwell_and_resets_after_motion(self):
        from scripts.ur3_pose_bridge import packet_from_state
        pose = [.1,.2,.3,0,0,0]; speed = [0]*6
        packet,since = packet_from_state(pose,speed,100.,'tool0',None)
        self.assertFalse(packet['stationary'])
        packet,since = packet_from_state(pose,speed,100.6,'tool0',since)
        self.assertTrue(packet['stationary'])
        packet,since = packet_from_state(pose,[.02,0,0,0,0,0],100.7,'tool0',since)
        self.assertFalse(packet['stationary']); self.assertIsNone(since)
        packet,since = packet_from_state(pose,speed,100.8,'tool0',since)
        self.assertFalse(packet['stationary'])

    def test_capture_quality_recommends_missing_arc_and_distinguishes_elevation(self):
        from transparent3d.quality import capture_quality
        quality = capture_quality([orbit_pose(a) for a in np.linspace(0,2*np.pi,24,endpoint=False)],.1)
        self.assertTrue(quality['azimuth_coverage_adequate'])
        self.assertFalse(quality['multiple_elevations'])
        self.assertAlmostEqual(quality['max_azimuth_gap_deg'],15,places=4)
        quality = capture_quality([orbit_pose(0),orbit_pose(.1)],.1)
        self.assertGreater(quality['max_azimuth_gap_deg'],350)


if __name__ == '__main__': unittest.main()
