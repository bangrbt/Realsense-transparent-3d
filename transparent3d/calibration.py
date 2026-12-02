"""Metric ArUco board, PnP/RANSAC and reprojection checks for robot vision."""
import cv2
import numpy as np


def align_empty_board(background, reference_pose, current_pose, K, distortion=None):
    """Register the empty board by its plane homography; keep the room static.

    H = K [r1 r2 t]. Only the current A4 sheet footprint is replaced, because
    the fixed camera's surrounding room does not rotate with the board.
    """
    distortion = np.asarray(distortion if distortion is not None else [0.]*5, np.float64)
    reference = np.asarray(reference_pose); current = np.asarray(current_pose)
    before = K@reference[:3, [0, 1, 3]]
    after = K@current[:3, [0, 1, 3]]
    if abs(np.linalg.det(before)) < 1e-10:
        raise ValueError('Bảng gần như nhìn cạnh, không đủ ổn định để đăng ký nền.')
    h, w = background.shape[:2]
    undistorted = cv2.undistort(background, K, distortion) if np.any(distortion) else background
    warped = cv2.warpPerspective(undistorted, after@np.linalg.inv(before), (w, h),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    corners = np.array([[-.105, -.1485, 0], [.105, -.1485, 0], [.105, .1485, 0], [-.105, .1485, 0]])
    camera = corners@current[:3, :3].T+current[:3, 3]
    if (camera[:, 2] <= .01).any(): raise ValueError('Bảng nằm sau camera.')
    pixels = camera[:, :2]/camera[:, 2:]@K[:2, :2].T+K[:2, 2]
    region = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(region, np.rint(pixels).astype(np.int32), 255)
    result = undistorted.copy(); result[region > 0] = warped[region > 0]
    if np.any(distortion):
        y, x = np.indices((h, w), np.float32)
        grid = cv2.undistortPoints(np.stack((x, y), -1).reshape(-1, 1, 2), K, distortion, P=K).reshape(h, w, 2)
        result = cv2.remap(result, grid[:, :, 0], grid[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return result


class RingBoard:
    def __init__(self, options):
        self.options = options
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, cv2.aruco.DetectorParameters())
        self.corners = {}
        columns, rows = options.get('columns', 5), options.get('rows', 7)
        if columns*rows > 50:
            raise ValueError('Bảng DICT_4X4_50 có tối đa 50 ID.')
        side = float(options.get('marker_size_m', .028)); gap = float(options.get('gap_m', .008))
        if side <= 0 or gap <= 0:
            raise ValueError('Kích thước marker và khoảng cách phải dương, theo mét.')
        for row in range(rows):
            for column in range(columns):
                if 1 <= column < columns-1 and 2 <= row < rows-2:
                    continue
                x = (column-(columns-1)/2)*(side+gap)
                y = ((rows-1)/2-row)*(side+gap)
                half = side/2
                self.corners[row*columns+column] = np.array([[x-half, y+half, 0], [x+half, y+half, 0],
                                                            [x+half, y-half, 0], [x-half, y-half, 0]], np.float32)

    def sheet(self, dpi=300):
        ratio = dpi/.0254
        h, w = round(.297*ratio), round(.210*ratio)
        image = np.full((h, w), 255, np.uint8)
        marker_size = round(self.options.get('marker_size_m', .028)*ratio)
        for index, corners in self.corners.items():
            x = round(w/2+corners[0, 0]*ratio); y = round(h/2-corners[0, 1]*ratio)
            if x < 0 or y < 0 or x+marker_size > w or y+marker_size > h:
                raise ValueError('Bảng vượt khổ A4, giảm kích thước hoặc số marker.')
            image[y:y+marker_size, x:x+marker_size] = cv2.aruco.generateImageMarker(self.dictionary, index, marker_size)
        y = h-100; x = round(w/2-.05*ratio)
        cv2.line(image, (x, y), (round(x+.1*ratio), y), 0, 4)
        cv2.putText(image, '100 mm - Print at 100% / Actual size', (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, .8, 0, 2)
        return image

    def estimate(self, image, K, distortion=None):
        distortion = np.asarray(distortion if distortion is not None else [0.]*5, np.float64)
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        overlay = image.copy()
        if ids is None:
            return None, {'reason': 'Không thấy ArUco', 'markers': 0}, overlay
        cv2.aruco.drawDetectedMarkers(overlay, corners, ids)
        pairs = [(self.corners[int(i)], c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners) if int(i) in self.corners]
        if len(pairs) < self.options.get('min_markers', 4):
            return None, {'reason': 'Chưa đủ marker', 'markers': len(pairs)}, overlay
        world = np.concatenate([p[0] for p in pairs]); pixels = np.concatenate([p[1] for p in pairs])
        success, rotation, translation, inliers = cv2.solvePnPRansac(world, pixels, K, distortion,
                                                                   iterationsCount=150, reprojectionError=3.,
                                                                   confidence=.999, flags=cv2.SOLVEPNP_ITERATIVE)
        if not success or inliers is None or len(inliers) < 8:
            return None, {'reason': 'PnP không ổn định', 'markers': len(pairs)}, overlay
        selected = inliers.ravel()
        supported_markers = int(np.count_nonzero(np.bincount(selected//4, minlength=len(pairs)) >= 3))
        if supported_markers < self.options.get('min_markers', 4) or len(selected) < .6*len(world):
            return None, {'reason': 'Nhiều marker không nhất quán; kiểm tra đúng bảng và kích thước in',
                          'markers': len(pairs), 'inlier_markers': supported_markers}, overlay
        success, rotation, translation = cv2.solvePnP(world[selected], pixels[selected], K, distortion,
                                                     rotation, translation, True, cv2.SOLVEPNP_ITERATIVE)
        uv, _ = cv2.projectPoints(world[selected], rotation, translation, K, distortion)
        error = float(np.linalg.norm(uv.reshape(-1, 2)-pixels[selected], axis=1).mean())
        report = {'markers': len(pairs), 'inlier_corners': len(inliers), 'reprojection_px': error}
        if not success or error > self.options.get('max_reprojection_px', 2.5):
            return None, dict(report, reason='Sai số chiếu lại lớn'), overlay
        pose = np.eye(4); pose[:3, :3] = cv2.Rodrigues(rotation)[0]; pose[:3, 3] = translation.ravel()
        if (world@pose[:3, :3].T+pose[:3, 3])[:, 2].min() <= .01:
            return None, dict(report, reason='Bảng nằm sau camera'), overlay
        cv2.drawFrameAxes(overlay, K, distortion, rotation, translation, .05)
        return pose, report, overlay
