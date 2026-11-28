"""MATLAB-Style Scientific 3D OpenGL Figure Viewport (Parula Surf, Colorbar, 3D Axes Box)."""

from __future__ import annotations

import ctypes
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPen,
    QWheelEvent,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from OpenGL.GL import (
    GL_AMBIENT,
    GL_AMBIENT_AND_DIFFUSE,
    GL_ARRAY_BUFFER,
    GL_BLEND,
    GL_COLOR_ARRAY,
    GL_COLOR_BUFFER_BIT,
    GL_COLOR_MATERIAL,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_DIFFUSE,
    GL_ELEMENT_ARRAY_BUFFER,
    GL_FILL,
    GL_FLOAT,
    GL_FRONT_AND_BACK,
    GL_LIGHT0,
    GL_LIGHT1,
    GL_LIGHTING,
    GL_LIGHT_MODEL_TWO_SIDE,
    GL_LINE,
    GL_LINES,
    GL_LINE_SMOOTH,
    GL_MODELVIEW,
    GL_NORMALIZE,
    GL_NORMAL_ARRAY,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_POINTS,
    GL_POINT_SMOOTH,
    GL_POLYGON_OFFSET_FILL,
    GL_POSITION,
    GL_PROJECTION,
    GL_SHININESS,
    GL_SMOOTH,
    GL_SPECULAR,
    GL_SRC_ALPHA,
    GL_STATIC_DRAW,
    GL_TRIANGLES,
    GL_UNSIGNED_INT,
    GL_VERTEX_ARRAY,
    glBegin,
    glBindBuffer,
    glBlendFunc,
    glBufferData,
    glClear,
    glClearColor,
    glColor3f,
    glColor4f,
    glColorMaterial,
    glColorPointer,
    glDeleteBuffers,
    glDisable,
    glDisableClientState,
    glDrawArrays,
    glDrawElements,
    glEnable,
    glEnableClientState,
    glEnd,
    glGenBuffers,
    glLightModelf,
    glLightfv,
    glLineWidth,
    glLoadIdentity,
    glLoadMatrixf,
    glMaterialf,
    glMaterialfv,
    glMatrixMode,
    glNormalPointer,
    glPointSize,
    glPolygonMode,
    glPolygonOffset,
    glShadeModel,
    glVertex3f,
    glVertexPointer,
    glViewport,
)


# Authentic MATLAB Parula colormap control stops (t in [0, 1] -> RGB in [0, 1])
_PARULA_STOPS = np.array(
    [
        [0.00, 0.208, 0.165, 0.529],
        [0.20, 0.059, 0.361, 0.867],
        [0.42, 0.071, 0.565, 0.553],
        [0.65, 0.388, 0.745, 0.475],
        [0.84, 0.906, 0.741, 0.235],
        [1.00, 0.976, 0.984, 0.055],
    ],
    dtype=np.float32,
)


def map_parula_colors(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map 1D float array to (N, 3) float32 MATLAB parula RGB colors."""
    span = max(vmax - vmin, 1e-5)
    t = np.clip((values - vmin) / span, 0.0, 1.0)
    r = np.interp(t, _PARULA_STOPS[:, 0], _PARULA_STOPS[:, 1])
    g = np.interp(t, _PARULA_STOPS[:, 0], _PARULA_STOPS[:, 2])
    b = np.interp(t, _PARULA_STOPS[:, 0], _PARULA_STOPS[:, 3])
    return np.ascontiguousarray(np.column_stack([r, g, b]), dtype=np.float32)


def _perspective_matrix(fov_y_deg: float, aspect: float, z_near: float, z_far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (z_far + z_near) / (z_near - z_far)
    m[2, 3] = (2.0 * z_far * z_near) / (z_near - z_far)
    m[3, 2] = -1.0
    return m.T


class GL3DViewport(QOpenGLWidget):
    """
    MATLAB-Style 3D Scientific Figure Viewport:
      - Modes: 'parula_surf' (MATLAB surf + mesh lines + colorbar), 'solid_shaded',
        'textured_rgb', 'point_cloud'
      - White background, 3D calibrated metric coordinate box (cm), tick labels & colorbar.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(520, 400)

        self.yaw_deg: float = -38.0
        self.pitch_deg: float = 25.0
        self.distance: float = 0.36
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.target = np.array([0.0, 0.0, 0.075], dtype=np.float32)

        self._last_mouse_pos = QPoint()
        self.render_mode: str = "parula_surf"
        self.show_axes_box: bool = True
        self.show_scene_overlay: bool = False

        self._verts: Optional[np.ndarray] = None
        self._normals: Optional[np.ndarray] = None
        self._vcolors_rgb: Optional[np.ndarray] = None
        self._vcolors_parula: Optional[np.ndarray] = None
        self._tris: Optional[np.ndarray] = None
        self._wire_tris: Optional[np.ndarray] = None

        self._pcd_pts: Optional[np.ndarray] = None
        self._pcd_cols: Optional[np.ndarray] = None
        self._scene_rest_pts: Optional[np.ndarray] = None
        self._scene_rest_cols: Optional[np.ndarray] = None
        self._scene_raw_pts: Optional[np.ndarray] = None
        self._scene_raw_cols: Optional[np.ndarray] = None

        # GPU VBO handles (uploaded once per model, zero CPU->GPU transfer during orbit!)
        self._vbo_dirty: bool = False
        self._vbos: Dict[str, int] = {}
        self._tris_count: int = 0
        self._wire_tris_count: int = 0
        self._pcd_count: int = 0
        self._scene_rest_count: int = 0
        self._scene_raw_count: int = 0

        self.z_min_cm: float = 0.0
        self.z_max_cm: float = 15.0
        self.xy_bound_m: float = 0.06
        self.z_bound_m: float = 0.16

        self.num_vertices: int = 0
        self.num_faces: int = 0
        self.height_cm: float = 0.0
        self.diameter_cm: float = 0.0
        self.model_title: str = "Figure 1: Chưa có dữ liệu 3D"

        self._hud_widget = _MatlabFigureOverlay(self)
        self._hud_widget.setGeometry(self.rect())

    @staticmethod
    def _extract_pcd_arrays(
        pcd: Optional[o3d.geometry.PointCloud], max_pts: int = 220000
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if pcd is None or len(pcd.points) == 0:
            return None, None
        pts = np.asarray(pcd.points)
        if len(pts) > max_pts:
            idx = np.random.default_rng(0).choice(len(pts), size=max_pts, replace=False)
            pts = pts[idx]
            cols = np.asarray(pcd.colors)[idx] if pcd.has_colors() else None
        else:
            cols = np.asarray(pcd.colors) if pcd.has_colors() else None

        pts_f = np.ascontiguousarray(pts, dtype=np.float32)
        if cols is not None and len(cols) == len(pts):
            cols_f = np.ascontiguousarray(cols, dtype=np.float32)
        else:
            cols_f = map_parula_colors(pts[:, 2] * 100.0, 0.0, 15.0)
        return pts_f, cols_f

    def set_geometry_data(
        self,
        mesh: Optional[o3d.geometry.TriangleMesh] = None,
        pcd: Optional[o3d.geometry.PointCloud] = None,
        scene_pcd_restored: Optional[o3d.geometry.PointCloud] = None,
        scene_pcd_raw: Optional[o3d.geometry.PointCloud] = None,
        height_cm: float = 0.0,
        diameter_cm: float = 0.0,
        title: str = "",
        auto_fit: bool = True,
    ) -> None:
        if mesh is not None and len(mesh.vertices) > 0:
            if not mesh.has_vertex_normals():
                mesh.compute_vertex_normals()
            self._verts = np.ascontiguousarray(np.asarray(mesh.vertices), dtype=np.float32)
            self._normals = np.ascontiguousarray(np.asarray(mesh.vertex_normals), dtype=np.float32)
            self._tris = np.ascontiguousarray(np.asarray(mesh.triangles), dtype=np.uint32)

            # Decimate wireframe overlay if mesh > 12k triangles so lines stay crisp like MATLAB surf
            if len(self._tris) > 10000:
                step = max(1, len(self._tris) // 8000)
                self._wire_tris = np.ascontiguousarray(self._tris[::step], dtype=np.uint32)
            else:
                self._wire_tris = self._tris

            z_vals_cm = self._verts[:, 2] * 100.0
            self.z_min_cm = float(np.min(z_vals_cm))
            self.z_max_cm = max(float(np.max(z_vals_cm)), self.z_min_cm + 1.0)
            self._vcolors_parula = map_parula_colors(z_vals_cm, self.z_min_cm, self.z_max_cm)

            if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(mesh.vertices):
                self._vcolors_rgb = np.ascontiguousarray(np.asarray(mesh.vertex_colors), dtype=np.float32)
            else:
                self._vcolors_rgb = self._vcolors_parula

            self.num_vertices = len(self._verts)
            self.num_faces = len(self._tris)

            max_xy = float(np.max(np.abs(self._verts[:, :2])))
            self.xy_bound_m = max(math.ceil(max_xy * 100.0 + 1.0) / 100.0, 0.05)
            self.z_bound_m = max(math.ceil(self.z_max_cm + 1.0) / 100.0, 0.10)

            if height_cm <= 0.0:
                height_cm = self.z_max_cm - self.z_min_cm
            if diameter_cm <= 0.0:
                diameter_cm = float(np.percentile(np.hypot(self._verts[:, 0], self._verts[:, 1]), 95)) * 200.0
        else:
            self._verts = None
            self._normals = None
            self._tris = None
            self._wire_tris = None
            self._vcolors_rgb = None
            self._vcolors_parula = None
            self.num_vertices = 0
            self.num_faces = 0

        self._pcd_pts, self._pcd_cols = self._extract_pcd_arrays(pcd, max_pts=180000)
        self._scene_rest_pts, self._scene_rest_cols = self._extract_pcd_arrays(
            scene_pcd_restored, max_pts=240000
        )
        self._scene_raw_pts, self._scene_raw_cols = self._extract_pcd_arrays(
            scene_pcd_raw, max_pts=240000
        )

        if self._verts is None and self._pcd_pts is not None:
            self.num_vertices = len(self._pcd_pts)
            self.num_faces = 0
            if self.render_mode not in ("point_cloud", "scene_point_cloud", "raw_scene_point_cloud"):
                self.render_mode = "point_cloud"

        self.height_cm = height_cm
        self.diameter_cm = diameter_cm
        if title:
            self.model_title = title
        self._vbo_dirty = True

        if auto_fit:
            self.reset_camera_view()
        else:
            self.update()

    def clear_geometry(self) -> None:
        self._verts = None
        self._normals = None
        self._tris = None
        self._wire_tris = None
        self._pcd_pts = None
        self._pcd_cols = None
        self._scene_rest_pts = None
        self._scene_rest_cols = None
        self._scene_raw_pts = None
        self._scene_raw_cols = None
        self._vbo_dirty = True
        self.num_vertices = 0
        self.num_faces = 0
        self.height_cm = 0.0
        self.diameter_cm = 0.0
        self.model_title = "Figure 1: Chưa có dữ liệu 3D"
        self.update()

    def _sync_gpu_vbos(self) -> None:
        if not self._vbo_dirty:
            return
        if self._vbos:
            glDeleteBuffers(len(self._vbos), list(self._vbos.values()))
            self._vbos.clear()

        def _make_buf(target: int, arr: np.ndarray) -> int:
            bid = int(glGenBuffers(1))
            glBindBuffer(target, bid)
            glBufferData(target, arr.nbytes, arr, GL_STATIC_DRAW)
            glBindBuffer(target, 0)
            return bid

        if self._verts is not None and self._normals is not None and self._tris is not None:
            self._vbos["verts"] = _make_buf(GL_ARRAY_BUFFER, self._verts)
            self._vbos["normals"] = _make_buf(GL_ARRAY_BUFFER, self._normals)
            self._vbos["tris"] = _make_buf(GL_ELEMENT_ARRAY_BUFFER, self._tris)
            self._tris_count = int(self._tris.size)
            if self._vcolors_parula is not None:
                self._vbos["col_parula"] = _make_buf(GL_ARRAY_BUFFER, self._vcolors_parula)
            if self._vcolors_rgb is not None:
                self._vbos["col_rgb"] = _make_buf(GL_ARRAY_BUFFER, self._vcolors_rgb)
            if self._wire_tris is not None:
                self._vbos["wire_tris"] = _make_buf(GL_ELEMENT_ARRAY_BUFFER, self._wire_tris)
                self._wire_tris_count = int(self._wire_tris.size)

        if self._pcd_pts is not None and self._pcd_cols is not None:
            self._vbos["pcd_pts"] = _make_buf(GL_ARRAY_BUFFER, self._pcd_pts)
            self._vbos["pcd_cols"] = _make_buf(GL_ARRAY_BUFFER, self._pcd_cols)
            self._pcd_count = int(len(self._pcd_pts))
        else:
            self._pcd_count = 0

        if self._scene_rest_pts is not None and self._scene_rest_cols is not None:
            self._vbos["scene_rest_pts"] = _make_buf(GL_ARRAY_BUFFER, self._scene_rest_pts)
            self._vbos["scene_rest_cols"] = _make_buf(GL_ARRAY_BUFFER, self._scene_rest_cols)
            self._scene_rest_count = int(len(self._scene_rest_pts))
        else:
            self._scene_rest_count = 0

        if self._scene_raw_pts is not None and self._scene_raw_cols is not None:
            self._vbos["scene_raw_pts"] = _make_buf(GL_ARRAY_BUFFER, self._scene_raw_pts)
            self._vbos["scene_raw_cols"] = _make_buf(GL_ARRAY_BUFFER, self._scene_raw_cols)
            self._scene_raw_count = int(len(self._scene_raw_pts))
        else:
            self._scene_raw_count = 0

        self._vbo_dirty = False

    def set_render_mode(self, mode: str) -> None:
        prev_scene = self.render_mode in ("scene_point_cloud", "raw_scene_point_cloud")
        now_scene = mode in ("scene_point_cloud", "raw_scene_point_cloud")
        self.render_mode = mode
        if prev_scene != now_scene:
            self.reset_camera_view()
        else:
            self.update()

    def set_show_scene_overlay(self, enabled: bool) -> None:
        self.show_scene_overlay = bool(enabled)
        if enabled and self.distance < 0.65:
            self.distance = 0.92
        self.update()

    def reset_camera_view(self) -> None:
        is_scene_mode = self.render_mode in ("scene_point_cloud", "raw_scene_point_cloud")
        if is_scene_mode and (self._scene_rest_pts is not None or self._scene_raw_pts is not None):
            self.target = np.array([0.0, 0.0, max(0.06, 0.45 * self.z_bound_m)], dtype=np.float32)
            self.distance = 0.98
        elif self._verts is not None and len(self._verts) > 0:
            self.target = np.array([0.0, 0.0, 0.5 * self.z_bound_m], dtype=np.float32)
            extent = math.hypot(2.0 * self.xy_bound_m, self.z_bound_m)
            base_d = float(np.clip(extent * 1.55, 0.20, 2.20))
            self.distance = max(base_d, 0.90) if self.show_scene_overlay else base_d
        elif self._pcd_pts is not None and len(self._pcd_pts) > 0:
            vmin = np.percentile(self._pcd_pts, 5, axis=0)
            vmax = np.percentile(self._pcd_pts, 95, axis=0)
            self.target = (0.5 * (vmin + vmax)).astype(np.float32)
            self.distance = float(np.clip(np.linalg.norm(vmax - vmin) * 1.5, 0.20, 2.40))
        else:
            self.target = np.array([0.0, 0.0, 0.075], dtype=np.float32)
            self.distance = 0.36
        self.yaw_deg = -38.0
        self.pitch_deg = 25.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()

    def set_preset_view(self, preset: str) -> None:
        self.pan_x = 0.0
        self.pan_y = 0.0
        if preset == "front":
            self.yaw_deg = -90.0
            self.pitch_deg = 8.0
        elif preset == "top":
            self.yaw_deg = 0.0
            self.pitch_deg = 86.0
        else:
            self.reset_camera_view()
            return
        self.update()

    def initializeGL(self) -> None:
        glClearColor(1.0, 1.0, 1.0, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_NORMALIZE)
        glShadeModel(GL_SMOOTH)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_LINE_SMOOTH)
        glEnable(GL_POINT_SMOOTH)

        glLightModelf(GL_LIGHT_MODEL_TWO_SIDE, 1.0)
        glEnable(GL_LIGHT0)
        glEnable(GL_LIGHT1)

        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.38, 0.38, 0.40, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.72, 0.72, 0.74, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [0.22, 0.22, 0.24, 1.0])

        glLightfv(GL_LIGHT1, GL_AMBIENT, [0.05, 0.05, 0.05, 1.0])
        glLightfv(GL_LIGHT1, GL_DIFFUSE, [0.28, 0.28, 0.30, 1.0])
        glLightfv(GL_LIGHT1, GL_SPECULAR, [0.05, 0.05, 0.05, 1.0])

    def resizeGL(self, w: int, h: int) -> None:
        dpr = self.devicePixelRatioF()
        glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))
        self._hud_widget.setGeometry(0, 0, w, h)

    def _build_camera_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (proj_row, view_row, view_col_gl, eye_world)."""
        w = max(1, self.width() - 68)  # Leave clean margin on right for MATLAB Colorbar
        h = max(1, self.height())
        aspect = float(self.width()) / float(h)
        proj_col = _perspective_matrix(36.0, aspect, 0.02, 12.0)
        proj_row = proj_col.T

        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)

        cam_dir = np.array([cp * cy, cp * sy, sp], dtype=np.float32)
        forward = -cam_dir
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(forward, world_up)
        r_norm = float(np.linalg.norm(right))
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32) if r_norm < 1e-5 else right / r_norm
        up = np.cross(right, forward)
        up /= np.linalg.norm(up)

        # Slight horizontal shift left so centered 3D plot + right colorbar stays balanced
        center = self.target - (self.pan_x - 0.012) * right + self.pan_y * up
        eye = center + self.distance * cam_dir

        R = np.vstack([right, up, -forward])
        view_row = np.eye(4, dtype=np.float32)
        view_row[:3, :3] = R
        view_row[:3, 3] = -(R @ eye)
        return proj_row, view_row, view_row.T, eye

    def project_world_to_screen(
        self, pts_world: np.ndarray, proj_row: np.ndarray, view_row: np.ndarray
    ) -> np.ndarray:
        """Project (K, 3) world coordinates to (K, 3) [x_px, y_px, clip_w]."""
        w, h = float(self.width()), float(self.height())
        pts_h = np.hstack([pts_world, np.ones((len(pts_world), 1), dtype=np.float32)])
        clip = (pts_h @ view_row.T) @ proj_row.T
        cw = np.maximum(clip[:, 3:4], 1e-5)
        ndc = clip[:, :3] / cw
        sx = (ndc[:, 0] * 0.5 + 0.5) * w
        sy = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * h
        return np.column_stack([sx, sy, clip[:, 3]])

    def paintGL(self) -> None:
        glClearColor(1.0, 1.0, 1.0, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glEnable(GL_DEPTH_TEST)

        proj_row, _, view_col, eye = self._build_camera_matrices()

        glMatrixMode(GL_PROJECTION)
        glLoadMatrixf(proj_row.T)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glLightfv(GL_LIGHT0, GL_POSITION, [0.35, 0.55, 1.0, 0.0])
        glLightfv(GL_LIGHT1, GL_POSITION, [-0.60, -0.30, 0.50, 0.0])
        glLoadMatrixf(view_col)
        self._sync_gpu_vbos()

        if self.show_axes_box:
            self._draw_matlab_axes_box(eye)

        mode = self.render_mode
        if mode == "scene_point_cloud" and "scene_rest_pts" in self._vbos:
            self._draw_vbo_cloud("scene_rest_pts", "scene_rest_cols", self._scene_rest_count, pt_size=2.3)
        elif mode == "raw_scene_point_cloud" and "scene_raw_pts" in self._vbos:
            self._draw_vbo_cloud("scene_raw_pts", "scene_raw_cols", self._scene_raw_count, pt_size=2.3)
        elif mode == "point_cloud" and "pcd_pts" in self._vbos:
            if self.show_scene_overlay and "scene_rest_pts" in self._vbos:
                self._draw_vbo_cloud("scene_rest_pts", "scene_rest_cols", self._scene_rest_count, pt_size=2.1)
            else:
                self._draw_vbo_cloud("pcd_pts", "pcd_cols", self._pcd_count, pt_size=2.5)
        elif "verts" in self._vbos and "tris" in self._vbos:
            if self.show_scene_overlay and "scene_rest_pts" in self._vbos:
                self._draw_vbo_cloud("scene_rest_pts", "scene_rest_cols", self._scene_rest_count, pt_size=2.0)
            self._draw_mesh(mode)
        elif "pcd_pts" in self._vbos:
            self._draw_vbo_cloud("pcd_pts", "pcd_cols", self._pcd_count, pt_size=2.5)

        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glDisable(GL_LIGHTING)

    def update(self) -> None:  # type: ignore[override]
        super().update()
        if hasattr(self, "_hud_widget"):
            self._hud_widget.update()

    def _draw_matlab_axes_box(self, eye: np.ndarray) -> None:
        """Draw authentic MATLAB 3D coordinate box (floor + 2 back walls with grid lines)."""
        glDisable(GL_LIGHTING)
        glDisable(GL_COLOR_MATERIAL)

        r = self.xy_bound_m
        zmax = self.z_bound_m
        step_xy = 0.02
        step_z = 0.02

        # Determine which X and Y walls are on the back side away from camera eye
        bx = -r if eye[0] >= 0 else r
        by = -r if eye[1] >= 0 else r

        glLineWidth(1.0)
        glBegin(GL_LINES)
        glColor4f(0.84, 0.86, 0.89, 1.0)

        n_xy = int(round(r / step_xy))
        n_z = max(2, int(round(zmax / step_z)))

        # 1. Floor grid (Z = 0)
        for i in range(-n_xy, n_xy + 1):
            v = np.clip(i * step_xy, -r, r)
            glVertex3f(v, -r, 0.0)
            glVertex3f(v, r, 0.0)
            glVertex3f(-r, v, 0.0)
            glVertex3f(r, v, 0.0)

        # 2. Back wall X = bx
        for i in range(-n_xy, n_xy + 1):
            vy = np.clip(i * step_xy, -r, r)
            glVertex3f(bx, vy, 0.0)
            glVertex3f(bx, vy, zmax)
        for k in range(0, n_z + 1):
            vz = min(k * step_z, zmax)
            glVertex3f(bx, -r, vz)
            glVertex3f(bx, r, vz)

        # 3. Back wall Y = by
        for i in range(-n_xy, n_xy + 1):
            vx = np.clip(i * step_xy, -r, r)
            glVertex3f(vx, by, 0.0)
            glVertex3f(vx, by, zmax)
        for k in range(0, n_z + 1):
            vz = min(k * step_z, zmax)
            glVertex3f(-r, by, vz)
            glVertex3f(r, by, vz)
        glEnd()

        # Crisp dark MATLAB axis border lines along outer edges
        glLineWidth(1.3)
        glBegin(GL_LINES)
        glColor4f(0.20, 0.22, 0.25, 1.0)
        fx = -bx
        fy = -by
        # Floor front edges
        glVertex3f(-r, fy, 0.0)
        glVertex3f(r, fy, 0.0)
        glVertex3f(fx, -r, 0.0)
        glVertex3f(fx, r, 0.0)
        # Vertical Z axis on left-back corner
        glVertex3f(bx, fy, 0.0)
        glVertex3f(bx, fy, zmax)
        glEnd()

    def _draw_mesh(self, mode: str) -> None:
        glEnable(GL_LIGHTING)
        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [0.18, 0.18, 0.20, 1.0])
        glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 42.0)

        glEnableClientState(GL_VERTEX_ARRAY)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbos["verts"])
        glVertexPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))

        glEnableClientState(GL_NORMAL_ARRAY)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbos["normals"])
        glNormalPointer(GL_FLOAT, 0, ctypes.c_void_p(0))

        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

        has_col_buf = False
        if mode == "parula_surf" and "col_parula" in self._vbos:
            glEnableClientState(GL_COLOR_ARRAY)
            glBindBuffer(GL_ARRAY_BUFFER, self._vbos["col_parula"])
            glColorPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
            has_col_buf = True
        elif mode == "textured_rgb" and "col_rgb" in self._vbos:
            glEnableClientState(GL_COLOR_ARRAY)
            glBindBuffer(GL_ARRAY_BUFFER, self._vbos["col_rgb"])
            glColorPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
            has_col_buf = True
        else:
            glColor3f(0.16, 0.50, 0.78)

        draw_edges = mode in ("parula_surf", "wireframe")
        if draw_edges:
            glEnable(GL_POLYGON_OFFSET_FILL)
            glPolygonOffset(1.2, 1.2)

        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._vbos["tris"])
        glDrawElements(GL_TRIANGLES, self._tris_count, GL_UNSIGNED_INT, ctypes.c_void_p(0))

        if has_col_buf:
            glDisableClientState(GL_COLOR_ARRAY)

        if draw_edges and "wire_tris" in self._vbos:
            glDisable(GL_POLYGON_OFFSET_FILL)
            glDisable(GL_LIGHTING)
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            glLineWidth(0.65)
            alpha = 0.24 if mode == "parula_surf" else 0.55
            glColor4f(0.08, 0.10, 0.14, alpha)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._vbos["wire_tris"])
            glDrawElements(GL_TRIANGLES, self._wire_tris_count, GL_UNSIGNED_INT, ctypes.c_void_p(0))
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glDisableClientState(GL_NORMAL_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)
        glDisable(GL_COLOR_MATERIAL)
        glDisable(GL_LIGHTING)

    def _draw_vbo_cloud(self, pts_key: str, cols_key: str, count: int, pt_size: float = 2.4) -> None:
        if count <= 0 or pts_key not in self._vbos or cols_key not in self._vbos:
            return
        glDisable(GL_LIGHTING)
        glPointSize(pt_size)
        glEnableClientState(GL_VERTEX_ARRAY)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbos[pts_key])
        glVertexPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))

        glEnableClientState(GL_COLOR_ARRAY)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbos[cols_key])
        glColorPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))

        glDrawArrays(GL_POINTS, 0, count)

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glDisableClientState(GL_COLOR_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_mouse_pos = event.position().toPoint()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        dx = pos.x() - self._last_mouse_pos.x()
        dy = pos.y() - self._last_mouse_pos.y()
        self._last_mouse_pos = pos

        buttons = event.buttons()
        if buttons & Qt.LeftButton:
            self.yaw_deg = (self.yaw_deg - dx * 0.45) % 360.0
            self.pitch_deg = float(np.clip(self.pitch_deg + dy * 0.45, -85.0, 88.0))
            self.update()
        elif (buttons & Qt.RightButton) or (buttons & Qt.MiddleButton):
            scale = self.distance * 0.0016
            self.pan_x += dx * scale
            self.pan_y += dy * scale
            self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        factor = 0.88 if delta > 0 else 1.14
        self.distance = float(np.clip(self.distance * factor, 0.10, 3.50))
        self.update()


class _MatlabFigureOverlay(QWidget):
    """Crisp MATLAB Figure Annotations: 3D Axis Ticks, Colorbar, and Technical Readout."""

    def __init__(self, viewport: GL3DViewport) -> None:
        super().__init__(viewport)
        self._vp = viewport
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def paintEvent(self, event) -> None:
        vp = self._vp
        w, h = self.width(), self.height()
        proj_row, view_row, _, eye = vp._build_camera_matrices()

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # 1. Figure Title (top-center Studio style, Arial Regular)
        painter.setFont(QFont("Arial", 10, QFont.Weight.Normal))
        painter.setPen(QColor(30, 41, 59))
        painter.drawText(QRect(0, 8, w - 60, 22), Qt.AlignCenter, vp.model_title)

        # 2. 3D Axis Tick Labels & X/Y/Z (cm) Labels
        if vp.show_axes_box:
            r = vp.xy_bound_m
            zmax = vp.z_bound_m
            bx = -r if eye[0] >= 0 else r
            by = -r if eye[1] >= 0 else r
            fx, fy = -bx, -by

            painter.setFont(QFont("Arial", 8, QFont.Weight.Normal))
            painter.setPen(QColor(71, 85, 105))

            # Z ticks along vertical axis (bx, fy, z)
            z_ticks = np.linspace(0.0, zmax, 5)
            z_pts = np.column_stack([np.full_like(z_ticks, bx), np.full_like(z_ticks, fy), z_ticks]).astype(np.float32)
            z_scr = vp.project_world_to_screen(z_pts, proj_row, view_row)
            for val, (sx, sy, cw) in zip(z_ticks, z_scr):
                if cw > 0.05 and 10 < sx < w - 80 and 15 < sy < h - 15:
                    painter.drawText(int(sx) - 34, int(sy) + 4, f"{val*100:.0f}")

            # X ticks along front floor edge (x, fy, 0)
            x_ticks = np.array([-r, 0.0, r], dtype=np.float32)
            x_pts = np.column_stack([x_ticks, np.full_like(x_ticks, fy), np.zeros_like(x_ticks)])
            x_scr = vp.project_world_to_screen(x_pts, proj_row, view_row)
            for val, (sx, sy, cw) in zip(x_ticks, x_scr):
                if cw > 0.05 and 15 < sx < w - 80 and 15 < sy < h - 10:
                    painter.drawText(int(sx) - 10, int(sy) + 15, f"{val*100:.0f}")

            # Y ticks along side floor edge (fx, y, 0)
            y_ticks = np.array([-r, 0.0, r], dtype=np.float32)
            y_pts = np.column_stack([np.full_like(y_ticks, fx), y_ticks, np.zeros_like(y_ticks)])
            y_scr = vp.project_world_to_screen(y_pts, proj_row, view_row)
            for val, (sx, sy, cw) in zip(y_ticks, y_scr):
                if cw > 0.05 and 15 < sx < w - 80 and 15 < sy < h - 10:
                    painter.drawText(int(sx) + 6, int(sy) + 14, f"{val*100:.0f}")

            # Axis titles: X (cm), Y (cm), Z (cm)
            painter.setFont(QFont("Arial", 9, QFont.Weight.Normal))
            painter.setPen(QColor(30, 41, 59))
            lbl_pts = np.array(
                [
                    [0.0, fy * 1.22, 0.0],
                    [fx * 1.22, 0.0, 0.0],
                    [bx * 1.18, fy * 1.18, 0.52 * zmax],
                ],
                dtype=np.float32,
            )
            lbl_scr = vp.project_world_to_screen(lbl_pts, proj_row, view_row)
            for txt, (sx, sy, cw) in zip(["X (cm)", "Y (cm)", "Z (cm)"], lbl_scr):
                if cw > 0.05 and 15 < sx < w - 85 and 15 < sy < h - 12:
                    painter.drawText(int(sx) - 18, int(sy) + 4, txt)

        # 3. MATLAB Vertical Parula Colorbar on Right Side
        if vp.render_mode == "parula_surf":
            cb_w = 16
            cb_x = w - 64
            cb_y = int(h * 0.14)
            cb_h = int(h * 0.70)

            grad = QLinearGradient(cb_x, cb_y + cb_h, cb_x, cb_y)
            for stop_t, r_c, g_c, b_c in _PARULA_STOPS:
                grad.setColorAt(
                    float(stop_t),
                    QColor(int(r_c * 255), int(g_c * 255), int(b_c * 255)),
                )
            painter.fillRect(cb_x, cb_y, cb_w, cb_h, grad)
            painter.setPen(QPen(QColor(71, 85, 105), 1.0))
            painter.drawRect(cb_x, cb_y, cb_w, cb_h)

            painter.setFont(QFont("Arial", 8, QFont.Weight.Normal))
            for k in range(6):
                frac = k / 5.0
                ty = int(cb_y + cb_h * (1.0 - frac))
                val_cm = vp.z_min_cm + frac * (vp.z_max_cm - vp.z_min_cm)
                painter.drawLine(cb_x + cb_w - 3, ty, cb_x + cb_w, ty)
                painter.drawText(cb_x + cb_w + 5, ty + 4, f"{val_cm:.1f}")

            painter.setFont(QFont("Arial", 8, QFont.Weight.Normal))
            painter.drawText(cb_x - 4, cb_y - 7, "Z (cm)")

        # 4. Compact Technical Status Line at Bottom-Left (Arial Regular)
        painter.setFont(QFont("Arial", 9, QFont.Weight.Normal))
        painter.setPen(QColor(71, 85, 105))
        if vp.render_mode == "scene_point_cloud":
            geom_txt = f"Điểm ảnh chụp (Đã khôi phục): {vp._scene_rest_count:,}"
        elif vp.render_mode == "raw_scene_point_cloud":
            geom_txt = f"Điểm ảnh chụp (Thô gốc Cam): {vp._scene_raw_count:,}"
        elif vp.render_mode == "point_cloud":
            geom_txt = f"Điểm vật 3D: {vp._pcd_count:,}"
        else:
            geom_txt = f"Đỉnh: {vp.num_vertices:,}   |   Mặt lưới: {vp.num_faces:,}"

        painter.drawText(
            14,
            h - 10,
            f"{geom_txt}   |   "
            f"Cao = {vp.height_cm:.2f} cm   |   Đường kính = {vp.diameter_cm:.2f} cm   |   "
            f"Góc nhìn: Az {vp.yaw_deg:.0f}°, El {vp.pitch_deg:.0f}°",
        )
        painter.end()
