import unittest
import numpy as np
from transparent3d.mesh_preview import OrthographicPreview


class MeshPreviewTests(unittest.TestCase):
    def test_intersecting_surfaces_show_the_nearest_face_per_pixel(self):
        # Two overlapping planes: the tilted plane is behind on the left and
        # in front on the right. A triangle-average painter cannot express this.
        rotation=np.array([[1.,0,0],[0,.35,-.94],[0,.94,.35]])
        xy=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
        rear=np.c_[xy,np.zeros(4)];tilted=np.c_[xy,.8*xy[:,0]]
        vertices=np.vstack((rear,tilted))@np.linalg.inv(rotation).T
        faces=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
        preview=OrthographicPreview(vertices,faces);image=preview.render(200,200,0.)
        np.testing.assert_allclose(image[100,60],[90,190,225],atol=1)
        self.assertLess(int(image[100,140,2]),210)
        self.assertGreater(int(image[100,140,2]),170)
        np.testing.assert_array_equal(image[0,0],[23,32,44])
        np.testing.assert_array_equal(preview.vertices,vertices);np.testing.assert_array_equal(preview.faces,faces)

    def test_invalid_mesh_and_projection_are_rejected(self):
        vertices=np.array([[0.,0,0],[1.,0,0],[0,1.,0]]);faces=np.array([[0,1,2]])
        for points,triangles in [(vertices*np.nan,faces),(vertices,np.array([[0,1,3]])),(vertices,np.empty((0,3),int))]:
            with self.assertRaises(ValueError):OrthographicPreview(points,triangles)
        preview=OrthographicPreview(vertices,faces)
        with self.assertRaises(ValueError):preview.render(0,100,0.)
        with self.assertRaises(ValueError):preview.render(100,100,float('nan'))


if __name__=='__main__':unittest.main()
