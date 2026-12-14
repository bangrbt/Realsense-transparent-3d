"""Local surface regularity, without an object template or symmetry assumption."""
import torch
import torch.nn.functional as F


def adjacent_face_pairs(faces):
    """Pairs sharing an edge; boundary/nonmanifold edges are not paired."""
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = edges.sort(dim=1).values
    face_ids = torch.arange(len(faces), device=faces.device).repeat(3)
    keys = edges[:, 0] * (faces.max() + 1) + edges[:, 1]
    keys, order = keys.sort()
    same = keys[1:] == keys[:-1]
    # Exclude all occurrences of edges used by more than two faces.
    repeated = torch.zeros_like(same)
    repeated[1:] |= same[1:] & same[:-1]
    repeated[:-1] |= same[1:] & same[:-1]
    ids = torch.nonzero(same & ~repeated).flatten()
    return torch.stack((face_ids[order[ids]], face_ids[order[ids + 1]]), dim=1)


def normal_consistency(vertices, faces, pairs=None):
    if not len(faces):
        return vertices.sum() * 0
    pairs = adjacent_face_pairs(faces) if pairs is None else pairs
    if not len(pairs):
        return vertices.sum() * 0
    triangles = vertices[faces]
    normals = F.normalize(torch.linalg.cross(triangles[:, 1] - triangles[:, 0],
                                            triangles[:, 2] - triangles[:, 0]), dim=1, eps=1e-12)
    return (1 - (normals[pairs[:, 0]] * normals[pairs[:, 1]]).sum(1).clamp(-1, 1)).mean()
