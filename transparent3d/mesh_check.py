"""Self-intersection and closedness tests that do not raise false alarms.

Open3D's ``is_self_intersecting`` compares every pair of triangles, so its time
grows with the square of their number, and it also reports pairs that do not
touch (checked with rational arithmetic, see docs/RAY_FIT.md). ``is_watertight``
calls it, so a false alarm there turns a closed mesh into an "open" one.

Here a hash grid proposes pairs whose boxes overlap; signs of tetrahedron
volumes decide in float64, and exact integer arithmetic decides whenever
rounding could change a sign.
"""
import hashlib

import numpy as np

# Generous multiple of the float64 rounding error of a 3x3 determinant.
ROUNDING = 64*np.finfo(np.float64).eps
# One reconstruction asks about the same surface several times.
_ANSWERS, _ANSWERS_KEPT = {}, 32


def _box_pairs(low, high, cell, budget=4_000_000):
    """Yield index pairs with overlapping boxes, each pair once."""
    first, last = np.floor(low/cell).astype(np.int64), np.floor(high/cell).astype(np.int64)
    origin = first.min(0); first -= origin; last -= origin
    span = last-first+1
    count = span.prod(1)
    owner = np.repeat(np.arange(len(low)), count)
    step = np.arange(len(owner))-np.repeat(np.cumsum(count)-count, count)
    sx, sy = span[owner, 0], span[owner, 1]
    cells = first[owner]+np.column_stack((step % sx, step//sx % sy, step//(sx*sy)))
    size = last.max(0)+1
    key = (cells[:, 2]*size[1]+cells[:, 1])*size[0]+cells[:, 0]
    order = np.argsort(key, kind='stable')
    key, owner, cells = key[order], owner[order], cells[order]
    ends = np.searchsorted(key, key, side='right')
    ahead = ends-np.arange(len(key))-1
    total = np.cumsum(ahead)
    start = 0
    while start < len(key):
        stop = max(start+1, int(np.searchsorted(total, (total[start-1] if start else 0)+budget, side='right')))
        rows = np.arange(start, stop)
        a = np.repeat(rows, ahead[rows])
        b = a+1+np.arange(len(a))-np.repeat(np.cumsum(ahead[rows])-ahead[rows], ahead[rows])
        i, j = owner[a], owner[b]
        # Report a pair only in the first cell that both boxes cover.
        keep = (cells[a] == np.maximum(first[i], first[j])).all(1)
        keep[keep] = ((low[i[keep]] <= high[j[keep]]) & (low[j[keep]] <= high[i[keep]])).all(1)
        yield i[keep], j[keep]
        start = stop


def _side(a, b, c, d, size):
    """Sign of det(b-a, c-a, d-a); 2 marks a value rounding could flip.

    `size` is the largest coordinate, which sets the error of the differences.
    """
    u, v, w = b-a, c-a, d-a
    value = np.einsum('ij,ij->i', u, np.cross(v, w))
    lengths = [np.sqrt(np.einsum('ij,ij->i', e, e)) for e in (u, v, w)]
    bound = ROUNDING*(lengths[0]*lengths[1]*lengths[2]
                      + size*(lengths[0]*lengths[1]+lengths[1]*lengths[2]+lengths[0]*lengths[2]))
    return np.where(np.abs(value) <= bound, 2, np.sign(value)).astype(np.int8)


def _integers(points):
    """Every float is an integer times a power of two; one shared scale keeps signs."""
    mantissa, exponent = np.frexp(points)
    lowest = int(exponent[mantissa != 0].min(initial=2000))
    whole = (mantissa*2.**53).astype(np.int64).ravel().tolist()
    shift = np.where(mantissa != 0, exponent-lowest, 0).ravel().tolist()
    return np.array([m << e for m, e in zip(whole, shift)]+[None], object)[:-1].reshape(points.shape).tolist()


def _exact_side(a, b, c, d):
    u, v, w = [[x-y for x, y in zip(p, a)] for p in (b, c, d)]
    value = (u[0]*(v[1]*w[2]-v[2]*w[1])-u[1]*(v[0]*w[2]-v[2]*w[0])+u[2]*(v[0]*w[1]-v[1]*w[0]))
    return (value > 0)-(value < 0)


def _segment_hits(p, q, triangle):
    """Exact: does segment pq meet the triangle? Coplanar segments: no."""
    s, t = _exact_side(*triangle, p), _exact_side(*triangle, q)
    if s == t:
        return False
    turns = [_exact_side(p, q, triangle[k], triangle[(k+1) % 3]) for k in range(3)]
    return min(turns) >= 0 or max(turns) <= 0


def _coplanar_overlap(first, second):
    """Exact overlap of two triangles in one plane, seen along the safest axis."""
    u, v = [[x-y for x, y in zip(first[k], first[0])] for k in (1, 2)]
    normal = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
    axis = max(range(3), key=lambda k: abs(normal[k]))
    if normal[axis] == 0:
        return False
    flat = [[[x for k, x in enumerate(p) if k != axis] for p in t] for t in (first, second)]

    def separated(one, other):
        area = (one[1][0]-one[0][0])*(one[2][1]-one[0][1])-(one[1][1]-one[0][1])*(one[2][0]-one[0][0])
        for k in range(3):
            a, b = one[k], one[(k+1) % 3]
            if all(((b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]))*area <= 0 for p in other):
                return True
        return False
    return not separated(*flat) and not separated(*flat[::-1])


def _exact_pair(first, second, shared):
    """Exact test of two triangles; `shared` pairs their common corner."""
    a, b = _integers(np.stack((first, second)))
    if all(_exact_side(*a, p) == 0 for p in b):
        return _coplanar_overlap(a, b)
    if shared is not None:
        # Only the edges opposite the common corner can cross the other face.
        i, j = shared
        return _segment_hits(a[(i+1) % 3], a[(i+2) % 3], b) or _segment_hits(b[(j+1) % 3], b[(j+2) % 3], a)
    return any(_segment_hits(s[k], s[(k+1) % 3], t) for s, t in ((a, b), (b, a)) for k in range(3))


def _separated(one, other, corner_one, corner_other):
    """True where a line in the plane of `one`, along one edge, parts the two.

    This settles flat regions (cut top and bottom) without exact numbers.
    A common corner may lie on the line itself.
    """
    origin = one[:, :1]
    p, q = one-origin, other-origin
    normal = np.cross(p[:, 1], p[:, 2])
    slack = ROUNDING*np.maximum(np.abs(p).max((1, 2)), np.abs(q).max((1, 2)))
    apart = np.zeros(len(one), bool)
    for k in range(3):
        n = (k+1) % 3
        axis = np.cross(p[:, n]-p[:, k], normal)
        length = np.linalg.norm(axis, axis=1)
        axis = axis/np.maximum(length, 1e-300)[:, None]
        reach = np.einsum('ijk,ik->ij', p, axis).max(1)
        beyond = np.einsum('ijk,ik->ij', q, axis) > (reach+slack)[:, None]
        on_edge = corner_other & (corner_one[:, k] | corner_one[:, n])[:, None]
        apart |= (length > 0) & (beyond | on_edge).all(1)
    return apart


def self_intersecting_pairs(vertices, faces, limit=None):
    """Triangle pairs that meet away from a common corner or edge.

    Pairs sharing an edge are skipped: they can only overlap by folding flat.
    """
    vertices, faces = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    if len(faces) < 2:
        return np.empty((0, 2), int)
    corners, size = vertices[faces], float(np.abs(vertices).max())
    low, high = corners.min(1), corners.max(1)
    cell = max(float(np.quantile((high-low).max(1), .9)), 1e-12)
    # Very long triangles would fill thousands of cells of a fine grid.
    cell = max(cell, float((high-low).max())/32)
    found = []
    for i, j in _box_pairs(low, high, cell):
        same = faces[i][:, :, None] == faces[j][:, None, :]
        common = same.sum((1, 2))
        keep = common < 2
        i, j, same, common = i[keep], j[keep], same[keep], common[keep]
        if not len(i):
            continue
        a, b = corners[i], corners[j]
        # Reject when one triangle lies strictly on one side of the other's plane.
        # The common corner lies in both planes, so it is left out of the vote.
        apart = np.zeros(len(i), bool)
        for one, other, touching in ((a, b, same.any(1)), (b, a, same.any(2))):
            sides = np.column_stack([_side(one[:, 0], one[:, 1], one[:, 2], other[:, k], size) for k in range(3)])
            apart |= ((sides == 1) | touching).all(1) | ((sides == -1) | touching).all(1)
        i, j, same, common, a, b = [x[~apart] for x in (i, j, same, common, a, b)]
        if not len(i):
            continue
        # Definite answers in float64: some edge of one clearly crosses the
        # other, or every edge clearly misses.
        hit, unsure = np.zeros(len(i), bool), np.zeros(len(i), bool)
        for one, other, touching in ((a, b, same.any(2)), (b, a, same.any(1))):
            for k in range(3):
                n = (k+1) % 3
                p, q = one[:, k], one[:, n]
                s, t = [_side(other[:, 0], other[:, 1], other[:, 2], x, size) for x in (p, q)]
                turn = np.column_stack([_side(p, q, other[:, m], other[:, (m+1) % 3], size) for m in range(3)])
                usable = ~(touching[:, k] | touching[:, n])
                misses = ((s == t) & (s != 2)) | ((turn == 1).any(1) & (turn == -1).any(1))
                crosses = (s*t == -1) & ((turn == 1).all(1) | (turn == -1).all(1))
                hit |= usable & crosses
                unsure |= usable & ~misses & ~crosses
        unsure &= ~hit
        rows = np.flatnonzero(unsure)
        first, second = same[rows].any(2), same[rows].any(1)
        unsure[rows] = ~(_separated(a[rows], b[rows], first, second) | _separated(b[rows], a[rows], second, first))
        for row in np.flatnonzero(unsure):
            shared = tuple(np.argwhere(same[row])[0]) if common[row] else None
            hit[row] = _exact_pair(a[row], b[row], shared)
        found.append(np.column_stack((i[hit], j[hit])))
        if limit and sum(map(len, found)) >= limit:
            break
    return np.concatenate(found) if found else np.empty((0, 2), int)


def is_self_intersecting(mesh):
    vertices, faces = np.ascontiguousarray(mesh.vertices, np.float64), np.ascontiguousarray(mesh.triangles, np.int64)
    key = hashlib.blake2b(vertices.tobytes()+faces.tobytes()).digest()
    if key not in _ANSWERS:
        answer = len(self_intersecting_pairs(vertices, faces, limit=1)) > 0
        while len(_ANSWERS) >= _ANSWERS_KEPT:
            _ANSWERS.pop(next(iter(_ANSWERS)), None)
        _ANSWERS[key] = answer
        return answer
    return _ANSWERS[key]


def is_watertight(mesh):
    """Every edge has two faces, every corner one fan, and no face crosses another."""
    return topology(mesh)[0]


def topology(mesh):
    """(closed, self-intersecting) with one intersection search for both."""
    crossing = is_self_intersecting(mesh)
    closed = bool(len(mesh.triangles) and not crossing and mesh.is_edge_manifold(allow_boundary_edges=False)
                  and mesh.is_vertex_manifold())
    return closed, crossing
