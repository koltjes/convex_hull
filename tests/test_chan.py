"""Tests for chans_algorithm in src/chan.py."""

from __future__ import annotations

import math
import random

import pytest

from chan import Point3D, chans_algorithm
from bruteforce_degenerate import DegenerateBruteforce3D
from bruteforce_degenerate import Point3D as BFPoint3D

_bf = DegenerateBruteforce3D()


def _make_tetra():
    return [Point3D(0.0, 0.0, 0.0), Point3D(1.0, 0.0, 0.0), Point3D(0.0, 1.0, 0.0), Point3D(0.0, 0.0, 1.0)]


def _points_on_sphere_cls(P, n: int, *, seed=None):
    rng = random.Random(seed)
    result = []
    while len(result) < n:
        x, y, z = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
        r = math.sqrt(x * x + y * y + z * z)
        if r > 1e-10:
            result.append(P(x / r, y / r, z / r))
    return result


def _points_on_sphere(n: int, *, seed=None):
    return _points_on_sphere_cls(Point3D, n, seed=seed)


def _bf_points_on_sphere(n: int, *, seed=None):
    return _points_on_sphere_cls(BFPoint3D, n, seed=seed)


def _transform(pts, sx, sy, sz, tx, ty, tz):
    return [Point3D(p.x * sx + tx, p.y * sy + ty, p.z * sz + tz) for p in pts]


def _unique_faces(mesh):
    return list({id(f): f for f in mesh.face_map.values()}.values())


def assert_mesh_closed(mesh):
    for key, edge in mesh.edge_map.items():
        assert edge.symmetric is not None, f"Edge {key} has no symmetric"


def _signed_volume(a, b, c, d):
    ab = (b.x - a.x, b.y - a.y, b.z - a.z)
    ac = (c.x - a.x, c.y - a.y, c.z - a.z)
    ad = (d.x - a.x, d.y - a.y, d.z - a.z)
    cross = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    return cross[0] * ad[0] + cross[1] * ad[1] + cross[2] * ad[2]


def assert_all_faces_supporting(points, mesh):
    for face in _unique_faces(mesh):
        verts = face.get_vertices()
        if len(verts) < 3:
            continue
        a, b, c = verts[0], verts[1], verts[2]
        values = [_signed_volume(a, b, c, p) for p in points]
        ok = all(v >= -1e-9 for v in values) or all(v <= 1e-9 for v in values)
        assert ok, f"Face {face} is not a supporting plane"


def assert_normals_outward(points, mesh):
    n = len(points)
    cx = sum(p.x for p in points) / n
    cy = sum(p.y for p in points) / n
    cz = sum(p.z for p in points) / n
    for face in _unique_faces(mesh):
        normal = face.normal
        if normal is None:
            continue
        verts = face.get_vertices()
        if not verts:
            continue
        anchor = verts[0]
        dot = (
            normal.x * (anchor.x - cx)
            + normal.y * (anchor.y - cy)
            + normal.z * (anchor.z - cz)
        )
        assert dot > 0.0, f"Face normal does not point outward (dot={dot:.6g})"


def hull_vertex_coords_from_mesh(mesh):
    return frozenset(
        (v.x, v.y, v.z) for face in _unique_faces(mesh) for v in face.get_vertices()
    )


def hull_vertex_coords_from_bruteforce(bf_result):
    return frozenset(
        (bf_result.points[i].x, bf_result.points[i].y, bf_result.points[i].z)
        for i in bf_result.vertex_indices
    )


def test_tetrahedron_vertex_count():
    mesh = chans_algorithm(_make_tetra())
    assert len(mesh.vertex_neighbors) == 4


def test_tetrahedron_face_count():
    mesh = chans_algorithm(_make_tetra())
    assert len(_unique_faces(mesh)) == 4


def test_tetrahedron_half_edge_count():
    mesh = chans_algorithm(_make_tetra())
    assert len(mesh.edge_map) == 12


def test_tetrahedron_all_faces_triangular():
    mesh = chans_algorithm(_make_tetra())
    for face in _unique_faces(mesh):
        assert len(face.get_vertices()) == 3


def test_tetrahedron_all_half_edges_have_symmetric():
    mesh = chans_algorithm(_make_tetra())
    assert_mesh_closed(mesh)


def test_tetrahedron_normals_outward():
    tetra = _make_tetra()
    mesh = chans_algorithm(tetra)
    assert_normals_outward(tetra, mesh)


@pytest.mark.parametrize("n", [5, 8, 15, 16, 17, 32])
def test_points_on_sphere_closed_mesh(n):
    pts = _points_on_sphere(n, seed=1000 + n)
    mesh = chans_algorithm(pts)
    assert_mesh_closed(mesh)
    assert_all_faces_supporting(pts, mesh)


@pytest.mark.parametrize("n", [5, 8, 15])
def test_points_on_sphere_matches_bruteforce(n):
    pts = _points_on_sphere(n, seed=2000 + n)
    bf_pts = _bf_points_on_sphere(n, seed=2000 + n)
    mesh = chans_algorithm(pts)
    bf_result = _bf.compute(bf_pts)
    assert hull_vertex_coords_from_mesh(mesh) == hull_vertex_coords_from_bruteforce(bf_result)


def test_input_order_all_produce_same_vertex_set():
    pts = _points_on_sphere(20, seed=42)
    reversed_pts = list(reversed(pts))
    shuffled = list(pts)
    random.Random(123).shuffle(shuffled)

    verts_orig = hull_vertex_coords_from_mesh(chans_algorithm(pts))
    verts_rev = hull_vertex_coords_from_mesh(chans_algorithm(reversed_pts))
    verts_shuf = hull_vertex_coords_from_mesh(chans_algorithm(shuffled))

    assert verts_orig == verts_rev
    assert verts_orig == verts_shuf


def test_input_order_reversed_closed_mesh():
    pts = list(reversed(_points_on_sphere(20, seed=42)))
    mesh = chans_algorithm(pts)
    assert_mesh_closed(mesh)
    assert_all_faces_supporting(pts, mesh)


def test_input_order_shuffled_closed_mesh():
    pts = _points_on_sphere(20, seed=42)
    random.Random(123).shuffle(pts)
    mesh = chans_algorithm(pts)
    assert_mesh_closed(mesh)
    assert_all_faces_supporting(pts, mesh)


@pytest.mark.parametrize(
    "sx,sy,sz,tx,ty,tz",
    [
        (1.0, 1.0, 1.0, 100.0, -50.0, 25.0),
        (10.0, 0.5, 3.0, -1000.0, 2000.0, -3000.0),
        (1e-3, 2e-3, 3e-3, 0.0, 0.0, 0.0),
        (1e3, 2e3, 3e3, -1e6, 1e6, -1e6),
    ],
    ids=["shift", "scale-shift", "tiny-scale", "large-scale-shift"],
)
def test_scale_translate_produces_valid_hull(sx, sy, sz, tx, ty, tz):
    pts = _transform(_points_on_sphere(16, seed=77), sx, sy, sz, tx, ty, tz)
    mesh = chans_algorithm(pts)
    assert_mesh_closed(mesh)
    max_coord = max(max(abs(p.x), abs(p.y), abs(p.z)) for p in pts)
    if max_coord < 1e5:
        assert_all_faces_supporting(pts, mesh)


@pytest.mark.parametrize("n", [4, 5, 8, 17, 32])
def test_euler_characteristic(n):
    pts = _points_on_sphere(n, seed=200 + n)
    mesh = chans_algorithm(pts)
    v = len(mesh.vertex_neighbors)
    e = len(mesh.edge_map) // 2
    f = len(_unique_faces(mesh))
    assert v - e + f == 2, f"Euler: V={v} E={e} F={f}"
    assert f == 2 * v - 4, f"F={f} != 2V-4={2*v-4}"
    assert e == 3 * v - 6, f"E={e} != 3V-6={3*v-6}"


def test_each_face_is_supporting_plane():
    pts = _points_on_sphere(24, seed=123)
    mesh = chans_algorithm(pts)
    assert_all_faces_supporting(pts, mesh)


def test_coplanar_input_fails():
    pts = [
        Point3D(0, 0, 0), Point3D(1, 0, 0), Point3D(0, 1, 0),
        Point3D(1, 1, 0), Point3D(0.5, 0.5, 0),
    ]
    with pytest.raises(Exception):
        chans_algorithm(pts)


def test_collinear_input_fails():
    pts = [Point3D(i, 0, 0) for i in range(6)]
    with pytest.raises(Exception):
        chans_algorithm(pts)