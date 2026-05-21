"""Tests for DegenerateBruteforce3D"""

from __future__ import annotations

import pytest

from bruteforce_degenerate import (
    DegenerateBruteforce3D,
    Point3D,
    UnsupportedAffineDimensionError,
)

_algo = DegenerateBruteforce3D()


def _p(x: float, y: float, z: float) -> Point3D:
    return Point3D(x, y, z)


def unit_cube_exact() -> list[Point3D]:
    return [
        _p(0, 0, 0), _p(1, 0, 0), _p(1, 1, 0), _p(0, 1, 0),
        _p(0, 0, 1), _p(1, 0, 1), _p(1, 1, 1), _p(0, 1, 1),
    ]


def cube_with_face_centers() -> list[Point3D]:
    return [
        *unit_cube_exact(),
        _p(0.5, 0.5, 0.0), _p(0.5, 0.5, 1.0),
        _p(0.5, 0.0, 0.5), _p(0.5, 1.0, 0.5),
        _p(0.0, 0.5, 0.5), _p(1.0, 0.5, 0.5),
    ]


def cube_with_edge_midpoints() -> list[Point3D]:
    return [
        *unit_cube_exact(),
        _p(0.5, 0.0, 0.0), _p(1.0, 0.5, 0.0), _p(0.5, 1.0, 0.0), _p(0.0, 0.5, 0.0),
    ]


def cube_with_duplicate_vertices() -> list[Point3D]:
    cube = unit_cube_exact()
    return [*cube, cube[0], cube[1], cube[7]]


def tetrahedron_with_edge_points() -> list[Point3D]:
    return [
        _p(0, 0, 0), _p(1, 0, 0), _p(0, 1, 0), _p(0, 0, 1),
        _p(0.5, 0, 0), _p(0, 0.5, 0), _p(0, 0, 0.5),
    ]


def coplanar_square_with_center() -> list[Point3D]:
    return [
        _p(0, 0, 0), _p(1, 0, 0), _p(1, 1, 0), _p(0, 1, 0),
        _p(0.5, 0.5, 0),
    ]


def coplanar_square_with_edge_points() -> list[Point3D]:
    return [
        _p(0, 0, 0), _p(1, 0, 0), _p(1, 1, 0), _p(0, 1, 0),
        _p(0.5, 0, 0), _p(1, 0.5, 0),
    ]


def coplanar_y0_mixed() -> list[Point3D]:
    return [
        _p(0, 0, 0),    # 0 - interior
        _p(0, 0, 1),    # 1 - interior
        _p(1, 0, 0),    # 2 - hull vertex
        _p(1, 0, 1),    # 3 - interior
        _p(2, 0, 4),    # 4 - hull vertex
        _p(-1, 0, -1),  # 5 - hull vertex
        _p(-2, 0, 0),   # 6 - hull vertex
    ]


def collinear_points() -> list[Point3D]:
    return [_p(0, 0, 0), _p(1, 0, 0), _p(2, 0, 0), _p(3, 0, 0)]


def repeated_single_point() -> list[Point3D]:
    return [_p(0, 0, 0), _p(0, 0, 0), _p(0, 0, 0), _p(0, 0, 0)]


def validate_topology(result) -> None:
    edges = result.oriented_edges
    n = len(edges)
    for i, e in enumerate(edges):
        assert e.twin_id is not None, f"Half-edge {i} has no twin"
        tid = e.twin_id
        assert 0 <= tid < n, f"Half-edge {i} twin_id={tid} out of range [0, {n})"
        twin = edges[tid]
        assert twin.twin_id == i, (
            f"Half-edge {i} twin ({tid}) does not point back: twin.twin_id={twin.twin_id}"
        )
        assert twin.tail == e.head and twin.head == e.tail, (
            f"Half-edge {i} ({e.tail}->{e.head}) and twin {tid} "
            f"({twin.tail}->{twin.head}) are not antiparallel"
        )


def assert_points_inside_or_on_hull(result, tol: float = 1e-10) -> None:
    for fi, face in enumerate(result.faces):
        anchor = result.points[face.vertex_indices[0]]
        n = face.normal
        for pi, pt in enumerate(result.points):
            dist = n.x * (pt.x - anchor.x) + n.y * (pt.y - anchor.y) + n.z * (pt.z - anchor.z)
            assert dist <= tol, (
                f"Point {pi} is outside face {fi} (signed dist={dist:.6g} > tol={tol})"
            )


def assert_normals_outward(result, tol: float = 1e-10) -> None:
    hull_pts = [result.points[i] for i in result.vertex_indices]
    n = len(hull_pts)
    cx = sum(p.x for p in hull_pts) / n
    cy = sum(p.y for p in hull_pts) / n
    cz = sum(p.z for p in hull_pts) / n
    for fi, face in enumerate(result.faces):
        anchor = result.points[face.vertex_indices[0]]
        nm = face.normal
        dist = nm.x * (cx - anchor.x) + nm.y * (cy - anchor.y) + nm.z * (cz - anchor.z)
        assert dist < tol, (
            f"Face {fi} normal does not point outward: dist from centroid={dist:.6g}"
        )


def assert_euler_characteristic(result) -> None:
    v = len(result.vertex_indices)
    e = len(result.oriented_edges) // 2
    f = len(result.faces)
    assert v - e + f == 2, f"Euler: V={v} E={e} F={f}, V-E+F={v-e+f} != 2"


def canonical_face_vertices(result) -> frozenset:
    face_set = set()
    for face in result.faces:
        coords = tuple(sorted(
            (result.points[i].x, result.points[i].y, result.points[i].z)
            for i in face.vertex_indices
        ))
        face_set.add(coords)
    return frozenset(face_set)


def check_all_invariants(result) -> None:
    validate_topology(result)
    assert_euler_characteristic(result)
    assert_normals_outward(result)
    assert_points_inside_or_on_hull(result)


def check_all_degenerate_hull_invariants(result) -> None:
    validate_topology(result)
    assert_euler_characteristic(result)
    assert_points_inside_or_on_hull(result)
    if len(result.faces) != 2:
        assert_normals_outward(result)


def test_unit_cube_has_six_quad_faces() -> None:
    result = _algo.compute(unit_cube_exact())
    assert len(result.vertex_indices) == 8
    assert len(result.faces) == 6
    assert sorted(len(f.vertex_indices) for f in result.faces) == [4, 4, 4, 4, 4, 4]
    assert len(result.oriented_edges) == 24
    validate_topology(result)
    check_all_invariants(result)


def test_cube_with_face_centers_excludes_centers() -> None:
    result = _algo.compute(cube_with_face_centers())
    assert len(result.vertex_indices) == 8
    assert len(result.faces) == 6
    assert set(result.vertex_indices) == set(range(8))
    validate_topology(result)
    check_all_invariants(result)


def test_cube_with_edge_midpoints_excludes_midpoints() -> None:
    result = _algo.compute(cube_with_edge_midpoints())
    assert len(result.vertex_indices) == 8
    assert len(result.faces) == 6
    assert set(result.vertex_indices) == set(range(8))
    validate_topology(result)
    check_all_invariants(result)


def test_cube_with_duplicate_vertices() -> None:
    result = _algo.compute(cube_with_duplicate_vertices())
    assert len(result.vertex_indices) == 8
    assert len(result.faces) == 6
    assert set(result.vertex_indices) == set(range(8))
    validate_topology(result)
    check_all_invariants(result)


def test_tetrahedron_with_edge_points_excludes_edge_points() -> None:
    result = _algo.compute(tetrahedron_with_edge_points())
    assert len(result.vertex_indices) == 4
    assert len(result.faces) == 4
    assert sorted(len(f.vertex_indices) for f in result.faces) == [3, 3, 3, 3]
    assert set(result.vertex_indices) == {0, 1, 2, 3}
    validate_topology(result)
    check_all_invariants(result)


def test_coplanar_square_has_two_faces() -> None:
    points = [_p(0, 0, 0), _p(1, 0, 0), _p(1, 1, 0), _p(0, 1, 0)]
    result = _algo.compute(points)
    assert len(result.faces) == 2
    assert len(result.vertex_indices) == 4
    validate_topology(result)
    check_all_degenerate_hull_invariants(result)


def test_coplanar_square_with_center_excludes_center() -> None:
    result = _algo.compute(coplanar_square_with_center())
    assert 4 not in result.vertex_indices
    assert len(result.vertex_indices) == 4
    check_all_degenerate_hull_invariants(result)


def test_coplanar_square_with_edge_points_excludes_edge_points() -> None:
    result = _algo.compute(coplanar_square_with_edge_points())
    assert set(result.vertex_indices) == {0, 1, 2, 3}
    check_all_degenerate_hull_invariants(result)


def test_coplanar_y0_expected_hull_vertices() -> None:
    result = _algo.compute(coplanar_y0_mixed())
    assert set(result.vertex_indices) == {2, 4, 5, 6}
    check_all_degenerate_hull_invariants(result)


def test_coplanar_with_duplicates_uses_representatives() -> None:
    points = [
        _p(0, 0, 0), _p(1, 0, 0), _p(1, 1, 0), _p(0, 1, 0),
        _p(0, 0, 0), _p(1, 1, 0),
    ]
    result = _algo.compute(points)
    assert set(result.vertex_indices) == {0, 1, 2, 3}
    check_all_degenerate_hull_invariants(result)


def test_collinear_input_raises() -> None:
    with pytest.raises(UnsupportedAffineDimensionError, match="affine dimension 1"):
        _algo.compute(collinear_points())


def test_repeated_single_point_raises() -> None:
    with pytest.raises(UnsupportedAffineDimensionError, match="affine dimension 0"):
        _algo.compute(repeated_single_point())