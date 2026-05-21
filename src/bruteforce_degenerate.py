from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from fractions import Fraction
from itertools import combinations
from typing import Any


@dataclass(frozen=True)
class Vector3D:
    x: float
    y: float
    z: float

    def __add__(self, other: Vector3D) -> Vector3D:
        return Vector3D(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vector3D) -> Vector3D:
        return Vector3D(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> Vector3D:
        return Vector3D(self.x * scalar, self.y * scalar, self.z * scalar)

    def __neg__(self) -> Vector3D:
        return Vector3D(-self.x, -self.y, -self.z)

    def dot(self, other: Vector3D) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vector3D) -> Vector3D:
        return Vector3D(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def norm(self) -> float:
        return math.sqrt(self.dot(self))

    def is_zero(self, tol: float = 0.0) -> bool:
        return self.norm() <= tol


@dataclass(frozen=True)
class Point3D:
    x: float
    y: float
    z: float

    def __add__(self, other: Vector3D) -> Point3D:
        return Point3D(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Point3D) -> Vector3D:
        return Vector3D(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> Point3D:
        return Point3D(self.x * scalar, self.y * scalar, self.z * scalar)

    def to_vector(self) -> Vector3D:
        return Vector3D(self.x, self.y, self.z)


@dataclass(frozen=True)
class Face3D:
    vertex_indices: tuple[int, ...]
    normal: Vector3D

    def __post_init__(self) -> None:
        if len(self.vertex_indices) < 3:
            raise ValueError(
                f"Face3D requires at least 3 vertices, got {len(self.vertex_indices)}."
            )
        if len(set(self.vertex_indices)) != len(self.vertex_indices):
            raise ValueError(
                f"Face3D vertex indices must be unique, got {self.vertex_indices}."
            )
        if self.normal.is_zero():
            raise ValueError("Face3D normal must be a non-zero vector.")


@dataclass(frozen=True)
class OrientedEdge:
    tail: int
    head: int
    face_id: int
    twin_id: int | None = field(default=None)


@dataclass(frozen=True)
class HullMetadata:
    algorithm: str
    seed: int | None = field(default=None)
    n_points_input: int = field(default=0)
    n_vertices_hull: int = field(default=0)
    n_faces: int = field(default=0)
    trace: Any = field(default=None)


@dataclass(frozen=True)
class HullResult3D:
    points: tuple[Point3D, ...]
    vertex_indices: frozenset[int]
    faces: tuple[Face3D, ...]
    oriented_edges: tuple[OrientedEdge, ...]
    metadata: HullMetadata


def as_fraction(value: float) -> Fraction:
    if not math.isfinite(value):
        raise ValueError(f"Point coordinate must be finite, got {value!r}")
    numerator, denominator = value.as_integer_ratio()
    return Fraction(numerator, denominator)


class Orientation(Enum):
    POSITIVE = auto()
    NEGATIVE = auto()
    COPLANAR = auto()


def orient3d_exact(a: Point3D, b: Point3D, c: Point3D, d: Point3D) -> Orientation:
    ax = as_fraction(a.x) - as_fraction(d.x)
    ay = as_fraction(a.y) - as_fraction(d.y)
    az = as_fraction(a.z) - as_fraction(d.z)
    bx = as_fraction(b.x) - as_fraction(d.x)
    by = as_fraction(b.y) - as_fraction(d.y)
    bz = as_fraction(b.z) - as_fraction(d.z)
    cx = as_fraction(c.x) - as_fraction(d.x)
    cy = as_fraction(c.y) - as_fraction(d.y)
    cz = as_fraction(c.z) - as_fraction(d.z)
    det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    if det == 0:
        return Orientation.COPLANAR
    return Orientation.POSITIVE if det > 0 else Orientation.NEGATIVE


@dataclass(frozen=True, order=True)
class PlaneKey:
    a: Fraction
    b: Fraction
    c: Fraction
    d: Fraction


def _normalize_plane_coefficients(
    a: Fraction,
    b: Fraction,
    c: Fraction,
    d: Fraction,
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    coefficients = (a, b, c, d)
    first_nonzero = next((coeff for coeff in coefficients if coeff != 0), None)
    if first_nonzero is None:
        raise ValueError("Cannot build a plane from collinear points.")
    scale = abs(first_nonzero)
    na, nb, nc, nd = a / scale, b / scale, c / scale, d / scale
    normalized = (na, nb, nc, nd)
    if normalized[next(i for i, v in enumerate(normalized) if v != 0)] < 0:
        return (-na, -nb, -nc, -nd)
    return na, nb, nc, nd


def canonical_plane_key(a: Point3D, b: Point3D, c: Point3D) -> PlaneKey:
    ax = as_fraction(a.x)
    ay = as_fraction(a.y)
    az = as_fraction(a.z)
    abx = as_fraction(b.x) - ax
    aby = as_fraction(b.y) - ay
    abz = as_fraction(b.z) - az
    acx = as_fraction(c.x) - ax
    acy = as_fraction(c.y) - ay
    acz = as_fraction(c.z) - az
    coeff_a = aby * acz - abz * acy
    coeff_b = abz * acx - abx * acz
    coeff_c = abx * acy - aby * acx
    if coeff_a == 0 and coeff_b == 0 and coeff_c == 0:
        raise ValueError("Cannot build a plane from collinear points.")
    coeff_d = -(coeff_a * ax + coeff_b * ay + coeff_c * az)
    return PlaneKey(*_normalize_plane_coefficients(coeff_a, coeff_b, coeff_c, coeff_d))


def point_lies_on_plane(point: Point3D, plane: PlaneKey) -> bool:
    x = as_fraction(point.x)
    y = as_fraction(point.y)
    z = as_fraction(point.z)
    return plane.a * x + plane.b * y + plane.c * z + plane.d == 0


@dataclass(frozen=True)
class DeduplicatedPoints:
    points: tuple[Point3D, ...]
    representative_indices: tuple[int, ...]
    original_to_unique: tuple[int, ...]


def deduplicate_points(points: Sequence[Point3D]) -> DeduplicatedPoints:
    for point in points:
        if not all(math.isfinite(coord) for coord in (point.x, point.y, point.z)):
            raise ValueError(f"Point coordinates must be finite, got {point!r}")
    seen: dict[tuple[float, float, float], int] = {}
    unique_points: list[Point3D] = []
    representative_indices: list[int] = []
    original_to_unique: list[int] = []
    for original_index, point in enumerate(points):
        key = (point.x, point.y, point.z)
        unique_index = seen.get(key)
        if unique_index is None:
            unique_index = len(unique_points)
            seen[key] = unique_index
            unique_points.append(point)
            representative_indices.append(original_index)
        original_to_unique.append(unique_index)
    return DeduplicatedPoints(
        points=tuple(unique_points),
        representative_indices=tuple(representative_indices),
        original_to_unique=tuple(original_to_unique),
    )


def _are_collinear_exact(a: Point3D, b: Point3D, c: Point3D) -> bool:
    abx = as_fraction(b.x) - as_fraction(a.x)
    aby = as_fraction(b.y) - as_fraction(a.y)
    abz = as_fraction(b.z) - as_fraction(a.z)
    acx = as_fraction(c.x) - as_fraction(a.x)
    acy = as_fraction(c.y) - as_fraction(a.y)
    acz = as_fraction(c.z) - as_fraction(a.z)
    cross_x = aby * acz - abz * acy
    cross_y = abz * acx - abx * acz
    cross_z = abx * acy - aby * acx
    return cross_x == 0 and cross_y == 0 and cross_z == 0


def _find_non_collinear_triple_in_unique(
    points: Sequence[Point3D],
) -> tuple[int, int, int] | None:
    if len(points) < 3:
        return None
    anchor = points[0]
    direction = points[1]
    for point_index in range(2, len(points)):
        if not _are_collinear_exact(anchor, direction, points[point_index]):
            return 0, 1, point_index
    return None


def find_non_collinear_triple(points: Sequence[Point3D]) -> tuple[int, int, int] | None:
    deduplicated = deduplicate_points(points)
    triple = _find_non_collinear_triple_in_unique(deduplicated.points)
    if triple is None:
        return None
    i, j, k = triple
    representatives = deduplicated.representative_indices
    return representatives[i], representatives[j], representatives[k]


def _find_non_coplanar_quadruple_in_unique(
    points: Sequence[Point3D],
) -> tuple[int, int, int, int] | None:
    if len(points) < 4:
        return None
    triple = _find_non_collinear_triple_in_unique(points)
    if triple is None:
        return None
    i, j, k = triple
    a, b, c = points[i], points[j], points[k]
    for point_index, point in enumerate(points):
        if point_index in triple:
            continue
        if orient3d_exact(a, b, c, point) != Orientation.COPLANAR:
            return i, j, k, point_index
    return None


def classify_affine_dimension(points: Sequence[Point3D]) -> int:
    deduplicated = deduplicate_points(points)
    unique_points = deduplicated.points
    if not unique_points:
        raise ValueError("Cannot classify affine dimension of an empty point set.")
    if len(unique_points) == 1:
        return 0
    if len(unique_points) == 2:
        return 1
    if _find_non_collinear_triple_in_unique(unique_points) is None:
        return 1
    if _find_non_coplanar_quadruple_in_unique(unique_points) is None:
        return 2
    return 3


@dataclass(frozen=True)
class PlaneBasis2D:
    plane: PlaneKey
    drop_axis: int
    axes: tuple[int, int]
    reverse_orientation: bool


def _point_axis_value(point: Point3D, axis: int) -> float:
    if axis == 0:
        return point.x
    if axis == 1:
        return point.y
    if axis == 2:
        return point.z
    raise ValueError(f"Axis must be 0, 1, or 2, got {axis}.")


def _orient2d_exact(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> Fraction:
    ax = as_fraction(a[0])
    ay = as_fraction(a[1])
    bx = as_fraction(b[0])
    by = as_fraction(b[1])
    cx = as_fraction(c[0])
    cy = as_fraction(c[1])
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def make_plane_basis(plane: PlaneKey) -> PlaneBasis2D:
    if plane.a == 0 and plane.b == 0 and plane.c == 0:
        raise ValueError("Plane normal must be non-zero.")
    abs_a = abs(plane.a)
    abs_b = abs(plane.b)
    abs_c = abs(plane.c)
    if abs_a >= abs_b and abs_a >= abs_c:
        return PlaneBasis2D(
            plane=plane, drop_axis=0, axes=(1, 2), reverse_orientation=plane.a < 0
        )
    if abs_b >= abs_c:
        return PlaneBasis2D(
            plane=plane, drop_axis=1, axes=(2, 0), reverse_orientation=plane.b < 0
        )
    return PlaneBasis2D(plane=plane, drop_axis=2, axes=(0, 1), reverse_orientation=plane.c < 0)


def project_points_to_plane(
    points: Sequence[Point3D],
    basis: PlaneBasis2D,
) -> tuple[tuple[float, float], ...]:
    axis_u, axis_v = basis.axes
    return tuple(
        (_point_axis_value(point, axis_u), _point_axis_value(point, axis_v)) for point in points
    )


def convex_hull_2d_indices(points: Sequence[tuple[float, float]]) -> tuple[int, ...]:
    seen: dict[tuple[float, float], int] = {}
    unique_points: list[tuple[tuple[float, float], int]] = []
    for original_index, point in enumerate(points):
        x, y = point
        as_fraction(x)
        as_fraction(y)
        if point in seen:
            continue
        seen[point] = original_index
        unique_points.append((point, original_index))
    if not unique_points:
        return ()
    unique_points.sort(key=lambda item: item[0])
    if len(unique_points) == 1:
        return (unique_points[0][1],)
    if len(unique_points) == 2:
        return unique_points[0][1], unique_points[1][1]
    lower: list[tuple[tuple[float, float], int]] = []
    for entry in unique_points:
        while len(lower) >= 2 and _orient2d_exact(lower[-2][0], lower[-1][0], entry[0]) <= 0:
            lower.pop()
        lower.append(entry)
    upper: list[tuple[tuple[float, float], int]] = []
    for entry in reversed(unique_points):
        while len(upper) >= 2 and _orient2d_exact(upper[-2][0], upper[-1][0], entry[0]) <= 0:
            upper.pop()
        upper.append(entry)
    hull = lower[:-1] + upper[:-1]
    return tuple(entry[1] for entry in hull)


def order_coplanar_facet_vertices(
    points: Sequence[Point3D],
    plane: PlaneKey,
    candidate_indices: Sequence[int],
) -> tuple[int, ...]:
    if not candidate_indices:
        return ()
    for index in candidate_indices:
        if not point_lies_on_plane(points[index], plane):
            raise ValueError("Candidate point does not lie on the given plane.")
    basis = make_plane_basis(plane)
    selected_points = tuple(points[index] for index in candidate_indices)
    projected = project_points_to_plane(selected_points, basis)
    local_hull_indices = convex_hull_2d_indices(projected)
    result = tuple(candidate_indices[index] for index in local_hull_indices)
    if basis.reverse_orientation and len(result) >= 3:
        return tuple(reversed(result))
    return result


def unit_normal_for_face(
    points: Sequence[Point3D],
    vertex_indices: tuple[int, ...],
) -> Vector3D:
    p0 = points[vertex_indices[0]]
    p1 = points[vertex_indices[1]]
    p2 = points[vertex_indices[2]]
    normal = (p1 - p0).cross(p2 - p0)
    length = normal.norm()
    if length == 0.0:
        raise RuntimeError(f"Face vertices are collinear: {vertex_indices}.")
    return Vector3D(normal.x / length, normal.y / length, normal.z / length)


def build_oriented_edges(faces: Sequence[Face3D]) -> tuple[OrientedEdge, ...]:
    raw_edges: list[OrientedEdge] = []
    directed_to_idx: dict[tuple[int, int], int] = {}
    for face_id, face in enumerate(faces):
        vertices = face.vertex_indices
        for offset, tail in enumerate(vertices):
            head = vertices[(offset + 1) % len(vertices)]
            key = (tail, head)
            if key in directed_to_idx:
                raise RuntimeError(f"Duplicate directed half-edge {tail}->{head}.")
            directed_to_idx[key] = len(raw_edges)
            raw_edges.append(OrientedEdge(tail=tail, head=head, face_id=face_id))
    final_edges: list[OrientedEdge] = []
    for edge_id, edge in enumerate(raw_edges):
        twin_id = directed_to_idx.get((edge.head, edge.tail))
        if twin_id is None:
            raise RuntimeError(
                f"No twin for half-edge {edge_id} ({edge.tail}->{edge.head})."
            )
        final_edges.append(
            OrientedEdge(
                tail=edge.tail, head=edge.head, face_id=edge.face_id, twin_id=twin_id
            )
        )
    return tuple(final_edges)


def centroid(points: Sequence[Point3D]) -> Point3D:
    n = len(points)
    if n == 0:
        raise ValueError("Cannot compute centroid of an empty sequence.")
    sx = math.fsum(p.x for p in points)
    sy = math.fsum(p.y for p in points)
    sz = math.fsum(p.z for p in points)
    return Point3D(sx / n, sy / n, sz / n)


def compute_planar_hull_result(
    points: Sequence[Point3D],
    *,
    algorithm_name: str,
    seed: int | None = None,
) -> HullResult3D:
    original_points = tuple(points)
    deduplicated = deduplicate_points(original_points)
    unique_points = deduplicated.points
    dimension = classify_affine_dimension(unique_points)
    if dimension != 2:
        raise ValueError(
            f"compute_planar_hull_result requires affine dimension 2, "
            f"got affine dimension {dimension}."
        )
    triple = find_non_collinear_triple(unique_points)
    if triple is None:
        raise RuntimeError("No non-collinear triple found despite affine_dim == 2.")
    i, j, k = triple
    plane = canonical_plane_key(unique_points[i], unique_points[j], unique_points[k])
    all_unique_indices = tuple(range(len(unique_points)))
    ordered_unique_indices = order_coplanar_facet_vertices(
        unique_points, plane, all_unique_indices
    )
    cycle = tuple(
        deduplicated.representative_indices[unique_idx] for unique_idx in ordered_unique_indices
    )
    normal = unit_normal_for_face(original_points, cycle)
    face_a = Face3D(vertex_indices=cycle, normal=normal)
    face_b = Face3D(vertex_indices=tuple(reversed(cycle)), normal=-normal)
    faces = (face_a, face_b)
    oriented_edges = build_oriented_edges(faces)
    vertex_indices = frozenset(cycle)
    metadata = HullMetadata(
        algorithm=algorithm_name,
        seed=seed,
        n_points_input=len(original_points),
        n_vertices_hull=len(vertex_indices),
        n_faces=len(faces),
    )
    return HullResult3D(
        points=original_points,
        vertex_indices=vertex_indices,
        faces=faces,
        oriented_edges=oriented_edges,
        metadata=metadata,
    )


class UnsupportedAffineDimensionError(ValueError):
    """Raised when the input does not have sufficient affine dimension"""

def _is_supporting_plane(
    points: Sequence[Point3D],
    i: int,
    j: int,
    k: int,
) -> bool:
    has_positive = False
    has_negative = False
    for m, point in enumerate(points):
        if m in (i, j, k):
            continue
        orientation = orient3d_exact(points[i], points[j], points[k], point)
        if orientation == Orientation.POSITIVE:
            has_positive = True
        elif orientation == Orientation.NEGATIVE:
            has_negative = True
        if has_positive and has_negative:
            return False
    return has_positive or has_negative


def _boundary_indices_on_plane(
    points: Sequence[Point3D],
    plane: PlaneKey,
) -> tuple[int, ...]:
    return tuple(
        index for index, point in enumerate(points) if point_lies_on_plane(point, plane)
    )


def _orient_face_outward(
    points: Sequence[Point3D],
    vertex_indices: tuple[int, ...],
    interior_point: Point3D,
) -> tuple[tuple[int, ...], Vector3D]:
    normal = unit_normal_for_face(points, vertex_indices)
    anchor = points[vertex_indices[0]]
    signed = normal.dot(interior_point - anchor)
    if signed > 0.0:
        return tuple(reversed(vertex_indices)), -normal
    return vertex_indices, normal


class DegenerateBruteforce3D:

    def compute(
        self,
        points: Sequence[Point3D],
        *,
        seed: int | None = None,
    ) -> HullResult3D:
        original_points = tuple(points)
        deduplicated = deduplicate_points(original_points)
        unique_points = deduplicated.points

        dimension = classify_affine_dimension(original_points)
        if dimension == 2:
            return compute_planar_hull_result(
                original_points,
                algorithm_name="DegenerateBruteforce3D",
                seed=seed,
            )

        if dimension < 2:
            raise UnsupportedAffineDimensionError(
                "DegenerateBruteforce3D requires at least affine dimension 2, "
                f"got affine dimension {dimension}."
            )

        supporting_planes: dict[PlaneKey, None] = {}
        for i, j, k in combinations(range(len(unique_points)), 3):
            try:
                plane = canonical_plane_key(
                    unique_points[i], unique_points[j], unique_points[k]
                )
            except ValueError:
                continue
            if _is_supporting_plane(unique_points, i, j, k):
                supporting_planes[plane] = None

        if not supporting_planes:
            raise RuntimeError("No supporting planes found for full-dimensional input.")

        interior_point = centroid(unique_points)
        faces: list[Face3D] = []

        for plane in sorted(supporting_planes):
            boundary_unique_indices = _boundary_indices_on_plane(unique_points, plane)
            ordered_unique_indices = order_coplanar_facet_vertices(
                unique_points, plane, boundary_unique_indices,
            )
            if len(ordered_unique_indices) < 3:
                raise RuntimeError("Supporting plane produced fewer than 3 facet vertices.")

            face_original_indices = tuple(
                deduplicated.representative_indices[unique_index]
                for unique_index in ordered_unique_indices
            )
            oriented_indices, normal = _orient_face_outward(
                original_points, face_original_indices, interior_point,
            )
            faces.append(Face3D(vertex_indices=oriented_indices, normal=normal))

        oriented_edges = build_oriented_edges(faces)
        vertex_indices = frozenset(
            index for face in faces for index in face.vertex_indices
        )

        metadata = HullMetadata(
            algorithm="DegenerateBruteforce3D",
            seed=seed,
            n_points_input=len(original_points),
            n_vertices_hull=len(vertex_indices),
            n_faces=len(faces),
        )

        return HullResult3D(
            points=original_points,
            vertex_indices=vertex_indices,
            faces=tuple(faces),
            oriented_edges=oriented_edges,
            metadata=metadata,
        )
