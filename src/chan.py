import math
from collections import deque


EPS = 1e-15
MAX_DEGREE_DK = 11


class Point3D:
    __slots__ = ("x", "y", "z", "_hash")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
        self._hash = hash((x, y, z))

    def __sub__(self, other):
        return Point3D(self.x - other.x, self.y - other.y, self.z - other.z)

    def __add__(self, other):
        return Point3D(self.x + other.x, self.y + other.y, self.z + other.z)

    def __eq__(self, other):
        return (
            isinstance(other, Point3D)
            and self.x == other.x
            and self.y == other.y
            and self.z == other.z
        )

    def __hash__(self):
        return self._hash

    def __repr__(self):
        return f"({self.x:.2f}, {self.y:.2f}, {self.z:.2f})"

    # векторное произведение
    def cross(self, other):
        return Point3D(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    # скалярное произведение
    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z

    def length(self):
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)


class HalfEdge:
    __slots__ = (
        "origin",
        "destination",
        "symmetric",
        "origin_next",
        "destination_next",
        "face",
        "direct_successor",
        "indirect_successor",
        "_hash"
    )

    def __init__(self, origin: Point3D, destination: Point3D):
        self.origin = origin
        self.destination = destination
        self._hash = hash((origin, destination))

        self.symmetric = None
        self.origin_next = None  # ребро, выходящее из origin
        self.destination_next = None  # ребро, выходящее из destination
        self.face = None

        # указатели иерархии Добкина-Киркпатрика
        self.direct_successor = None  # (ребро в P_{i+1})
        self.indirect_successor = None  # (ребро в P_{i+1})

    def __eq__(self, other):
        return (
            isinstance(other, HalfEdge)
            and self.origin == other.origin
            and self.destination == other.destination
        )

    def __hash__(self):
        return self._hash

    def __repr__(self):
        return f"({self.origin} -> {self.destination})"


class Face:
    __slots__ = ("edge", "normal")

    def __init__(self, edge=None):
        self.edge = edge  # ссылка на одно (любое) полуребро границы
        self.normal = None

    def __repr__(self):
        return f"({self.edge}, {self.normal})"

    def get_vertices(self):
        """
        возвращает список вершин грани против часовой стрелки
        """
        if not self.edge:
            return []

        vertices = []

        start_edge = self.edge
        current_edge = start_edge

        while True:
            vertices.append(current_edge.origin)
            current_edge = current_edge.destination_next

            if current_edge is start_edge:
                break

        return vertices

    def calculate_normal(self):
        """
        вычисляет нормированный вектор нормали грани
        """
        edge_1 = self.edge

        if not edge_1.destination_next:
            return Point3D(0, 0, 0)

        edge_2 = edge_1.destination_next

        edge_1_coordinates = edge_1.destination - edge_1.origin
        edge_2_coordinates = edge_2.destination - edge_2.origin

        normal = edge_1_coordinates.cross(edge_2_coordinates)
        length_normal = normal.length()

        if length_normal > 0:
            self.normal = Point3D(
                normal.x / length_normal, normal.y / length_normal, normal.z / length_normal
            )
        else:
            self.normal = Point3D(0, 0, 0)

        return self.normal


class DCELMesh:
    """
    класс для записи данных о выпуклом многограннике
    отвечает за сшивание symmetrics
    """

    __slots__ = (
        "face_map",
        "edge_map",
        "vertex_neighbors",
        "outgoing_edges_by_origin",
        "ordered_outgoing_edges_by_origin"
    )

    def __init__(self):
        self.face_map = dict() # возвращает грань по вершинам её ребра: (start_point, end_point) -> Face()
        self.edge_map = dict()  # для быстрого поиска symmetric: (start_point, end_point) -> HalfEdge(start_point, end_point)
        self.vertex_neighbors = dict()  # словарь инцидентности: vertex -> set(), vertex_neighbors.keys() -- множество вершин
        self.outgoing_edges_by_origin = dict() # origin -> list[HalfEdge], чтобы не сканировать edge_map для PH и DK
        self.ordered_outgoing_edges_by_origin = dict()  # origin -> tuple[HalfEdge, ...], кэш

    def add_triangular_face(self, point_1: Point3D, point_2: Point3D, point_3: Point3D):
        """
        создает грань (треугольник), связывает symmetrics, если они существуют
        порядок point_1, point_2, point_3: против часовой стрелки при взгляде извне
        """
        new_face = Face()

        edge_12 = self.add_edge(point_1, point_2, new_face)
        edge_23 = self.add_edge(point_2, point_3, new_face)
        edge_31 = self.add_edge(point_3, point_1, new_face)

        edge_12.origin_next = edge_31.symmetric
        edge_12.destination_next = edge_23
        edge_23.origin_next = edge_12.symmetric
        edge_23.destination_next = edge_31
        edge_31.origin_next = edge_23.symmetric
        edge_31.destination_next = edge_12

        new_face.edge = edge_12
        new_face.calculate_normal()

        self.face_map[(edge_12.origin, edge_12.destination)] = new_face

    def add_edge(self, start, end, face):
        """
        записывает ребро в словарь, ищет и привязывает его symmetric
        """
        edge = HalfEdge(start, end)

        if start not in self.vertex_neighbors:
            self.vertex_neighbors[start] = set()

        if end not in self.vertex_neighbors:
            self.vertex_neighbors[end] = set()

        self.vertex_neighbors[start].add(end)
        self.vertex_neighbors[end].add(start)

        self.edge_map[(start, end)] = edge
        self.outgoing_edges_by_origin.setdefault(start, []).append(edge)
        self.ordered_outgoing_edges_by_origin.pop(start, None)

        symmetric_key = (end, start)
        if symmetric_key in self.edge_map:
            symmetric_edge = self.edge_map[symmetric_key]
            edge.symmetric = symmetric_edge
            symmetric_edge.symmetric = edge

        edge.face = face

        return edge


# класс удалён
# class DKTransition:
#     """
#     Переход coarse -> fine в DK-иерархии.
#     """

#     __slots__ = ("coarse_mesh", "fine_mesh", "removed_neighbors")

#     def __init__(
#         self,
#         coarse_mesh: DCELMesh,
#         fine_mesh: DCELMesh,
#         removed_neighbors: dict[Point3D, set[Point3D]]
#     ):
#         self.coarse_mesh = coarse_mesh
#         self.fine_mesh = fine_mesh
#         self.removed_neighbors = removed_neighbors


class DKHierarchy:
    """
    Иерархия Добкина-Киркпатрика.

    levels[0] -- самый грубый уровень, треугольник.
    levels[-1] -- исходный выпуклый многогранник.
    """

    __slots__ = ("levels")

    def __init__(self, levels: list[DCELMesh]):
        self.levels = levels
        #self.transitions = transitions # соответствующий класс удалён


class SubHull:
    """
    Предобработанный поднабор S_i в алгоритме Чана.
    """

    __slots__ = ("points", "mesh", "hierarchy")

    def __init__(self, points: list[Point3D], mesh: DCELMesh, hierarchy: DKHierarchy):
        self.points = points
        self.mesh = mesh
        self.hierarchy = hierarchy


def calculate_signed_volume(a: Point3D, b: Point3D, c: Point3D, d: Point3D) -> float:
    """
    Вычисляет ориентированный объём параллелепипеда abcd (смешанное произведение (ab, ac, ad))
    для определения, с какой стороны от плоскости abc лежит точка d:

    res > 0: ab, ac, ad - правая тройка

    res < 0: ab, ac, ad - левая тройка

    res = 0: ab, ac, ad компланарны.
    """

    vector_ab = b - a
    vector_ac = c - a
    vector_ad = d - a

    cross = vector_ab.cross(vector_ac)

    return cross.dot(vector_ad)


def are_collinear(point_1: Point3D, point_2: Point3D, point_3: Point3D) -> bool:
    """
    Возвращает True, если точки коллинеарны
    Возвращает False, если точки не коллинеарны
    """

    vector_12 = point_2 - point_1
    vector_13 = point_3 - point_1
    cross = vector_12.cross(vector_13)

    return cross.length() == 0


def get_face_edges(face: tuple[Point3D, Point3D, Point3D]) -> list[tuple[Point3D, Point3D]]:
    """
    Возвращает ориентированные рёбра треугольной грани.
    """
    a, b, c = face
    return [(a, b), (b, c), (c, a)]


def get_face_key(face: tuple[Point3D, Point3D, Point3D]) -> frozenset[Point3D]:
    """
    Ключ грани без учёта порядка вершин.
    """
    return frozenset(face)


def orient_support_face(
    face: tuple[Point3D, Point3D, Point3D],
    points: list[Point3D]
) -> tuple[Point3D, Point3D, Point3D] | None:
    """
    Ориентирует опорную грань так, чтобы остальные точки лежали за ней при обходе грани против часовой стрелки.
    Возвращает None, если тройка не задаёт опорную грань.
    """
    a, b, c = face
    if are_collinear(a, b, c):
        return None

    positive = False
    negative = False

    for point in points:
        if point == a or point == b or point == c:
            continue

        volume = calculate_signed_volume(a, b, c, point)
        if volume > EPS:
            positive = True
        elif volume < -EPS:
            negative = True
        else:
            return None

        if positive and negative:
            return None

    if positive:
        return (a, c, b)

    return (a, b, c)


def recompute_halfedge_links(mesh: DCELMesh) -> None:
    """
    Установка недостающих указателей для рёбер
    """
    for current_face in list(mesh.face_map.values()):
        start_edge = current_face.edge
        if start_edge is None:
            continue

        face_edges: list[HalfEdge] = []
        edge = start_edge
        seen: set[HalfEdge] = set()
        while edge is not None and edge not in seen:
            face_edges.append(edge)
            seen.add(edge)
            edge = edge.destination_next
            if edge is start_edge:
                break

        if len(face_edges) < 3:
            continue

        for index, edge in enumerate(face_edges):
            previous_edge = face_edges[index - 1]
            next_edge = face_edges[(index + 1) % len(face_edges)]
            edge.destination_next = next_edge
            edge.origin_next = previous_edge.symmetric


def ensure_symmetric_edges(mesh: DCELMesh) -> None:
    """
    Добавляет symmetric рёбра без face к границе незамкнутого уровня иерархии.
    Если уровень -- выпуклый многогранник, ничего не происходит.
    """
    for (start, end), edge in list(mesh.edge_map.items()):
        if edge.symmetric is not None:
            continue
        reverse_edge = mesh.edge_map.get((end, start))
        if reverse_edge is None:
            reverse_edge = mesh.add_edge(end, start, None)

    recompute_halfedge_links(mesh)


def build_mesh_from_faces(faces: dict[frozenset[Point3D], tuple[Point3D, Point3D, Point3D]]) -> DCELMesh:
    """
    Собирает DCELMesh из набора ориентированных треугольных граней.
    """
    mesh = DCELMesh()
    for face in faces.values():
        mesh.add_triangular_face(*face)
    ensure_symmetric_edges(mesh)
    return mesh


def get_outgoing_edges(mesh: DCELMesh, vertex: Point3D):
    """
    Возвращает рёбра многогранника, выходящие из его вершины vertex.
    """
    return mesh.outgoing_edges_by_origin.get(vertex, ())


def get_initial_reference_face_third_vertex(a0: Point3D, b0: Point3D) -> Point3D:
    """
    Возвращает третью вершину искусственной начальной грани заворачивания.
    """
    middle_x = 0.5 * (a0.x + b0.x)
    middle_y = 0.5 * (a0.y + b0.y)
    min_z = min(a0.z, b0.z)
    return Point3D(middle_x, middle_y, min_z - 1.0)


def get_angle_key(
    shared_edge: tuple[Point3D, Point3D],
    reference_face_point: Point3D,
    candidate: Point3D
) -> tuple[int, float] | None:
    """
    Ключ точки candidate при заворачивании.
    """
    a, b = shared_edge

    shared_vector = b - a
    shared_vector_length_square = shared_vector.dot(shared_vector)
    if shared_vector_length_square <= EPS * EPS:
        return None
    
    def get_projection(p: Point3D) -> Point3D:
        """
        Проекция на плоскость, перпендикулярную shared_vector
        """
        v = p - a
        t = v.dot(shared_vector) / shared_vector_length_square
        return v - Point3D(shared_vector.x * t, shared_vector.y * t, shared_vector.z * t)
    
    reference_projection = get_projection(reference_face_point)
    candidate_projection = get_projection(candidate)

    if (
        reference_projection.dot(reference_projection) <= EPS * EPS
        or candidate_projection.dot(candidate_projection) <= EPS * EPS
    ):
        return None

    sin_raw = reference_projection.cross(candidate_projection).dot(shared_vector)
    cos_raw = reference_projection.dot(candidate_projection) * math.sqrt(shared_vector_length_square)

    if abs(sin_raw) <= EPS:
        if cos_raw < 0.0:
            return (0, float("inf"))
        return (1, float("inf"))

    sector = 0 if sin_raw > 0.0 else 1
    return (sector, -cos_raw / sin_raw)


def make_no_faces_mesh_ph(points: list[Point3D]) -> DCELMesh:
    """
    Создаёт mesh без граней для len(points) <= 2.
    """
    mesh = DCELMesh()
    for point in points:
        mesh.vertex_neighbors.setdefault(point, set())

    if len(points) == 2:
        mesh.add_edge(points[0], points[1], None)
        mesh.add_edge(points[1], points[0], None)

    return mesh


def brute_force_hull_ph(points: list[Point3D]) -> DCELMesh:
    """
    brute force оболочка. используется для len(points) <= 7.
    """
    faces = {}
    n = len(points)
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            for k in range(j + 1, n):
                face = orient_support_face((points[i], points[j], points[k]), points)
                if face is not None:
                    faces[get_face_key(face)] = face
    return build_mesh_from_faces(faces)


def get_cross_z_ph(o: Point3D, a: Point3D, b: Point3D) -> float:
    """
    Возвращает аппликату векторного произведения точек (ориентацию поворота oa к ob вокруг o).
    """
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)


def get_projection_signed_area_ph(cycle: list[Point3D]) -> float:
    """
    Удвоенная ориентированная площадь проекции многогранника на Oxy (по формуле Гаусса).
    """
    if len(cycle) < 3:
        return 0.0
    area = 0.0
    for index, point in enumerate(cycle):
        next = cycle[(index + 1) % len(cycle)]
        area += point.x * next.y - next.x * point.y
    return area


def get_projection_cycle_ph(mesh: DCELMesh) -> list[Point3D]:
    """
    Возвращает список рёбер выпуклой оболочки проекции многогранника на Oxy 
    в порядке обхода против часовой стрелки.
    """
    adjacency: dict[Point3D, list[Point3D]] = {}
    seen_edges: set[frozenset[Point3D]] = set()

    for edge in mesh.edge_map.values():
        if edge.face is None or edge.symmetric is None or edge.symmetric.face is None:
            continue
        key = frozenset((edge.origin, edge.destination))
        if key in seen_edges:
            continue
        seen_edges.add(key)

        z1 = edge.face.normal.z
        z2 = edge.symmetric.face.normal.z
        if abs(z1) <= EPS or abs(z2) <= EPS:
            continue
        if z1 * z2 >= 0:
            continue

        adjacency.setdefault(edge.origin, []).append(edge.destination)
        adjacency.setdefault(edge.destination, []).append(edge.origin)

    if len(adjacency) < 3:
        return []
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        return []

    start = min(adjacency, key=lambda point: (point.x, point.y, point.z))
    cycle: list[Point3D] = []
    previous = None
    current = start

    for _ in range(len(adjacency) + 1):
        cycle.append(current)
        neighbors = adjacency[current]
        next = neighbors[0] if neighbors[0] != previous else neighbors[1]
        previous, current = current, next
        if current == start:
            break
    else:
        return []

    if len(cycle) != len(adjacency):
        return []

    if get_projection_signed_area_ph(cycle) < 0:
        cycle.reverse()

    return cycle


def get_validated_projection_cycle_ph(mesh: DCELMesh) -> list[Point3D]:
    """
    Возвращает невырожденный список рёбер выпуклой оболочки проекции многогранника на Oxy 
    в порядке обхода против часовой стрелки.
    """
    cycle = get_projection_cycle_ph(mesh)
    if len(cycle) < 3:
        raise RuntimeError(
            "Проекция многогранника в слиянии алгоритма Препараты-Хонга должна определять плоский многоугольник; "
            "получен отрезок, точка или пустое множество"
        )
    if len(set(cycle)) != len(cycle):
        raise RuntimeError(
            "Проекция многогранника в слиянии алгоритма Препараты-Хонга не должна иметь самопересечений"
        )
    return cycle


def get_lower_tangent_for_projection_cycles_ph(
    left_cycle: list[Point3D],
    right_cycle: list[Point3D]
) -> tuple[Point3D, Point3D]:
    """
    Возвращает ребро, проекция которого на Oxy -- lower tangent для left_cycle и right_cycle.
    """
    left_index = max(
        range(len(left_cycle)),
        key=lambda index: (left_cycle[index].x, -left_cycle[index].y)
    )
    right_index = min(
        range(len(right_cycle)),
        key=lambda index: (right_cycle[index].x, right_cycle[index].y)
    )

    max_steps = 4 * (len(left_cycle) + len(right_cycle)) + 8
    visited: set[tuple[int, int]] = set()

    for _ in range(max_steps):
        state = (left_index, right_index)
        if state in visited:
            break
        visited.add(state)

        a = left_cycle[left_index]
        b = right_cycle[right_index]

        possible_moves: list[tuple[float, str, int]] = []
        for next_left_index in (
            (left_index - 1) % len(left_cycle),
            (left_index + 1) % len(left_cycle)
        ):
            cross_z = get_cross_z_ph(a, b, left_cycle[next_left_index])
            if cross_z < -EPS:
                possible_moves.append((cross_z, "L", next_left_index))
        for next_right_index in (
            (right_index - 1) % len(right_cycle),
            (right_index + 1) % len(right_cycle)
        ):
            cross_z = get_cross_z_ph(a, b, right_cycle[next_right_index])
            if cross_z < -EPS:
                possible_moves.append((cross_z, "R", next_right_index))

        if not possible_moves:
            return a, b

        _, side, index = min(possible_moves, key=lambda item: item[0])
        if side == "L":
            left_index = index
        else:
            right_index = index

    raise RuntimeError(
        "Не удалось построить lower tangent для проекций многогранников при слиянии в алгоритме Препараты-Хонга"
    )


def is_lower_tangent_ph(a: Point3D, b: Point3D, points: list[Point3D]) -> bool:
    """
    Проверяет, что проекции всех points на Oxy лежат не ниже ребра ab.
    """
    for point in points:
        if point == a or point == b:
            continue
        if get_cross_z_ph(a, b, point) < -EPS:
            return False
    return True


def get_start_common_edge_of_hull_ph(left_hull: DCELMesh, right_hull: DCELMesh) -> tuple[Point3D, Point3D]:
    """
    Строит первое ребро общей выпуклой оболочки left_hull и right_hull через lower tangent их проекций на Oxy.
    """
    left_cycle = get_validated_projection_cycle_ph(left_hull)
    right_cycle = get_validated_projection_cycle_ph(right_hull)

    a, b = get_lower_tangent_for_projection_cycles_ph(left_cycle, right_cycle)
    all_vertices = list(left_hull.vertex_neighbors.keys()) + list(right_hull.vertex_neighbors.keys())
    if not is_lower_tangent_ph(a, b, all_vertices):
        raise RuntimeError(
            "lower tangent для проекций многогранников при слиянии в алгоритме Препараты-Хонга была найдена неверно"
        )
    return a, b


def get_edge_key_ph(edge: HalfEdge | None) -> tuple[Point3D, Point3D] | None:
    if edge is None:
        return None
    return edge.origin, edge.destination


def get_reverse_edge_for_cursor_ph(mesh: DCELMesh, start: Point3D, end: Point3D) -> HalfEdge | None:
    return mesh.edge_map.get((start, end))


def get_ordered_outgoing_edges_from_vertex_ph(mesh: DCELMesh, vertex: Point3D) -> tuple[HalfEdge]:
    """
    Возвращает набор рёбер, выходящих из vertex, в порядке обхода по часовой стрелке.
    """
    cached = mesh.ordered_outgoing_edges_by_origin.get(vertex)
    if cached is not None:
        return cached

    outgoing_edges = get_outgoing_edges(mesh, vertex)
    if not outgoing_edges:
        mesh.ordered_outgoing_edges_by_origin[vertex] = ()
        return ()

    start_edge = None
    for edge in outgoing_edges:
        if (
            edge.face is not None
            and edge.symmetric is not None
            and edge.symmetric.destination_next is not None
        ):
            start_edge = edge
            break
    if start_edge is None:
        raise RuntimeError(
            "При поиске одной из winner вершин при заворачивании во время слияния в алгоритме Препараты-Хонга "
            "не удалось получить стартовое ребро, выходящее из текущей вершины"
        )

    ordered = []
    seen = set()
    edge = start_edge
    while edge is not None and edge not in seen and edge.origin == vertex:
        ordered.append(edge)
        seen.add(edge)
        if edge.symmetric is None:
            break
        edge = edge.symmetric.destination_next

    if len(ordered) != len(outgoing_edges) or any(edge not in seen for edge in outgoing_edges):
        raise RuntimeError(
            "При поиске одной из winner вершин при заворачивании во время слияния в алгоритме Препараты-Хонга "
            "не удалось получить упорядоченный набор рёбер, выходящих из текущей вершины"
        )

    ordered_tuple = tuple(ordered)
    mesh.ordered_outgoing_edges_by_origin[vertex] = ordered_tuple
    return ordered_tuple


def get_candidate_key_ph(
    edge: HalfEdge, 
    shared_edge: tuple[Point3D, Point3D], 
    reference_face_point: Point3D
) -> tuple[int, float] | None:
    """
    Ключ выбора ребра для следующей грани при заворачивании во время слияния в алгоритме Препараты-Хонга.
    """
    a, b = shared_edge
    candidate = edge.destination
    if candidate == a or candidate == b or candidate == reference_face_point:
        return None
    return get_angle_key(shared_edge, reference_face_point, candidate)


def get_first_valid_candidate_ph(
    ordered_edges: list[HalfEdge],
    shared_edge: tuple[Point3D, Point3D],
    reference_face_point: Point3D,
    start_index: int,
    scan_direction: int
) -> int | None:
    """
    Индекс и ключ ребра-кандидата при заворачивании во время слияния в алгоритме Препараты-Хонга.
    """
    if not ordered_edges:
        return None
    degree = len(ordered_edges)
    for offset in range(degree):
        index = (start_index + scan_direction * offset) % degree
        candidate_key = get_candidate_key_ph(ordered_edges[index], shared_edge, reference_face_point)
        if candidate_key is not None:
            return index, candidate_key
    return None


def get_winner_by_cursor_ph(
    mesh: DCELMesh,
    vertex: Point3D,
    shared_edge: tuple[Point3D, Point3D],
    reference_face_point: Point3D,
    cursor_edge: HalfEdge | None,
    scan_direction: int
) -> tuple[Point3D, tuple[int, float], HalfEdge] | None:
    """
    Возвращает winner вершину, её ключ и соответствующее ребро-кандидат 
    при заворчивании во время слияния в алгоритме Препараты-Хонга.
    """
    ordered_edges = get_ordered_outgoing_edges_from_vertex_ph(mesh, vertex)
    if not ordered_edges:
        return None
    
    cursor_key = get_edge_key_ph(cursor_edge)
    if cursor_key is None:
        best_edge = None
        best_key = None
        for edge in ordered_edges:
            key = get_candidate_key_ph(edge, shared_edge, reference_face_point)
            if key is None:
                continue
            if best_key is None or key < best_key:
                best_key = key
                best_edge = edge
        if best_edge is None or best_key is None:
            return None
        return best_edge.destination, best_key, best_edge
    
    start_index = 0
    for index, edge in enumerate(ordered_edges):
        if (edge.origin, edge.destination) == cursor_key:
            start_index = index
            break
    first_index, best_key = get_first_valid_candidate_ph(
        ordered_edges, shared_edge, reference_face_point, start_index, scan_direction
    )
    if first_index is None:
        return None
    if best_key is None:
        return None
    
    best_edge = ordered_edges[first_index]
    degree = len(ordered_edges)
    index = first_index
    scanned = 0
    while scanned < degree - 1:
        index = (index + scan_direction) % degree
        scanned += 1
        candidate_edge = ordered_edges[index]
        candidate_key = get_candidate_key_ph(
            candidate_edge, shared_edge, reference_face_point
        )
        if candidate_key is None:
            continue
        if candidate_key < best_key:
            best_key = candidate_key
            best_edge = candidate_edge
            continue
        break
    return best_edge.destination, best_key, best_edge


def validate_rim_ph(mesh: DCELMesh, rim_edges: list[tuple[Point3D, Point3D]], rim_name: str) -> None:
    """
    Проверяет построенный обод на наличие грубых ошибок после заворачивания 
    на этапе слияния в алгоритме Препараты-Хонга.
    """
    if not rim_edges:
        raise RuntimeError(
            f"{rim_name} пуст после заворачивания на этапе слияния в алгоритме Препараты-Хонга"
        )

    for index, (start, end) in enumerate(rim_edges):
        if start == end:
            raise RuntimeError(
                f"В {rim_name} ребро {index} вырожденное после заворачивания "
                f"на этапе слияния в алгоритме Препараты-Хонга"
            )

        next_start = rim_edges[(index + 1) % len(rim_edges)][0]
        if end != next_start:
            raise RuntimeError(
                f"В {rim_name} ребро {index} нарушает замкнутось после заворачивания "
                f"на этапе слияния в алгоритме Препараты-Хонга"
            )

        if (start, end) not in mesh.edge_map and (end, start) not in mesh.edge_map:
            raise RuntimeError(
                f"В {rim_name} ребро {start} -> {end} не принадлежит соответствующему "
                f"многограннику после заворачивания на этапе слияния в алгоритме Препараты-Хонга"
            )


def validate_strip_ph(
    left_hull: DCELMesh,
    right_hull: DCELMesh,
    strip_faces: list[tuple[Point3D, Point3D, Point3D]],
    left_rim_edges: list[tuple[Point3D, Point3D]],
    right_rim_edges: list[tuple[Point3D, Point3D]]
) -> None:
    """
    Проверяет построенную часть общей оболочки на наличие грубых ошибок 
    после заворачивания на этапе слияния в алгоритме Препараты-Хонга.
    """
    if len(strip_faces) != len(left_rim_edges) + len(right_rim_edges):
        raise RuntimeError(
            "Количество граней общей оболочки не равно количеству рёбер в ободах после заворачивания "
            "на этапе слияния в алгоритме Препараты-Хонга"
        )

    validate_rim_ph(left_hull, left_rim_edges, "Left_rim")
    validate_rim_ph(right_hull, right_rim_edges, "Right_rim")


def get_common_strip_ph(
        left_hull: DCELMesh, right_hull: DCELMesh, a0: Point3D, b0: Point3D
) -> tuple[
    list[tuple[Point3D, Point3D, Point3D]],
    list[Point3D],
    list[Point3D],
    list[tuple[Point3D, Point3D]],
    list[tuple[Point3D, Point3D]]
]:
    """
    Строит грани общей выпуклой оболочки left_hull и right_hull (заворачивание) 
    при слиянии в алгоритме Препараты-Хонга.
    """
    strip_faces: list[tuple[Point3D, Point3D, Point3D]] = []
    a_sequence: list[Point3D] = [a0]
    b_sequence: list[Point3D] = [b0]
    left_rim_edges: list[tuple[Point3D, Point3D]] = []
    right_rim_edges: list[tuple[Point3D, Point3D]] = []
    produced_face_keys: set[frozenset[Point3D]] = set()

    current_a = a0
    current_b = b0
    reference_face_point = get_initial_reference_face_third_vertex(a0, b0)
    left_scan_cursor: HalfEdge | None = None
    right_scan_cursor: HalfEdge | None = None
    left_scan_direction = 1
    right_scan_direction = -1

    max_wrap_steps = max(1, 2 * (len(left_hull.vertex_neighbors.keys()) + len(right_hull.vertex_neighbors.keys())) - 4)

    for _ in range(max_wrap_steps):
        current_edge = (current_a, current_b)
        left_winner = get_winner_by_cursor_ph(
            left_hull,
            current_a,
            current_edge,
            reference_face_point,
            left_scan_cursor,
            left_scan_direction
        )
        right_winner = get_winner_by_cursor_ph(
            right_hull,
            current_b,
            current_edge,
            reference_face_point,
            right_scan_cursor,
            right_scan_direction
        )

        if left_winner is None and right_winner is None:
            raise RuntimeError(
                "Обе winner вершины не были определены во время заворачивания при слиянии в алгоритме Препараты-Хонга"
            )

        if left_winner is None:
            chosen_side = "B"
            new_vertex, _, right_scan_cursor = right_winner
        elif right_winner is None:
            chosen_side = "A"
            new_vertex, _, left_scan_cursor = left_winner
        else:
            left_candidate_vertex, left_candidate_key, left_candidate_edge = left_winner
            right_candidate_vertex, right_candidate_key, right_candidate_edge = right_winner
            if left_candidate_key <= right_candidate_key:
                chosen_side = "A"
                new_vertex = left_candidate_vertex
                left_scan_cursor = left_candidate_edge
                right_scan_cursor = right_candidate_edge
            else:
                chosen_side = "B"
                new_vertex = right_candidate_vertex
                left_scan_cursor = left_candidate_edge
                right_scan_cursor = right_candidate_edge

        face = (current_a, new_vertex, current_b)
        face_key = get_face_key(face)
        if face_key in produced_face_keys:
            break

        strip_faces.append(face)
        produced_face_keys.add(face_key)

        if chosen_side == "A":
            old_a = current_a
            reference_face_point = current_a
            current_a = new_vertex
            a_sequence.append(current_a)
            left_rim_edges.append((old_a, current_a))
            left_scan_cursor = get_reverse_edge_for_cursor_ph(left_hull, current_a, old_a)
        else:
            old_b = current_b
            reference_face_point = current_b
            current_b = new_vertex
            b_sequence.append(current_b)
            right_rim_edges.append((old_b, current_b))
            right_scan_cursor = get_reverse_edge_for_cursor_ph(right_hull, current_b, old_b)

        if strip_faces and current_a == a0 and current_b == b0:
            break
    else:
        raise RuntimeError(
            "Не завершился шаг заворачивания во время слияния в алгоритме Препараты-Хонга"
        )

    if len(a_sequence) > 1 and a_sequence[-1] == a0:
        a_sequence.pop()
    if len(b_sequence) > 1 and b_sequence[-1] == b0:
        b_sequence.pop()

    validate_strip_ph(left_hull, right_hull, strip_faces, left_rim_edges, right_rim_edges)

    return strip_faces, a_sequence, b_sequence, left_rim_edges, right_rim_edges


def get_face_tuple_ph(face: Face) -> tuple[Point3D, Point3D, Point3D]:
    """
    Возвращает треугольную грань в виде кортежа её вершин.
    """
    vertices = face.get_vertices()
    if len(vertices) != 3:
        raise RuntimeError(
            "Встречена нетреугольная грань после заворачивания во время слияния в алгоритме Препараты-Хонга"
        )
    return vertices[0], vertices[1], vertices[2]


def cancel_reversed_boundary_pairs_ph(rim_edges: list[tuple[Point3D, Point3D]]) -> list[tuple[Point3D, Point3D]]:
    """
    Возвращает effective рёбра из rim.
    """
    active_indices_by_edge: dict[tuple[Point3D, Point3D], list[int]] = {}
    records: list[tuple[tuple[Point3D, Point3D], bool]] = []

    for edge in rim_edges:
        reverse = (edge[1], edge[0])
        reverse_indices = active_indices_by_edge.get(reverse)
        if reverse_indices:
            cancelled_index = reverse_indices.pop()
            cancelled_edge, _ = records[cancelled_index]
            records[cancelled_index] = (cancelled_edge, False)
            if not reverse_indices:
                active_indices_by_edge.pop(reverse, None)
            continue

        record_index = len(records)
        records.append((edge, True))
        active_indices_by_edge.setdefault(edge, []).append(record_index)

    return [edge for edge, is_active in records if is_active]


def orient_edges_of_boundary_by_strip_ph(
    strip_faces: list[tuple[Point3D, Point3D, Point3D]],
    boundary_edges: list[tuple[Point3D, Point3D]],
    boundary_name: str
) -> dict[frozenset[Point3D], tuple[Point3D, Point3D]]:
    """
    Ориентирует рёбра boundary в соответствии с гранями strip.
    """
    boundary_keys = {frozenset(edge) for edge in boundary_edges}
    oriented_by_key: dict[frozenset[Point3D], tuple[Point3D, Point3D]] = {}

    for face in strip_faces:
        for edge in get_face_edges(face):
            key = frozenset(edge)
            if key not in boundary_keys:
                continue
            visited = oriented_by_key.get(key)
            if visited is not None and visited != edge:
                raise RuntimeError(
                    f"В {boundary_name} не ясна ориентация ребра грани strip "
                    f"после заворачивания во время слияния в алгоритме Препараты-Хонга"
                )
            oriented_by_key[key] = edge

    missing = boundary_keys.difference(oriented_by_key)
    if missing:
        raise RuntimeError(
            f"В {boundary_name} есть ребро, не являющееся ребром грани strip "
            f"после заворачивания во время слияния в алгоритме Препараты-Хонга"
        )
    return oriented_by_key


def get_face_of_reversed_edge_ph(mesh: DCELMesh, edge: tuple[Point3D, Point3D]) -> Face | None:
    """
    Возвращает грань развёрнутого ребра.
    """
    reverse = mesh.edge_map.get((edge[1], edge[0]))
    if reverse is None:
        return None
    return reverse.face


def get_removed_faces_ph(
    hull: DCELMesh,
    rim_edges: list[tuple[Point3D, Point3D]],
    strip_faces: list[tuple[Point3D, Point3D, Point3D]],
    rim_name: str
) -> set[Face]:
    """
    Определяет грани hull, закрытые strip после заворачивания во время слияния в алгоритме Препараты-Хонга.
    """
    effective_boundary_edges = cancel_reversed_boundary_pairs_ph(rim_edges)
    all_faces = set(hull.face_map.values())
    if not effective_boundary_edges:
        return all_faces

    boundary_keys = {frozenset(edge) for edge in effective_boundary_edges}
    boundary_edge_by_key = orient_edges_of_boundary_by_strip_ph(
        strip_faces,
        effective_boundary_edges,
        rim_name
    )

    queue: deque[Face] = deque()
    for current_edge in boundary_edge_by_key.values():
        old_edge = hull.edge_map.get(current_edge)
        if old_edge is None or old_edge.face is None:
            raise RuntimeError(
                f"В {rim_name} ребро {current_edge[0]} -> {current_edge[1]} не связано с гранью старого многогранника, "
                "которая должна быть удалена после заворачивания во время слияния в алгоритме Препараты-Хонга"
            )
        queue.append(old_edge.face)

    removed: set[Face] = set()
    while queue:
        current_face = queue.popleft()
        if current_face in removed:
            continue
        removed.add(current_face)
        face_tuple = get_face_tuple_ph(current_face)
        for edge in get_face_edges(face_tuple):
            if frozenset(edge) in boundary_keys:
                continue
            neighbor = get_face_of_reversed_edge_ph(hull, edge)
            if neighbor is not None and neighbor not in removed:
                queue.append(neighbor)

    if not removed:
        raise RuntimeError(
            f"{rim_name} не определяет грани, закрытые strip "
            f"после заворачивания во время слияния в алгоритме Препараты-Хонга"
        )

    return removed


def get_kept_faces_ph(
    hull: DCELMesh,
    rim_edges: list[tuple[Point3D, Point3D]],
    strip_faces: list[tuple[Point3D, Point3D, Point3D]],
    rim_name: str
) -> list[tuple[Point3D, Point3D, Point3D]]:
    """
    Возвращает грани hull, не закрытые strip после заворачивания во время слияния в алгоритме Препараты-Хонга.
    """
    removed_faces = get_removed_faces_ph(hull, rim_edges, strip_faces, rim_name)

    kept_faces: list[tuple[Point3D, Point3D, Point3D]] = []
    seen: set[frozenset[Point3D]] = set()
    for current_face in hull.face_map.values():
        if current_face in removed_faces:
            continue
        face_tuple = get_face_tuple_ph(current_face)
        key = get_face_key(face_tuple)
        if key in seen:
            continue
        seen.add(key)
        kept_faces.append(face_tuple)

    return kept_faces


#_ph
def preparata_hong_merge_hulls(left_hull: DCELMesh, right_hull: DCELMesh) -> DCELMesh:
    """
    Слияние алгоритма Препараты-Хонга для двух разделённых по x выпуклых многогранников.
    """
    if not left_hull.face_map or not right_hull.face_map:
        raise RuntimeError(
            "Для слияния в алгоритме Препараты-Хонга был получен многогранник без граней"
        )

    a0, b0 = get_start_common_edge_of_hull_ph(left_hull, right_hull)
    strip_faces, _, _, left_rim_edges, right_rim_edges = get_common_strip_ph(left_hull, right_hull, a0, b0)

    merged_faces: dict[frozenset[Point3D], tuple[Point3D, Point3D, Point3D]] = {}

    for face in get_kept_faces_ph(left_hull, left_rim_edges, strip_faces, "Left_rim"):
        merged_faces[get_face_key(face)] = face
    for face in get_kept_faces_ph(right_hull, right_rim_edges, strip_faces, "Right_rim"):
        merged_faces[get_face_key(face)] = face
    for face in strip_faces:
        merged_faces[get_face_key(face)] = face

    return build_mesh_from_faces(merged_faces)


#_ph
def preparata_hong_hull(points: list[Point3D], is_first_run_mode=True) -> DCELMesh:
    """
    строит выпуклую оболочку points алгоритмом Препараты-Хонга
    """
    if is_first_run_mode:
        points = sorted(points, key=lambda point: point.x)

    n = len(points)

    if n < 3:
        return make_no_faces_mesh_ph(points)

    if n <= 7:
        return brute_force_hull_ph(points)

    middle = n // 2
    left_hull = preparata_hong_hull(points[:middle], is_first_run_mode=False)
    right_hull = preparata_hong_hull(points[middle:], is_first_run_mode=False)
    return preparata_hong_merge_hulls(left_hull, right_hull)


def face_third_vertex_for_edge_dk(
    face: tuple[Point3D, Point3D, Point3D],
    edge: tuple[Point3D, Point3D]
) -> Point3D | None:
    """
    Возвращает вершину face, не лежащую на edge.
    """
    u, v = edge
    for vertex in face:
        if vertex != u and vertex != v:
            return vertex
    return None


def get_wrapping_angle_key_dk(
    shared_edge: tuple[Point3D, Point3D],
    reference: Point3D,
    candidate: Point3D | None
) -> tuple[int, float] | None:
    """
    Ключ точки candidate при заворачивании с помощью иерархии.
    """
    if candidate is None:
        return None
    if candidate == shared_edge[0] or candidate == shared_edge[1]:
        return None
    if candidate == reference:
        return (-1, float("-inf"))
    return get_angle_key(shared_edge, reference, candidate)


def get_best_wrapping_vertex_by_scan_dk(
    reference_face: tuple[Point3D, Point3D, Point3D],
    edge: tuple[Point3D, Point3D],
    candidates: set[Point3D] | list[Point3D]
) -> Point3D | None:
    """
    Аналог экстремального запроса для малых множеств.
    """
    reference = face_third_vertex_for_edge_dk(reference_face, edge)
    if reference is None:
        return None

    best: Point3D | None = None
    best_key: tuple[int, float] | None = None

    for candidate in candidates:
        candidate_key = get_wrapping_angle_key_dk(edge, reference, candidate)
        if candidate_key is None:
            continue
        if best_key is None or candidate_key > best_key:
            best = candidate
            best_key = candidate_key

    return best


def get_patch_faces_dk(boundary: list[Point3D], removed_vertex: Point3D) -> list[tuple[Point3D, Point3D, Point3D]]:
    """
    Строит patch, закрывающий дыру после удаления одной вершины из независимого множества.
    """
    faces = []
    seen = set()
    count = len(boundary)

    if count < 3:
        return faces

    for i in range(count - 2):
        for j in range(i + 1, count - 1):
            for k in range(j + 1, count):
                a, b, c = boundary[i], boundary[j], boundary[k]
                if are_collinear(a, b, c):
                    continue

                if calculate_signed_volume(a, b, c, removed_vertex) < 0:
                    b, c = c, b

                good = True
                for point in boundary:
                    if point == a or point == b or point == c:
                        continue
                    if calculate_signed_volume(a, b, c, point) > EPS:
                        good = False
                        break

                if not good:
                    continue

                key = get_face_key((a, b, c))
                if key not in seen:
                    seen.add(key)
                    faces.append((a, b, c))

    return faces


def add_face_once_dk(mesh: DCELMesh, face: tuple[Point3D, Point3D, Point3D], added: set[frozenset[Point3D]]) -> None:
    """
    Добавляет face в mesh, если она не была добавлена ранее.
    """
    key = get_face_key(face)
    if key in added:
        return
    added.add(key)
    mesh.add_triangular_face(*face)


def find_independent_set_for_dk(mesh: DCELMesh, max_degree: int = MAX_DEGREE_DK) -> set[Point3D]:
    """
    Выделяет независимое множество вершин степени >= 11
    """
    independent_set = set()
    marked = set()

    for vertex in mesh.vertex_neighbors.keys():
        if vertex in marked:
            continue

        degree = len(mesh.vertex_neighbors.get(vertex, set()))
        if degree > max_degree:
            continue

        if len(mesh.vertex_neighbors.keys()) - len(independent_set) <= 3:
            break

        independent_set.add(vertex)
        marked.add(vertex)
        for neighbor in mesh.vertex_neighbors.get(vertex, set()):
            marked.add(neighbor)

    if not independent_set:
        raise RuntimeError(
            "Независимое множество не найдено"
        )

    return independent_set


def delete_independent_set_dk(fine_mesh: DCELMesh, independent_set: set[Point3D]) -> DCELMesh:
    """
    Удаляет независимое множество из fine (строит coarse).
    """
    ensure_symmetric_edges(fine_mesh)

    coarse_mesh = DCELMesh()
    added = set()
    indirect_successor_by_edge: dict[tuple[Point3D, Point3D], HalfEdge] = {}

    for face in fine_mesh.face_map.values():
        vertices = tuple(face.get_vertices())
        if any(vertex in independent_set for vertex in vertices):
            continue

        add_face_once_dk(coarse_mesh, vertices, added)

        for index in range(3):
            edge_key = (vertices[index], vertices[(index + 1) % 3])
            coarse_edge = coarse_mesh.edge_map.get(edge_key)
            fine_edge = fine_mesh.edge_map.get(edge_key)
            if coarse_edge is None or fine_edge is None:
                raise RuntimeError("Оставшееся в предыдущем уровне иерархии ребро не имеет direct_successor")
            if (
                coarse_edge.direct_successor is not None
                and coarse_edge.direct_successor != fine_edge
            ):
                raise RuntimeError("Для ребра уже установлен другой direct_successor")
            coarse_edge.direct_successor = fine_edge

    for removed_vertex in independent_set:
        boundary = list(fine_mesh.vertex_neighbors.get(removed_vertex, set()))

        for patch_face in get_patch_faces_dk(boundary, removed_vertex):
            patch_key = get_face_key(patch_face)
            if patch_key in added:
                continue

            add_face_once_dk(coarse_mesh, patch_face, added)

            for index in range(3):
                start = patch_face[index]
                end = patch_face[(index + 1) % 3]

                for directed_start, directed_end in ((start, end), (end, start)):
                    edge_key = (directed_start, directed_end)
                    coarse_edge = coarse_mesh.edge_map.get(edge_key)
                    direct = fine_mesh.edge_map.get(edge_key)

                    if direct is not None:
                        if coarse_edge is not None:
                            coarse_edge.direct_successor = direct
                            coarse_edge.indirect_successor = None
                        continue

                    indirect = fine_mesh.edge_map.get((removed_vertex, directed_start))
                    if indirect is None:
                        raise RuntimeError(
                            "Образовавшееся в предыдущем уровне иерархии ребро не имеет indirect_successor"
                        )

                    existing = indirect_successor_by_edge.get(edge_key)
                    if existing is not None and existing != indirect:
                        raise RuntimeError("Для ребра уже определён другой indirect_successor")
                    indirect_successor_by_edge[edge_key] = indirect

                    if coarse_edge is not None:
                        coarse_edge.direct_successor = None
                        coarse_edge.indirect_successor = indirect

    ensure_symmetric_edges(coarse_mesh)

    for edge_key, coarse_edge in coarse_mesh.edge_map.items():
        if coarse_edge.direct_successor is None and coarse_edge.indirect_successor is None:
            direct = fine_mesh.edge_map.get(edge_key)
            if direct is not None:
                coarse_edge.direct_successor = direct
            else:
                indirect = indirect_successor_by_edge.get(edge_key)
                if indirect is None:
                    raise RuntimeError("Для ребра в предыдущем уровне иерархии не найден successor")
                coarse_edge.indirect_successor = indirect

        has_direct = coarse_edge.direct_successor is not None
        has_indirect = coarse_edge.indirect_successor is not None
        if has_direct == has_indirect:
            raise RuntimeError("У ребра в предыдущем уровне иерархии установлены оба successor")

    return coarse_mesh


def build_dk_hierarchy(mesh: DCELMesh) -> DKHierarchy:
    """
    Строит иерархию Добкина-Киркпатрика
    """
    fine_to_coarse_levels = [mesh]
    current_mesh = mesh

    while len(current_mesh.vertex_neighbors.keys()) > 3:
        independent_set = find_independent_set_for_dk(current_mesh)
        coarse_mesh = delete_independent_set_dk(current_mesh, independent_set) # класс DKTransition удалён

        if len(coarse_mesh.vertex_neighbors.keys()) >= len(current_mesh.vertex_neighbors.keys()):
            raise RuntimeError("Многогранник в DK Hierarchy не уменьшился")

        fine_to_coarse_levels.append(coarse_mesh)
        current_mesh = coarse_mesh

    levels = list(reversed(fine_to_coarse_levels))
    return DKHierarchy(levels) # класс DKTransition удалён


def get_candidate_vertices_dk(v_i: Point3D, e_i: HalfEdge, f_i: HalfEdge) -> set[Point3D]:
    """
    Кандидаты для v_{i+1}.
    """
    candidates = {v_i}

    for edge in (e_i, f_i):
        if edge.indirect_successor is not None:
            candidates.add(edge.indirect_successor.origin)
            continue

        direct_successor = edge.direct_successor
        if direct_successor is None:
            continue

        if direct_successor.origin_next is not None:
            candidates.add(direct_successor.origin_next.destination)
        if direct_successor.symmetric is not None and direct_successor.symmetric.destination_next is not None:
            candidates.add(direct_successor.symmetric.destination_next.destination)

    return candidates


def get_edge_candidates_for_same_vertex_dk(e_i: HalfEdge, f_i: HalfEdge) -> list[HalfEdge]:
    """
    Определяет рёбра-кандидаты в экстремальные для v_{i+1} == v_i.
    """
    result: list[HalfEdge] = []
    seen: set[HalfEdge] = set()

    def add(edge: HalfEdge | None) -> None:
        if edge is None or edge in seen:
            return
        seen.add(edge)
        result.append(edge)

    for edge in (e_i, f_i):
        if edge.indirect_successor is not None:
            add(edge.indirect_successor.symmetric)

        direct_successor = edge.direct_successor
        if direct_successor is None:
            continue
        add(direct_successor)
        add(direct_successor.origin_next)
        if direct_successor.symmetric is not None:
            add(direct_successor.symmetric.destination_next)

    return result


def get_extreme_edges_degenerate_dk(
    vertex: Point3D,
    edges: list[HalfEdge],
    axis_edge: tuple[Point3D, Point3D]
) -> tuple[HalfEdge, HalfEdge] | None:
    """
    Возвращает e_i, f_i для вырожденного случая их проекции.
    В остальных случаях возвращает None.
    """
    axis_start, axis_end = axis_edge
    e_i: HalfEdge | None = None
    f_i: HalfEdge | None = None

    for edge in edges:
        if edge is None or edge.origin != vertex:
            continue
        if edge.destination == axis_start:
            e_i = edge
        elif edge.destination == axis_end:
            f_i = edge

    if e_i is not None and f_i is not None:
        return e_i, f_i
    return None


def get_extreme_edges_geometric_dk(
    vertex: Point3D,
    candidate_edges: list[HalfEdge],
    axis_edge: tuple[Point3D, Point3D]
) -> tuple[HalfEdge, HalfEdge] | None:
    """
    Определяет экстремальные рёбра e_i и f_i с помощью геометрической проверки.
    """
    validated_candidates: list[HalfEdge] = []
    seen: set[HalfEdge] = set()
    for edge in candidate_edges:
        if edge is None or edge in seen:
            continue
        if edge.origin != vertex or edge.destination == vertex:
            continue
        validated_candidates.append(edge)
        seen.add(edge)

    if len(validated_candidates) < 2:
        return None
    if len(validated_candidates) == 2:
        return validated_candidates[0], validated_candidates[1]
    
    axis_start, axis_end = axis_edge
    axis_vector = axis_end - axis_start
    if axis_vector.dot(axis_vector) <= EPS * EPS:
        return None
    
    boundary_edges: list[HalfEdge] = []
    for edge in validated_candidates:
        previous_edge = edge.origin_next
        next_edge = edge.symmetric.destination_next if edge.symmetric is not None else None
        if previous_edge is None or next_edge is None:
            continue
        if previous_edge.origin != vertex or next_edge.origin != vertex:
            continue
        side_previous = calculate_signed_volume(vertex, edge.destination, vertex + axis_vector, previous_edge.destination)
        side_next = calculate_signed_volume(vertex, edge.destination, vertex + axis_vector, next_edge.destination)

        if abs(side_previous) <= EPS or abs(side_next) <= EPS:
            continue

        if side_previous * side_next > 0.0:
            boundary_edges.append(edge)

    if len(boundary_edges) != 2:
        return None
    return boundary_edges[0], boundary_edges[1]


def get_extreme_edges_dk(
    mesh: DCELMesh,
    vertex: Point3D,
    axis_edge: tuple[Point3D, Point3D],
    candidate_edges: list[HalfEdge] | None = None
) -> tuple[HalfEdge, HalfEdge] | None:
    """
    Находит e_i, f_i для экстремального запроса.
    """
    if candidate_edges is None:
        outgoing_edges = get_outgoing_edges(mesh, vertex)
        extreme_edges_degenerate = get_extreme_edges_degenerate_dk(vertex, outgoing_edges, axis_edge)
        if extreme_edges_degenerate is not None:
            return extreme_edges_degenerate
        return get_extreme_edges_geometric_dk(vertex, outgoing_edges, axis_edge)

    if not candidate_edges:
        return None

    extreme_edges_degenerate = get_extreme_edges_degenerate_dk(vertex, candidate_edges, axis_edge)
    if extreme_edges_degenerate is not None:
        return extreme_edges_degenerate

    extreme_edges = get_extreme_edges_geometric_dk(vertex, candidate_edges, axis_edge)
    if extreme_edges is not None:
        return extreme_edges

    return None


def get_initial_state_dk(
    mesh: DCELMesh,
    reference_face: tuple[Point3D, Point3D, Point3D],
    edge: tuple[Point3D, Point3D]
) -> tuple[Point3D, HalfEdge, HalfEdge] | None:
    """
    Возвращает v0, e0, f0 для экстремального запроса.
    """
    v0 = get_best_wrapping_vertex_by_scan_dk(reference_face, edge, mesh.vertex_neighbors.keys())
    if v0 is None:
        return None
    extreme_edges = get_extreme_edges_dk(mesh, v0, edge)
    if extreme_edges is None:
        return None
    return v0, extreme_edges[0], extreme_edges[1]


def make_extremal_query_dk(
    hierarchy: DKHierarchy,
    reference_face: tuple[Point3D, Point3D, Point3D],
    edge: tuple[Point3D, Point3D]
) -> Point3D | None:
    """
    Экстремальный запрос к иерархии.
    """
    state = get_initial_state_dk(hierarchy.levels[0], reference_face, edge)
    if state is None:
        return None

    v_i, e_i, f_i = state

    for level_index in range(len(hierarchy.levels) - 1):
        fine_mesh = hierarchy.levels[level_index + 1]
        candidate_vertices = get_candidate_vertices_dk(v_i, e_i, f_i)
        next_vertex = get_best_wrapping_vertex_by_scan_dk(reference_face, edge, candidate_vertices)
        if next_vertex is None:
            return None

        if next_vertex == v_i:
            candidate_edges = get_edge_candidates_for_same_vertex_dk(e_i, f_i)
            next_edges = get_extreme_edges_dk(fine_mesh, next_vertex, edge, candidate_edges)
        else:
            degree = len(fine_mesh.vertex_neighbors.get(next_vertex, set()))
            if degree > MAX_DEGREE_DK:
                raise RuntimeError(
                    f"Степень полученной v_i в иерархии превышает {MAX_DEGREE_DK}"
                )
            next_edges = get_extreme_edges_dk(fine_mesh, next_vertex, edge)

        if next_edges is None:
            raise RuntimeError(
                "Не удалось определить экстремальные рёбра для экстремального запроса в иерархии"
            )

        v_i, e_i, f_i = next_vertex, next_edges[0], next_edges[1]

    return v_i


def find_global_wrapped_point_dk(
    reference_face: tuple[Point3D, Point3D, Point3D],
    edge: tuple[Point3D, Point3D],
    subhulls: list[SubHull]
) -> Point3D | None:
    """
    Возвращает третью вершину следующей грани общей оболочки (extremal query по subhulls).
    """
    reference = face_third_vertex_for_edge_dk(reference_face, edge)
    if reference is None:
        return None

    best_vertex: Point3D | None = None
    best_key: tuple[int, float] | None = None

    for subhull in subhulls:
        if subhull.hierarchy is None:
            candidate = get_best_wrapping_vertex_by_scan_dk(
                reference_face, edge, subhull.points
            )
        else:
            candidate = make_extremal_query_dk(subhull.hierarchy, reference_face, edge)

        candidate_key = get_wrapping_angle_key_dk(edge, reference, candidate)
        if candidate_key is None:
            continue
        if best_key is None or candidate_key > best_key:
            best_vertex = candidate
            best_key = candidate_key

    if best_vertex is None or best_vertex == edge[0] or best_vertex == edge[1] or best_vertex == reference:
        return None
    return best_vertex


def find_start_edge_of_hull(points: list[Point3D]) -> tuple[Point3D, Point3D] | None:
    """
    Находит стартовое ребро выпуклой оболочки points.
    """
    if len(points) < 2:
        return None

    start_vertex = min(points, key=lambda point: (point.x, point.y, point.z))

    best_vertex = None
    best_key = None

    for candidate_vertex in points:
        if candidate_vertex == start_vertex:
            continue

        dx = candidate_vertex.x - start_vertex.x
        if dx <= EPS:
            continue

        key = (
            (candidate_vertex.y - start_vertex.y) / dx,
            (candidate_vertex.z - start_vertex.z) / dx,
        )

        if best_key is None or key < best_key:
            best_key = key
            best_vertex = candidate_vertex

    if best_vertex is None:
        return None

    return (start_vertex, best_vertex)


def find_initial_face(points: list[Point3D], subhulls: list[SubHull]) -> tuple[Point3D, Point3D, Point3D] | None:
    """
    Находит стартовую грань общей выпуклой оболочки subhulls.
    """
    start_edge = find_start_edge_of_hull(points)
    if start_edge is None:
        return None

    candidate_edges = [
        (start_edge[0], start_edge[1]),
        (start_edge[1], start_edge[0])
    ]

    for edge in candidate_edges:
        synthetic_vertex = get_initial_reference_face_third_vertex(edge[0], edge[1])
        synthetic_face = (edge[0], edge[1], synthetic_vertex)
        third_vertex = find_global_wrapped_point_dk(synthetic_face, edge, subhulls)
        if third_vertex is None:
            continue
        if third_vertex == edge[0] or third_vertex == edge[1]:
            continue

        oriented = orient_support_face((edge[0], edge[1], third_vertex), points)
        if oriented is not None:
            return oriented

    return None


def add_face_to_frontier(
    face: tuple[Point3D, Point3D, Point3D],
    faces: dict[frozenset[Point3D], tuple[Point3D, Point3D, Point3D]],
    open_edges: set[tuple[Point3D, Point3D]],
    queue: deque[tuple[Point3D, Point3D]],
    open_edge_owner: dict[tuple[Point3D, Point3D], tuple[Point3D, Point3D, Point3D]] | None = None
) -> bool:
    """
    Добавляет грань и обновляет множество открытых рёбер.
    """
    key = get_face_key(face)
    if key in faces:
        return False

    faces[key] = face

    for edge in get_face_edges(face):
        reverse_edge = (edge[1], edge[0])
        if reverse_edge in open_edges:
            open_edges.remove(reverse_edge)
            if open_edge_owner is not None:
                open_edge_owner.pop(reverse_edge, None)
        else:
            open_edges.add(edge)
            queue.append(edge)
            if open_edge_owner is not None:
                open_edge_owner[edge] = face

    return True


def get_unique_points(points: list[Point3D]) -> list[Point3D]:
    return list(set(points))


def build_subhull(points: list[Point3D]) -> SubHull:
    points = get_unique_points(points)

    if len(points) < 4:
        return SubHull(points=points, mesh=preparata_hong_hull(points), hierarchy=None)

    mesh = preparata_hong_hull(points)
    hierarchy = build_dk_hierarchy(mesh)
    return SubHull(points=points, mesh=mesh, hierarchy=hierarchy)


def chans_step(points: list[Point3D], m: int) -> DCELMesh | None:
    """
    основная часть алгоритма
    """
    n = len(points)
    if n < 4:
        return None

    subsets = []
    for start_index in range(0, n, m):
        subsets.append(points[start_index:min(start_index + m, n)])

    subhulls = [build_subhull(subset) for subset in subsets]
    if not subhulls:
        raise RuntimeError(
            "Не удалось создать оболочки поднаборов в ходе шага алгоритма Чана"
        )

    initial_face = find_initial_face(points, subhulls)
    if initial_face is None:
        return None

    faces = {}
    open_edges = set()
    queue = deque()
    open_edge_owner = {}
    add_face_to_frontier(initial_face, faces, open_edges, queue, open_edge_owner)

    max_faces = 2 * m - 4

    while open_edges:
        if len(faces) > max_faces:
            return None

        if not queue:
            queue.append(next(iter(open_edges)))

        current_edge = queue.popleft()
        if current_edge not in open_edges:
            continue

        current_face = open_edge_owner.get(current_edge)
        if current_face is None:
            return None
        
        wrap_edge = (current_edge[1], current_edge[0])
        wrapped_point = find_global_wrapped_point_dk(current_face, wrap_edge, subhulls)
        if wrapped_point is None:
            return None

        new_face = (wrap_edge[0], wrap_edge[1], wrapped_point)
        add_face_to_frontier(new_face, faces, open_edges, queue, open_edge_owner)

    if len(faces) > max_faces:
        return None

    return build_mesh_from_faces(faces)


def chans_algorithm(points: list[Point3D]) -> DCELMesh:
    """
    Итерирует m, вызывая шаг алгоритма
    """
    n = len(points)

    t = 1
    while True:
        # m : 4, 16, 256, 65536, 4294967296, ...
        m = min(2 ** (2 ** t), n)

        convex_hull = chans_step(points, m)

        if convex_hull is not None:
            return convex_hull

        if m == n:
            raise ValueError(
                "Не удалось построить оболочку. Вероятно, вход содержит вырожденность."
            )

        t += 1