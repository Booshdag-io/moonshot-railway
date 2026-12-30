import json
import math
import sys

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

DETOUR_TARGET = 1.45
COVER_TARGET = 0.65
COVER_TOPN = 500
TREE_MILP_SECONDS = 20.0
TSP_MILP_SECONDS = 45.0


def edge_len(nodes, edge):
    a, b = edge
    return math.dist(nodes[a], nodes[b])


def network_len(nodes, edges):
    return sum(edge_len(nodes, e) for e in edges)


def sample_segment(a, b, step):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    length = float(np.linalg.norm(b - a))
    count = max(2, int(length / step) + 1)
    return a + (b - a) * np.linspace(0.0, 1.0, count)[:, None]


def sample_network(nodes, edges, step=0.05):
    chunks = []
    for a, b in edges:
        chunks.append(sample_segment(nodes[a], nodes[b], step))
    return np.vstack(chunks) if chunks else np.zeros((0, 2))


def coverage_mask(points, nodes, edges, step=0.05):
    samples = sample_network(nodes, edges, step)
    if len(samples) == 0:
        return np.zeros(len(points), dtype=bool)
    d = cKDTree(samples).query(points, k=1)[0]
    return d <= 1.0 + 1e-12


def mst_edges(points):
    d = cdist(points, points)
    tree = nx.minimum_spanning_tree(nx.from_numpy_array(d))
    return sorted({(min(a, b), max(a, b)) for a, b in tree.edges()})


def make_2ec_greedy(points, tree_edges):
    n = len(points)
    edges = set((min(a, b), max(a, b)) for a, b in tree_edges)
    d = cdist(points, points)
    while True:
        graph = nx.Graph()
        graph.add_nodes_from(range(n))
        graph.add_edges_from(edges)
        bridges = [(min(a, b), max(a, b)) for a, b in nx.bridges(graph)]
        if not bridges:
            return sorted(edges)
        bridge_set = set(bridges)
        tree = nx.Graph()
        tree.add_nodes_from(range(n))
        tree.add_edges_from(nx.bfs_edges(graph, 0))
        best = None
        best_ratio = -1.0
        for u in range(n):
            for v in range(u + 1, n):
                if (u, v) in edges:
                    continue
                path = nx.shortest_path(tree, u, v)
                covered = sum(
                    1
                    for a, b in zip(path, path[1:])
                    if (min(a, b), max(a, b)) in bridge_set
                )
                if covered <= 0:
                    continue
                ratio = covered / d[u, v]
                if ratio > best_ratio:
                    best_ratio = ratio
                    best = (u, v)
        if best is None:
            return sorted(edges)
        edges.add(best)


def tree_aug_milp(points, time_limit=TREE_MILP_SECONDS):
    """Minimum-length set of chords covering every MST edge."""
    n = len(points)
    d = cdist(points, points)
    tree = nx.minimum_spanning_tree(nx.from_numpy_array(d))
    tree_edges = [(min(a, b), max(a, b)) for a, b in tree.edges()]
    tree_index = {e: i for i, e in enumerate(tree_edges)}
    parent = [-1] * n
    depth = [0] * n
    order = [0]
    for u in order:
        for v in tree.neighbors(u):
            if v == parent[u]:
                continue
            parent[v] = u
            depth[v] = depth[u] + 1
            order.append(v)

    def path_edges(u, v):
        out = []
        while depth[u] > depth[v]:
            out.append(tree_index[(min(u, parent[u]), max(u, parent[u]))])
            u = parent[u]
        while depth[v] > depth[u]:
            out.append(tree_index[(min(v, parent[v]), max(v, parent[v]))])
            v = parent[v]
        while u != v:
            out.append(tree_index[(min(u, parent[u]), max(u, parent[u]))])
            u = parent[u]
            out.append(tree_index[(min(v, parent[v]), max(v, parent[v]))])
            v = parent[v]
        return out

    candidates = []
    weights = []
    for u in range(n):
        for v in range(u + 1, n):
            if (u, v) in tree_index:
                continue
            candidates.append((u, v))
            weights.append(d[u, v])

    rows = []
    cols = []
    data = []
    for j, (u, v) in enumerate(candidates):
        for i in path_edges(u, v):
            rows.append(i)
            cols.append(j)
            data.append(1.0)
    a = csr_matrix((data, (rows, cols)), shape=(len(tree_edges), len(candidates)))
    c = np.asarray(weights, dtype=float)
    try:
        result = milp(
            c,
            integrality=np.ones(len(c), dtype=int),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, 1.0, np.inf),
            options={"time_limit": time_limit, "mip_rel_gap": 0.0},
        )
    except Exception:
        return None
    if result.status != 0 or result.x is None:
        return None
    chosen = [candidates[i] for i, x in enumerate(result.x) if x > 0.5]
    edges = set(tree_edges) | set((min(a, b), max(a, b)) for a, b in chosen)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    if not nx.is_connected(graph) or list(nx.bridges(graph)):
        return None
    return sorted(edges)


def min_2ecss_milp(points, time_limit=TSP_MILP_SECONDS):
    """Exact minimum-length 2-edge-connected spanning subgraph by cut separation."""
    import time

    n = len(points)
    if n < 3:
        return None
    d = cdist(points, points)
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    c = np.asarray([d[u, v] for u, v in pairs], dtype=float)
    rows = []
    cols = []
    data = []
    for i, (u, v) in enumerate(pairs):
        rows.extend((u, v))
        cols.extend((i, i))
        data.extend((1.0, 1.0))
    degree_a = csr_matrix((data, (rows, cols)), shape=(n, len(pairs)))
    degree_lb = np.full(n, 2.0)
    degree_ub = np.full(n, np.inf)
    cuts = set()
    started = time.time()
    for _ in range(120):
        if time.time() - started > time_limit:
            return None
        cut_rows = []
        for cut in sorted(cuts, key=lambda s: tuple(sorted(s))):
            row = np.zeros(len(pairs), dtype=float)
            for i, (u, v) in enumerate(pairs):
                if (u in cut) != (v in cut):
                    row[i] = 1.0
            cut_rows.append(row)
        if cut_rows:
            a = vstack([degree_a, csr_matrix(np.vstack(cut_rows))], format="csr")
            lb = np.r_[degree_lb, np.full(len(cut_rows), 2.0)]
            ub = np.r_[degree_ub, np.full(len(cut_rows), np.inf)]
        else:
            a = degree_a
            lb = degree_lb
            ub = degree_ub
        remaining = max(1.0, time_limit - (time.time() - started))
        try:
            result = milp(
                c,
                integrality=np.ones(len(c), dtype=int),
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(a, lb, ub),
                options={"time_limit": remaining, "mip_rel_gap": 0.0},
            )
        except Exception:
            return None
        if result.status != 0 or result.x is None:
            return None
        selected = [pairs[i] for i, x in enumerate(result.x) if x > 0.5]
        graph = nx.Graph()
        graph.add_nodes_from(range(n))
        graph.add_edges_from(selected)
        new_cuts = set()
        if not nx.is_connected(graph):
            components = list(nx.connected_components(graph))
            for comp in components[:-1]:
                side = frozenset(comp)
                other = frozenset(set(range(n)) - set(comp))
                new_cuts.add(min(side, other, key=lambda s: tuple(sorted(s))))
        else:
            bridges = list(nx.bridges(graph))
            if not bridges:
                return selected
            graph.remove_edges_from(bridges)
            for comp in nx.connected_components(graph):
                if len(comp) == n:
                    continue
                side = frozenset(comp)
                other = frozenset(set(range(n)) - set(comp))
                new_cuts.add(min(side, other, key=lambda s: tuple(sorted(s))))
        added = 0
        for cut in new_cuts:
            key = tuple(sorted(cut))
            complement = tuple(sorted(set(range(n)) - set(cut)))
            canonical = min(key, complement)
            normalized = frozenset(canonical)
            if normalized not in cuts:
                cuts.add(normalized)
                added += 1
        if added == 0:
            return None
    return None


def tsp_heuristic(points):
    n = len(points)
    d = cdist(points, points)
    best = None
    best_length = math.inf
    for start in range(n):
        remaining = set(range(n))
        remaining.remove(start)
        tour = [start]
        while remaining:
            u = tour[-1]
            v = min(remaining, key=lambda x: d[u, x])
            tour.append(v)
            remaining.remove(v)
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                a = tour[i]
                b = tour[(i + 1) % n]
                for j in range(i + 2, n):
                    c = tour[j]
                    e = tour[(j + 1) % n]
                    if i == 0 and j == n - 1:
                        continue
                    if d[a, c] + d[b, e] < d[a, b] + d[c, e] - 1e-9:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        improved = True
        length = sum(d[tour[i], tour[(i + 1) % n]] for i in range(n))
        if length < best_length:
            best_length = length
            best = tour[:]
    return sorted(
        {
            (min(best[i], best[(i + 1) % n]), max(best[i], best[(i + 1) % n]))
            for i in range(n)
        }
    )


def shortest_matrix(points, edges):
    n = len(points)
    a = np.full((n, n), 1e18)
    np.fill_diagonal(a, 0.0)
    for u, v in edges:
        w = math.dist(points[u], points[v])
        a[u, v] = a[v, u] = min(a[u, v], w)
    for k in range(n):
        a = np.minimum(a, a[:, k, None] + a[None, k, :])
    return a


def detour_mean(d, dist):
    vals = []
    for i in range(len(d)):
        for j in range(i + 1, len(d)):
            if d[i, j] > 1e-9:
                vals.append(dist[i, j] / d[i, j])
    return float(np.mean(vals)) if vals else 0.0


def augment_detour(points, edges, target, max_edges=180):
    n = len(points)
    d = cdist(points, points)
    d_nan = d.copy()
    np.fill_diagonal(d_nan, np.inf)
    current = set(edges)
    mask = np.triu(np.ones((n, n), dtype=bool), 1)
    while len(current) < max_edges:
        dist = shortest_matrix(points, current)
        if detour_mean(d, dist) <= target:
            break
        old_sum = float(np.sum(dist[mask] / d_nan[mask]))
        best = None
        best_efficiency = 0.0
        for u in range(n):
            for v in range(u + 1, n):
                if (u, v) in current:
                    continue
                w = d[u, v]
                candidate = np.minimum(
                    dist,
                    np.minimum(
                        dist[:, u][:, None] + w + dist[v, :][None, :],
                        dist[:, v][:, None] + w + dist[u, :][None, :],
                    ),
                )
                new_sum = float(np.sum(candidate[mask] / d_nan[mask]))
                efficiency = (old_sum - new_sum) / w
                if efficiency > best_efficiency:
                    best_efficiency = efficiency
                    best = (u, v)
        if best is None:
            break
        current.add(best)
    return sorted(current)


def nearest_on_network(x, nodes, edge_list):
    a = np.asarray([nodes[u] for u, v in edge_list], dtype=float)
    b = np.asarray([nodes[v] for u, v in edge_list], dtype=float)
    ab = b - a
    denom = np.sum(ab * ab, axis=1)
    t = np.sum((x[None, :] - a) * ab, axis=1) / np.maximum(denom, 1e-18)
    t = np.clip(t, 0.0, 1.0)
    p = a + t[:, None] * ab
    dist = np.linalg.norm(x[None, :] - p, axis=1)
    k = int(np.argmin(dist))
    return float(dist[k]), k, float(t[k]), p[k], edge_list[k]


def greedy_cover(points, base_edges, people, target, topn=COVER_TOPN):
    nodes = [[float(x), float(y)] for x, y in points]
    edges = set((min(a, b), max(a, b)) for a, b in base_edges)
    all_xy = np.asarray(people, dtype=float)[:, :2]
    weights = np.asarray(people, dtype=float)[:, 2]
    total = float(weights.sum())
    covered = coverage_mask(all_xy, nodes, edges)
    cov = float(weights[covered].sum() / total)
    while cov < target:
        uncovered = np.flatnonzero(~covered)
        if len(uncovered) == 0:
            break
        order = uncovered[np.argsort(-weights[uncovered])]
        candidates = order[:topn]
        uncovered_xy = all_xy[uncovered]
        uncovered_weights = weights[uncovered]
        index = cKDTree(uncovered_xy)
        edge_list = sorted(edges)
        best = None
        for cell_index in candidates:
            x = all_xy[cell_index]
            distance_to_network, edge_index, t, attach_point, edge_pair = nearest_on_network(
                x, nodes, edge_list
            )
            length = float(np.linalg.norm(x - attach_point))
            if length < 0.05:
                continue
            segment = sample_segment(attach_point, x, 0.5)
            hits = set()
            for sample in segment:
                hits.update(index.query_ball_point(sample, 1.0))
            if not hits:
                continue
            gain = float(uncovered_weights[list(hits)].sum())
            ratio = gain / max(length, 0.01)
            if best is None or ratio > best[0]:
                best = (ratio, x, attach_point, t, edge_pair, length)
        if best is None:
            break
        _, x, attach_point, t, edge_pair, _ = best
        a, b = edge_pair
        branch_node = len(nodes)
        nodes.append([float(x[0]), float(x[1])])
        if t <= 1e-8:
            attach_node = a
        elif t >= 1.0 - 1e-8:
            attach_node = b
        else:
            attach_node = len(nodes)
            nodes.append([float(attach_point[0]), float(attach_point[1])])
            edges.remove((min(a, b), max(a, b)))
            edges.add((min(a, attach_node), max(a, attach_node)))
            edges.add((min(b, attach_node), max(b, attach_node)))
        edges.add((min(attach_node, branch_node), max(attach_node, branch_node)))
        segment = sample_segment(attach_point, x, 0.05)
        added = cKDTree(segment).query(all_xy, k=1)[0] <= 1.0 + 1e-12
        covered |= added
        cov = float(weights[covered].sum() / total)
    return nodes, sorted(edges), cov


def valid_2ec(points, edges):
    if not edges:
        return False
    graph = nx.Graph()
    graph.add_nodes_from(range(len(points)))
    graph.add_edges_from(edges)
    return nx.is_connected(graph) and not list(nx.bridges(graph))


def build_network(city):
    points = np.asarray(city["peaks"], dtype=float)
    people = city["people"]
    n = len(points)
    candidates = []

    if n >= 3:
        exact = min_2ecss_milp(points)
        if exact is not None and valid_2ec(points, exact):
            candidates.append(("2ecss", exact))
    tree_milp = tree_aug_milp(points)
    if tree_milp is not None and valid_2ec(points, tree_milp):
        candidates.append(("tree_milp", tree_milp))
    candidates.append(("tsp", tsp_heuristic(points)))
    candidates.append(("mst_greedy", make_2ec_greedy(points, mst_edges(points))))

    unique = []
    seen = set()
    for name, edges in candidates:
        key = frozenset(edges)
        if key not in seen:
            seen.add(key)
            unique.append((name, edges))

    best = None
    for name, core in unique:
        if not valid_2ec(points, core):
            continue
        enriched = augment_detour(points, core, DETOUR_TARGET)
        nodes, edges, cov = greedy_cover(points, enriched, people, COVER_TARGET)
        length = network_len(nodes, edges)
        if best is None or length < best[0]:
            best = (length, name, nodes, edges, cov)
    if best is None:
        # Fallback: a connected star is always possible.
        edges = [(0, i) for i in range(1, n)]
        nodes = [[float(x), float(y)] for x, y in points]
        return {"nodes": nodes, "links": edges, "peaks": list(range(n))}
    _, _, nodes, edges, _ = best
    return {"nodes": nodes, "links": [[a, b] for a, b in edges], "peaks": list(range(n))}


def main():
    city = json.load(open(sys.argv[1], "r", encoding="utf-8"))
    network = build_network(city)
    json.dump(network, open(sys.argv[2], "w", encoding="utf-8"), separators=(",", ":"))


if __name__ == "__main__":
    main()
