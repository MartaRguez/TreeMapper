"""
TreeMapper pipeline.

Topology-aware individual tree segmentation from LiDAR point clouds.
The pipeline voxelizes a `.las` cloud, detects trunks at ground level,
builds a Mapper graph over the voxels, propagates labels from trunks
through the graph (BFS with edge pruning), and finally extends the
classification to the full cloud via weighted KNN.
"""

import itertools
import time
from itertools import product as iproduct
from pathlib import Path
from typing import Literal, Tuple

import laspy
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import MinMaxScaler


# ==========================
# 1. LAS READING
# ==========================

def read_las(filepath: Path) -> pd.DataFrame:
    """Read a LAS point cloud into a DataFrame with X, Y, Z columns."""
    las = laspy.read(filepath)
    return pd.DataFrame({
        'X': np.array(las.x),
        'Y': np.array(las.y),
        'Z': np.array(las.z),
    })


# ==========================
# 2. VOXELIZATION
# ==========================

def voxelize(df: pd.DataFrame, voxel_size: float = 0.07,
             output_dir: Path = None) -> pd.DataFrame:
    """Downsample the cloud by averaging points within voxels of fixed size."""
    coords = df[['X', 'Y', 'Z']].values
    keys   = np.floor(coords / voxel_size).astype(np.int32)
    df2    = pd.DataFrame({
        'X': coords[:, 0], 'Y': coords[:, 1], 'Z': coords[:, 2],
        'vx': keys[:, 0],  'vy': keys[:, 1],  'vz': keys[:, 2],
    })
    result = (
        df2.groupby(['vx', 'vy', 'vz'])[['X', 'Y', 'Z']]
        .mean()
        .reset_index(drop=True)
    )
    if output_dir is not None:
        result.to_csv(Path(output_dir) / 'voxels.csv', index=False)
    return result


# ==========================
# 3. TRUNK DETECTION
# ==========================

def detect_trunks(
    df: pd.DataFrame,
    ground_height: float = 0.2,
    trunk_radius: float  = 0.3,
    min_points: int      = 40,
) -> Tuple[int, pd.DataFrame]:
    """Detect tree trunks at the base of the cloud using 2D DBSCAN."""
    z_min  = df['Z'].min()
    base   = df[df['Z'] <= z_min + ground_height]
    coords = base[['X', 'Y']].values
    labels = DBSCAN(eps=trunk_radius, min_samples=min_points).fit(coords).labels_
    n_trees = len(set(labels)) - (1 if -1 in labels else 0)

    rows = []
    for tid in range(n_trees):
        pts = base[labels == tid]
        rows.append({
            'tree_id'  : tid,
            'X'        : float(pts['X'].mean()),
            'Y'        : float(pts['Y'].mean()),
            'Z'        : float(pts['Z'].mean()),
            'n_points' : int(len(pts)),
        })
    trunk_df = pd.DataFrame(rows)

    for _, r in trunk_df.iterrows():
        print(f"      Trunk {int(r.tree_id)}: "
              f"({r.X:.2f}, {r.Y:.2f}, {r.Z:.2f})  [{int(r.n_points)} pts]")

    return n_trees, trunk_df


# ==========================
# 4. ADAPTIVE N_CUBES
# ==========================

def _compute_n_cubes(
    n_trees: int,
    base_cubes_per_tree: int = 8,
    min_cubes: int = 8,
    max_cubes: int = 70,
) -> int:
    """Scale the Mapper cover resolution with the number of detected trees."""
    return max(min_cubes, min(max_cubes, base_cubes_per_tree * n_trees))


# ==========================
# 5. MAPPER
# ==========================

def _build_cover(proj: np.ndarray, n_cubes: int, perc_overlap: float):
    """Build a regular hyperrectangular cover with the given overlap."""
    lo     = proj.min(axis=0)
    hi     = proj.max(axis=0)
    ranges = hi - lo
    n      = n_cubes

    inner_range = ((n - 1) / n) * ranges
    inset       = (ranges - inner_range) / 2.0
    radius      = ranges / (2.0 * n * (1.0 - perc_overlap))

    centers_per_dim = [
        np.linspace(lo[d] + inset[d], hi[d] - inset[d], n)
        for d in range(proj.shape[1])
    ]
    centers = [np.array(c) for c in iproduct(*centers_per_dim)]

    return centers, radius


def _process_cube(
    center: np.ndarray,
    radius: np.ndarray,
    proj: np.ndarray,
    data: np.ndarray,
    kdtree,
    eps: float,
    min_samples: int,
) -> list:
    """Cluster the points falling inside one cover element with DBSCAN."""
    r_l2       = float(np.linalg.norm(radius))
    candidates = np.array(kdtree.query_ball_point(center, r=r_l2), dtype=np.int64)
    if len(candidates) == 0:
        return []

    diff = np.abs(proj[candidates] - center)
    mask = np.all(diff <= radius, axis=1)
    idx  = candidates[mask]

    if len(idx) < min_samples:
        return []

    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=1).fit(data[idx]).labels_

    results = []
    for lbl in np.unique(labels):
        if lbl == -1:
            continue
        results.append(idx[labels == lbl])
    return results


def fast_mapper(
    data: np.ndarray,
    projection: Literal['xy', 'xyz'] = 'xyz',
    n_cubes: int = 16,
    overlap: float = 0.3,
    eps: float = 0.14,
    min_samples: int = 3,
    n_jobs: int = -1,
) -> dict:
    """Parallel implementation of the Mapper algorithm on the voxel cloud."""
    N = len(data)

    if projection == 'xy':
        proj = MinMaxScaler().fit_transform(data[:, :2])
    elif projection == 'xyz':
        proj = MinMaxScaler().fit_transform(data)
    else:
        raise ValueError("projection must be either 'xy' or 'xyz'.")

    centers, radius = _build_cover(proj, n_cubes, overlap)
    kdtree = cKDTree(proj)

    results = Parallel(n_jobs=n_jobs, prefer='threads')(
        delayed(_process_cube)(center, radius, proj, data, kdtree, eps, min_samples)
        for center in centers
    )

    point_nodes: list = [[] for _ in range(N)]
    nodes: dict       = {}
    node_id           = 0

    for cluster_list in results:
        for cluster_pts in cluster_list:
            nodes[node_id] = cluster_pts
            for pt in cluster_pts:
                point_nodes[pt].append(node_id)
            node_id += 1

    edges: set = set()
    for pt_node_list in point_nodes:
        if len(pt_node_list) >= 2:
            for a, b in itertools.combinations(pt_node_list, 2):
                edges.add((min(a, b), max(a, b)))

    links: dict = {}
    for a, b in edges:
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)

    return {'nodes': nodes, 'links': links}


# ==========================
# 6. BOTTOM-UP CLASSIFICATION FROM TRUNKS
# ==========================

def _node_centroids(graph: dict, data: np.ndarray) -> dict:
    """Return the (x, y, z) centroid of each Mapper node."""
    info = {}
    for node_id, indices in graph['nodes'].items():
        pts = data[indices]
        info[node_id] = {
            'x': float(pts[:, 0].mean()),
            'y': float(pts[:, 1].mean()),
            'z': float(pts[:, 2].mean()),
        }
    return info


def _initialize_from_trunks(
    graph: dict,
    node_centroids: dict,
    trunk_df: pd.DataFrame,
    data: np.ndarray,
    trunk_z_margin: float = 0.5,
) -> Tuple[dict, dict]:
    """Seed the BFS by mapping each trunk to its closest low-altitude node."""
    tree_assignments: dict = {}
    tree_state: dict       = {}

    z_min       = float(data[:, 2].min())
    z_max_trunk = z_min + trunk_z_margin

    trunk_candidates = {
        nid: c for nid, c in node_centroids.items()
        if c['z'] <= z_max_trunk
    }
    if not trunk_candidates:
        trunk_candidates = node_centroids

    for _, row in trunk_df.iterrows():
        tid   = int(row['tree_id'])
        trunk = np.array([row['X'], row['Y'], row['Z']])

        best_node, best_dist = None, float('inf')
        for node_id, c in trunk_candidates.items():
            d = float(np.linalg.norm(trunk - np.array([c['x'], c['y'], c['z']])))
            if d < best_dist:
                best_dist, best_node = d, node_id

        tree_assignments[best_node] = tid
        tree_state[tid] = {
            'base_x': float(row['X']),
            'base_y': float(row['Y']),
            'x'     : node_centroids[best_node]['x'],
            'y'     : node_centroids[best_node]['y'],
        }

    return tree_assignments, tree_state


def _classify_nodes(
    graph: dict,
    node_centroids: dict,
    tree_assignments: dict,
    tree_state: dict,
    weight_connections: float = 0.6,
    weight_xy: float = 0.4,
) -> Tuple[dict, dict]:
    """Propagate tree labels through the graph by BFS from trunk seeds."""
    from collections import deque

    EPS   = 0.1
    alpha = 0.3

    node_confidences = {nid: 1.0 for nid in tree_assignments}
    queue   = deque(tree_assignments.keys())
    visited = set(tree_assignments.keys())

    while queue:
        current = queue.popleft()

        for nb in graph['links'].get(current, []):
            if nb in visited:
                continue
            visited.add(nb)

            c       = node_centroids[nb]
            node_xy = np.array([c['x'], c['y']])
            scores  = {}

            for tid, state in tree_state.items():
                neighbors  = graph['links'].get(nb, [])
                classified = [n for n in neighbors if n in tree_assignments]
                s_conn = (
                    sum(1 for n in classified if tree_assignments[n] == tid)
                    / len(classified)
                ) if classified else 0.5

                dist_xy = float(np.linalg.norm(
                    node_xy - np.array([state['base_x'], state['base_y']])
                ))
                scores[tid] = weight_connections * s_conn + weight_xy / (dist_xy + EPS)

            total = sum(scores.values())
            probs = {tid: s / total for tid, s in scores.items()} if total > 0 \
                    else {tid: 1 / len(scores) for tid in scores}
            best  = max(probs, key=lambda t: probs[t])

            tree_assignments[nb] = best
            node_confidences[nb] = probs[best]

            state = tree_state[best]
            state['x'] = (1 - alpha) * state['x'] + alpha * c['x']
            state['y'] = (1 - alpha) * state['y'] + alpha * c['y']

            queue.append(nb)

    # Fallback: isolated nodes not reached by BFS
    for nid, c in node_centroids.items():
        if nid in tree_assignments:
            continue
        node_xy = np.array([c['x'], c['y']])
        scores  = {
            tid: 1.0 / (float(np.linalg.norm(
                node_xy - np.array([state['base_x'], state['base_y']])
            )) + EPS)
            for tid, state in tree_state.items()
        }
        total = sum(scores.values())
        best  = max(scores, key=lambda t: scores[t])
        tree_assignments[nid] = best
        node_confidences[nid] = scores[best] / total

    return tree_assignments, node_confidences


def _prune_graph(
    graph: dict,
    node_centroids: dict,
    tree_assignments: dict,
    trunk_df: pd.DataFrame,
) -> dict:
    """Remove edges connecting nodes from different trees that are too far apart."""
    trunk_xy = trunk_df[['X', 'Y']].values
    if len(trunk_xy) < 2:
        return graph

    min_trunk_dist = float('inf')
    for i in range(len(trunk_xy)):
        for j in range(i + 1, len(trunk_xy)):
            d = float(np.linalg.norm(trunk_xy[i] - trunk_xy[j]))
            if d < min_trunk_dist:
                min_trunk_dist = d

    threshold = min_trunk_dist * 0.5
    print(f"      Graph pruning: threshold={threshold:.2f} m "
          f"(min. trunk distance={min_trunk_dist:.2f} m)")

    pruned_links: dict = {}
    n_removed = 0

    for node_a, neighbors in graph['links'].items():
        tree_a = tree_assignments.get(node_a)
        ca     = node_centroids[node_a]
        xy_a   = np.array([ca['x'], ca['y']])

        kept = []
        for node_b in neighbors:
            tree_b = tree_assignments.get(node_b)
            cb     = node_centroids[node_b]
            xy_b   = np.array([cb['x'], cb['y']])

            if tree_a == tree_b or float(np.linalg.norm(xy_a - xy_b)) <= threshold:
                kept.append(node_b)
            else:
                n_removed += 1

        if kept:
            pruned_links[node_a] = kept

    print(f"      Edges removed: {n_removed // 2}")
    return {'nodes': graph['nodes'], 'links': pruned_links}


def classify_voxels(
    graph: dict,
    vox: pd.DataFrame,
    trunk_df: pd.DataFrame,
    weight_connections: float = 0.6,
    weight_xy: float = 0.4,
    trunk_z_margin: float = 0.5,
) -> pd.DataFrame:
    """Assign every voxel to a tree id by propagating labels through the Mapper graph."""
    data     = vox[['X', 'Y', 'Z']].values
    node_cen = _node_centroids(graph, data)

    tree_assignments, tree_state = _initialize_from_trunks(
        graph, node_cen, trunk_df, data,
        trunk_z_margin=trunk_z_margin,
    )

    # Pass 1: initial XY-distance assignment used by _prune_graph
    EPS = 0.1
    initial_assignments = dict(tree_assignments)
    for node_id, c in node_cen.items():
        if node_id in initial_assignments:
            continue
        node_xy = np.array([c['x'], c['y']])
        scores  = {
            tid: 1.0 / (float(np.linalg.norm(
                node_xy - np.array([state['base_x'], state['base_y']])
            )) + EPS)
            for tid, state in tree_state.items()
        }
        initial_assignments[node_id] = max(scores, key=lambda t: scores[t])

    # Pass 2: prune cross-tree edges
    pruned_graph = _prune_graph(graph, node_cen, initial_assignments, trunk_df)

    # Pass 3: BFS over the pruned graph
    tree_assignments, node_conf = _classify_nodes(
        pruned_graph, node_cen, tree_assignments, tree_state,
        weight_connections, weight_xy,
    )

    tree_id_arr = np.full(len(vox), -1, dtype=np.int32)
    conf_arr    = np.full(len(vox), np.nan, dtype=np.float32)

    for node_id, indices in graph['nodes'].items():
        if node_id in tree_assignments:
            tree_id_arr[indices] = tree_assignments[node_id]
            conf_arr[indices]    = node_conf.get(node_id, 0.5)

    df_out               = vox.copy()
    df_out['tree_id']    = tree_id_arr
    df_out['confidence'] = conf_arr
    return df_out


# ==========================
# 7. EXPORT GRAPH GEOMETRY
# ==========================

def export_graph_geometry(
    graph: dict,
    node_cen: dict,
    output_dir: Path,
    connections_density: int = 10,
) -> None:
    """Export node centroids and edge polylines as CSV for external visualization."""
    rows_cen = [
        {'X': c['x'], 'Y': c['y'], 'Z': c['z']}
        for c in node_cen.values()
    ]
    pd.DataFrame(rows_cen).to_csv(output_dir / 'node_centroids.csv', index=False)
    print(f"      node_centroids.csv  -> {len(rows_cen)} nodes")

    rows_con = []
    seen: set = set()

    for node_a, neighbors in graph['links'].items():
        ca = node_cen[node_a]
        for node_b in neighbors:
            key = (min(node_a, node_b), max(node_a, node_b))
            if key in seen:
                continue
            seen.add(key)

            cb   = node_cen[node_b]
            dist = float(np.linalg.norm(
                np.array([ca['x'], ca['y'], ca['z']]) -
                np.array([cb['x'], cb['y'], cb['z']])
            ))
            n_pts = max(2, int(dist * connections_density))

            for j in range(n_pts):
                t = j / (n_pts - 1) if n_pts > 1 else 0.0
                rows_con.append({
                    'X': ca['x'] + t * (cb['x'] - ca['x']),
                    'Y': ca['y'] + t * (cb['y'] - ca['y']),
                    'Z': ca['z'] + t * (cb['z'] - ca['z']),
                })

    pd.DataFrame(rows_con).to_csv(output_dir / 'connections.csv', index=False)
    print(f"      connections.csv     -> {len(seen)} edges, {len(rows_con)} points")


# ==========================
# 8. KNN — PROPAGATE TO FULL CLOUD
# ==========================

def _knn_vote(
    src_coords: np.ndarray,
    src_labels: np.ndarray,
    src_confs: np.ndarray,
    dst_coords: np.ndarray,
    n_cls: int,
    k: int,
    confidence_threshold: float,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted KNN majority vote with inverse-distance and confidence weighting."""
    kd  = cKDTree(src_coords)
    n   = len(dst_coords)
    ids = np.empty(n, dtype=np.int32)
    cfs = np.empty(n, dtype=np.float32)

    for start in range(0, n, batch_size):
        end  = min(start + batch_size, n)
        bs   = end - start
        dists, idx = kd.query(dst_coords[start:end], k=k, workers=-1)
        if k == 1:
            dists = dists[:, None]
            idx   = idx[:, None]

        nb_lbl  = src_labels[idx]
        nb_conf = src_confs[idx]
        w       = (1.0 / (dists.astype(np.float32) + 1e-6)) * nb_conf

        wm   = np.zeros((bs, n_cls), dtype=np.float32)
        rows = np.repeat(np.arange(bs), k)
        np.add.at(wm, (rows, nb_lbl.ravel()), w.ravel())

        win  = wm.argmax(axis=1).astype(np.int32)
        conf = wm[np.arange(bs), win] / (wm.sum(axis=1) + 1e-10)
        win[conf < confidence_threshold] = -1

        ids[start:end] = win
        cfs[start:end] = conf

    return ids, cfs


def propagate_to_full_cloud(
    vox_classified: pd.DataFrame,
    df_full: pd.DataFrame,
    k: int = 7,
    confidence_threshold: float = 0.55,
    batch_size: int = 200_000,
) -> pd.DataFrame:
    """Extend the voxel-level classification to every point of the original cloud."""
    src    = vox_classified[vox_classified['tree_id'] >= 0].copy()
    coords = src[['X', 'Y', 'Z']].values.astype(np.float32)
    labels = src['tree_id'].values.astype(np.int32)
    confs  = src['confidence'].fillna(0.5).values.astype(np.float32)
    dst    = df_full[['X', 'Y', 'Z']].values.astype(np.float32)
    n_cls  = int(labels.max()) + 1

    ids, cfs = _knn_vote(
        coords, labels, confs, dst,
        n_cls=n_cls, k=k,
        confidence_threshold=confidence_threshold,
        batch_size=batch_size,
    )

    noise_mask = ids == -1
    n_noise    = int(noise_mask.sum())

    if n_noise > 0:
        noise_ids, noise_cfs = _knn_vote(
            coords, labels, confs, dst[noise_mask],
            n_cls=n_cls, k=1,
            confidence_threshold=0.0,
            batch_size=batch_size,
        )
        ids[noise_mask] = noise_ids
        cfs[noise_mask] = noise_cfs
        print(f"      {n_noise:,} noise points reassigned to nearest neighbour")

    df_out               = df_full.copy()
    df_out['tree_id']    = ids
    df_out['confidence'] = cfs
    return df_out


# ==========================
# 9. FULL PIPELINE
# ==========================

def run_pipeline(
    las_file: Path,
    output_dir: Path,
    # Voxelization
    voxel_size: float = 0.07,
    # Trunks
    ground_height: float = 0.2,
    trunk_radius: float  = 0.3,
    min_trunk_points: int = 40,
    # Mapper
    projection: Literal['xy', 'xyz'] = 'xyz',
    base_cubes_per_tree: int = 8,
    min_cubes: int = 8,
    max_cubes: int = 70,
    overlap: float = 0.3,
    eps_factor: float = 2.0,        # eps_dbscan = voxel_size * eps_factor
    # Classification
    weight_connections: float = 0.6,
    weight_xy: float = 0.4,
    # KNN
    knn_k: int = 7,
    confidence_threshold: float = 0.55,
    trunk_z_margin: float = 0.5,
    # Export
    connections_density: int = 10,
) -> pd.DataFrame:
    """End-to-end pipeline: LAS -> trunks -> Mapper -> classification -> full cloud."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t_global = time.perf_counter()

    print("[1/6] Reading LAS file...")
    t0 = time.perf_counter()
    df = read_las(las_file)
    print(f"      {len(df):,} points  ({time.perf_counter()-t0:.1f}s)")

    print("[2/6] Detecting trunks (DBSCAN)...")
    t0 = time.perf_counter()
    n_trees, trunk_df = detect_trunks(df, ground_height, trunk_radius, min_trunk_points)
    print(f"      {n_trees} tree(s)  ({time.perf_counter()-t0:.1f}s)")

    if n_trees == 0:
        print("      [error] No trunks detected. Adjust ground_height or trunk_radius.")
        return pd.DataFrame()

    n_cubes = _compute_n_cubes(n_trees, base_cubes_per_tree, min_cubes, max_cubes)
    print(f"      adaptive n_cubes: {n_cubes}  "
          f"({base_cubes_per_tree} x {n_trees} trees, "
          f"clamped to [{min_cubes}, {max_cubes}])")

    print("[3/6] Voxelizing for Mapper...")
    t0 = time.perf_counter()
    vox = voxelize(df, voxel_size, output_dir)
    print(f"      {len(vox):,} voxels (from {len(df):,})  ({time.perf_counter()-t0:.1f}s)")

    eps_dbscan = voxel_size * eps_factor
    print(f"      eps_dbscan: {eps_dbscan:.4f} m  "
          f"(voxel_size {voxel_size} x eps_factor {eps_factor})")

    print(f"[4/6] Building Mapper graph "
          f"(projection={projection}, n_cubes={n_cubes}, eps={eps_dbscan:.3f})...")
    t0       = time.perf_counter()
    data_vox = vox[['X', 'Y', 'Z']].values

    graph = fast_mapper(
        data_vox,
        projection=projection,
        n_cubes=n_cubes,
        overlap=overlap,
        eps=eps_dbscan,
    )
    print(f"      {len(graph['nodes'])} nodes, {len(graph['links'])} edges  "
          f"({time.perf_counter()-t0:.1f}s)")

    print("[5/6] Classifying voxels (bottom-up from trunks)...")
    t0 = time.perf_counter()
    vox_classified = classify_voxels(
        graph, vox, trunk_df,
        weight_connections=weight_connections,
        weight_xy=weight_xy,
        trunk_z_margin=trunk_z_margin,
    )
    pct = (vox_classified['tree_id'] >= 0).mean()
    print(f"      {pct:.1%} voxels classified  ({time.perf_counter()-t0:.1f}s)")

    print("      Exporting graph geometry...")
    node_cen = _node_centroids(graph, data_vox)
    export_graph_geometry(graph, node_cen, output_dir, connections_density)

    print(f"[6/6] Propagating to {len(df):,} points (KNN)...")
    t0 = time.perf_counter()
    df_out = propagate_to_full_cloud(
        vox_classified, df, knn_k, confidence_threshold,
    )
    print(f"      ({time.perf_counter()-t0:.1f}s)")

    df_out['confidence'] = df_out['confidence'].fillna(1.0)
    df_out.to_csv(output_dir / 'classification.csv', index=False)

    tree_counts = df_out[df_out['tree_id'] >= 0]['tree_id'].value_counts().sort_index()
    n_unclass   = (df_out['tree_id'] < 0).sum()
    mean_conf   = df_out.loc[df_out['tree_id'] >= 0, 'confidence'].mean()

    print(f"\n{'='*50}")
    print(f"SUMMARY")
    print(f"{'='*50}")
    print(f"Total points     : {len(df_out):,}")
    print(f"Unclassified     : {n_unclass:,} ({n_unclass/len(df_out):.1%})")
    print(f"Mean confidence  : {mean_conf:.3f}")
    for tid, cnt in tree_counts.items():
        print(f"  Tree {tid}        : {cnt:,} points")
    print(f"Saved to         : {output_dir / 'classification.csv'}")
    print(f"\nTotal: {time.perf_counter()-t_global:.1f}s")

    return df_out