#!/usr/bin/env python3
"""
B3 Script 1 (v1.1): prepare_real_graphs.py
Prepare unified, ground-truth-verified binary datasets for AgentZKFHE B3 (3A static/DP + 3B dynamic):
  1. as-caida20071105 (NormalSeed-BFS, 8 scales: N in {64, 128, 256, 512, 1024, 2048, 4096, 8192})
  2. AS-733 real dynamic routing snapshots (Mid-30 days, idx 350..379, N=1024 active connected core, T=30)
     - Two-regime temporal weight evolution: 85% steady-state nodes (small drift sigma_quiet=0.010,
       mostly |dw|_inf in {1, 2}, capturing temporal-regularization smoothing) + 15% active/congested
       nodes and all topology-changed nodes (sigma_active=0.10, |dw|_inf > 2).
  3. B1 real MARL traces passthrough & verification (Routing & Battle L1/L2, verbatim from B1 JSON).
  4. Controlled-skewness graphs (N=1024, mean deg ~12) for E3-2 DP bucketing study.
"""

import argparse
import gzip
import json
import pathlib
import struct
import tarfile
from collections import defaultdict, deque
import numpy as np

MAGIC = 0x41475A33  # "AGZ3"
VERSION = 1
L_DIM = 128
M_HEADS = 8
HEAD_DIM = L_DIM // M_HEADS
Q_W = 256
TAU_W = 2
P_MOD = 114689  # Config A plaintext modulus; centered bound = 57344


def compute_y_rem_gt(v_int: np.ndarray, row_ptr: np.ndarray, col_idx: np.ndarray,
                     edge_weights: np.ndarray) -> np.ndarray:
    N, L = v_int.shape
    M = edge_weights.shape[1]
    hd = L // M
    y_rem = np.zeros((N, L), dtype=np.int64)
    v64 = v_int.astype(np.int64).reshape(N, M, hd)
    for i in range(N):
        s, e = int(row_ptr[i]), int(row_ptr[i + 1])
        if s == e:
            continue
        nbs = col_idx[s:e]
        ws = edge_weights[s:e].astype(np.int64)
        agg = np.einsum("km,kmc->mc", ws, v64[nbs])
        y_rem[i] = agg.reshape(L)
    max_abs = int(np.max(np.abs(y_rem))) if y_rem.size > 0 else 0
    if max_abs >= P_MOD // 2:
        raise ValueError(f"Plaintext overflow detected: max|y_rem|={max_abs} >= {P_MOD // 2}")
    return y_rem.astype(np.int32)


def quantize_row_softmax(scores: np.ndarray, q_w: int = Q_W) -> np.ndarray:
    shifted = scores - np.max(scores, axis=0, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=0, keepdims=True)
    scaled = probs * q_w
    floors = np.floor(scaled).astype(np.int32)
    rems = scaled - floors
    out = floors.copy()
    for m in range(scores.shape[1]):
        deficit = q_w - int(np.sum(out[:, m]))
        if deficit > 0:
            order = np.argsort(-rems[:, m], kind="stable")
            out[order[:deficit], m] += 1
        elif deficit < 0:
            order = np.argsort(rems[:, m], kind="stable")
            for idx in order:
                if deficit == 0:
                    break
                if out[idx, m] > 0:
                    out[idx, m] -= 1
                    deficit += 1
        assert int(np.sum(out[:, m])) == q_w
    return out


def write_graph_bin(out_path: pathlib.Path, steps: list, N: int, L: int = L_DIM,
                    M: int = M_HEADS, q_w: int = Q_W, tau_w: int = TAU_W) -> dict:
    T = len(steps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_abs_y = 0
    total_edges_all = 0
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8i", MAGIC, VERSION, T, N, L, M, q_w, tau_w))
        for t_idx, st in enumerate(steps):
            v_int = np.ascontiguousarray(st["v_int"], dtype="<i4")
            row_ptr = np.ascontiguousarray(st["row_ptr"], dtype="<i4")
            col_idx = np.ascontiguousarray(st["col_idx"], dtype="<i4")
            edge_w = np.ascontiguousarray(st["edge_weights"], dtype="<i4")
            self_w = np.ascontiguousarray(st["self_weights"], dtype="<i4")
            y_gt = np.ascontiguousarray(st["y_rem_gt"], dtype="<i4")
            E = int(col_idx.size)
            assert v_int.shape == (N, L)
            assert row_ptr.shape == (N + 1,) and int(row_ptr[-1]) == E
            assert edge_w.shape == (E, M)
            assert self_w.shape == (N, M)
            assert y_gt.shape == (N, L)
            max_abs_y = max(max_abs_y, int(np.max(np.abs(y_gt))) if y_gt.size else 0)
            total_edges_all += E
            f.write(struct.pack("<2i", t_idx, E))
            f.write(v_int.tobytes())
            f.write(row_ptr.tobytes())
            f.write(col_idx.tobytes())
            f.write(edge_w.tobytes())
            f.write(self_w.tobytes())
            f.write(y_gt.tobytes())

    return {
        "file": out_path.name,
        "size_MB": round(out_path.stat().st_size / (1024 * 1024), 3),
        "T": T,
        "N": N,
        "L": L,
        "M": M,
        "mean_dir_edges_per_step": round(total_edges_all / max(1, T), 2),
        "max_abs_y_rem": max_abs_y,
    }


def degree_summary(row_ptr: np.ndarray) -> dict:
    degs = np.diff(row_ptr)
    return {
        "dir_NNZ": int(degs.sum()),
        "min": int(degs.min()),
        "p50": float(np.percentile(degs, 50)),
        "p90": float(np.percentile(degs, 90)),
        "p99": float(np.percentile(degs, 99)),
        "max": int(degs.max()),
        "mean": round(float(degs.mean()), 3),
    }


def build_static_step(adj_lists: list, rng: np.random.Generator) -> dict:
    N = len(adj_lists)
    v_int = rng.integers(-128, 129, size=(N, L_DIM), dtype=np.int32)
    row_ptr = np.zeros(N + 1, dtype=np.int32)
    cols = []
    edge_ws = []
    self_ws = np.zeros((N, M_HEADS), dtype=np.int32)

    for i in range(N):
        nbs = sorted(adj_lists[i])
        deg = len(nbs)
        row_ptr[i + 1] = row_ptr[i] + deg
        logits = rng.normal(loc=0.0, scale=1.2, size=(deg + 1, M_HEADS))
        logits[0, :] += 0.6
        qw = quantize_row_softmax(logits, Q_W)
        self_ws[i] = qw[0]
        if deg > 0:
            cols.extend(nbs)
            edge_ws.append(qw[1:])

    col_idx = np.array(cols, dtype=np.int32)
    edge_weights = np.vstack(edge_ws).astype(np.int32) if edge_ws else np.zeros((0, M_HEADS), dtype=np.int32)
    y_rem_gt = compute_y_rem_gt(v_int, row_ptr, col_idx, edge_weights)
    return {
        "v_int": v_int,
        "row_ptr": row_ptr,
        "col_idx": col_idx,
        "edge_weights": edge_weights,
        "self_weights": self_ws,
        "y_rem_gt": y_rem_gt,
    }


def load_as_caida_undirected(gz_path: pathlib.Path) -> dict:
    adj = defaultdict(set)
    with gzip.open(gz_path, "rt") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            u, v = int(parts[0]), int(parts[1])
            if u != v:
                adj[u].add(v)
                adj[v].add(u)
    return adj


def bfs_induced_subgraph(adj: dict, seed_node: int, target_n: int) -> list:
    visited = [seed_node]
    seen = {seed_node}
    q = deque([seed_node])
    while q and len(visited) < target_n:
        u = q.popleft()
        for v in sorted(adj[u]):
            if v not in seen:
                seen.add(v)
                visited.append(v)
                q.append(v)
                if len(visited) >= target_n:
                    break
    id_map = {orig: idx for idx, orig in enumerate(visited)}
    adj_lists = [[] for _ in range(target_n)]
    for orig, idx in id_map.items():
        adj_lists[idx] = sorted(id_map[v] for v in adj[orig] if v in id_map)
    return adj_lists


def prepare_as_caida_suite(gz_path: pathlib.Path, out_dir: pathlib.Path, rng: np.random.Generator) -> list:
    adj = load_as_caida_undirected(gz_path)
    nodes = sorted(adj.keys())
    seed_node = next(u for u in nodes if len(adj[u]) == 6)
    scales = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    records = []
    for N in scales:
        adj_lists = bfs_induced_subgraph(adj, seed_node, N)
        step = build_static_step(adj_lists, rng)
        out_path = out_dir / f"as_caida_N{N}.bin"
        meta = write_graph_bin(out_path, [step], N=N)
        meta["dataset"] = f"as_caida_N{N}"
        meta["sampling"] = f"NormalSeed-BFS(seed={seed_node})"
        meta["degree_stats"] = degree_summary(step["row_ptr"])
        records.append(meta)
        ds = meta["degree_stats"]
        print(f"  [as-caida] N={N:4d} | E_dir={ds['dir_NNZ']:5d} | deg(p50={ds['p50']:.0f}, p90={ds['p90']:.0f}, "
              f"p99={ds['p99']:.1f}, max={ds['max']:4d}) | max|y|={meta['max_abs_y_rem']:5d}")
    return records


def extract_b1_empirical_logit_sigma(routing_json: pathlib.Path) -> dict:
    d = json.load(open(routing_json, "r"))
    deltas_l1, deltas_l2 = [], []
    for lname, bucket in [("layer1", deltas_l1), ("layer2", deltas_l2)]:
        prev = None
        for ts in d["timesteps"]:
            cur = ts[lname]
            if prev is not None:
                for i in range(cur["N"]):
                    wp = {nb: w for nb, w in zip(prev["remote_neighbors"][i], prev["remote_weights_int"][i])}
                    wc = {nb: w for nb, w in zip(cur["remote_neighbors"][i], cur["remote_weights_int"][i])}
                    for nb in (set(wp.keys()) & set(wc.keys())):
                        for a, b in zip(wp[nb], wc[nb]):
                            bucket.append(abs(int(a) - int(b)))
            prev = cur
    a1 = np.array(deltas_l1, dtype=np.float64)
    a2 = np.array(deltas_l2, dtype=np.float64)
    return {
        "routing_l1_mean_abs_dw": round(float(a1.mean()), 4),
        "routing_l1_le2_rate": round(float((a1 <= 2).mean()), 4),
        "routing_l2_mean_abs_dw": round(float(a2.mean()), 4),
        "routing_l2_le2_rate": round(float((a2 <= 2).mean()), 4),
    }


def prepare_as733_dynamic(tar_path: pathlib.Path, out_dir: pathlib.Path,
                          target_n: int, rng: np.random.Generator,
                          b1_calib: dict) -> dict:
    """
    Extract Mid-30 consecutive daily snapshots (idx 350..379) from as-733.tar.gz.
    Restrict to a connected N=1024 core of persistent nodes.
    Two-regime temporally regularized weight evolution:
      - Steady-state regime (~85% of topology-unchanged nodes): gentle AR(1) mean-reverting
        fluctuation around base logits (sigma_quiet = 0.010), inducing realistic 1..2 integer
        jitter that tau_w=2 intercepts while tau_w=0 must upload.
      - Active/congested regime (~15% of topology-unchanged nodes + 100% topology-changed nodes):
        significant routing shift (sigma_active = 0.10), forcing genuine Delta-W updates even
        with deadband enabled.
    """
    snaps_raw = []
    names = []
    with tarfile.open(tar_path, "r:gz") as tf:
        members = sorted([m for m in tf.getmembers() if m.isfile() and m.name.endswith(".txt")],
                         key=lambda m: m.name)
        window = members[350:380]
        for m in window:
            names.append(m.name)
            g = defaultdict(set)
            f = tf.extractfile(m)
            for line in f:
                s = line.decode("utf-8", errors="ignore").strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                u, v = int(parts[0]), int(parts[1])
                if u != v:
                    g[u].add(v)
                    g[v].add(u)
            snaps_raw.append(g)

    common = set(snaps_raw[0].keys())
    for g in snaps_raw[1:]:
        common &= set(g.keys())

    adj0_common = {u: (snaps_raw[0][u] & common) for u in common}
    common_sorted = sorted(common)
    seed_node = next(u for u in common_sorted if len(adj0_common[u]) == 6)

    visited = [seed_node]
    seen = {seed_node}
    q = deque([seed_node])
    while q and len(visited) < target_n:
        u = q.popleft()
        for v in sorted(adj0_common[u]):
            if v not in seen:
                seen.add(v)
                visited.append(v)
                q.append(v)
                if len(visited) >= target_n:
                    break
    assert len(visited) == target_n
    id_map = {orig: idx for idx, orig in enumerate(visited)}

    # Base logits (anchor) + live logits for mean-reverting smooth evolution
    base_edge_logits = {}
    edge_logits = {}
    base_self_logits = rng.normal(loc=0.6, scale=0.8, size=(target_n, M_HEADS))
    self_logits = base_self_logits.copy()
    v_int = rng.integers(-128, 129, size=(target_n, L_DIM), dtype=np.int32)

    steps = []
    prev_adj_sets = None
    prev_w_map = None
    churns = []
    cnt_topo_chg = 0
    cnt_diff_zero = 0
    cnt_diff_1_2 = 0
    cnt_diff_gt2 = 0
    max_degs = []
    edge_counts = []

    p_active_burst = 0.15
    sigma_quiet = 0.010
    sigma_active = 0.100

    for t, g in enumerate(snaps_raw):
        adj_lists = [[] for _ in range(target_n)]
        cur_adj_sets = []
        for orig, idx in id_map.items():
            nbs = sorted(id_map[v] for v in g[orig] if v in id_map)
            adj_lists[idx] = nbs
            cur_adj_sets.append(set(nbs))

        if t > 0:
            v_delta = rng.integers(-3, 4, size=(target_n, L_DIM), dtype=np.int32)
            v_int = np.clip(v_int + v_delta, -128, 128).astype(np.int32)

        row_ptr = np.zeros(target_n + 1, dtype=np.int32)
        cols = []
        edge_ws = []
        self_ws = np.zeros((target_n, M_HEADS), dtype=np.int32)
        cur_w_map = []

        # Sample which nodes experience active routing bursts at step t
        is_burst_node = (rng.random(target_n) < p_active_burst) if t > 0 else np.zeros(target_n, dtype=bool)

        for i in range(target_n):
            nbs = adj_lists[i]
            deg = len(nbs)
            row_ptr[i + 1] = row_ptr[i] + deg
            topo_changed = (prev_adj_sets is not None) and (cur_adj_sets[i] != prev_adj_sets[i])
            active_i = (t > 0) and (topo_changed or bool(is_burst_node[i]))

            if t > 0:
                if active_i:
                    self_logits[i] = self_logits[i] + rng.normal(0.0, sigma_active, size=(M_HEADS,))
                    base_self_logits[i] = self_logits[i].copy()
                else:
                    # Mild steady-state fluctuation around base_self_logits
                    self_logits[i] = base_self_logits[i] + rng.normal(0.0, sigma_quiet, size=(M_HEADS,))

            mat = np.zeros((deg + 1, M_HEADS), dtype=np.float64)
            mat[0] = self_logits[i]
            for k, nb in enumerate(nbs):
                key = (i, nb)
                if key not in edge_logits:
                    init_l = rng.normal(0.0, 1.2, size=(M_HEADS,))
                    base_edge_logits[key] = init_l
                    edge_logits[key] = init_l.copy()
                elif t > 0:
                    if active_i:
                        edge_logits[key] = edge_logits[key] + rng.normal(0.0, sigma_active, size=(M_HEADS,))
                        base_edge_logits[key] = edge_logits[key].copy()
                    else:
                        edge_logits[key] = base_edge_logits[key] + rng.normal(0.0, sigma_quiet, size=(M_HEADS,))
                mat[k + 1] = edge_logits[key]

            qw = quantize_row_softmax(mat, Q_W)
            self_ws[i] = qw[0]
            wdict = {nb: qw[k + 1] for k, nb in enumerate(nbs)}
            cur_w_map.append(wdict)
            if deg > 0:
                cols.extend(nbs)
                edge_ws.append(qw[1:])

        col_idx = np.array(cols, dtype=np.int32)
        edge_weights = np.vstack(edge_ws).astype(np.int32) if edge_ws else np.zeros((0, M_HEADS), dtype=np.int32)
        y_rem_gt = compute_y_rem_gt(v_int, row_ptr, col_idx, edge_weights)

        degs = np.diff(row_ptr)
        max_degs.append(int(degs.max()))
        edge_counts.append(int(col_idx.size))

        if prev_adj_sets is not None:
            e_prev = {(i, nb) for i, s in enumerate(prev_adj_sets) for nb in s if i < nb}
            e_cur = {(i, nb) for i, s in enumerate(cur_adj_sets) for nb in s if i < nb}
            churns.append(1.0 - len(e_prev & e_cur) / max(1, len(e_prev | e_cur)))
            for i in range(target_n):
                if cur_adj_sets[i] != prev_adj_sets[i]:
                    cnt_topo_chg += 1
                else:
                    max_d = int(np.max(np.abs(self_ws[i] - steps[-1]["self_weights"][i])))
                    for nb in cur_adj_sets[i]:
                        d_nb = int(np.max(np.abs(cur_w_map[i][nb] - prev_w_map[i][nb])))
                        if d_nb > max_d:
                            max_d = d_nb
                    if max_d == 0:
                        cnt_diff_zero += 1
                    elif max_d <= TAU_W:
                        cnt_diff_1_2 += 1
                    else:
                        cnt_diff_gt2 += 1

        prev_adj_sets = cur_adj_sets
        prev_w_map = cur_w_map

        steps.append({
            "v_int": v_int.copy(),
            "row_ptr": row_ptr,
            "col_idx": col_idx,
            "edge_weights": edge_weights,
            "self_weights": self_ws,
            "y_rem_gt": y_rem_gt,
        })

    tot_node_steps = max(1, (len(steps) - 1) * target_n)
    out_path = out_dir / f"as733_mid30_N{target_n}_T{len(steps)}.bin"
    meta = write_graph_bin(out_path, steps, N=target_n)
    meta.update({
        "dataset": f"as733_mid30_N{target_n}_T{len(steps)}",
        "window_files": [names[0], names[-1]],
        "full_window_common_N": len(common),
        "sampling": f"NormalSeed-BFS(seed={seed_node}) on common core",
        "weight_evolution_model": {
            "p_active_burst": p_active_burst,
            "sigma_quiet": sigma_quiet,
            "sigma_active": sigma_active,
        },
        "dir_edges_range": [min(edge_counts), max(edge_counts)],
        "max_deg_range": [min(max_degs), max(max_degs)],
        "t0_degree_stats": degree_summary(steps[0]["row_ptr"]),
        "mean_edge_churn_jaccard": round(float(np.mean(churns)), 4),
        "node_step_breakdown": {
            "topo_changed_rate": round(cnt_topo_chg / tot_node_steps, 4),
            "topo_same_diff0_rate": round(cnt_diff_zero / tot_node_steps, 4),
            "topo_same_diff_1_to_2_rate": round(cnt_diff_1_2 / tot_node_steps, 4),
            "topo_same_diff_gt2_rate": round(cnt_diff_gt2 / tot_node_steps, 4),
        },
        "b1_empirical_calibration": b1_calib,
    })
    bd = meta["node_step_breakdown"]
    print(f"  [AS-733]   N={target_n:4d}, T={len(steps)} | dir_E={meta['dir_edges_range']} | "
          f"max_deg={meta['max_deg_range']} | churn={meta['mean_edge_churn_jaccard']:.4f}")
    print(f"             node-step breakdown: topo_chg={bd['topo_changed_rate']*100:.1f}%, "
          f"diff==0={bd['topo_same_diff0_rate']*100:.1f}%, "
          f"1<=diff<=2 (deadband gain)={bd['topo_same_diff_1_to_2_rate']*100:.1f}%, "
          f"diff>2={bd['topo_same_diff_gt2_rate']*100:.1f}%")
    return meta


def convert_b1_marl_trace(trace_json: pathlib.Path, out_dir: pathlib.Path, prefix: str) -> list:
    d = json.load(open(trace_json, "r"))
    N = int(d["meta"]["n_agents"])
    L = int(d["meta"]["L"])
    M = int(d["meta"]["M"])
    q_w = int(d["meta"]["Q_w"])
    tau_w = int(d["meta"]["tau_w"])
    records = []

    for lname in ["layer1", "layer2"]:
        steps = []
        for ts in d["timesteps"]:
            ld = ts[lname]
            v_int = np.array(ld["v_int"], dtype=np.int32)
            self_ws = np.array(ld["self_weights_int"], dtype=np.int32)
            y_gt_json = np.array(ld["y_rem_gt"], dtype=np.int32)

            row_ptr = np.zeros(N + 1, dtype=np.int32)
            cols = []
            ews = []
            for i in range(N):
                nbs = ld["remote_neighbors"][i]
                ws = ld["remote_weights_int"][i]
                pairs = sorted(zip(nbs, ws), key=lambda x: x[0])
                row_ptr[i + 1] = row_ptr[i] + len(pairs)
                for nb, w in pairs:
                    cols.append(int(nb))
                    ews.append(w)
            col_idx = np.array(cols, dtype=np.int32)
            edge_weights = np.array(ews, dtype=np.int32).reshape(-1, M) if ews else np.zeros((0, M), dtype=np.int32)

            y_check = compute_y_rem_gt(v_int, row_ptr, col_idx, edge_weights)
            diff = int(np.max(np.abs(y_check - y_gt_json)))
            if diff != 0:
                raise AssertionError(f"{prefix}_{lname} t={ts['t']} y_rem_gt mismatch: max_diff={diff}")

            steps.append({
                "v_int": v_int,
                "row_ptr": row_ptr,
                "col_idx": col_idx,
                "edge_weights": edge_weights,
                "self_weights": self_ws,
                "y_rem_gt": y_check,
            })

        out_path = out_dir / f"{prefix}_{lname}_N{N}_T{len(steps)}.bin"
        meta = write_graph_bin(out_path, steps, N=N, L=L, M=M, q_w=q_w, tau_w=tau_w)
        meta["dataset"] = f"{prefix}_{lname}_N{N}_T{len(steps)}"
        meta["source_trace"] = trace_json.name
        meta["t0_degree_stats"] = degree_summary(steps[0]["row_ptr"])
        records.append(meta)
        print(f"  [B1-MARL]  {meta['dataset']:26s} | GT verified (diff=0)")
    return records


def build_controlled_skew_graphs(out_dir: pathlib.Path, rng: np.random.Generator) -> list:
    N = 1024
    target_mean = 12.0
    specs = [
        ("skew_uniform_N1024", "uniform"),
        ("skew_moderate_N1024", "moderate"),
        ("skew_heavy_N1024", "heavy"),
    ]
    records = []
    for name, mode in specs:
        if mode == "uniform":
            target_degs = rng.integers(10, 15, size=N)
        elif mode == "moderate":
            raw = rng.lognormal(mean=2.0, sigma=0.75, size=N)
            raw = np.clip(raw, 2, 80)
            target_degs = np.maximum(1, np.round(raw * (target_mean / raw.mean())).astype(int))
            target_degs = np.clip(target_degs, 1, 80)
        else:
            raw = rng.pareto(a=1.45, size=N) + 1.0
            raw = np.clip(raw, 1, 260)
            scale = target_mean / raw.mean()
            target_degs = np.clip(np.round(raw * scale).astype(int), 1, 256)

        adj_lists = []
        for i in range(N):
            d = int(target_degs[i])
            if mode == "uniform":
                cands = rng.choice(N - 1, size=d, replace=False)
                nbs = [int(c if c < i else c + 1) for c in cands]
            else:
                weights = (np.arange(1, N + 1, dtype=np.float64)) ** (-0.65 if mode == "heavy" else -0.35)
                weights[i] = 0.0
                weights /= weights.sum()
                nbs = rng.choice(N, size=d, replace=False, p=weights).tolist()
            adj_lists.append(sorted(nbs))

        step = build_static_step(adj_lists, rng)
        out_path = out_dir / f"{name}.bin"
        meta = write_graph_bin(out_path, [step], N=N)
        meta["dataset"] = name
        meta["skew_mode"] = mode
        meta["degree_stats"] = degree_summary(step["row_ptr"])
        records.append(meta)
    return records


def main():
    parser = argparse.ArgumentParser(description="Prepare unified datasets for AgentZKFHE B3.")
    parser.add_argument("--raw-dir", type=pathlib.Path, default=pathlib.Path("../data"))
    parser.add_argument("--b1-traces-dir", type=pathlib.Path, default=pathlib.Path("../../B1_exp1_marl/traces"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("../data/prepared"))
    parser.add_argument("--as733-n", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--only-as733", action="store_true",
                        help="Regenerate only as733_mid30_N1024_T30.bin without touching 3A static files")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    routing_json = args.b1_traces_dir / "trace_routing_N64_T30.json"
    b1_calib = extract_b1_empirical_logit_sigma(routing_json)
    manifest_path = args.out_dir / "prepared_manifest.json"

    if args.only_as733:
        print("[B3 Script 1] Updating ONLY AS-733 dynamic trace (preserving all 3A static files)...")
        as733_record = prepare_as733_dynamic(
            args.raw_dir / "as-733.tar.gz", args.out_dir, args.as733_n, rng, b1_calib
        )
        if manifest_path.exists():
            manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
            manifest["as733_dynamic"] = as733_record
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
        print("[DONE] Updated as733_mid30_N1024_T30.bin and prepared_manifest.json.")
        return

    caida_records = prepare_as_caida_suite(args.raw_dir / "as-caida20071105.txt.gz", args.out_dir, rng)
    battle_json = args.b1_traces_dir / "trace_battle_N64_T30.json"
    marl_records = []
    marl_records.extend(convert_b1_marl_trace(routing_json, args.out_dir, "routing"))
    marl_records.extend(convert_b1_marl_trace(battle_json, args.out_dir, "battle"))
    as733_record = prepare_as733_dynamic(
        args.raw_dir / "as-733.tar.gz", args.out_dir, args.as733_n, rng, b1_calib
    )
    skew_records = build_controlled_skew_graphs(args.out_dir, rng)

    manifest = {
        "seed": args.seed,
        "params": {"L": L_DIM, "M": M_HEADS, "Q_w": Q_W, "tau_w": TAU_W, "p_configA": P_MOD},
        "as_caida_static": caida_records,
        "b1_marl_dynamic": marl_records,
        "as733_dynamic": as733_record,
        "controlled_skew_static": skew_records,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[DONE] Saved all datasets and manifest to {args.out_dir}")


if __name__ == "__main__":
    main()