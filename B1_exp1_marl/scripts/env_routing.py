import numpy as np


class Router:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y
        self.neighbor = []
        self.edge = []


class Edge:
    def __init__(self, start: int, end: int, dist: float):
        self.start = start
        self.end = end
        self.len = int(int(dist * 10) / 2 + 1)
        self.load = 0.0


class Packet:
    def __init__(self, now: int, target: int, size: float, priority: int):
        self.now = now
        self.target = target
        self.size = size
        self.priority = priority
        self.time = 0
        self.edge = -1
        self.edge_slot = -1
        self.next_node = now
        self.age = 0


class RoutingEnv:
    """
    Markovian PyTorch-friendly packet-switching routing environment (DGN benchmark).
    Returns (obs, adj, edge_feat, valid_mask) where edge_feat only exposes
    locally/publicly observable link & router metadata (no neighbor private target/size).
    """

    def __init__(
        self,
        n_router: int = 20,
        n_data: int = 20,
        graph_mode: str = "dynamic",
        max_neighbors: int = 16,
        topo_seed: int = 476,
        seed: int = 0,
    ):
        assert graph_mode in ("fixed3", "dynamic")
        self.n_router = n_router
        self.n_data = n_data
        self.graph_mode = graph_mode
        self.max_neighbors = max_neighbors
        self.topo_seed = topo_seed
        self.rng = np.random.default_rng(seed)

        self.routers, self.edges = self._build_topology(n_router, topo_seed)
        self.n_edges = len(self.edges)
        self.router_pair_edge = {}
        for eid, e in enumerate(self.edges):
            self.router_pair_edge[(e.start, e.end)] = eid
            self.router_pair_edge[(e.end, e.start)] = eid

        self.max_deg = max(len(r.edge) for r in self.routers)
        self.action_dim = 1 + self.max_deg
        # now_oh(R) + target_oh(R) + coords(4) + pkt_state(3)
        # + transit_slot_oh(max_deg) + per_edge(max_deg * 8)
        self.obs_dim = 2 * n_router + 7 + self.max_deg + self.max_deg * 8
        # edge_feat[i, j]:
        # [is_self, same_router, adj_router, link_len_norm, link_load,
        #  can_fit, dx, dy, nb_router_queue_norm, nb_in_transit]
        self.edge_feat_dim = 10

        self.dist_mat, self.next_hop = self._compute_floyd()
        self.packets = []
        self.reset(seed=seed)

    def _build_topology(self, n_router: int, topo_seed: int):
        trng = np.random.RandomState(topo_seed)
        routers = [Router(float(trng.random()), float(trng.random())) for _ in range(n_router)]
        edges = []

        for i in range(n_router):
            dis = []
            for j in range(n_router):
                d2 = (routers[j].x - routers[i].x) ** 2 + (routers[j].y - routers[i].y) ** 2
                dis.append((d2, j))
            dis.sort(key=lambda x: x[0])

            for d2, j in dis:
                if len(routers[i].neighbor) == 3:
                    break
                if j == i or j in routers[i].neighbor:
                    continue
                if len(routers[j].neighbor) < 3:
                    eid = len(edges)
                    u, v = (i, j) if i < j else (j, i)
                    edges.append(Edge(u, v, float(np.sqrt(d2))))
                    routers[i].neighbor.append(j)
                    routers[j].neighbor.append(i)
                    routers[i].edge.append(eid)
                    routers[j].edge.append(eid)

        # Ensure full graph connectivity
        visited = set()
        components = []
        for i in range(n_router):
            if i in visited:
                continue
            comp = []
            stack = [i]
            visited.add(i)
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in routers[u].neighbor:
                    if v not in visited:
                        visited.add(v)
                        stack.append(v)
            components.append(comp)

        while len(components) > 1:
            c0 = components[0]
            best = None
            for idx in range(1, len(components)):
                for u in c0:
                    for v in components[idx]:
                        d2 = (routers[u].x - routers[v].x) ** 2 + (routers[u].y - routers[v].y) ** 2
                        if best is None or d2 < best[0]:
                            best = (d2, u, v, idx)
            d2, u, v, idx = best
            eid = len(edges)
            a, b = (u, v) if u < v else (v, u)
            edges.append(Edge(a, b, float(np.sqrt(d2))))
            routers[u].neighbor.append(v)
            routers[v].neighbor.append(u)
            routers[u].edge.append(eid)
            routers[v].edge.append(eid)
            components[0].extend(components.pop(idx))

        return routers, edges

    def _compute_floyd(self):
        n = self.n_router
        inf = 10**9
        dist = np.full((n, n), inf, dtype=np.int64)
        nxt = np.full((n, n), -1, dtype=np.int64)
        for i in range(n):
            dist[i, i] = 0
            nxt[i, i] = i
        for e in self.edges:
            u, v, w = e.start, e.end, e.len
            if w < dist[u, v]:
                dist[u, v] = dist[v, u] = w
                nxt[u, v] = v
                nxt[v, u] = u
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if dist[i, k] + dist[k, j] < dist[i, j]:
                        dist[i, j] = dist[i, k] + dist[k, j]
                        nxt[i, j] = nxt[i, k]
        return dist, nxt

    def _sample_src_dst(self):
        src = int(self.rng.integers(0, self.n_router))
        dst = int(self.rng.integers(0, self.n_router - 1))
        if dst >= src:
            dst += 1
        return src, dst

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        for e in self.edges:
            e.load = 0.0
        self.packets = []
        for i in range(self.n_data):
            src, dst = self._sample_src_dst()
            size = float(self.rng.uniform(0.05, 0.95))
            self.packets.append(Packet(src, dst, size, i))
        return self.get_obs_and_adj()

    def get_obs_and_adj(self):
        n_d = self.n_data
        n_r = self.n_router

        obs = np.zeros((n_d, self.obs_dim), dtype=np.float32)
        adj = np.zeros((n_d, n_d), dtype=bool)
        edge_feat = np.zeros((n_d, n_d, self.edge_feat_dim), dtype=np.float32)
        valid_mask = np.zeros((n_d, self.action_dim), dtype=bool)

        router_pkts = [[] for _ in range(n_r)]
        for idx, p in enumerate(self.packets):
            router_pkts[p.now].append(idx)

        for i, p in enumerate(self.packets):
            adj[i, i] = True
            inc_edges = self.routers[p.now].edge
            r_now = self.routers[p.now]
            r_tgt = self.routers[p.target]

            # Action validity mask: in-transit packets can only execute action 0
            valid_mask[i, 0] = True
            if p.edge == -1:
                for slot in range(len(inc_edges)):
                    valid_mask[i, slot + 1] = True

            # Build Markovian local observation
            ptr = 0
            obs[i, ptr + p.now] = 1.0
            ptr += n_r
            obs[i, ptr + p.target] = 1.0
            ptr += n_r

            obs[i, ptr : ptr + 4] = [r_now.x, r_now.y, r_tgt.x, r_tgt.y]
            ptr += 4

            in_transit = 1.0 if p.edge != -1 else 0.0
            obs[i, ptr : ptr + 3] = [p.size, in_transit, p.time / 6.0]
            ptr += 3

            if p.edge != -1 and 0 <= p.edge_slot < self.max_deg:
                obs[i, ptr + p.edge_slot] = 1.0
            ptr += self.max_deg

            for slot in range(self.max_deg):
                if slot < len(inc_edges):
                    eid = inc_edges[slot]
                    e = self.edges[eid]
                    other = e.end if e.start == p.now else e.start
                    r_oth = self.routers[other]
                    can_fit = 1.0 if (e.load + p.size <= 1.0 + 1e-9) else 0.0
                    is_tgt = 1.0 if (other == p.target) else 0.0
                    nb_cnt = min(len(router_pkts[other]), 10) / 10.0
                    obs[i, ptr : ptr + 8] = [
                        1.0,
                        r_oth.x,
                        r_oth.y,
                        e.len / 6.0,
                        e.load,
                        can_fit,
                        is_tgt,
                        nb_cnt,
                    ]
                ptr += 8

            # Self-loop observable edge feature
            own_q_norm = min(len(router_pkts[p.now]), 10) / 10.0
            edge_feat[i, i] = [
                1.0,        # is_self
                0.0,        # same_router (remote)
                0.0,        # adj_router (remote)
                0.0,        # link_len_norm
                0.0,        # link_load
                1.0,        # can_fit (local self)
                0.0,        # dx
                0.0,        # dy
                own_q_norm, # router queue density
                in_transit, # in_transit
            ]

            # Dynamic neighbor graph: packets at same router or adjacent routers
            candidates = [j for j in router_pkts[p.now] if j != i]
            for nb_r in r_now.neighbor:
                candidates.extend(router_pkts[nb_r])

            if self.graph_mode == "fixed3":
                chosen = candidates[:3]
            else:
                chosen = candidates if self.max_neighbors is None else candidates[: self.max_neighbors]

            for j in chosen:
                adj[i, j] = True
                pj = self.packets[j]
                rj = self.routers[pj.now]
                if pj.now == p.now:
                    same_r = 1.0
                    adj_r = 0.0
                    l_len = 0.0
                    l_load = 0.0
                    c_fit = 0.0
                else:
                    same_r = 0.0
                    adj_r = 1.0
                    eid = self.router_pair_edge[(p.now, pj.now)]
                    e = self.edges[eid]
                    l_len = e.len / 6.0
                    l_load = e.load
                    c_fit = 1.0 if (e.load + p.size <= 1.0 + 1e-9) else 0.0

                dx = rj.x - r_now.x
                dy = rj.y - r_now.y
                nb_q_norm = min(len(router_pkts[pj.now]), 10) / 10.0
                nb_in_transit = 1.0 if pj.edge != -1 else 0.0
                edge_feat[i, j] = [
                    0.0,
                    same_r,
                    adj_r,
                    l_len,
                    l_load,
                    c_fit,
                    dx,
                    dy,
                    nb_q_norm,
                    nb_in_transit,
                ]

        return obs, adj, edge_feat, valid_mask

    def step(self, actions: np.ndarray, ignore_bandwidth: bool = False):
        rewards = np.zeros(self.n_data, dtype=np.float32)
        dones = np.zeros(self.n_data, dtype=bool)
        delivered_delays = []

        # Phase 1: Dispatch waiting packets
        for i, p in enumerate(self.packets):
            p.age += 1
            if p.edge != -1:
                continue
            a = int(actions[i])
            if a == 0:
                continue
            inc_edges = self.routers[p.now].edge
            if a - 1 >= len(inc_edges):
                continue
            eid = inc_edges[a - 1]
            e = self.edges[eid]
            if (not ignore_bandwidth) and (e.load + p.size > 1.0 + 1e-9):
                rewards[i] = -0.2
            else:
                p.edge = eid
                p.edge_slot = a - 1
                p.time = e.len
                p.next_node = e.end if e.start == p.now else e.start
                e.load += p.size

        # Phase 2: Advance transit and handle arrivals
        for i, p in enumerate(self.packets):
            if p.edge != -1:
                p.time -= 1
                if p.time <= 0:
                    e = self.edges[p.edge]
                    e.load = max(0.0, e.load - p.size)
                    p.edge = -1
                    p.edge_slot = -1
                    p.now = p.next_node
                    if p.now == p.target:
                        rewards[i] = 10.0
                        dones[i] = True
                        delivered_delays.append(p.age)
                        src, dst = self._sample_src_dst()
                        p.now = src
                        p.target = dst
                        p.next_node = src
                        p.size = float(self.rng.uniform(0.05, 0.95))
                        p.age = 0

        next_obs, next_adj, next_edge_feat, next_mask = self.get_obs_and_adj()
        info = {"delivered_delays": delivered_delays}
        return next_obs, next_adj, next_edge_feat, next_mask, rewards, dones, info

    def floyd_actions(self) -> np.ndarray:
        acts = np.zeros(self.n_data, dtype=np.int64)
        for i, p in enumerate(self.packets):
            if p.edge != -1 or p.now == p.target:
                continue
            nxt_r = int(self.next_hop[p.now, p.target])
            for k, eid in enumerate(self.routers[p.now].edge):
                e = self.edges[eid]
                other = e.end if e.start == p.now else e.start
                if other == nxt_r:
                    acts[i] = k + 1
                    break
        return acts


def eval_floyd_baseline(
    n_data: int,
    n_router: int = 20,
    episodes: int = 10,
    steps: int = 300,
    with_bl: bool = True,
    graph_mode: str = "dynamic",
    max_neighbors: int = 16,
    base_seed: int = 1000,
):
    env = RoutingEnv(
        n_router=n_router,
        n_data=n_data,
        graph_mode=graph_mode,
        max_neighbors=max_neighbors,
        seed=base_seed,
    )
    total_rewards = []
    all_delays = []
    throughputs = []

    for ep in range(episodes):
        env.reset(seed=base_seed + ep)
        ep_rew = 0.0
        ep_deliv = 0
        for _ in range(steps):
            acts = env.floyd_actions()
            _, _, _, _, rews, _, info = env.step(acts, ignore_bandwidth=(not with_bl))
            ep_rew += float(rews.mean())
            if info["delivered_delays"]:
                all_delays.extend(info["delivered_delays"])
                ep_deliv += len(info["delivered_delays"])
        total_rewards.append(ep_rew / steps)
        throughputs.append(ep_deliv / float(steps))

    return {
        "mean_reward": float(np.mean(total_rewards)),
        "delay": float(np.mean(all_delays)) if all_delays else float("nan"),
        "throughput": float(np.mean(throughputs)),
    }


if __name__ == "__main__":
    for n_d in [20, 64]:
        env = RoutingEnv(n_router=20, n_data=n_d, graph_mode="dynamic", max_neighbors=16, seed=0)
        obs, adj, efeat, mask = env.reset(seed=0)
        rem_degs = adj.sum(axis=1) - 1
        assert obs.shape == (n_d, env.obs_dim)
        assert adj.shape == (n_d, n_d)
        assert efeat.shape == (n_d, n_d, env.edge_feat_dim)
        assert mask.shape == (n_d, env.action_dim)
        assert np.all(efeat[~adj] == 0.0), "Non-adjacent edge_feat must be zero"
        for _ in range(20):
            acts = env.floyd_actions()
            obs, adj, efeat, mask, rews, dones, info = env.step(acts)
        print(
            f"[Routing Smoke OK] N={n_d:2d} | obs={obs.shape} | efeat={efeat.shape} | "
            f"rem_deg(min/mean/max)={rem_degs.min()}/{rem_degs.mean():.2f}/{rem_degs.max()}"
        )

    for n_d in [20, 40, 60]:
        bl = eval_floyd_baseline(n_data=n_d, episodes=10, steps=300, with_bl=True)
        ideal = eval_floyd_baseline(n_data=n_d, episodes=10, steps=300, with_bl=False)
        print(
            f"[Floyd Baseline] N={n_d:2d} | w/BL: rew={bl['mean_reward']:.3f}, "
            f"delay={bl['delay']:.2f}, thru={bl['throughput']:.3f} | "
            f"ideal delay={ideal['delay']:.2f}"
        )