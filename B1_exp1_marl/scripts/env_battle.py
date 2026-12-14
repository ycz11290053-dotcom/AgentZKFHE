import numpy as np


class BattleEnv:
    """
    Grid-world multi-agent Battle environment following DGN (ICLR 2020) Sec. 4.1 & App. B.
    - Default training setup: 30x30 grid, N=20 agents vs 12 superior enemies, 6 HP each.
    - Agent actions (9): 0=stay, 1..4=move (4-neighborhood), 5..8=attack (4-neighborhood).
    - Superior enemies: move within 12-neighborhood (L1 <= 2), attack within 8-neighborhood (L_inf <= 1).
    - Rewards: +5.0 for attacking an enemy, -2.0 for being killed, -0.01 for attacking a blank grid.
    - Respawn upon death at random free cells to preserve team balance.
    - Returns (obs, adj, edge_feat, valid_mask) matching RoutingEnv interface.
    """

    MOVE_DIRS_4 = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int32)
    ATTACK_DIRS_4 = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int32)
    ENEMY_MOVE_12 = np.array(
        [
            [-1, 0], [1, 0], [0, -1], [0, 1],
            [-2, 0], [2, 0], [0, -2], [0, 2],
            [-1, -1], [-1, 1], [1, -1], [1, 1],
        ],
        dtype=np.int32,
    )

    def __init__(
        self,
        grid_size: int = 30,
        n_agents: int = 20,
        n_enemies: int = 12,
        max_hp: int = 6,
        view_radius: int = 5,
        comm_radius: int = 6,
        max_neighbors: int = 16,
        seed: int = 0,
    ):
        self.grid_size = grid_size
        self.n_agents = n_agents
        self.n_enemies = n_enemies
        self.max_hp = max_hp
        self.view_radius = view_radius
        self.view_size = 2 * view_radius + 1  # 11x11
        self.comm_radius = comm_radius
        self.max_neighbors = max_neighbors
        self.rng = np.random.default_rng(seed)

        self.action_dim = 9  # stay(1) + move4(4) + attack4(4)
        # 11x11x3 local view (out_of_bounds, ally_hp, enemy_hp) + 14 local scalar features
        self.obs_dim = self.view_size * self.view_size * 3 + 14
        # edge_feat[i, j]:
        # [is_self, dx_norm, dy_norm, l1_norm, l2_norm, is_close, dir_has_enemy, nb_near_enemy]
        self.edge_feat_dim = 8

        self.agent_pos = np.zeros((n_agents, 2), dtype=np.int32)
        self.agent_hp = np.full(n_agents, max_hp, dtype=np.int32)
        self.enemy_pos = np.zeros((n_enemies, 2), dtype=np.int32)
        self.enemy_hp = np.full(n_enemies, max_hp, dtype=np.int32)
        self.grid_id = np.zeros((grid_size, grid_size), dtype=np.int32)
        # grid_id encoding: 0=empty, +(i+1)=agent i, -(e+1)=enemy e

        self.reset(seed=seed)

    def _spawn_random_free(self):
        G = self.grid_size
        for _ in range(500):
            r = int(self.rng.integers(0, G))
            c = int(self.rng.integers(0, G))
            if self.grid_id[r, c] == 0:
                return r, c
        free = np.argwhere(self.grid_id == 0)
        idx = int(self.rng.integers(0, len(free)))
        return int(free[idx, 0]), int(free[idx, 1])

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        G = self.grid_size
        self.grid_id.fill(0)

        # Spawn agents slightly clustered on left/center-left and enemies on right/center-right
        # with overlap so engagements start promptly, matching MAgent battle skirmishes.
        for i in range(self.n_agents):
            placed = False
            for _ in range(100):
                r = int(self.rng.integers(2, G - 2))
                c = int(self.rng.integers(2, max(4, int(G * 0.55))))
                if self.grid_id[r, c] == 0:
                    self.agent_pos[i] = [r, c]
                    self.agent_hp[i] = self.max_hp
                    self.grid_id[r, c] = i + 1
                    placed = True
                    break
            if not placed:
                r, c = self._spawn_random_free()
                self.agent_pos[i] = [r, c]
                self.agent_hp[i] = self.max_hp
                self.grid_id[r, c] = i + 1

        for e in range(self.n_enemies):
            placed = False
            for _ in range(100):
                r = int(self.rng.integers(2, G - 2))
                c = int(self.rng.integers(min(G - 4, int(G * 0.45)), G - 2))
                if self.grid_id[r, c] == 0:
                    self.enemy_pos[e] = [r, c]
                    self.enemy_hp[e] = self.max_hp
                    self.grid_id[r, c] = -(e + 1)
                    placed = True
                    break
            if not placed:
                r, c = self._spawn_random_free()
                self.enemy_pos[e] = [r, c]
                self.enemy_hp[e] = self.max_hp
                self.grid_id[r, c] = -(e + 1)

        return self.get_obs_and_adj()

    def get_obs_and_adj(self):
        N = self.n_agents
        G = self.grid_size
        R = self.view_radius
        V = self.view_size

        # Build padded global 3-channel map: [oob, ally_hp_norm, enemy_hp_norm]
        pad_map = np.zeros((3, G + 2 * R, G + 2 * R), dtype=np.float32)
        pad_map[0, :, :] = 1.0
        pad_map[0, R : R + G, R : R + G] = 0.0
        for i in range(N):
            r, c = self.agent_pos[i]
            pad_map[1, r + R, c + R] = self.agent_hp[i] / float(self.max_hp)
        for e in range(self.n_enemies):
            r, c = self.enemy_pos[e]
            pad_map[2, r + R, c + R] = self.enemy_hp[e] / float(self.max_hp)

        obs = np.zeros((N, self.obs_dim), dtype=np.float32)
        adj = np.zeros((N, N), dtype=bool)
        edge_feat = np.zeros((N, N, self.edge_feat_dim), dtype=np.float32)
        valid_mask = np.ones((N, self.action_dim), dtype=bool)

        view_flat_dim = V * V * 3
        inv_g = 1.0 / float(max(1, G - 1))
        inv_cr = 1.0 / float(self.comm_radius)
        inv_l1 = 1.0 / float(2 * self.comm_radius)
        inv_l2 = 1.0 / (np.sqrt(2.0) * float(self.comm_radius))

        # Precompute agent-agent pairwise deltas
        diff_aa = self.agent_pos[None, :, :] - self.agent_pos[:, None, :]  # (N, N, 2)
        cheb_aa = np.max(np.abs(diff_aa), axis=-1)  # (N, N)
        # Precompute agent-enemy pairwise deltas
        diff_ae = self.enemy_pos[None, :, :] - self.agent_pos[:, None, :]  # (N, E, 2)
        cheb_ae = np.max(np.abs(diff_ae), axis=-1)  # (N, E)

        for i in range(N):
            ri, ci = int(self.agent_pos[i, 0]), int(self.agent_pos[i, 1])
            patch = pad_map[:, ri : ri + V, ci : ci + V]  # (3, V, V)
            obs[i, :view_flat_dim] = patch.reshape(-1)

            # 14 local scalar features
            scalars = np.zeros(14, dtype=np.float32)
            scalars[0] = ri * inv_g
            scalars[1] = ci * inv_g
            scalars[2] = self.agent_hp[i] / float(self.max_hp)

            for d_idx in range(4):
                nr = ri + int(self.ATTACK_DIRS_4[d_idx, 0])
                nc = ci + int(self.ATTACK_DIRS_4[d_idx, 1])
                if 0 <= nr < G and 0 <= nc < G:
                    cell = self.grid_id[nr, nc]
                    if cell == 0:
                        scalars[3 + d_idx] = 1.0  # can move
                    elif cell < 0:
                        scalars[7 + d_idx] = 1.0  # enemy in 4-attack range

            # Nearest visible enemy within 11x11 local view (pure local observation)
            vis_e = np.flatnonzero(cheb_ae[i] <= R)
            if len(vis_e) > 0:
                dists_e = np.abs(diff_ae[i, vis_e, 0]) + np.abs(diff_ae[i, vis_e, 1])
                best_e = vis_e[int(np.argmin(dists_e))]
                er, ec = int(diff_ae[i, best_e, 0]), int(diff_ae[i, best_e, 1])
                scalars[11] = er / float(R)
                scalars[12] = ec / float(R)
                scalars[13] = 1.0  # enemy visible flag
            obs[i, view_flat_dim:] = scalars

            # Self-loop edge feature
            adj[i, i] = True
            edge_feat[i, i] = [
                1.0,  # is_self
                0.0,  # dx
                0.0,  # dy
                0.0,  # l1
                0.0,  # l2
                1.0,  # is_close
                scalars[13],  # local enemy visible
                1.0 if np.any(scalars[7:11] > 0.5) else 0.0,  # enemy adjacent to self
            ]

            # Dynamic communication neighbors within comm_radius (sorted closest first)
            cand = np.flatnonzero((cheb_aa[i] <= self.comm_radius) & (np.arange(N) != i))
            if len(cand) > self.max_neighbors:
                cand_d2 = diff_aa[i, cand, 0] ** 2 + diff_aa[i, cand, 1] ** 2
                order = np.argsort(cand_d2)[: self.max_neighbors]
                cand = cand[order]

            vis_e_pos = self.enemy_pos[vis_e] if len(vis_e) > 0 else None

            for j in cand:
                adj[i, j] = True
                dr = int(diff_aa[i, j, 0])
                dc = int(diff_aa[i, j, 1])
                l1 = abs(dr) + abs(dc)
                l2 = float(np.sqrt(dr * dr + dc * dc))
                is_close = 1.0 if max(abs(dr), abs(dc)) <= 2 else 0.0

                dir_has_enemy = 0.0
                nb_near_enemy = 0.0
                if vis_e_pos is not None:
                    # Only enemies inside agent i's OWN local view are inspected (zero privacy leakage)
                    e_dr = vis_e_pos[:, 0] - ri
                    e_dc = vis_e_pos[:, 1] - ci
                    if np.any(e_dr * dr + e_dc * dc > 0):
                        dir_has_enemy = 1.0
                    rj, cj = int(self.agent_pos[j, 0]), int(self.agent_pos[j, 1])
                    if np.any(
                        np.maximum(np.abs(vis_e_pos[:, 0] - rj), np.abs(vis_e_pos[:, 1] - cj)) <= 2
                    ):
                        nb_near_enemy = 1.0

                edge_feat[i, j] = [
                    0.0,
                    dr * inv_cr,
                    dc * inv_cr,
                    l1 * inv_l1,
                    l2 * inv_l2,
                    is_close,
                    dir_has_enemy,
                    nb_near_enemy,
                ]

        return obs, adj, edge_feat, valid_mask

    def _enemy_policy(self):
        """
        Fixed superior enemy policy (12-neighborhood move, 8-neighborhood attack):
        - If any agent is in 8-neighborhood, attack the lowest-HP target.
        - Otherwise move within 12-neighborhood toward the nearest agent.
        Returns list of tuples: ('attack', target_agent_idx) or ('move', (nr, nc)) or ('stay', None).
        """
        G = self.grid_size
        decisions = []
        for e in range(self.n_enemies):
            er, ec = int(self.enemy_pos[e, 0]), int(self.enemy_pos[e, 1])
            dr = self.agent_pos[:, 0] - er
            dc = self.agent_pos[:, 1] - ec
            cheb = np.maximum(np.abs(dr), np.abs(dc))
            in_range = np.flatnonzero(cheb <= 1)
            if len(in_range) > 0:
                hps = self.agent_hp[in_range]
                min_hp = hps.min()
                cands = in_range[hps == min_hp]
                tgt = int(cands[int(self.rng.integers(0, len(cands)))])
                decisions.append(("attack", tgt))
            else:
                l1 = np.abs(dr) + np.abs(dc)
                nearest = int(np.argmin(l1))
                tr, tc = int(self.agent_pos[nearest, 0]), int(self.agent_pos[nearest, 1])
                best_score = (tr - er) ** 2 + (tc - ec) ** 2
                best_moves = []
                for m in self.ENEMY_MOVE_12:
                    nr, nc = er + int(m[0]), ec + int(m[1])
                    if 0 <= nr < G and 0 <= nc < G and self.grid_id[nr, nc] == 0:
                        sc = (tr - nr) ** 2 + (tc - nc) ** 2
                        if sc < best_score:
                            best_score = sc
                            best_moves = [(nr, nc)]
                        elif sc == best_score and best_moves:
                            best_moves.append((nr, nc))
                if best_moves:
                    mv = best_moves[int(self.rng.integers(0, len(best_moves)))]
                    decisions.append(("move", mv))
                else:
                    decisions.append(("stay", None))
        return decisions

    def step(self, actions: np.ndarray):
        N = self.n_agents
        E = self.n_enemies
        G = self.grid_size

        rewards = np.zeros(N, dtype=np.float32)
        dones = np.zeros(N, dtype=bool)
        enemy_decisions = self._enemy_policy()

        # Phase 1: Movement (agents + enemies in random tie-break order)
        move_order = list(range(N + E))
        self.rng.shuffle(move_order)
        for uid in move_order:
            if uid < N:
                i = uid
                a = int(actions[i])
                if 1 <= a <= 4:
                    r, c = int(self.agent_pos[i, 0]), int(self.agent_pos[i, 1])
                    nr = r + int(self.MOVE_DIRS_4[a, 0])
                    nc = c + int(self.MOVE_DIRS_4[a, 1])
                    if 0 <= nr < G and 0 <= nc < G and self.grid_id[nr, nc] == 0:
                        self.grid_id[r, c] = 0
                        self.grid_id[nr, nc] = i + 1
                        self.agent_pos[i] = [nr, nc]
            else:
                e = uid - N
                kind, payload = enemy_decisions[e]
                if kind == "move":
                    nr, nc = payload
                    if self.grid_id[nr, nc] == 0:
                        r, c = int(self.enemy_pos[e, 0]), int(self.enemy_pos[e, 1])
                        self.grid_id[r, c] = 0
                        self.grid_id[nr, nc] = -(e + 1)
                        self.enemy_pos[e] = [nr, nc]

        # Phase 2: Simultaneous attack resolution
        agent_dmg = np.zeros(N, dtype=np.int32)
        enemy_dmg = np.zeros(E, dtype=np.int32)

        for i in range(N):
            a = int(actions[i])
            if 5 <= a <= 8:
                d_idx = a - 5
                r, c = int(self.agent_pos[i, 0]), int(self.agent_pos[i, 1])
                nr = r + int(self.ATTACK_DIRS_4[d_idx, 0])
                nc = c + int(self.ATTACK_DIRS_4[d_idx, 1])
                if 0 <= nr < G and 0 <= nc < G and self.grid_id[nr, nc] < 0:
                    e = -int(self.grid_id[nr, nc]) - 1
                    enemy_dmg[e] += 1
                    rewards[i] += 5.0
                else:
                    rewards[i] -= 0.01

        for e in range(E):
            kind, payload = enemy_decisions[e]
            if kind == "attack":
                tgt = payload
                er, ec = int(self.enemy_pos[e, 0]), int(self.enemy_pos[e, 1])
                tr, tc = int(self.agent_pos[tgt, 0]), int(self.agent_pos[tgt, 1])
                if max(abs(tr - er), abs(tc - ec)) <= 1:
                    agent_dmg[tgt] += 1

        self.agent_hp -= agent_dmg
        self.enemy_hp -= enemy_dmg

        # Phase 3: Deaths and immediate respawns to maintain balance
        kills = 0
        deaths = 0
        for i in range(N):
            if self.agent_hp[i] <= 0:
                deaths += 1
                rewards[i] -= 2.0
                dones[i] = True
                r, c = int(self.agent_pos[i, 0]), int(self.agent_pos[i, 1])
                self.grid_id[r, c] = 0
                nr, nc = self._spawn_random_free()
                self.agent_pos[i] = [nr, nc]
                self.agent_hp[i] = self.max_hp
                self.grid_id[nr, nc] = i + 1

        for e in range(E):
            if self.enemy_hp[e] <= 0:
                kills += 1
                r, c = int(self.enemy_pos[e, 0]), int(self.enemy_pos[e, 1])
                self.grid_id[r, c] = 0
                nr, nc = self._spawn_random_free()
                self.enemy_pos[e] = [nr, nc]
                self.enemy_hp[e] = self.max_hp
                self.grid_id[nr, nc] = -(e + 1)

        next_obs, next_adj, next_edge_feat, next_mask = self.get_obs_and_adj()
        info = {"kills": kills, "deaths": deaths}
        return next_obs, next_adj, next_edge_feat, next_mask, rewards, dones, info

    def greedy_heuristic_actions(self) -> np.ndarray:
        """Simple local heuristic baseline (attack adjacent enemy else chase nearest visible enemy)."""
        N = self.n_agents
        G = self.grid_size
        acts = np.zeros(N, dtype=np.int64)
        for i in range(N):
            ri, ci = int(self.agent_pos[i, 0]), int(self.agent_pos[i, 1])
            attacked = False
            for d_idx in range(4):
                nr = ri + int(self.ATTACK_DIRS_4[d_idx, 0])
                nc = ci + int(self.ATTACK_DIRS_4[d_idx, 1])
                if 0 <= nr < G and 0 <= nc < G and self.grid_id[nr, nc] < 0:
                    acts[i] = 5 + d_idx
                    attacked = True
                    break
            if attacked:
                continue
            dr = self.enemy_pos[:, 0] - ri
            dc = self.enemy_pos[:, 1] - ci
            l1 = np.abs(dr) + np.abs(dc)
            tgt = int(np.argmin(l1))
            er, ec = int(self.enemy_pos[tgt, 0]), int(self.enemy_pos[tgt, 1])
            best_d = abs(er - ri) + abs(ec - ci)
            best_a = 0
            for a in range(1, 5):
                nr = ri + int(self.MOVE_DIRS_4[a, 0])
                nc = ci + int(self.MOVE_DIRS_4[a, 1])
                if 0 <= nr < G and 0 <= nc < G and self.grid_id[nr, nc] == 0:
                    d = abs(er - nr) + abs(ec - nc)
                    if d < best_d:
                        best_d = d
                        best_a = a
            acts[i] = best_a
        return acts


def eval_battle_baseline(
    policy: str = "greedy",
    grid_size: int = 30,
    n_agents: int = 20,
    n_enemies: int = 12,
    episodes: int = 30,
    steps: int = 300,
    base_seed: int = 2000,
):
    env = BattleEnv(grid_size=grid_size, n_agents=n_agents, n_enemies=n_enemies, seed=base_seed)
    ep_rewards, ep_kills, ep_deaths = [], [], []
    rng = np.random.default_rng(base_seed + 999)
    for ep in range(episodes):
        env.reset(seed=base_seed + ep)
        rew_sum = 0.0
        k_sum, d_sum = 0, 0
        for _ in range(steps):
            if policy == "random":
                acts = rng.integers(0, env.action_dim, size=n_agents)
            else:
                acts = env.greedy_heuristic_actions()
            _, _, _, _, rews, _, info = env.step(acts)
            rew_sum += float(rews.mean())
            k_sum += info["kills"]
            d_sum += info["deaths"]
        ep_rewards.append(rew_sum / steps)
        ep_kills.append(k_sum)
        ep_deaths.append(d_sum)
    mean_k = float(np.mean(ep_kills))
    mean_d = float(np.mean(ep_deaths))
    return {
        "mean_reward": float(np.mean(ep_rewards)),
        "kills": mean_k,
        "deaths": mean_d,
        "kd_ratio": mean_k / max(1e-6, mean_d),
    }


if __name__ == "__main__":
    for (G, N, E) in [(30, 20, 12), (48, 64, 38)]:
        env = BattleEnv(grid_size=G, n_agents=N, n_enemies=E, seed=0)
        obs, adj, efeat, mask = env.reset(seed=0)
        assert obs.shape == (N, env.obs_dim)
        assert adj.shape == (N, N)
        assert efeat.shape == (N, N, env.edge_feat_dim)
        assert mask.shape == (N, env.action_dim)
        assert np.all(efeat[~adj] == 0.0), "Non-adjacent edge_feat must be zero"
        degs = []
        for _ in range(30):
            acts = env.greedy_heuristic_actions()
            obs, adj, efeat, mask, rews, dones, info = env.step(acts)
            degs.extend((adj.sum(axis=1) - 1).tolist())
        print(
            f"[Battle Smoke OK] G={G}, N={N:2d}, E={E:2d} | obs={obs.shape} | efeat={efeat.shape} | "
            f"rem_deg(min/mean/max)={min(degs)}/{np.mean(degs):.2f}/{max(degs)}"
        )

    for pol in ["random", "greedy"]:
        res = eval_battle_baseline(policy=pol, episodes=10, steps=300)
        print(
            f"[Battle {pol.capitalize():6s}] rew={res['mean_reward']:.3f} | "
            f"kills={res['kills']:.1f} | deaths={res['deaths']:.1f} | KD={res['kd_ratio']:.2f}"
        )