import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_attention_integer(alpha: np.ndarray, adj: np.ndarray, Q_w: int = 256) -> np.ndarray:
    """
    Largest-remainder integer quantization of multi-head attention weights.
    alpha: (N, M, N) float probabilities masked by adj (N, N), with adj[i, i] == True.
    Returns int64 array (N, M, N) where sum_j alpha_int[i, m, j] == Q_w strictly.
    """
    N, M, _ = alpha.shape
    out = np.zeros((N, M, N), dtype=np.int64)
    for i in range(N):
        valid = np.flatnonzero(adj[i])
        for m in range(M):
            probs = np.maximum(alpha[i, m, valid], 0.0)
            s = float(probs.sum())
            if s <= 0.0:
                probs = np.zeros_like(probs)
                probs[np.searchsorted(valid, i)] = 1.0
            else:
                probs = probs / s
            scaled = probs * Q_w
            floored = np.floor(scaled).astype(np.int64)
            rem = int(Q_w - floored.sum())
            if rem > 0:
                frac = scaled - floored
                top_idx = np.argsort(-frac)[:rem]
                floored[top_idx] += 1
            elif rem < 0:
                frac = scaled - floored
                bot_idx = np.argsort(frac)[:(-rem)]
                floored[bot_idx] -= 1
            out[i, m, valid] = floored
    return out


class DeadbandCache:
    """
    AgentZKFHE 1.1 per-layer deadband filter with paired full-row (remote + self-loop) lock.
    Intercepts update iff:
      1) tau_w >= 0,
      2) remote neighbor set is unchanged, and
      3) max_{m, j in {i} U N_rem(i)} |alpha_int[i, m, j] - cached[i, m, j]| <= tau_w.
    """

    def __init__(self, n_agents: int):
        self.n_agents = n_agents
        self.prev_rem_sets = [None] * n_agents
        self.cached_weights = [None] * n_agents

    def apply(self, alpha_int: np.ndarray, adj: np.ndarray, tau_w: int):
        N = alpha_int.shape[0]
        used = np.zeros_like(alpha_int)
        intercepted = np.zeros(N, dtype=bool)

        for i in range(N):
            rem_neighbors = tuple(int(j) for j in np.flatnonzero(adj[i]) if j != i)
            if (
                tau_w >= 0
                and self.prev_rem_sets[i] is not None
                and self.prev_rem_sets[i] == rem_neighbors
            ):
                active_idx = [i] + list(rem_neighbors)
                diff = int(
                    np.max(
                        np.abs(alpha_int[i][:, active_idx] - self.cached_weights[i][:, active_idx])
                    )
                )
                if diff <= tau_w:
                    used[i] = self.cached_weights[i]
                    intercepted[i] = True
                    continue

            self.prev_rem_sets[i] = rem_neighbors
            self.cached_weights[i] = alpha_int[i].copy()
            used[i] = alpha_int[i]

        return used, intercepted


class MultiHeadGraphConv(nn.Module):
    """
    Supports two attention modes:
      - 'dot': original DGN dot-product attention <W_Q h_i, W_K h_j> / sqrt(dv)
      - 'edge_local': AgentZKFHE 1.1 local edge-driven Softmax where agent i computes
        multi-head logits strictly from its own h_i and locally observable edge_feat[i, j],
        with zero dependence on neighbor hidden state h_j.
    """

    def __init__(
        self,
        dim: int = 128,
        num_heads: int = 8,
        attn_mode: str = "edge_local",
        edge_feat_dim: int = 10,
        logit_cap: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0
        assert attn_mode in ("dot", "edge_local")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_mode = attn_mode
        self.edge_feat_dim = edge_feat_dim
        self.logit_cap = float(logit_cap)

        self.W_Q = nn.Linear(dim, dim)
        self.W_V = nn.Linear(dim, dim)
        self.W_O = nn.Linear(dim, dim)

        if attn_mode == "dot":
            self.W_K = nn.Linear(dim, dim)
        else:
            self.edge_key_net = nn.Sequential(
                nn.Linear(edge_feat_dim, 64),
                nn.ReLU(),
                nn.Linear(64, dim),
            )
            self.edge_bias_net = nn.Sequential(
                nn.Linear(edge_feat_dim, 32),
                nn.ReLU(),
                nn.Linear(32, num_heads),
            )

    def _compute_attention(self, h: torch.Tensor, adj: torch.Tensor, edge_feat: torch.Tensor):
        """
        h: (B, N, D), adj: (B, N, N) bool, edge_feat: (B, N, N, E)
        Returns att: (B, M, N, N)
        """
        B, N, D = h.shape
        M, dv = self.num_heads, self.head_dim

        q = self.W_Q(h).view(B, N, M, dv)  # (B, N, M, dv)
        if self.attn_mode == "dot":
            q_t = q.transpose(1, 2)  # (B, M, N, dv)
            k_t = self.W_K(h).view(B, N, M, dv).transpose(1, 2)
            scores = torch.matmul(q_t, k_t.transpose(-2, -1)) / math.sqrt(dv)  # (B, M, N, N)
        else:
            # Strictly local to agent i: only uses h_i (via q_i) and edge_feat[i, j]
            k_e = self.edge_key_net(edge_feat).view(B, N, N, M, dv)
            b_e = self.edge_bias_net(edge_feat)  # (B, N, N, M)
            # scores_nm: (B, N, N, M) -> transpose to (B, M, N, N)
            scores_nm = (
                torch.einsum("bimc,bijmc->bijm", q, k_e) / math.sqrt(dv) + b_e
            )
            scores = scores_nm.permute(0, 3, 1, 2).contiguous()

        if self.logit_cap > 0.0:
            scores = self.logit_cap * torch.tanh(scores / self.logit_cap)
        mask = adj.unsqueeze(1)  # (B, 1, N, N)
        scores = scores.masked_fill(~mask, -1e9)
        att = F.softmax(scores, dim=-1)
        att = att * mask.to(att.dtype)
        return att

    def forward(self, h: torch.Tensor, adj: torch.Tensor, edge_feat: torch.Tensor):
        B, N, D = h.shape
        M, dv = self.num_heads, self.head_dim

        att = self._compute_attention(h, adj, edge_feat)  # (B, M, N, N)
        v = self.W_V(h).view(B, N, M, dv).transpose(1, 2)  # (B, M, N, dv)

        out = torch.matmul(att, v)  # (B, M, N, dv)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = F.relu(self.W_O(out))
        return out, att

    @torch.no_grad()
    def forward_quantized_single(
        self,
        h: torch.Tensor,
        adj_np: np.ndarray,
        edge_feat_np: np.ndarray,
        v_scale: float,
        Q_w: int = 256,
        v_bits: int = 8,
        tau_w: int = -1,
        cache: DeadbandCache = None,
        return_trace: bool = False,
    ):
        """
        Module 1 integer-friendly inference for one snapshot (N, D):
        - Signed v_bits quantization of V in [-2^(b-1), 2^(b-1)-1] (default 8-bit [-128, 127])
        - Local Softmax quantized to strict integer sum == Q_w
        - Paired deadband cache lock (self-loop + remote)
        - Self-loop stripped locally; remote aggregation in exact int64
        """
        N, D = h.shape
        M, dv = self.num_heads, self.head_dim
        device = h.device

        h_b = h.unsqueeze(0)
        adj_t = torch.from_numpy(adj_np).to(device=device, dtype=torch.bool).unsqueeze(0)
        efeat_t = torch.from_numpy(edge_feat_np).to(device=device, dtype=torch.float32).unsqueeze(0)

        att = self._compute_attention(h_b, adj_t, efeat_t).squeeze(0)  # (M, N, N)
        att_np = att.transpose(0, 1).cpu().numpy()  # (N, M, N)

        alpha_int = quantize_attention_integer(att_np, adj_np, Q_w=Q_w)
        if cache is not None:
            alpha_used, intercepted = cache.apply(alpha_int, adj_np, tau_w=tau_w)
        else:
            alpha_used = alpha_int
            intercepted = np.zeros(N, dtype=bool)

        # Signed integer quantization of value vectors V
        v_min = -(1 << (v_bits - 1))
        v_max = (1 << (v_bits - 1)) - 1
        v_np = self.W_V(h).view(N, M, dv).cpu().numpy()
        v_int = np.clip(np.rint(v_np / v_scale), v_min, v_max).astype(np.int64)

        # Self-loop stripped locally + exact int64 remote aggregation
        y_rem = np.zeros((N, M, dv), dtype=np.int64)
        y_self = np.zeros((N, M, dv), dtype=np.int64)
        for i in range(N):
            y_self[i] = alpha_used[i, :, i : i + 1] * v_int[i]
            rem_js = [int(j) for j in np.flatnonzero(adj_np[i]) if j != i]
            if rem_js:
                w_rem = alpha_used[i][:, rem_js]  # (M, len_rem)
                v_rem = v_int[rem_js]             # (len_rem, M, dv)
                y_rem[i] = np.einsum("mr,rmc->mc", w_rem, v_rem, optimize=True)

        y_full = y_rem + y_self

        # Local plaintext dequantization + W_O + ReLU
        y_float = y_full.reshape(N, D).astype(np.float32) * (float(v_scale) / float(Q_w))
        y_tensor = torch.from_numpy(y_float).to(device=device)
        out = F.relu(self.W_O(y_tensor))

        stats = {
            "intercepted_count": int(intercepted.sum()),
            "total_agents": int(N),
            "max_abs_y_rem": int(np.max(np.abs(y_rem))),
            "max_abs_y_full": int(np.max(np.abs(y_full))),
        }

        if not return_trace:
            return out, stats, None

        remote_neighbors = []
        remote_weights = []
        self_weights = []
        for i in range(N):
            rem_js = [int(j) for j in np.flatnonzero(adj_np[i]) if j != i]
            remote_neighbors.append(rem_js)
            remote_weights.append(
                [alpha_used[i, :, j].astype(int).tolist() for j in rem_js]
            )
            self_weights.append(alpha_used[i, :, i].astype(int).tolist())

        trace = {
            "N": int(N),
            "L": int(D),
            "M": int(M),
            "head_dim": int(dv),
            "Q_w": int(Q_w),
            "v_bits": int(v_bits),
            "tau_w": int(tau_w),
            "v_scale": float(v_scale),
            "v_int": v_int.reshape(N, D).astype(int).tolist(),
            "remote_neighbors": remote_neighbors,
            "remote_weights_int": remote_weights,
            "self_weights_int": self_weights,
            "deadband_intercepted": intercepted.tolist(),
            "y_rem_gt": y_rem.reshape(N, D).astype(int).tolist(),
            "y_full_gt": y_full.reshape(N, D).astype(int).tolist(),
        }
        return out, stats, trace


class DGN(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        edge_feat_dim: int = 10,
        hidden_dim: int = 128,
        enc_hidden: int = 256,
        num_heads: int = 8,
        attn_mode: str = "edge_local",
        logit_cap: float = 0.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.edge_feat_dim = edge_feat_dim
        self.hidden_dim = hidden_dim
        self.enc_hidden = enc_hidden
        self.num_heads = num_heads
        self.attn_mode = attn_mode
        self.logit_cap = float(logit_cap)

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, enc_hidden),
            nn.ReLU(),
            nn.Linear(enc_hidden, hidden_dim),
            nn.ReLU(),
        )
        self.conv1 = MultiHeadGraphConv(
            dim=hidden_dim,
            num_heads=num_heads,
            attn_mode=attn_mode,
            edge_feat_dim=edge_feat_dim,
            logit_cap=logit_cap,
        )
        self.conv2 = MultiHeadGraphConv(
            dim=hidden_dim,
            num_heads=num_heads,
            attn_mode=attn_mode,
            edge_feat_dim=edge_feat_dim,
            logit_cap=logit_cap,
        )
        self.q_net = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(
        self,
        obs: torch.Tensor,
        adj: torch.Tensor,
        edge_feat: torch.Tensor,
        return_att: bool = False,
    ):
        h0 = self.encoder(obs)
        h1, att1 = self.conv1(h0, adj, edge_feat)
        h2, att2 = self.conv2(h1, adj, edge_feat)
        q = self.q_net(torch.cat([h0, h1, h2], dim=-1))
        if return_att:
            return q, att1, att2
        return q

    @torch.no_grad()
    def collect_v_values(self, obs: torch.Tensor, adj: torch.Tensor, edge_feat: torch.Tensor):
        h0 = self.encoder(obs)
        v1 = self.conv1.W_V(h0)
        h1, _ = self.conv1(h0, adj, edge_feat)
        v2 = self.conv2.W_V(h1)
        return v1, v2

    @torch.no_grad()
    def forward_quantized_single(
        self,
        obs_np: np.ndarray,
        adj_np: np.ndarray,
        edge_feat_np: np.ndarray,
        v_scales: tuple,
        Q_w: int = 256,
        v_bits: int = 8,
        tau_w: int = -1,
        caches: tuple = None,
        return_trace: bool = False,
    ):
        device = next(self.parameters()).device
        obs_t = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
        h0 = self.encoder(obs_t)

        c1 = caches[0] if caches is not None else None
        c2 = caches[1] if caches is not None else None

        h1, st1, tr1 = self.conv1.forward_quantized_single(
            h0,
            adj_np,
            edge_feat_np,
            v_scales[0],
            Q_w=Q_w,
            v_bits=v_bits,
            tau_w=tau_w,
            cache=c1,
            return_trace=return_trace,
        )
        h2, st2, tr2 = self.conv2.forward_quantized_single(
            h1,
            adj_np,
            edge_feat_np,
            v_scales[1],
            Q_w=Q_w,
            v_bits=v_bits,
            tau_w=tau_w,
            cache=c2,
            return_trace=return_trace,
        )
        q = self.q_net(torch.cat([h0, h1, h2], dim=-1))
        return q, (st1, st2), (tr1, tr2)


if __name__ == "__main__":
    from env_routing import RoutingEnv
    from env_battle import BattleEnv

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for name, env in [
        ("Routing", RoutingEnv(n_router=20, n_data=20, seed=0)),
        ("Battle", BattleEnv(grid_size=30, n_agents=20, n_enemies=12, seed=0)),
    ]:
        obs, adj, efeat, mask = env.reset(seed=0)
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
        adj_t = torch.from_numpy(adj).unsqueeze(0).to(device)
        efeat_t = torch.from_numpy(efeat).unsqueeze(0).to(device)

        for mode in ("dot", "edge_local"):
            net = DGN(
                obs_dim=env.obs_dim,
                action_dim=env.action_dim,
                edge_feat_dim=env.edge_feat_dim,
                hidden_dim=128,
                num_heads=8,
                attn_mode=mode,
            ).to(device)
            q, att1, att2 = net(obs_t, adj_t, efeat_t, return_att=True)
            assert q.shape == (1, obs.shape[0], env.action_dim)

            # Privacy sanity check for edge_local: perturbing agent 1..N-1 obs MUST NOT change agent 0's att1
            if mode == "edge_local":
                obs_pert = obs_t.clone()
                obs_pert[:, 1:, :] += 5.0
                _, att1_pert, _ = net(obs_pert, adj_t, efeat_t, return_att=True)
                diff0 = float((att1[:, :, 0, :] - att1_pert[:, :, 0, :]).abs().max().item())
                assert diff0 == 0.0, f"Leakage detected! diff0={diff0}"

            # Quantized + Deadband check
            caches = (DeadbandCache(obs.shape[0]), DeadbandCache(obs.shape[0]))
            q_q, (st1, st2), (tr1, tr2) = net.forward_quantized_single(
                obs, adj, efeat, v_scales=(0.05, 0.05), Q_w=256, tau_w=2, caches=caches, return_trace=True
            )
            # Re-run identical input -> 100% deadband interception expected
            _, (st1_r, st2_r), _ = net.forward_quantized_single(
                obs, adj, efeat, v_scales=(0.05, 0.05), Q_w=256, tau_w=2, caches=caches, return_trace=False
            )
            assert st1_r["intercepted_count"] == obs.shape[0]
            assert st1["max_abs_y_rem"] <= 256 * 128 < 114689 // 2
            print(
                f"[Model Smoke OK] {name:7s} | mode={mode:10s} | q={tuple(q.shape)} | "
                f"max_rem={st1['max_abs_y_rem']} (<57344) | repeat_DB={st1_r['intercepted_count']}/{obs.shape[0]}"
            )