import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from env_battle import BattleEnv, eval_battle_baseline
from env_routing import RoutingEnv, eval_floyd_baseline
from model_dgn import DGN


class GraphReplayBuffer:
    def __init__(
        self,
        capacity: int,
        n_agents: int,
        obs_dim: int,
        edge_feat_dim: int,
        action_dim: int,
    ):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float16)
        self.adj = np.zeros((capacity, n_agents, n_agents), dtype=bool)
        self.efeat = np.zeros((capacity, n_agents, n_agents, edge_feat_dim), dtype=np.float16)
        self.actions = np.zeros((capacity, n_agents), dtype=np.int64)
        self.rewards = np.zeros((capacity, n_agents), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float16)
        self.next_adj = np.zeros((capacity, n_agents, n_agents), dtype=bool)
        self.next_efeat = np.zeros((capacity, n_agents, n_agents, edge_feat_dim), dtype=np.float16)
        self.next_mask = np.zeros((capacity, n_agents, action_dim), dtype=bool)
        self.dones = np.zeros((capacity, n_agents), dtype=np.float32)

    def add(
        self,
        obs,
        adj,
        efeat,
        actions,
        rewards,
        next_obs,
        next_adj,
        next_efeat,
        next_mask,
        dones,
    ):
        idx = self.ptr
        self.obs[idx] = obs
        self.adj[idx] = adj
        self.efeat[idx] = efeat
        self.actions[idx] = actions
        self.rewards[idx] = rewards
        self.next_obs[idx] = next_obs
        self.next_adj[idx] = next_adj
        self.next_efeat[idx] = next_efeat
        self.next_mask[idx] = next_mask
        self.dones[idx] = dones.astype(np.float32)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device, rng: np.random.Generator):
        idxs = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idxs].astype(np.float32)).to(device),
            torch.from_numpy(self.adj[idxs]).to(device),
            torch.from_numpy(self.efeat[idxs].astype(np.float32)).to(device),
            torch.from_numpy(self.actions[idxs]).to(device),
            torch.from_numpy(self.rewards[idxs]).to(device),
            torch.from_numpy(self.next_obs[idxs].astype(np.float32)).to(device),
            torch.from_numpy(self.next_adj[idxs]).to(device),
            torch.from_numpy(self.next_efeat[idxs].astype(np.float32)).to(device),
            torch.from_numpy(self.next_mask[idxs]).to(device),
            torch.from_numpy(self.dones[idxs]).to(device),
        )


def make_env(env_name: str, seed: int):
    if env_name == "routing":
        env_kwargs = {
            "n_router": 20,
            "n_data": 20,
            "graph_mode": "dynamic",
            "max_neighbors": 16,
            "topo_seed": 476,
        }
        return RoutingEnv(**env_kwargs, seed=seed), env_kwargs
    elif env_name == "battle":
        env_kwargs = {
            "grid_size": 30,
            "n_agents": 20,
            "n_enemies": 12,
            "max_hp": 6,
            "view_radius": 5,
            "comm_radius": 6,
            "max_neighbors": 16,
        }
        return BattleEnv(**env_kwargs, seed=seed), env_kwargs
    else:
        raise ValueError(f"Unknown env: {env_name}")


@torch.no_grad()
def select_actions(
    model: DGN,
    obs: np.ndarray,
    adj: np.ndarray,
    efeat: np.ndarray,
    valid_mask: np.ndarray,
    epsilon: float,
    device: torch.device,
    rng: np.random.Generator,
) -> np.ndarray:
    N, A = valid_mask.shape
    obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
    adj_t = torch.from_numpy(adj).unsqueeze(0).to(device)
    efeat_t = torch.from_numpy(efeat).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(valid_mask).to(device)

    q = model(obs_t, adj_t, efeat_t).squeeze(0)
    greedy = q.masked_fill(~mask_t, -1e9).argmax(dim=-1).cpu().numpy()

    if epsilon <= 0.0:
        return greedy

    acts = greedy.copy()
    rand_u = rng.random(N)
    for i in range(N):
        if rand_u[i] < epsilon:
            valid_idx = np.flatnonzero(valid_mask[i])
            acts[i] = int(valid_idx[int(rng.integers(0, len(valid_idx)))])
    return acts


@torch.no_grad()
def evaluate_policy(
    model: DGN,
    env_name: str,
    device: torch.device,
    episodes: int = 10,
    steps: int = 300,
    base_seed: int = 1000,
):
    model.eval()
    env, _ = make_env(env_name, seed=base_seed)
    rng = np.random.default_rng(base_seed + 12345)

    ep_rewards = []
    if env_name == "routing":
        all_delays = []
        throughputs = []
        for ep in range(episodes):
            obs, adj, efeat, mask = env.reset(seed=base_seed + ep)
            ep_rew = 0.0
            ep_deliv = 0
            for _ in range(steps):
                acts = select_actions(model, obs, adj, efeat, mask, 0.0, device, rng)
                obs, adj, efeat, mask, rews, _, info = env.step(acts)
                ep_rew += float(rews.mean())
                if info["delivered_delays"]:
                    all_delays.extend(info["delivered_delays"])
                    ep_deliv += len(info["delivered_delays"])
            ep_rewards.append(ep_rew / steps)
            throughputs.append(ep_deliv / float(steps))
        return {
            "mean_reward": float(np.mean(ep_rewards)),
            "delay": float(np.mean(all_delays)) if all_delays else float("nan"),
            "throughput": float(np.mean(throughputs)),
        }
    else:
        ep_kills, ep_deaths = [], []
        for ep in range(episodes):
            obs, adj, efeat, mask = env.reset(seed=base_seed + ep)
            ep_rew = 0.0
            k_sum, d_sum = 0, 0
            for _ in range(steps):
                acts = select_actions(model, obs, adj, efeat, mask, 0.0, device, rng)
                obs, adj, efeat, mask, rews, _, info = env.step(acts)
                ep_rew += float(rews.mean())
                k_sum += info["kills"]
                d_sum += info["deaths"]
            ep_rewards.append(ep_rew / steps)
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


def train_one(
    env_name: str,
    variant: str,
    seed: int,
    episodes: int,
    steps_per_ep: int,
    batch_size: int,
    buffer_capacity: int,
    lr: float,
    gamma: float,
    tau_soft: float,
    lambda_kl_base: float,
    eval_every: int,
    base_dir: str,
    device: torch.device,
    logit_cap: float = 0.0,
):
    assert variant in ("dot", "edge_local", "edge_noreg")
    attn_mode = "dot" if variant == "dot" else "edge_local"
    lambda_kl = 0.0 if variant == "edge_noreg" else lambda_kl_base

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed + 101)

    env, env_kwargs = make_env(env_name, seed=seed)
    n_agents = env.n_data if env_name == "routing" else env.n_agents
    enc_hidden = 128 if env_name == "routing" else 256

    model = DGN(
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        edge_feat_dim=env.edge_feat_dim,
        hidden_dim=128,
        enc_hidden=enc_hidden,
        num_heads=8,
        attn_mode=attn_mode,
        logit_cap=logit_cap,
    ).to(device)
    target_model = copy.deepcopy(model).to(device)
    target_model.eval()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, episodes), eta_min=lr * 0.1)
    buffer = GraphReplayBuffer(
        capacity=buffer_capacity,
        n_agents=n_agents,
        obs_dim=env.obs_dim,
        edge_feat_dim=env.edge_feat_dim,
        action_dim=env.action_dim,
    )

    eps_start = 0.70
    eps_end = 0.05
    eps_decay_episodes = max(1, int(episodes * 0.65))
    warmup_transitions = max(batch_size * 4, 256)
    updates_per_env_step = 1
    update_interval = 2

    best_score = -1e9
    best_state = None
    best_eval = None
    curves = []
    t0 = time.time()
    total_env_steps = 0

    print(
        f"\n[Train Start] env={env_name} | variant={variant} (mode={attn_mode}, "
        f"lambda_kl={lambda_kl}) | seed={seed} | episodes={episodes} x {steps_per_ep} steps"
    )

    for ep in range(1, episodes + 1):
        obs, adj, efeat, mask = env.reset(seed=seed * 10000 + ep)
        frac = min(1.0, (ep - 1) / float(eps_decay_episodes))
        epsilon = eps_start + frac * (eps_end - eps_start)

        ep_rew_sum = 0.0
        ep_td_losses = []
        ep_kl_losses = []

        model.train()
        for step in range(steps_per_ep):
            acts = select_actions(model, obs, adj, efeat, mask, epsilon, device, rng)
            next_obs, next_adj, next_efeat, next_mask, rews, dones, _ = env.step(acts)
            buffer.add(obs, adj, efeat, acts, rews, next_obs, next_adj, next_efeat, next_mask, dones)

            obs, adj, efeat, mask = next_obs, next_adj, next_efeat, next_mask
            ep_rew_sum += float(rews.mean())
            total_env_steps += 1

            if buffer.size >= warmup_transitions and (total_env_steps % update_interval == 0):
                for _ in range(updates_per_env_step):
                    (
                        b_obs,
                        b_adj,
                        b_efeat,
                        b_act,
                        b_rew,
                        b_nobs,
                        b_nadj,
                        b_nefeat,
                        b_nmask,
                        b_done,
                    ) = buffer.sample(batch_size, device, rng)

                    q_all, _, att2 = model(b_obs, b_adj, b_efeat, return_att=True)
                    q_taken = q_all.gather(-1, b_act.unsqueeze(-1)).squeeze(-1)

                    with torch.no_grad():
                        # Current network for Double-DQN action selection & DGN temporal target att2
                        nq_online, _, next_att2 = model(b_nobs, b_nadj, b_nefeat, return_att=True)
                        best_next_act = nq_online.masked_fill(~b_nmask, -1e9).argmax(dim=-1)
                        nq_target = target_model(b_nobs, b_nadj, b_nefeat)
                        next_q = nq_target.gather(-1, best_next_act.unsqueeze(-1)).squeeze(-1)
                        td_target = b_rew + gamma * (1.0 - b_done) * next_q

                    td_loss = F.smooth_l1_loss(q_taken, td_target)

                    if lambda_kl > 0.0:
                        common = (b_adj & b_nadj).unsqueeze(1)  # (B, 1, N, N), diagonal always True
                        p = att2 * common
                        q = next_att2.detach() * common
                        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        kl = (
                            p * (torch.log(p.clamp_min(1e-8)) - torch.log(q.clamp_min(1e-8)))
                        ).sum(dim=-1)
                        kl_loss = kl.mean()
                    else:
                        kl_loss = torch.zeros((), device=device)

                    loss = td_loss + lambda_kl * kl_loss
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()

                    with torch.no_grad():
                        for tp, p_param in zip(target_model.parameters(), model.parameters()):
                            tp.data.mul_(1.0 - tau_soft).add_(p_param.data, alpha=tau_soft)

                    ep_td_losses.append(float(td_loss.item()))
                    ep_kl_losses.append(float(kl_loss.item()))

        train_rew = ep_rew_sum / steps_per_ep
        mean_td = float(np.mean(ep_td_losses)) if ep_td_losses else 0.0
        mean_kl = float(np.mean(ep_kl_losses)) if ep_kl_losses else 0.0

        record = {
            "episode": ep,
            "epsilon": round(epsilon, 4),
            "train_reward": train_rew,
            "td_loss": mean_td,
            "kl_loss": mean_kl,
        }

        if ep % eval_every == 0 or ep == episodes:
            late_phase = (ep >= int(episodes * 0.65)) or (ep == episodes)
            eval_eps = (10 if env_name == "routing" else 15) if ep == episodes else (10 if late_phase else 5)
            eval_steps = 300 if late_phase else 200
            ev = evaluate_policy(
                model,
                env_name,
                device,
                episodes=eval_eps,
                steps=eval_steps,
                base_seed=1000 if env_name == "routing" else 2000,
            )
            record["eval"] = ev
            score = ev["mean_reward"]
            if late_phase and score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_eval = ev

            elapsed = time.time() - t0
            if env_name == "routing":
                print(
                    f"  ep {ep:4d}/{episodes} | eps={epsilon:.2f} | train_r={train_rew:.3f} | "
                    f"eval_r={ev['mean_reward']:.3f}, delay={ev['delay']:.2f}, "
                    f"thru={ev['throughput']:.3f} | td={mean_td:.4f}, kl={mean_kl:.4f} | {elapsed:.1f}s"
                )
            else:
                print(
                    f"  ep {ep:4d}/{episodes} | eps={epsilon:.2f} | train_r={train_rew:.3f} | "
                    f"eval_r={ev['mean_reward']:.3f}, K={ev['kills']:.1f}, D={ev['deaths']:.1f}, "
                    f"KD={ev['kd_ratio']:.2f} | td={mean_td:.4f}, kl={mean_kl:.4f} | {elapsed:.1f}s"
                )

        scheduler.step()
        curves.append(record)

    # Final standardized evaluation on the best checkpoint
    model.load_state_dict(best_state)
    final_eval = evaluate_policy(
        model,
        env_name,
        device,
        episodes=10 if env_name == "routing" else 20,
        steps=300,
        base_seed=1000 if env_name == "routing" else 2000,
    )

    ckpt_dir = os.path.join(base_dir, "checkpoints")
    res_dir = os.path.join(base_dir, "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    ckpt_path = os.path.join(ckpt_dir, f"{env_name}_{variant}_seed{seed}.pt")
    torch.save(
        {
            "env_name": env_name,
            "variant": variant,
            "attn_mode": attn_mode,
            "lambda_kl": lambda_kl,
            "seed": seed,
            "env_kwargs": env_kwargs,
            "obs_dim": env.obs_dim,
            "action_dim": env.action_dim,
            "edge_feat_dim": env.edge_feat_dim,
            "hidden_dim": 128,
            "enc_hidden": enc_hidden,
            "num_heads": 8,
            "logit_cap": float(logit_cap),
            "final_eval": final_eval,
            "state_dict": best_state,
        },
        ckpt_path,
    )

    curve_path = os.path.join(res_dir, f"train_curve_{env_name}_{variant}_seed{seed}.json")
    with open(curve_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": {
                    "env_name": env_name,
                    "variant": variant,
                    "attn_mode": attn_mode,
                    "lambda_kl": lambda_kl,
                    "seed": seed,
                    "episodes": episodes,
                    "steps_per_ep": steps_per_ep,
                    "train_seconds": round(time.time() - t0, 2),
                },
                "final_eval": final_eval,
                "curves": curves,
            },
            f,
            indent=2,
        )

    print(f"[Saved] {ckpt_path} | final_eval={final_eval}")
    return final_eval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="all", choices=["routing", "battle", "all"])
    parser.add_argument(
        "--variant",
        type=str,
        default="all",
        choices=["dot", "edge_local", "edge_noreg", "all"],
    )
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--episodes", type=int, default=0, help="0 uses default (routing=600, battle=800)")
    parser.add_argument("--steps-per-ep", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--buffer-capacity", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.96)
    parser.add_argument("--tau-soft", type=float, default=0.01)
    parser.add_argument("--lambda-kl", type=float, default=-1.0, help="<0 uses env default (routing=0.002, battle=0.20)")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--logit-cap", type=float, default=-1.0, help="<0 uses env default (routing=3.0, battle=0.0)")
    parser.add_argument("--smoke", action="store_true", help="Fast 6-episode smoke test")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device} | Base dir: {base_dir}")

    envs = ["routing", "battle"] if args.env == "all" else [args.env]
    variants = ["dot", "edge_local", "edge_noreg"] if args.variant == "all" else [args.variant]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""]

    summary_path = os.path.join(base_dir, "results", "train_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {"baselines": {}, "runs": {}}

    # Record non-RL baselines for quick reference
    if "routing_floyd_bl" not in summary["baselines"]:
        summary["baselines"]["routing_floyd_bl"] = eval_floyd_baseline(n_data=20, episodes=10, steps=300, with_bl=True)
    if "battle_greedy" not in summary["baselines"]:
        summary["baselines"]["battle_greedy"] = eval_battle_baseline(policy="greedy", episodes=20, steps=300)

    for env_name in envs:
        default_eps = 600 if env_name == "routing" else 800
        ep_count = 6 if args.smoke else (args.episodes if args.episodes > 0 else default_eps)
        ev_every = 3 if args.smoke else args.eval_every
        buf_cap = 2000 if args.smoke else args.buffer_capacity
        env_lambda_kl = (0.002 if env_name == "routing" else 0.20) if args.lambda_kl < 0 else args.lambda_kl
        env_logit_cap = (3.0 if env_name == "routing" else 0.0) if args.logit_cap < 0 else args.logit_cap

        for variant in variants:
            for seed in seeds:
                ev = train_one(
                    env_name=env_name,
                    variant=variant,
                    seed=seed,
                    episodes=ep_count,
                    steps_per_ep=args.steps_per_ep,
                    batch_size=args.batch_size,
                    buffer_capacity=buf_cap,
                    lr=args.lr,
                    gamma=args.gamma,
                    tau_soft=args.tau_soft,
                    lambda_kl_base=env_lambda_kl,
                    eval_every=ev_every,
                    base_dir=base_dir,
                    device=device,
                    logit_cap=env_logit_cap,
                )
                if not args.smoke:
                    key = f"{env_name}_{variant}_seed{seed}"
                    summary["runs"][key] = ev
                    with open(summary_path, "w", encoding="utf-8") as f:
                        json.dump(summary, f, indent=2)

    if not args.smoke:
        print(f"\n[Done] Updated summary -> {summary_path}")


if __name__ == "__main__":
    main()