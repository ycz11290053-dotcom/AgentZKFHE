import argparse
import csv
import json
import os

import numpy as np
import torch

from env_battle import BattleEnv, eval_battle_baseline
from env_routing import RoutingEnv, eval_floyd_baseline
from model_dgn import DGN, DeadbandCache


def load_checkpoint(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = DGN(
        obs_dim=ckpt["obs_dim"],
        action_dim=ckpt["action_dim"],
        edge_feat_dim=ckpt["edge_feat_dim"],
        hidden_dim=ckpt["hidden_dim"],
        enc_hidden=ckpt.get("enc_hidden", 128),
        num_heads=ckpt["num_heads"],
        attn_mode=ckpt["attn_mode"],
        logit_cap=ckpt.get("logit_cap", 0.0),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def build_eval_env(env_name: str, n_agents: int, seed: int):
    if env_name == "routing":
        return RoutingEnv(
            n_router=20,
            n_data=n_agents,
            graph_mode="dynamic",
            max_neighbors=16,
            topo_seed=476,
            seed=seed,
        )
    elif env_name == "battle":
        if n_agents == 20:
            grid_size, n_enemies = 30, 12
        else:
            # Scale grid area and enemies proportionally for N=64 trace export
            grid_size = int(round(30 * np.sqrt(n_agents / 20.0)))
            n_enemies = max(1, int(round(12 * (n_agents / 20.0))))
        return BattleEnv(
            grid_size=grid_size,
            n_agents=n_agents,
            n_enemies=n_enemies,
            max_hp=6,
            view_radius=5,
            comm_radius=6,
            max_neighbors=16,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown env_name: {env_name}")


@torch.no_grad()
def calibrate_v_scales(
    model: DGN,
    env_name: str,
    device: torch.device,
    steps: int = 200,
    percentile: float = 99.9,
):
    model.eval()
    n_cal = 40 if env_name == "routing" else 20
    env = build_eval_env(env_name, n_agents=n_cal, seed=777)
    obs, adj, efeat, mask = env.reset(seed=777)
    v1_abs, v2_abs = [], []
    for _ in range(steps):
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
        adj_t = torch.from_numpy(adj).unsqueeze(0).to(device)
        efeat_t = torch.from_numpy(efeat).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(mask).to(device)
        v1, v2 = model.collect_v_values(obs_t, adj_t, efeat_t)
        v1_abs.append(v1.abs().cpu().numpy().ravel())
        v2_abs.append(v2.abs().cpu().numpy().ravel())
        q = model(obs_t, adj_t, efeat_t).squeeze(0).masked_fill(~mask_t, -1e9)
        acts = q.argmax(dim=-1).cpu().numpy()
        obs, adj, efeat, mask, _, _, _ = env.step(acts)

    s1 = float(np.percentile(np.concatenate(v1_abs), percentile)) / 127.0
    s2 = float(np.percentile(np.concatenate(v2_abs), percentile)) / 127.0
    return max(s1, 1e-6), max(s2, 1e-6)


@torch.no_grad()
def eval_model(
    model: DGN,
    env_name: str,
    device: torch.device,
    n_agents: int,
    quantized: bool = False,
    v_scales: tuple = None,
    Q_w: int = 256,
    v_bits: int = 8,
    tau_w: int = -1,
    episodes: int = 10,
    steps: int = 300,
    base_seed: int = 1000,
):
    model.eval()
    env = build_eval_env(env_name, n_agents=n_agents, seed=base_seed)

    ep_rewards = []
    all_delays = []
    throughputs = []
    ep_kills = []
    ep_deaths = []

    inter_l1, tot_l1 = 0, 0
    inter_l2, tot_l2 = 0, 0
    same_topo_steps, tot_agent_steps = 0, 0
    max_abs_rem = 0
    max_abs_full = 0

    for ep in range(episodes):
        obs, adj, efeat, mask = env.reset(seed=base_seed + ep)
        caches = (DeadbandCache(n_agents), DeadbandCache(n_agents)) if quantized else None
        prev_rem_sets = None

        ep_rew = 0.0
        ep_deliv = 0
        k_sum, d_sum = 0, 0

        for _ in range(steps):
            if quantized:
                rem_sets = [tuple(int(j) for j in np.flatnonzero(adj[i]) if j != i) for i in range(n_agents)]
                if prev_rem_sets is not None:
                    for i in range(n_agents):
                        if rem_sets[i] == prev_rem_sets[i]:
                            same_topo_steps += 1
                        tot_agent_steps += 1
                prev_rem_sets = rem_sets

                q, (st1, st2), _ = model.forward_quantized_single(
                    obs,
                    adj,
                    efeat,
                    v_scales=v_scales,
                    Q_w=Q_w,
                    v_bits=v_bits,
                    tau_w=tau_w,
                    caches=caches,
                    return_trace=False,
                )
                inter_l1 += st1["intercepted_count"]
                tot_l1 += st1["total_agents"]
                inter_l2 += st2["intercepted_count"]
                tot_l2 += st2["total_agents"]
                max_abs_rem = max(max_abs_rem, st1["max_abs_y_rem"], st2["max_abs_y_rem"])
                max_abs_full = max(max_abs_full, st1["max_abs_y_full"], st2["max_abs_y_full"])
            else:
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                adj_t = torch.from_numpy(adj).unsqueeze(0).to(device)
                efeat_t = torch.from_numpy(efeat).unsqueeze(0).to(device)
                q = model(obs_t, adj_t, efeat_t).squeeze(0)

            mask_t = torch.from_numpy(mask).to(device)
            acts = q.masked_fill(~mask_t, -1e9).argmax(dim=-1).cpu().numpy()
            obs, adj, efeat, mask, rews, _, info = env.step(acts)

            ep_rew += float(rews.mean())
            if env_name == "routing":
                if info["delivered_delays"]:
                    all_delays.extend(info["delivered_delays"])
                    ep_deliv += len(info["delivered_delays"])
            else:
                k_sum += info["kills"]
                d_sum += info["deaths"]

        ep_rewards.append(ep_rew / steps)
        if env_name == "routing":
            throughputs.append(ep_deliv / float(steps))
        else:
            ep_kills.append(k_sum)
            ep_deaths.append(d_sum)

    res = {"mean_reward": float(np.mean(ep_rewards))}
    if env_name == "routing":
        res["delay"] = float(np.mean(all_delays)) if all_delays else float("nan")
        res["throughput"] = float(np.mean(throughputs))
    else:
        mean_k = float(np.mean(ep_kills))
        mean_d = float(np.mean(ep_deaths))
        res["kills"] = mean_k
        res["deaths"] = mean_d
        res["kd_ratio"] = mean_k / max(1e-6, mean_d)

    if quantized:
        # Strict Config A plaintext modulus overflow check (p = 114689 -> centered bound 57344)
        assert max_abs_rem < (114689 // 2), f"Overflow in y_rem: {max_abs_rem} >= 57344"
        res["deadband_rate_l1"] = inter_l1 / float(max(1, tot_l1))
        res["deadband_rate_l2"] = inter_l2 / float(max(1, tot_l2))
        res["same_topo_rate"] = same_topo_steps / float(max(1, tot_agent_steps))
        res["cond_db_rate_l1"] = (
            inter_l1 / float(max(1, same_topo_steps)) if same_topo_steps > 0 else 0.0
        )
        res["cond_db_rate_l2"] = (
            inter_l2 / float(max(1, same_topo_steps)) if same_topo_steps > 0 else 0.0
        )
        res["max_abs_y_rem"] = int(max_abs_rem)
        res["max_abs_y_full"] = int(max_abs_full)

    return res


def aggregate_seed_dicts(dict_list):
    keys = dict_list[0].keys()
    out = {}
    for k in keys:
        vals = [float(d[k]) for d in dict_list]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    return out


@torch.no_grad()
def export_multistep_trace(
    model: DGN,
    v_scales: tuple,
    env_name: str,
    out_path: str,
    n_agents: int = 64,
    warmup: int = 20,
    trace_steps: int = 30,
    Q_w: int = 256,
    tau_w: int = 2,
    seed: int = 2026,
):
    model.eval()
    device = next(model.parameters()).device
    env = build_eval_env(env_name, n_agents=n_agents, seed=seed)
    obs, adj, efeat, mask = env.reset(seed=seed)
    caches = (DeadbandCache(n_agents), DeadbandCache(n_agents))

    for _ in range(warmup):
        q, _, _ = model.forward_quantized_single(
            obs, adj, efeat, v_scales=v_scales, Q_w=Q_w, tau_w=tau_w, caches=caches, return_trace=False
        )
        mask_t = torch.from_numpy(mask).to(device)
        acts = q.masked_fill(~mask_t, -1e9).argmax(dim=-1).cpu().numpy()
        obs, adj, efeat, mask, _, _, _ = env.step(acts)

    timesteps = []
    deg_all = []
    db_l1_hits, db_l2_hits = 0, 0
    edge_churn_rates = []
    prev_edges = None

    for t in range(trace_steps):
        q, (st1, st2), (tr1, tr2) = model.forward_quantized_single(
            obs, adj, efeat, v_scales=v_scales, Q_w=Q_w, tau_w=tau_w, caches=caches, return_trace=True
        )
        assert st1["max_abs_y_rem"] < (114689 // 2)
        assert st2["max_abs_y_rem"] < (114689 // 2)

        rem_degs = [len(nb) for nb in tr1["remote_neighbors"]]
        deg_all.extend(rem_degs)
        db_l1_hits += st1["intercepted_count"]
        db_l2_hits += st2["intercepted_count"]

        cur_edges = set()
        for i, nbs in enumerate(tr1["remote_neighbors"]):
            for j in nbs:
                cur_edges.add((i, j))
        if prev_edges is not None:
            sym_diff = len(cur_edges ^ prev_edges)
            union_sz = max(1, len(cur_edges | prev_edges))
            edge_churn_rates.append(sym_diff / float(union_sz))
        prev_edges = cur_edges

        timesteps.append(
            {
                "t": t,
                "degree_stats": {
                    "min": int(min(rem_degs)),
                    "max": int(max(rem_degs)),
                    "mean": float(np.mean(rem_degs)),
                    "p90": float(np.percentile(rem_degs, 90)),
                },
                "layer1": tr1,
                "layer2": tr2,
            }
        )

        mask_t = torch.from_numpy(mask).to(device)
        acts = q.masked_fill(~mask_t, -1e9).argmax(dim=-1).cpu().numpy()
        obs, adj, efeat, mask, _, _, _ = env.step(acts)

    payload = {
        "meta": {
            "env_name": env_name,
            "n_agents": n_agents,
            "n_data": n_agents,
            "trace_steps": trace_steps,
            "L": 128,
            "M": 8,
            "Q_w": Q_w,
            "tau_w": tau_w,
            "v_scales": [float(v_scales[0]), float(v_scales[1])],
            "overall_rem_degree": {
                "min": int(min(deg_all)),
                "max": int(max(deg_all)),
                "mean": float(np.mean(deg_all)),
                "p90": float(np.percentile(deg_all, 90)),
            },
            "deadband_rate_l1": db_l1_hits / float(n_agents * trace_steps),
            "deadband_rate_l2": db_l2_hits / float(n_agents * trace_steps),
            "mean_edge_churn_jaccard": float(np.mean(edge_churn_rates)) if edge_churn_rates else 0.0,
        },
        "timesteps": timesteps,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(
        f"[Exported] {out_path} | env={env_name}, N={n_agents}, T={trace_steps} | "
        f"rem_deg(min/mean/p90/max)={min(deg_all)}/{np.mean(deg_all):.2f}/"
        f"{np.percentile(deg_all, 90):.1f}/{max(deg_all)} | "
        f"DB_L1={payload['meta']['deadband_rate_l1']*100:.1f}%, "
        f"DB_L2={payload['meta']['deadband_rate_l2']*100:.1f}%, "
        f"churn={payload['meta']['mean_edge_churn_jaccard']*100:.1f}%"
    )
    return payload["meta"]


def save_csv(path: str, fieldnames: list, rows: list):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--routing-episodes", type=int, default=10)
    parser.add_argument("--battle-episodes", type=int, default=20)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--export-N", type=int, default=64)
    parser.add_argument("--export-T", type=int, default=30)
    parser.add_argument("--export-tau", type=int, default=2)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    res_dir = os.path.join(base_dir, "results")
    trace_dir = os.path.join(base_dir, "traces")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(trace_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""]
    qw_grid = [16, 32, 64, 128, 256]
    tau_grid = [-1, 0, 1, 2, 4, 8, 16]

    print(f"[Eval B1] device={device} | seeds={seeds}")

    full_results = {
        "seeds": seeds,
        "qw_sweep": {},
        "tau_sweep": {},
        "main_table": {},
        "routing_scale": {},
        "exported_traces": {},
    }

    qw_csv_rows = []
    tau_csv_rows = []
    main_csv_rows = []
    scale_csv_rows = []

    for env_name in ["routing", "battle"]:
        eps = args.routing_episodes if env_name == "routing" else args.battle_episodes
        bseed = 1000 if env_name == "routing" else 2000
        n_base = 20

        print(f"\n==================== ENV: {env_name.upper()} (N={n_base}) ====================")

        # Load models & calibrate scales across seeds
        models = {v: [] for v in ["dot", "edge_local", "edge_noreg"]}
        scales = {v: [] for v in ["dot", "edge_local", "edge_noreg"]}
        for v in ["dot", "edge_local", "edge_noreg"]:
            for s in seeds:
                p = os.path.join(ckpt_dir, f"{env_name}_{v}_seed{s}.pt")
                m, _ = load_checkpoint(p, device)
                sc = calibrate_v_scales(m, env_name, device)
                models[v].append(m)
                scales[v].append(sc)

        # 1) Baselines & FP32 references
        if env_name == "routing":
            trad_bl = eval_floyd_baseline(n_data=20, episodes=eps, steps=args.steps, with_bl=True, base_seed=bseed)
            trad_name = "Floyd_w_BL"
        else:
            trad_bl = eval_battle_baseline(policy="greedy", episodes=eps, steps=args.steps, base_seed=bseed)
            trad_name = "Greedy_Heuristic"

        fp32_dot = aggregate_seed_dicts(
            [eval_model(m, env_name, device, n_base, quantized=False, episodes=eps, steps=args.steps, base_seed=bseed)
             for m in models["dot"]]
        )
        fp32_edge = aggregate_seed_dicts(
            [eval_model(m, env_name, device, n_base, quantized=False, episodes=eps, steps=args.steps, base_seed=bseed)
             for m in models["edge_local"]]
        )
        fp32_noreg = aggregate_seed_dicts(
            [eval_model(m, env_name, device, n_base, quantized=False, episodes=eps, steps=args.steps, base_seed=bseed)
             for m in models["edge_noreg"]]
        )

        # 2) Exp 1A: Q_w sweep (analogous to BioZKFHE Fig. 4, no deadband)
        full_results["qw_sweep"][env_name] = {
            "fp32_dot": fp32_dot,
            "fp32_edge_local": fp32_edge,
            "points": {},
        }
        print("\n[Exp 1A] Quantization Sweep (Q_w, 8-bit V, no deadband):")
        for Q_w in qw_grid:
            agg = aggregate_seed_dicts(
                [
                    eval_model(
                        models["edge_local"][idx],
                        env_name,
                        device,
                        n_base,
                        quantized=True,
                        v_scales=scales["edge_local"][idx],
                        Q_w=Q_w,
                        tau_w=-1,
                        episodes=eps,
                        steps=args.steps,
                        base_seed=bseed,
                    )
                    for idx in range(len(seeds))
                ]
            )
            rel_loss_pct = (fp32_edge["mean_reward"] - agg["mean_reward"]) / max(1e-6, abs(fp32_edge["mean_reward"])) * 100.0
            agg["rel_reward_loss_vs_edge_fp32_pct"] = float(rel_loss_pct)
            full_results["qw_sweep"][env_name]["points"][str(Q_w)] = agg

            if env_name == "routing":
                print(
                    f"  Q_w={Q_w:3d} | rew={agg['mean_reward']:.4f} (loss={rel_loss_pct:+.2f}%) | "
                    f"delay={agg['delay']:.3f} | thru={agg['throughput']:.3f} | max_rem={int(agg['max_abs_y_rem'])}"
                )
            else:
                print(
                    f"  Q_w={Q_w:3d} | rew={agg['mean_reward']:.4f} (loss={rel_loss_pct:+.2f}%) | "
                    f"K={agg['kills']:.1f} | D={agg['deaths']:.1f} | KD={agg['kd_ratio']:.3f} | max_rem={int(agg['max_abs_y_rem'])}"
                )

            qw_csv_rows.append(
                {
                    "env": env_name,
                    "Q_w": Q_w,
                    "mean_reward": round(agg["mean_reward"], 5),
                    "rel_loss_vs_edge_fp32_pct": round(rel_loss_pct, 4),
                    "delay_or_kd": round(agg["delay"] if env_name == "routing" else agg["kd_ratio"], 4),
                    "thru_or_kills": round(agg["throughput"] if env_name == "routing" else agg["kills"], 4),
                    "deaths": round(agg.get("deaths", 0.0), 4),
                    "max_abs_y_rem": int(agg["max_abs_y_rem"]),
                }
            )

        # 3) Exp 1B: Deadband tau_w sweep & Temporal Regularization Ablation (edge_local vs edge_noreg)
        full_results["tau_sweep"][env_name] = {"edge_local": {}, "edge_noreg": {}}
        print("\n[Exp 1B] Deadband Sweep (Q_w=256, edge_local vs edge_noreg):")
        for v_name in ["edge_local", "edge_noreg"]:
            ref_r = fp32_edge["mean_reward"] if v_name == "edge_local" else fp32_noreg["mean_reward"]
            for tau_w in tau_grid:
                agg = aggregate_seed_dicts(
                    [
                        eval_model(
                            models[v_name][idx],
                            env_name,
                            device,
                            n_base,
                            quantized=True,
                            v_scales=scales[v_name][idx],
                            Q_w=256,
                            tau_w=tau_w,
                            episodes=eps,
                            steps=args.steps,
                            base_seed=bseed,
                        )
                        for idx in range(len(seeds))
                    ]
                )
                rel_loss_pct = (ref_r - agg["mean_reward"]) / max(1e-6, abs(ref_r)) * 100.0
                agg["rel_reward_loss_pct"] = float(rel_loss_pct)
                label = "noDB" if tau_w == -1 else str(tau_w)
                full_results["tau_sweep"][env_name][v_name][label] = agg

                print(
                    f"  [{v_name:10s}] tau={label:>4s} | rew={agg['mean_reward']:.4f} ({rel_loss_pct:+.2f}%) | "
                    f"DB_L1={agg['deadband_rate_l1']*100:5.1f}% (cond={agg['cond_db_rate_l1']*100:5.1f}%) | "
                    f"DB_L2={agg['deadband_rate_l2']*100:5.1f}% (cond={agg['cond_db_rate_l2']*100:5.1f}%) | "
                    f"same_topo={agg['same_topo_rate']*100:5.1f}%"
                )

                tau_csv_rows.append(
                    {
                        "env": env_name,
                        "variant": v_name,
                        "tau_w": label,
                        "mean_reward": round(agg["mean_reward"], 5),
                        "rel_loss_pct": round(rel_loss_pct, 4),
                        "delay_or_kd": round(agg["delay"] if env_name == "routing" else agg["kd_ratio"], 4),
                        "db_rate_l1_pct": round(agg["deadband_rate_l1"] * 100.0, 2),
                        "db_rate_l2_pct": round(agg["deadband_rate_l2"] * 100.0, 2),
                        "same_topo_pct": round(agg["same_topo_rate"] * 100.0, 2),
                        "cond_db_l1_pct": round(agg["cond_db_rate_l1"] * 100.0, 2),
                        "cond_db_l2_pct": round(agg["cond_db_rate_l2"] * 100.0, 2),
                    }
                )

        # 4) Main Table IV entries
        q16 = full_results["qw_sweep"][env_name]["points"]["16"]
        q256_nodb = full_results["qw_sweep"][env_name]["points"]["256"]
        q256_tau2 = full_results["tau_sweep"][env_name]["edge_local"]["2"]
        q256_tau4 = full_results["tau_sweep"][env_name]["edge_local"]["4"]

        table_entries = [
            (trad_name, trad_bl),
            ("DGN_dot_FP32", fp32_dot),
            ("DGN_edge_FP32", fp32_edge),
            ("AgentZKFHE_Q16_noDB", q16),
            ("AgentZKFHE_Q256_noDB", q256_nodb),
            ("AgentZKFHE_Q256_tau2", q256_tau2),
            ("AgentZKFHE_Q256_tau4", q256_tau4),
        ]
        full_results["main_table"][env_name] = {k: v for k, v in table_entries}
        for cfg_name, d in table_entries:
            main_csv_rows.append(
                {
                    "env": env_name,
                    "config": cfg_name,
                    "mean_reward": round(d["mean_reward"], 4),
                    "delay_or_kd": round(d["delay"] if env_name == "routing" else d["kd_ratio"], 4),
                    "thru_or_kills": round(d["throughput"] if env_name == "routing" else d["kills"], 4),
                    "deaths": round(d.get("deaths", 0.0), 4),
                    "db_l1_pct": round(d.get("deadband_rate_l1", 0.0) * 100.0, 2),
                    "db_l2_pct": round(d.get("deadband_rate_l2", 0.0) * 100.0, 2),
                }
            )

        # 5) Exp 1C: Routing generalization across N = 20, 40, 60 (DGN Table 3)
        if env_name == "routing":
            print("\n[Exp 1C] Routing Scale Generalization (N=20, 40, 60):")
            for n_eval in [20, 40, 60]:
                bl_n = eval_floyd_baseline(n_data=n_eval, episodes=eps, steps=args.steps, with_bl=True, base_seed=bseed)
                dot_n = aggregate_seed_dicts(
                    [eval_model(m, "routing", device, n_eval, quantized=False, episodes=eps, steps=args.steps, base_seed=bseed)
                     for m in models["dot"]]
                )
                edge_n = aggregate_seed_dicts(
                    [eval_model(m, "routing", device, n_eval, quantized=False, episodes=eps, steps=args.steps, base_seed=bseed)
                     for m in models["edge_local"]]
                )
                az_n = aggregate_seed_dicts(
                    [
                        eval_model(
                            models["edge_local"][idx],
                            "routing",
                            device,
                            n_eval,
                            quantized=True,
                            v_scales=scales["edge_local"][idx],
                            Q_w=256,
                            tau_w=args.export_tau,
                            episodes=eps,
                            steps=args.steps,
                            base_seed=bseed,
                        )
                        for idx in range(len(seeds))
                    ]
                )
                full_results["routing_scale"][f"N{n_eval}"] = {
                    "Floyd_w_BL": bl_n,
                    "DGN_dot_FP32": dot_n,
                    "DGN_edge_FP32": edge_n,
                    f"AgentZKFHE_Q256_tau{args.export_tau}": az_n,
                }
                for tag, dd in full_results["routing_scale"][f"N{n_eval}"].items():
                    print(
                        f"  N={n_eval:2d} | {tag:<22s} | rew={dd['mean_reward']:.3f} | "
                        f"delay={dd['delay']:.2f} | thru={dd['throughput']:.3f} | "
                        f"DB_L2={dd.get('deadband_rate_l2', 0.0)*100:5.1f}%"
                    )
                    scale_csv_rows.append(
                        {
                            "N": n_eval,
                            "method": tag,
                            "mean_reward": round(dd["mean_reward"], 4),
                            "delay": round(dd["delay"], 3),
                            "throughput": round(dd["throughput"], 4),
                            "db_l1_pct": round(dd.get("deadband_rate_l1", 0.0) * 100.0, 2),
                            "db_l2_pct": round(dd.get("deadband_rate_l2", 0.0) * 100.0, 2),
                        }
                    )

        # 6) Export standardized N=64, T=30 trace using seed 0 edge_local model
        trace_path = os.path.join(trace_dir, f"trace_{env_name}_N{args.export_N}_T{args.export_T}.json")
        t_meta = export_multistep_trace(
            models["edge_local"][0],
            scales["edge_local"][0],
            env_name=env_name,
            out_path=trace_path,
            n_agents=args.export_N,
            warmup=20,
            trace_steps=args.export_T,
            Q_w=256,
            tau_w=args.export_tau,
            seed=2026,
        )
        full_results["exported_traces"][env_name] = t_meta

    # Save JSON + CSVs
    with open(os.path.join(res_dir, "b1_full_results.json"), "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)

    save_csv(
        os.path.join(res_dir, "b1_qw_sweep.csv"),
        ["env", "Q_w", "mean_reward", "rel_loss_vs_edge_fp32_pct", "delay_or_kd", "thru_or_kills", "deaths", "max_abs_y_rem"],
        qw_csv_rows,
    )
    save_csv(
        os.path.join(res_dir, "b1_tau_sweep.csv"),
        ["env", "variant", "tau_w", "mean_reward", "rel_loss_pct", "delay_or_kd", "db_rate_l1_pct", "db_rate_l2_pct", "same_topo_pct", "cond_db_l1_pct", "cond_db_l2_pct"],
        tau_csv_rows,
    )
    save_csv(
        os.path.join(res_dir, "b1_table_main.csv"),
        ["env", "config", "mean_reward", "delay_or_kd", "thru_or_kills", "deaths", "db_l1_pct", "db_l2_pct"],
        main_csv_rows,
    )
    save_csv(
        os.path.join(res_dir, "b1_routing_scale.csv"),
        ["N", "method", "mean_reward", "delay", "throughput", "db_l1_pct", "db_l2_pct"],
        scale_csv_rows,
    )
    print(f"\n[All Saved] JSON & CSVs -> {res_dir}")


if __name__ == "__main__":
    main()