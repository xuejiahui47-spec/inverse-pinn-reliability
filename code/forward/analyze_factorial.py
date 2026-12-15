"""Summarize the k/dt factorial and plot final rL1 vs the scale ratio rho.

Example:
  python analyze_factorial.py --configs 5:0.0001 3:0.01 5:0.01 3:0.0001 \
      --experiment fact500 --seeds 0 1 2
"""
import argparse
import json
import statistics
from pathlib import Path

from run_factorial import config_tag

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def first_hit(doc, target):
    for h in doc.get("history", []):
        if "eval_rl1" in h and h["eval_rl1"] <= target:
            return h
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--experiment", default="fact500")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--omega", type=float, default=5.0,
                   help="characteristic frequency of the 1D reaction")
    p.add_argument("--targets", nargs="+", type=float,
                   default=[0.01, 0.005, 0.003])
    p.add_argument("--plot", default="runs/factorial_rho.png")
    args = p.parse_args()

    configs = []
    for item in args.configs:
        k_s, dt_s = item.split(":")
        configs.append((int(k_s), float(dt_s)))

    rows = []
    for k, dt in configs:
        tag = config_tag(k, dt)
        docs = []
        for seed in args.seeds:
            path = RUNS / f"hardic_{tag}_{args.experiment}_s{seed}.json"
            if path.exists():
                docs.append(load(path))
        if not docs:
            print(f"missing all seeds for {tag}")
            continue
        rl1 = [d["summary"]["relative_L1"] for d in docs]
        rl2 = [d["summary"]["relative_L2"] for d in docs]
        wall = [d["summary"]["total_wall_s"] for d in docs]
        calls = [d["summary"]["mean_calls_step"] for d in docs]
        clo = [d["summary"]["mean_s_closure"] for d in docs]
        row = {
            "tag": tag, "k": k, "dt": dt,
            "rho": args.omega * (k - 1) * dt,
            "n": len(docs),
            "rl1": statistics.mean(rl1),
            "rl1_sd": statistics.stdev(rl1) if len(rl1) > 1 else 0.0,
            "rl2": statistics.mean(rl2),
            "wall": statistics.mean(wall),
            "calls": statistics.mean(calls),
            "clo": statistics.mean(clo),
            "hits": {},
        }
        for target in args.targets:
            hits = []
            transients = 0
            for d in docs:
                h = first_hit(d, target)
                if h is None:
                    continue
                hits.append(h)
                if d["summary"]["relative_L1"] > target:
                    transients += 1
            row["hits"][target] = (len(hits), hits, transients)
        rows.append(row)

    print("| config | k | dt | rho | n | final rL1 | rL2 | wall (s) | "
          "calls/step | s/closure |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['tag']} | {r['k']} | {r['dt']:g} | {r['rho']:.4g} | "
            f"{r['n']} | **{r['rl1']:.6f} +/- {r['rl1_sd']:.6f}** | "
            f"{r['rl2']:.6f} | {r['wall']:.1f} | {r['calls']:.2f} | "
            f"{r['clo']:.4f} |"
        )

    for target in args.targets:
        print(f"\ntime-to-target rL1 <= {target:g}:")
        print("| config | rho | hit/n | mean wall (s) | transient hits |")
        print("|---|---:|---:|---:|---:|")
        for r in rows:
            n, hits, transients = r["hits"][target]
            if hits:
                mt = statistics.mean(h["cum_wall_s"] for h in hits)
                mt_txt = f"{mt:.1f}"
            else:
                mt_txt = "n/a"
            print(f"| {r['tag']} | {r['rho']:.4g} | {n}/{r['n']} | "
                  f"{mt_txt} | {transients} |")

    # optional plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"\nplot skipped: {e}")
        return

    if not rows:
        return
    xs = [r["rho"] for r in rows]
    ys = [r["rl1"] for r in rows]
    es = [r["rl1_sd"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.errorbar(xs, ys, yerr=es, fmt="o-", capsize=3)
    for r in rows:
        ax.annotate(r["tag"], (r["rho"], r["rl1"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel(r"scale ratio $\rho=\omega_c(k-1)\Delta t$")
    ax.set_ylabel("final relative L1")
    ax.set_title("1D reaction: final error vs pseudo-sequence scale")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / args.plot, dpi=180)
    print(f"\nsaved plot -> {args.plot}")


if __name__ == "__main__":
    main()
