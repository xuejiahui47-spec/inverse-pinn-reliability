"""Build the per-seed supplementary tables from the frozen JSON runs."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "supplementary" / "PINNsFormer_Inverse_Supplementary.tex"


def load(name: str):
    with open(RUNS / name, encoding="utf-8") as f:
        return json.load(f)


def row(block: str, config: str, seed: int, s: dict, h: dict,
        estimate_key: str, error_key: str) -> str:
    estimate = s[estimate_key]
    err = 100.0 * s[error_key]
    failure = "yes" if err > 20.0 else "no"
    return (
        f"{block} & {config} & {seed} & {estimate:.4f} & "
        f"{err:.4f}\\% & {s['relative_L1']:.5f} & "
        f"{h['data']:.2e} & {failure} \\\\"
    )


def reaction_rows():
    rows = []
    for block, prefix, obs in [
        ("Core (20)", "inv_core", 20),
        ("1\\% noise", "inv_noise1", 20),
        ("5\\% noise", "inv_noise5", 20),
        ("10 sensors", "inv_sensor10", 10),
        ("50 sensors", "inv_sensor50", 50),
    ]:
        for k in (5, 3):
            for seed in range(5):
                j = load(f"{prefix}_k{k}_s{seed}.json")
                rows.append(row(block, f"$k={k}$", seed, j["summary"],
                                j["history"][-1], "k_hat",
                                "relative_k_error"))
    for model, label, k in [("pinn", "PINN ($k=1$)", 1),
                            ("pinnmamba", "PINNMamba ($k=5$)", 5)]:
        for seed in range(5):
            j = load(f"inv_base_{model}_s{seed}.json")
            rows.append(row("Baseline", label, seed, j["summary"],
                            j["history"][-1], "k_hat", "relative_k_error"))
    return rows


def convection_rows():
    rows = []
    for block, prefix in [
        ("Core (20)", "inv_conv_core"),
        ("1\\% noise", "inv_conv_noise1"),
        ("5\\% noise", "inv_conv_noise5"),
    ]:
        for k in (5, 3):
            for seed in range(5):
                j = load(f"{prefix}_k{k}_s{seed}.json")
                rows.append(row(block, f"$k={k}$", seed, j["summary"],
                                j["history"][-1], "beta_hat",
                                "relative_beta_error"))
    for model, label in [("pinn", "PINN ($k=1$)"),
                          ("pinnmamba", "PINNMamba ($k=5$)")]:
        for seed in range(5):
            j = load(f"inv_conv_base_{model}_s{seed}.json")
            rows.append(row("Baseline", label, seed, j["summary"],
                            j["history"][-1], "beta_hat",
                            "relative_beta_error"))
    return rows


def table(caption: str, label: str, header: str, rows: list[str]) -> str:
    return rf"""
\begin{{longtable}}{{@{{}}llcccccc@{{}}}}
\caption{{{caption}}}
\label{{{label}}}\\
\toprule
Block & Config & Seed & {header} & Rel. error & Field \(\rLone\) & Data loss & Failure \\
\midrule
\endfirsthead
\toprule
Block & Config & Seed & {header} & Rel. error & Field \(\rLone\) & Data loss & Failure \\
\midrule
\endhead
\bottomrule
\endfoot
""" + "\n".join(rows) + r"""
\end{longtable}
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    reaction = reaction_rows()
    convection = convection_rows()
    body = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=1.9cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{array}}
\usepackage{{hyperref}}
\hypersetup{{hidelinks}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\tabcolsep}}{{3pt}}
\newcommand{{\rLone}}{{\operatorname{{rL1}}}}

\title{{Supplementary Material for\\Transformer Physics-Informed Neural Networks for Inverse Problems:\\A Controlled Benchmark and Failure Analysis}}
\author{{[Author TBD]}}
\date{{}}

\begin{{document}}
\maketitle

\noindent
This supplement reports the per-seed results underlying the aggregate tables in
the main text. All runs use hard initial-condition enforcement, five seeds, and
a fixed 500-step LBFGS budget. The failure flag is defined as a relative
parameter error above 20\%. The data-loss column is the final unweighted
data mean-squared error. Reaction and convection use true parameters
\(\kappa=5\) and \(\beta=5\), respectively.

\section*{{Reaction: per-seed results}}
{table("Reaction per-seed results. The 20-observation, 0\\%-noise core runs also serve as the 20-sensor point of the sensor sweep.", "tab:supp-reaction", r"\(\hat\kappa\)", reaction)}

\clearpage
\section*{{Convection: per-seed results}}
{table("Convection per-seed results. The core runs use 20 observations and 0\\% noise.", "tab:supp-convection", r"\(\hat\beta\)", convection)}

\end{{document}}
"""
    OUT.write_text(body, encoding="utf-8")
    print(OUT)
    print("reaction rows", len(reaction), "convection rows", len(convection))


if __name__ == "__main__":
    main()
