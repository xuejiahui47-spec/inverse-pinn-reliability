"""Plot the 1D reaction prediction saved by run_1d_reaction.py."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.load("1dreaction_result.npz")
pred, exact = d["pred"], d["exact"]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, field, title in zip(axes, (exact, pred, np.abs(pred - exact)),
                            ("Exact", "PINNsFormer", "Absolute error")):
    im = ax.imshow(field, extent=[0, 2 * np.pi, 1, 0], aspect="auto")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig("1dreaction_comparison.png", dpi=150)
print("saved -> 1dreaction_comparison.png")
