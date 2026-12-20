"""
04_analysis.py — apply the hardware energy cost model, build the summary table, and draw
the accuracy-energy Pareto frontiers and cost-scenario sensitivity figure.

Run:  python 04_analysis.py
Outputs: results/summary.csv, results/summary.tex, results/pareto.png, results/sensitivity.png
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import greenqml as g

COST_SCENARIO = "superconducting_mid"      # headline scenario used in the Pareto plot
SCENARIOS = ["superconducting_low", "superconducting_mid", "superconducting_high"]

df = g.ResultLog("results/results.jsonl").frame()
if df.empty:
    raise SystemExit("No results yet — run 02_classical.py and 03_quantum.py first.")

# keep the latest row per (dataset, model) so re-runs overwrite cleanly
df = df.sort_values("ts").groupby(["dataset", "model"]).last().reset_index()


def total_energy(row, scenario):
    if row["family"].startswith("classical"):
        return row["energy_j"]
    return row["classical_loop_energy_j"] + g.quantum_energy_j(row["total_shots"], scenario)


for s in SCENARIOS:
    df[f"E_{s}"] = df.apply(lambda r: total_energy(r, s), axis=1)
df["energy_j_total"] = df[f"E_{COST_SCENARIO}"]
df["energy_per_train_sample_j"] = df["energy_j_total"] / df["n_train"]

# ---------------- summary table ----------------
cols = ["dataset", "model", "family", "acc", "bal_acc", "auc", "f1", "acc_std", "n_train", "energy_j_total",
        "E_superconducting_low", "E_superconducting_mid", "E_superconducting_high",
        "energy_per_train_sample_j",
        "n_qubits", "depth", "n_gates", "total_shots", "wall_s", "energy_source"]
cols = [c for c in cols if c in df.columns]
summary = df[cols].sort_values(["dataset", "energy_j_total"]).reset_index(drop=True)
summary.to_csv("results/summary.csv", index=False)
with open("results/summary.tex", "w") as f:
    f.write(summary[["dataset", "model", "acc", "bal_acc", "auc", "energy_j_total", "n_qubits", "depth", "total_shots"]]
            .to_latex(index=False, float_format="%.3g", na_rep="-"))
pd.set_option("display.width", 200, "display.max_columns", 20)
print(summary[["dataset", "model", "family", "acc", "bal_acc", "auc", "energy_j_total", "n_qubits", "depth", "total_shots"]])

# ---------------- Pareto frontiers ----------------
datasets = list(summary.dataset.unique())
fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4))
for ax, name in zip(np.atleast_1d(axes), datasets):
    dsub = summary[summary.dataset == name].rename(columns={"energy_j_total": "energy_j"})
    for fam, mk, col in [("classical", "o", "tab:blue"), ("classical_matched", "s", "tab:cyan"),
                         ("quantum", "^", "tab:red")]:
        s = dsub[dsub.family == fam]
        ax.scatter(s.energy_j, s.bal_acc, marker=mk, s=60, color=col, label=fam, zorder=3)
        for _, r in s.iterrows():
            ax.annotate(r.model, (r.energy_j, r.bal_acc), fontsize=7, xytext=(3, 3), textcoords="offset points")
    pf = g.pareto_front(dsub, "energy_j", "bal_acc")
    ax.step(pf.energy_j, pf.bal_acc, where="post", color="k", ls="--", lw=1, label="Pareto front")
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("Total energy (J, log scale)"); ax.set_ylabel("Balanced accuracy")
    ax.set_title(name.replace("_", " ")); ax.grid(alpha=.3); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig("results/pareto.png", dpi=200)

# ---------------- cost-scenario sensitivity ----------------
q = summary[summary.family == "quantum"].copy()
if not q.empty:
    q["label"] = q.dataset.str.replace("_direction", "").str.replace("_credit", "") + "\n" + q.model
    ax = q.set_index("label")[[f"E_{s}" for s in SCENARIOS]].rename(
        columns={f"E_{s}": s.replace("superconducting_", "") for s in SCENARIOS}
    ).plot.bar(logy=True, figsize=(max(8, 0.6 * len(q)), 4), width=0.8)
    # overlay best classical energy per dataset as a horizontal reference
    for name in datasets:
        c = summary[(summary.dataset == name) & (summary.family.str.startswith("classical"))]
        if not c.empty:
            ax.axhline(c.energy_j_total.min(), ls=":", lw=1, color="gray")
    ax.set_ylabel("Estimated total energy (J, log)"); ax.set_xlabel("")
    ax.set_title("Quantum energy under three hardware-cost scenarios (dotted: cheapest classical)")
    plt.xticks(rotation=0, fontsize=7); plt.tight_layout(); plt.savefig("results/sensitivity.png", dpi=200)

# ---------------- headline numbers for the paper ----------------
print("\n=== Energy ratio: quantum / best classical on the SAME subset (headline scenario) ===")
for name in datasets:
    dsub = summary[summary.dataset == name]
    c, qd = dsub[dsub.family == "classical_matched"], dsub[dsub.family == "quantum"]
    if c.empty:
        c = dsub[dsub.family == "classical"]
    if c.empty or qd.empty:
        continue
    best_c = c.loc[c.bal_acc.idxmax()]
    for _, r in qd.iterrows():
        print(f"{name:16s} {r.model:9s} bal-acc {r.bal_acc:.3f} vs best classical {best_c.model} {best_c.bal_acc:.3f} | "
              f"energy x{r.energy_j_total / best_c.energy_j_total:,.0f}")

print("\nSaved: results/summary.csv, results/summary.tex, results/pareto.png, results/sensitivity.png")
