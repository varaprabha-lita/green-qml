"""
02_classical.py — classical baselines (LogReg, SVM-RBF, RandomForest, XGBoost, LSTM)
with measured energy. Appends rows to results/results.jsonl.

Run:  python 02_classical.py
Energy is measured by the 10 Hz sampler in greenqml (needs: pip install psutil pynvml).
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import greenqml as g

SEED = 0
USE_CODECARBON = False     # sampler is primary; True adds a CodeCarbon cross-check column
N_REPEATS = 3          # repeat each fit to average out energy noise

print(f"GPU idle baseline: {g.gpu_baseline_w():.1f} W (measured before any CUDA work)")
d = np.load("data/prepared.npz")
datasets = {
    "german_credit":   (d["Xc"], d["yc"]),
    "spx_direction":   (d["Xs"], d["ys"]),
    "nifty_direction": (d["Xn"], d["yn"]),
}
log = g.ResultLog("results/results.jsonl")


def split(name, X, y):
    shuffle = name == "german_credit"            # time series: keep order
    return train_test_split(X, y, test_size=0.3, random_state=SEED,
                            shuffle=shuffle, stratify=y if shuffle else None)


# ---------------- sklearn / xgboost models ----------------
for name, (X, y) in datasets.items():
    Xtr, Xte, ytr, yte = split(name, X, y)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    for mname, model in g.classical_models(SEED).items():
        accs, Es, Ws, Ps, src = [], [], [], [], None
        for rep in range(N_REPEATS):
            _, res = g.measure(lambda: model.fit(Xtr_s, ytr), f"{name}_{mname}", min_s=2.0)
            met = g.classical_metrics(model, Xte_s, yte); accs.append(met["acc"])
            Es.append(res["energy_j"]); Ws.append(res["wall_s"]); Ps.append(res["mean_w"])
            src = f'{res["source"]}x{res["reps_in_window"]}'
            m = type("R", (), {"result": res})
        log.add(dataset=name, model=mname, family="classical",
                acc=float(np.mean(accs)), acc_std=float(np.std(accs)),
                bal_acc=met["bal_acc"], f1=met["f1"], auc=met.get("auc"),
                energy_j=float(np.mean(Es)), energy_j_std=float(np.std(Es)),
                wall_s=float(np.mean(Ws)), mean_w=float(np.mean(Ps)),
                cpu_j=m.result["cpu_j"], gpu_j=m.result["gpu_j"], energy_source=src,
                gpu_available=m.result["gpu_available"], n_train=len(ytr), n_test=len(yte), n_features=X.shape[1], repeats=N_REPEATS)
        print(f"{name:16s} {mname:13s} acc={np.mean(accs):.3f} bal={met['bal_acc']:.3f} auc={met.get('auc', float('nan')):.3f}  E={np.mean(Es):8.2f} J  t={np.mean(Ws):7.3f}s  {np.mean(Ps):5.0f} W  [{src}]")

# ---------------- LSTM on price series ----------------
for name in ["spx_direction", "nifty_direction"]:
    X, y = datasets[name]
    Xseq, yseq = g.to_sequences(StandardScaler().fit_transform(X), y, T=10)
    n = int(0.7 * len(yseq))
    g.train_lstm(Xseq[:64], yseq[:64], Xseq[:8], yseq[:8], epochs=1)   # CUDA warm-up, not measured
    accs, Es, Ws, Ps, src, dev = [], [], [], [], None, None
    for rep in range(N_REPEATS):
        r, res = g.measure(lambda: g.train_lstm(Xseq[:n], yseq[:n], Xseq[n:], yseq[n:], epochs=30, seed=SEED + rep),
                           f"{name}_LSTM", min_s=2.0)
        accs.append(r["acc"]); Es.append(res["energy_j"]); Ws.append(res["wall_s"]); Ps.append(res["mean_w"])
        src, dev = f'{res["source"]}x{res["reps_in_window"]}', r["device"]
        m = type("R", (), {"result": res})
    log.add(dataset=name, model="LSTM", family="classical",
            acc=float(np.mean(accs)), acc_std=float(np.std(accs)),
            bal_acc=r["bal_acc"], f1=r["f1"], auc=r.get("auc"),
            energy_j=float(np.mean(Es)), energy_j_std=float(np.std(Es)),
            wall_s=float(np.mean(Ws)), mean_w=float(np.mean(Ps)),
            cpu_j=m.result["cpu_j"], gpu_j=m.result["gpu_j"], energy_source=src, device=dev,
            gpu_available=m.result["gpu_available"],
            n_train=n, n_test=len(yseq) - n, n_features=X.shape[1], repeats=N_REPEATS)
    print(f"{name:16s} {'LSTM':13s} acc={np.mean(accs):.3f} bal={r['bal_acc']:.3f} auc={r.get('auc', float('nan')):.3f}  E={np.mean(Es):8.2f} J  t={np.mean(Ws):6.2f}s  {np.mean(Ps):5.0f} W\n{'':33s}[{dev}, gpu {m.result['gpu_j']:.1f} J of total, nvml={m.result['gpu_available']}, gpu peak {m.result['gpu_raw_max_w']:.0f} W]")

print("\nDone. Rows appended to results/results.jsonl")
print("Sanity: mean W should be ~20-60 W for CPU-only fits, up to ~150 W with the GPU active.")
