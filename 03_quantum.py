"""
03_quantum.py — VQC and QSVM (PennyLane, lightning.qubit simulator) on all three datasets
across a qubit grid, with shot counting and gate/depth resources. Appends rows to
results/results.jsonl.

Run:  python 03_quantum.py
Start with the small defaults below; once it runs clean, raise N_TRAIN_Q / QUBIT_GRID.
Rough cost: VQC ~ epochs * N_train * (2*params+1) circuits; QSVM ~ N_train^2 circuits.
"""
import numpy as np, time
from sklearn.model_selection import train_test_split
import greenqml as g

SEED = 0
USE_CODECARBON = False     # sampler is primary; True adds a CodeCarbon cross-check column
SHOTS = 1024                 # per-circuit shots assumed for the hardware cost model
N_TRAIN_Q = 500              # subsample for quantum runs (500 -> ~1 h total on the OMEN)
N_TEST_Q = 250
QUBIT_GRID = [4, 6, 8]
LAYERS = 2
EPOCHS = 30
RUN_VQC, RUN_QSVM = True, True

d = np.load("data/prepared.npz")
datasets = {
    "german_credit":   (d["Xc"], d["yc"]),
    "spx_direction":   (d["Xs"], d["ys"]),
    "nifty_direction": (d["Xn"], d["yn"]),
}
log = g.ResultLog("results/results.jsonl")


def split(name, X, y):
    shuffle = name == "german_credit"
    return train_test_split(X, y, test_size=0.3, random_state=SEED,
                            shuffle=shuffle, stratify=y if shuffle else None)


t_all = time.time()
for name, (X, y) in datasets.items():
    Xtr, Xte, ytr, yte = split(name, X, y)
    Xtr, ytr = Xtr[:N_TRAIN_Q], ytr[:N_TRAIN_Q]
    Xte, yte = Xte[:N_TEST_Q], yte[:N_TEST_Q]

    # ---- classical models on the *same* subset, for a like-for-like comparison ----
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    for mname, model in g.classical_models(SEED).items():
        _, res = g.measure(lambda: model.fit(Xtr_s, ytr), f"{name}_{mname}_matched", min_s=2.0)
        met = g.classical_metrics(model, Xte_s, yte); acc = met["acc"]
        log.add(dataset=name, model=f"{mname} (n={len(ytr)})", family="classical_matched", acc=acc,
                bal_acc=met["bal_acc"], f1=met["f1"], auc=met.get("auc"),
                energy_j=res["energy_j"], wall_s=res["wall_s"], mean_w=res["mean_w"],
                energy_source=res["source"], n_train=len(ytr), n_test=len(yte), n_features=X.shape[1])
        print(f"{name:16s} {mname:13s} (matched n={len(ytr)}) acc={acc:.3f} bal={met['bal_acc']:.3f} auc={met.get('auc', float('nan')):.3f}  E={res['energy_j']:.2f} J")

    for nq in QUBIT_GRID:
        if nq > X.shape[1]:
            print(f"{name}: skipping {nq} qubits (only {X.shape[1]} features)")
            continue
        qtr, qte, evr = g.reduce_for_quantum(Xtr, Xte, nq, SEED)
        common = dict(dataset=name, family="quantum", n_qubits=nq, shots=SHOTS,
                      pca_var=evr, n_train=len(ytr), n_test=len(yte), n_features=X.shape[1])

        if RUN_VQC:
            cnt = g.ShotCounter(SHOTS); t0 = time.time()
            with g.EnergyMeter(f"{name}_VQC_q{nq}", USE_CODECARBON) as m:
                r = g.train_vqc(qtr, ytr, qte, yte, nq, n_layers=LAYERS, epochs=EPOCHS,
                                seed=SEED, counter=cnt)
            log.add(model=f"VQC-{nq}q", acc=r["acc"], bal_acc=r["bal_acc"], f1=r["f1"], auc=r.get("auc"), layers=LAYERS, epochs=EPOCHS,
                    classical_loop_energy_j=m.result["energy_j"], wall_s=m.result["wall_s"],
                    energy_source=m.result["source"], total_shots=cnt.total_shots,
                    n_circuits=cnt.circuits, depth=r["resources"]["depth"],
                    n_gates=r["resources"]["num_gates"], gate_types=r["resources"]["gate_types"],
                    loss_trace=r["trace"], **common)
            print(f"{name:16s} VQC-{nq}q   acc={r['acc']:.3f} bal={r['bal_acc']:.3f} auc={r.get('auc', float('nan')):.3f}  circuits={cnt.circuits:.2e}  "
                  f"depth={r['resources']['depth']:3d} gates={r['resources']['num_gates']:3d}  "
                  f"sim E={m.result['energy_j']:.1f} J  t={time.time()-t0:.0f}s")

        if RUN_QSVM:
            cnt = g.ShotCounter(SHOTS); t0 = time.time()
            with g.EnergyMeter(f"{name}_QSVM_q{nq}", USE_CODECARBON) as m:
                r = g.train_qsvm(qtr, ytr, qte, yte, nq, counter=cnt)
            log.add(model=f"QSVM-{nq}q", acc=r["acc"], bal_acc=r["bal_acc"], f1=r["f1"], auc=r.get("auc"),
                    classical_loop_energy_j=m.result["energy_j"], wall_s=m.result["wall_s"],
                    energy_source=m.result["source"], total_shots=cnt.total_shots,
                    n_circuits=cnt.circuits, depth=r["resources"]["depth"],
                    n_gates=r["resources"]["num_gates"], gate_types=r["resources"]["gate_types"],
                    **common)
            print(f"{name:16s} QSVM-{nq}q  acc={r['acc']:.3f} bal={r['bal_acc']:.3f} auc={r.get('auc', float('nan')):.3f}  circuits={cnt.circuits:.2e}  "
                  f"depth={r['resources']['depth']:3d} gates={r['resources']['num_gates']:3d}  "
                  f"sim E={m.result['energy_j']:.1f} J  t={time.time()-t0:.0f}s")

print(f"\nDone in {(time.time()-t_all)/60:.1f} min. Rows appended to results/results.jsonl")
