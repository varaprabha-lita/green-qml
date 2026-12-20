"""
06_quantum_shots.py  --  Option B: re-run the quantum models with finite-shot sampling.

Same pipeline, split and hyperparameters as 03_quantum.py, but the PennyLane device is
created with shots=SHOTS, so accuracy and energy rest on the SAME assumption
(1,024 shots per circuit). Rows go to results/results_shots.jsonl (the original
results.jsonl is not touched), with family="quantum_shots".

Run from the green_qml folder:   python 06_quantum_shots.py
Quick smoke test:                python 06_quantum_shots.py --smoke
Other datasets:                  python 06_quantum_shots.py --datasets german_credit spx_direction
"""
import argparse, time
import numpy as np
from sklearn.model_selection import train_test_split
import greenqml as g

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="tiny run (60 train / 30 test, 4 qubits, 3 epochs)")
ap.add_argument("--datasets", nargs="+", default=["german_credit"],
                choices=["german_credit", "spx_direction", "nifty_direction"])
ap.add_argument("--qubits", nargs="+", type=int, default=[4, 6, 8])
ap.add_argument("--out", default="results/results_shots.jsonl")
args = ap.parse_args()

SEED, SHOTS, LAYERS = 0, 1024, 2
N_TRAIN_Q, N_TEST_Q, EPOCHS = 500, 250, 30
if args.smoke:
    N_TRAIN_Q, N_TEST_Q, EPOCHS, args.qubits = 60, 30, 3, [4]

d = np.load("data/prepared.npz")
ALL = {"german_credit": (d["Xc"], d["yc"]), "spx_direction": (d["Xs"], d["ys"]),
       "nifty_direction": (d["Xn"], d["yn"])}
log = g.ResultLog(args.out)


def split(name, X, y):                       # identical to 03_quantum.py
    shuffle = name == "german_credit"
    return train_test_split(X, y, test_size=0.3, random_state=SEED,
                            shuffle=shuffle, stratify=y if shuffle else None)


t_all = time.time()
for name in args.datasets:
    X, y = ALL[name]
    Xtr, Xte, ytr, yte = split(name, X, y)
    Xtr, ytr, Xte, yte = Xtr[:N_TRAIN_Q], ytr[:N_TRAIN_Q], Xte[:N_TEST_Q], yte[:N_TEST_Q]
    for nq in args.qubits:
        if nq > X.shape[1]:
            continue
        qtr, qte, evr = g.reduce_for_quantum(Xtr, Xte, nq, SEED)
        common = dict(dataset=name, family="quantum_shots", n_qubits=nq, shots=SHOTS, pca_var=evr,
                      n_train=len(ytr), n_test=len(yte), n_features=X.shape[1])

        cnt = g.ShotCounter(SHOTS); t0 = time.time()
        with g.EnergyMeter(f"{name}_VQC_q{nq}_shots") as m:
            r = g.train_vqc(qtr, ytr, qte, yte, nq, n_layers=LAYERS, epochs=EPOCHS,
                            seed=SEED, counter=cnt, shots=SHOTS)
        log.add(model=f"VQC-{nq}q", acc=r["acc"], bal_acc=r["bal_acc"], f1=r["f1"], auc=r.get("auc"),
                layers=LAYERS, epochs=EPOCHS, classical_loop_energy_j=m.result["energy_j"],
                wall_s=m.result["wall_s"], energy_source=m.result["source"],
                total_shots=cnt.total_shots, n_circuits=cnt.circuits, depth=r["resources"]["depth"],
                n_gates=r["resources"]["num_gates"], loss_trace=r["trace"], **common)
        print(f"{name:14s} VQC-{nq}q  (shots={SHOTS}) bal={r['bal_acc']:.3f} auc={r.get('auc', float('nan')):.3f} "
              f"circuits={cnt.circuits:.2e} t={time.time()-t0:.0f}s", flush=True)

        cnt = g.ShotCounter(SHOTS); t0 = time.time()
        with g.EnergyMeter(f"{name}_QSVM_q{nq}_shots") as m:
            r = g.train_qsvm(qtr, ytr, qte, yte, nq, counter=cnt, shots=SHOTS)
        log.add(model=f"QSVM-{nq}q", acc=r["acc"], bal_acc=r["bal_acc"], f1=r["f1"], auc=r.get("auc"),
                classical_loop_energy_j=m.result["energy_j"], wall_s=m.result["wall_s"],
                energy_source=m.result["source"], total_shots=cnt.total_shots, n_circuits=cnt.circuits,
                depth=r["resources"]["depth"], n_gates=r["resources"]["num_gates"], **common)
        print(f"{name:14s} QSVM-{nq}q (shots={SHOTS}) bal={r['bal_acc']:.3f} auc={r.get('auc', float('nan')):.3f} "
              f"circuits={cnt.circuits:.2e} t={time.time()-t0:.0f}s", flush=True)

print(f"Done in {(time.time()-t_all)/60:.1f} min -> {args.out}")
