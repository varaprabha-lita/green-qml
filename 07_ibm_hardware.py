"""
07_ibm_hardware.py  --  Option A: run the 4-qubit QSVM and VQC on IBM Quantum hardware.

WHAT RUNS WHERE (be explicit about this in the paper)
  * Training happens on the exact simulator, as in 03_quantum.py (VQC weights; QSVM fit).
  * Hardware is used for INFERENCE on a small test subsample:
      - VQC : <Z0> expectation of the trained 4-qubit circuit for each test sample.
      - QSVM: the test-vs-train kernel entries K(x_test, x_train) (fidelity circuits), then the
              SVM trained on the exact kernel is applied to the hardware kernel.
    Add --full-kernel to also measure the train-vs-train kernel on hardware (more circuits).
  * Everything is compared with (a) the exact simulator, (b) the same run with finite shots,
    (c) logistic regression on the same subsample. Accuracy gaps and wall time are saved.

SETUP (once):   pip install qiskit qiskit-ibm-runtime qiskit-aer pennylane
  Save your IBM Quantum token yourself (never paste it anywhere):
     python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(token='<YOUR_TOKEN>', channel='ibm_quantum_platform', overwrite=True)"
  (or set the environment variable QISKIT_IBM_TOKEN)

USAGE
  python 07_ibm_hardware.py --dry-run            # prints circuit counts and a rough QPU-time estimate, runs nothing
  python 07_ibm_hardware.py --backend local      # noisy local stand-in (fake IBM device): test the whole pipeline
  python 07_ibm_hardware.py --backend ibm        # real hardware: least-busy device, batch mode
  python 07_ibm_hardware.py --backend ibm --ibm-name ibm_brisbane   # a named device
Results: results/hardware_results.json
"""
import argparse, json, os, time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import greenqml as g

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["local", "ibm"], default="local")
ap.add_argument("--ibm-name", default=None)
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--n-train", type=int, default=30, help="training points for the QSVM kernel")
ap.add_argument("--n-test", type=int, default=30, help="test points (stratified)")
ap.add_argument("--shots", type=int, default=1024)
ap.add_argument("--full-kernel", action="store_true")
ap.add_argument("--vqc-epochs", type=int, default=30)
ap.add_argument("--skip", nargs="*", default=[], choices=["vqc", "qsvm"])
ap.add_argument("--out", default="results/hardware_results.json")
args = ap.parse_args()

NQ, LAYERS, SEED = 4, 2, 0
SEC_PER_CIRCUIT_GUESS = 0.3      # ROUGH guess of QPU seconds for 1,024 shots of a shallow circuit; check job.usage afterwards


# ----------------------------------------------------------------------------- data (same pipeline as 03_quantum.py)
d = np.load("data/prepared.npz"); X, y = d["Xc"], d["yc"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, shuffle=True, stratify=y)
Xtr, ytr, Xte, yte = Xtr[:500], ytr[:500], Xte[:250], yte[:250]
qtr, qte, evr = g.reduce_for_quantum(Xtr, Xte, NQ, SEED)

# hardware subsample (stratified test, stratified train for the QSVM)
sub_te = np.concatenate([np.where(yte == c)[0][: int(round(args.n_test * (yte == c).mean()))] for c in (0, 1)])
rng = np.random.default_rng(SEED)
sub_tr = np.concatenate([rng.permutation(np.where(ytr == c)[0])[: int(round(args.n_train * (ytr == c).mean()))] for c in (0, 1)])
n_tr, n_te = len(sub_tr), len(sub_te)

n_vqc_circ = 0 if "vqc" in args.skip else n_te
n_k_te = 0 if "qsvm" in args.skip else n_te * n_tr
n_k_tr = 0 if ("qsvm" in args.skip or not args.full_kernel) else n_tr * (n_tr - 1) // 2
total_circ = n_vqc_circ + n_k_te + n_k_tr
print(f"hardware subsample: {n_tr} train / {n_te} test (test positives: {int(yte[sub_te].sum())})")
print(f"circuits: VQC {n_vqc_circ} + QSVM test-kernel {n_k_te} + QSVM train-kernel {n_k_tr} = {total_circ}; "
      f"{total_circ * args.shots:,} shots")
print(f"rough QPU time at {SEC_PER_CIRCUIT_GUESS}s/circuit: ~{total_circ * SEC_PER_CIRCUIT_GUESS / 60:.1f} min "
      f"(a guess; the free tier gives about 10 min a month, so check your allowance first)")
if args.dry_run:
    raise SystemExit(0)

import pennylane as qml
from pennylane import numpy as pnp
from qiskit import QuantumCircuit, transpile
from qiskit.primitives import BackendSamplerV2


# ----------------------------------------------------------------------------- circuits (hand-built, then checked against PennyLane)
def vqc_circuit(weights, x):
    """AngleEmbedding(RX) + StronglyEntanglingLayers; measure all qubits. weights: (L, n, 3)."""
    n = weights.shape[1]; qc = QuantumCircuit(n)
    for i in range(n): qc.rx(float(x[i]), i)
    for l in range(weights.shape[0]):
        for i in range(n):
            phi, theta, omega = map(float, weights[l, i])
            qc.rz(phi, i); qc.ry(theta, i); qc.rz(omega, i)          # Rot(phi, theta, omega)
        r = (l % (n - 1)) + 1                                         # PennyLane default ranges
        for i in range(n): qc.cx(i, (i + r) % n)
    qc.measure_all(); return qc

def kernel_circuit(a, b):
    """|<0|U(b)^dag U(a)|0>|^2 : the probability of reading all zeros."""
    n = len(a); qc = QuantumCircuit(n)
    for i in range(n): qc.rx(float(a[i]), i)
    for i in reversed(range(n)): qc.rx(-float(b[i]), i)
    qc.measure_all(); return qc

def z0_from_counts(counts):
    tot = sum(counts.values())
    return sum(((-1) ** int(bs[-1])) * c for bs, c in counts.items()) / tot   # qubit 0 = last bit

def p0_from_counts(counts):
    return counts.get("0" * NQ, 0) / sum(counts.values())


# ----------------------------------------------------------------------------- exact simulator side (train + reference)
print("training on the simulator ...", flush=True)
circ, shape = g.make_vqc(NQ, LAYERS)            # exact device, for the reference and the weights check
W = None
if "vqc" not in args.skip:
    # same training code as greenqml.train_vqc, but we keep the weights (train_vqc does not return them)
    rg = np.random.default_rng(SEED)
    W = pnp.array(rg.uniform(0, 2 * np.pi, shape), requires_grad=True); b = pnp.array(0.0, requires_grad=True)
    y_pm = 2 * ytr - 1
    wp, wn = len(ytr) / (2 * ytr.sum()), len(ytr) / (2 * (1 - ytr).sum()); sw = np.where(ytr == 1, wp, wn)
    opt = qml.AdamOptimizer(0.05)
    lossf = lambda w, bb, Xb, yb, sb: pnp.sum(sb * (pnp.array([circ(w, x) for x in Xb]) + bb - yb) ** 2) / pnp.sum(sb)
    for ep in range(args.vqc_epochs):
        idx = rg.permutation(len(qtr))
        for i in range(0, len(idx), 16):
            bi = idx[i:i + 16]; W, b, _, _, _ = opt.step(lossf, W, b, qtr[bi], y_pm[bi], sw[bi])
    W_np, b_np = np.array(W), float(b)
    z_exact = np.array([circ(W, x) for x in qte[sub_te]])
    # check our hand-built Qiskit circuit equals PennyLane's (exact statevector)
    from qiskit.quantum_info import Statevector, SparsePauliOp
    qc0 = vqc_circuit(W_np, qte[sub_te][0]); qc0.remove_final_measurements()
    z_qk = float(Statevector(qc0).expectation_value(SparsePauliOp("I" * (NQ - 1) + "Z")).real)
    assert abs(z_qk - float(z_exact[0])) < 1e-6, f"circuit mismatch: {z_qk} vs {z_exact[0]}"
    print(f"circuit check OK (<Z0> qiskit={z_qk:.6f} pennylane={float(z_exact[0]):.6f})")

if "qsvm" not in args.skip:
    kdev = qml.device("default.qubit", wires=NQ)
    proj = np.zeros((2 ** NQ, 2 ** NQ)); proj[0, 0] = 1
    @qml.qnode(kdev)
    def kc(a, bb):
        qml.AngleEmbedding(a, wires=range(NQ)); qml.adjoint(qml.AngleEmbedding)(bb, wires=range(NQ))
        return qml.expval(qml.Hermitian(proj, wires=range(NQ)))
    Qa, Qb = qtr[sub_tr], qte[sub_te]
    K_tr_exact = np.array([[kc(a, c) for c in Qa] for a in Qa])
    K_te_exact = np.array([[kc(a, c) for c in Qa] for a in Qb])
    # NOTE for the paper: with plain angle embedding the kernel is a product of cos^2((a_i-b_i)/2),
    # i.e. it is classically computable in closed form. Verify that here:
    K_cf = np.array([[np.prod(np.cos((a - c) / 2) ** 2) for c in Qa] for a in Qb])
    print(f"QSVM kernel closed-form check: max|K_sim - prod cos^2| = {np.abs(K_te_exact - K_cf).max():.2e}")


# ----------------------------------------------------------------------------- backend
if args.backend == "local":
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
    backend = AerSimulator.from_backend(FakeSherbrooke())
    mode_name = "local noisy stand-in (FakeSherbrooke noise model)"
    sampler = BackendSamplerV2(backend=backend)
    job_ids, usage = [], []
    def run(circs):
        tc = transpile(circs, backend=backend, optimization_level=3, seed_transpiler=SEED)
        res = sampler.run(tc, shots=args.shots).result()
        return [r.data.meas.get_counts() for r in res], tc
else:
    from qiskit_ibm_runtime import QiskitRuntimeService, Batch, SamplerV2
    svc = QiskitRuntimeService()
    backend = svc.backend(args.ibm_name) if args.ibm_name else svc.least_busy(operational=True, simulator=False, min_num_qubits=NQ)
    mode_name = f"IBM Quantum: {backend.name}"
    job_ids, usage = [], []
    def run(circs):
        tc = transpile(circs, backend=backend, optimization_level=3, seed_transpiler=SEED)
        with Batch(backend=backend) as batch:
            sampler = SamplerV2(mode=batch)
            job = sampler.run(tc, shots=args.shots)
            print(f"  submitted job {job.job_id()} ({len(tc)} circuits); waiting in the queue ...", flush=True)
            res = job.result()
        job_ids.append(job.job_id())
        try: usage.append(job.usage())
        except Exception: pass
        return [r.data.meas.get_counts() for r in res], tc
print("backend:", mode_name)


# ----------------------------------------------------------------------------- run
out = dict(backend=mode_name, shots=args.shots, n_qubits=NQ, n_train_sub=n_tr, n_test_sub=n_te,
           seed=SEED, started=time.strftime("%Y-%m-%d %H:%M:%S"))
y_sub = yte[sub_te]
sc = StandardScaler().fit(Xtr); lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
out["logreg_same_subsample"] = g.clf_metrics(y_sub, lr.predict(sc.transform(Xte[sub_te])), lr.decision_function(sc.transform(Xte[sub_te])))
rng_s = np.random.default_rng(SEED + 1)

if "vqc" not in args.skip:
    t0 = time.time()
    counts, tc = run([vqc_circuit(W_np, x) for x in qte[sub_te]])
    z_hw = np.array([z0_from_counts(c) for c in counts]) + b_np
    # finite-shot ideal reference: sample 1,024 shots from the exact distribution
    z_fs = np.array([np.mean(rng_s.random(args.shots) < (1 - zz) / 2) for zz in z_exact])
    z_fs = (1 - 2 * z_fs) + b_np
    out["vqc"] = dict(hardware=g.clf_metrics(y_sub, (z_hw > 0).astype(int), z_hw),
                      simulator_exact=g.clf_metrics(y_sub, ((z_exact + b_np) > 0).astype(int), z_exact + b_np),
                      simulator_1024_shots=g.clf_metrics(y_sub, (z_fs > 0).astype(int), z_fs),
                      prediction_agreement_hw_vs_exact=float(np.mean((z_hw > 0) == ((z_exact + b_np) > 0))),
                      mean_abs_error_z0=float(np.mean(np.abs(z_hw - b_np - z_exact))),
                      wall_s=time.time() - t0, transpiled_depth_median=int(np.median([c.depth() for c in tc])),
                      two_qubit_gates_median=int(np.median([c.count_ops().get("cx", 0) + c.count_ops().get("ecr", 0) + c.count_ops().get("cz", 0) for c in tc])))
    print("VQC  hardware:", out["vqc"]["hardware"], "| exact:", out["vqc"]["simulator_exact"]["bal_acc"])

if "qsvm" not in args.skip:
    t0 = time.time()
    circs = [kernel_circuit(a, c) for a in Qb for c in Qa]
    counts, tc = run(circs)
    K_te_hw = np.array([p0_from_counts(c) for c in counts]).reshape(n_te, n_tr)
    if args.full_kernel:
        pairs = [(i, j) for i in range(n_tr) for j in range(i + 1, n_tr)]
        c2, _ = run([kernel_circuit(Qa[i], Qa[j]) for i, j in pairs])
        K_tr_hw = np.eye(n_tr)
        for (i, j), c in zip(pairs, c2): K_tr_hw[i, j] = K_tr_hw[j, i] = p0_from_counts(c)
    else:
        K_tr_hw = K_tr_exact
    y_trs = ytr[sub_tr]
    def fit_eval(Ktr, Kte):
        clf = SVC(kernel="precomputed", C=1.0, class_weight="balanced").fit(Ktr, y_trs)
        return g.clf_metrics(y_sub, clf.predict(Kte), clf.decision_function(Kte)), clf.predict(Kte)
    m_hw, p_hw = fit_eval(K_tr_hw, K_te_hw)
    m_ex, p_ex = fit_eval(K_tr_exact, K_te_exact)
    K_fs = rng_s.binomial(args.shots, np.clip(K_te_exact, 0, 1)) / args.shots
    m_fs, _ = fit_eval(K_tr_exact, K_fs)
    out["qsvm"] = dict(hardware=m_hw, simulator_exact=m_ex, simulator_1024_shots=m_fs,
                       prediction_agreement_hw_vs_exact=float(np.mean(p_hw == p_ex)),
                       kernel_mean_abs_error=float(np.mean(np.abs(K_te_hw - K_te_exact))),
                       kernel_mean_abs_error_shot_noise_only=float(np.mean(np.abs(K_fs - K_te_exact))),
                       wall_s=time.time() - t0, full_kernel_on_hardware=bool(args.full_kernel),
                       transpiled_depth_median=int(np.median([c.depth() for c in tc])))
    print("QSVM hardware:", m_hw, "| exact:", m_ex["bal_acc"])

out["ibm_job_ids"], out["ibm_usage"] = job_ids, usage
out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
os.makedirs("results", exist_ok=True)
with open(args.out, "w") as f: json.dump(out, f, indent=2, default=float)
print("saved", args.out)
