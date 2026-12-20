"""
greenqml.py — helper library for energy-aware QML vs classical benchmarking.

Two energy channels:
  1. Classical: sampled at 10 Hz — GPU board power via NVML, CPU power modelled as
     TDP x utilisation (RAPL is blocked on Windows), plus a fixed platform idle term.
     CodeCarbon can run alongside as a cross-check.
  2. Quantum:   estimated from a resource model — total shots x per-shot energy,
     plus classical optimiser-loop energy measured the same way as (1).
     Per-shot energy constants are parameters you cite from the literature
     (see COST_MODEL below); the paper reports sensitivity to them.
"""
import time, json, os, math, warnings
import numpy as np

# ---------------------------------------------------------------------------
# 1. Energy tracking for classical compute
# ---------------------------------------------------------------------------
CPU_TDP_W = 45.0        # Intel Core Ultra 7 255H sustained package power (PL1); cite in paper
GPU_FALLBACK_W = 80.0   # RTX 5060 Laptop typical TGP (used only if NVML is unavailable)
IDLE_W = 12.0           # platform idle overhead (RAM, board, SSD) — attributed pro rata
SAMPLE_S = 0.1          # sampler period
MAX_PLAUSIBLE_W = 250.0 # sanity ceiling for a gaming laptop
GPU_MAX_W = 150.0       # NVML on laptop GPUs occasionally returns garbage; clip above this


_GPU_BASELINE_W = None

def gpu_baseline_w(n=10, dt=0.1):
    """Measure true idle GPU power once (call before any CUDA work). Cached."""
    global _GPU_BASELINE_W
    if _GPU_BASELINE_W is not None:
        return _GPU_BASELINE_W
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); import pynvml
        pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
        vals = []
        for _ in range(n):
            vals.append(pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0); time.sleep(dt)
        pynvml.nvmlShutdown()
        _GPU_BASELINE_W = float(np.median(vals))
    except Exception:
        _GPU_BASELINE_W = 0.0
    return _GPU_BASELINE_W


def _trapz(y, x):
    return float(np.sum((y[1:] + y[:-1]) * 0.5 * np.diff(x)))


class EnergyMeter:
    """Context manager measuring energy of the enclosed block.

    Samples every SAMPLE_S seconds:
      cpu_w = CPU_TDP_W * cpu_utilisation        (psutil; RAPL is blocked on Windows)
      gpu_w = NVML instantaneous board power     (pynvml, falls back to GPU_FALLBACK_W*util)
      + IDLE_W platform overhead
    Result dict: wall_s, energy_j, energy_kwh, mean_w, cpu_j, gpu_j, idle_j, source.
    If CodeCarbon is installed and use_codecarbon=True it is run alongside as a
    cross-check (energy_j_codecarbon), but the sampler is the primary number.
    """
    def __init__(self, label, use_codecarbon=False, log_dir="results/codecarbon"):
        self.label, self.use_cc, self.log_dir = label, use_codecarbon, log_dir
        self.result = {}

    # -- sampler thread --
    def _sample_loop(self):
        import psutil
        psutil.cpu_percent(None)                        # prime
        while not self._stop.is_set():
            t = time.perf_counter()
            cpu_util = psutil.cpu_percent(None) / 100.0
            gpu_w = self._gpu_power(); self._last_gpu_w = gpu_w
            self._samples.append((t, CPU_TDP_W * cpu_util, gpu_w))
            self._stop.wait(SAMPLE_S)

    def _gpu_power(self):
        if self._nvml is not None:
            try:
                w = self._nvml.nvmlDeviceGetPowerUsage(self._h) / 1000.0
                if 0.0 <= w <= GPU_MAX_W:
                    return w
                self._gpu_glitches += 1
                return self._last_gpu_w
            except Exception:
                pass
        return 0.0

    def __enter__(self):
        import threading
        os.makedirs(self.log_dir, exist_ok=True)
        self._nvml, self._h = None, None
        self._gpu_glitches, self._last_gpu_w = 0, 0.0
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import pynvml
            pynvml.nvmlInit(); self._h = pynvml.nvmlDeviceGetHandleByIndex(0); self._nvml = pynvml
            self._gpu_idle_w = gpu_baseline_w()        # true idle, measured before any CUDA work
        except Exception:
            self._gpu_idle_w = 0.0
        self._samples, self._stop = [], threading.Event()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self.tracker = None
        if self.use_cc:
            try:
                from codecarbon import EmissionsTracker
                self.tracker = EmissionsTracker(project_name=self.label, output_dir=self.log_dir,
                                                measure_power_secs=1, log_level="error", save_to_file=True)
                self.tracker.start()
            except Exception:
                self.tracker = None
        self.t0 = time.perf_counter()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        wall = time.perf_counter() - self.t0
        self._stop.set(); self._thread.join(timeout=2)
        cc_j = None
        if self.tracker is not None:
            try:
                self.tracker.stop(); cc_j = float(self.tracker.final_emissions_data.energy_consumed) * 3.6e6
            except Exception:
                pass
        # trapezoidal integration of sampled power
        if len(self._samples) >= 2:
            t = np.array([s[0] for s in self._samples]); c = np.array([s[1] for s in self._samples])
            g_raw = np.array([s[2] for s in self._samples])
            gp = np.clip(g_raw - self._gpu_idle_w, 0, None)
            gpu_raw_max_w, gpu_idle_w = float(g_raw.max()), float(self._gpu_idle_w)
            cpu_j = float(_trapz(c, t)); gpu_j = float(_trapz(gp, t)); source = "sampler"
        else:   # block shorter than one sample period: assume full CPU load
            cpu_j, gpu_j, source = CPU_TDP_W * wall, 0.0, "tdp_short_block"
            gpu_raw_max_w, gpu_idle_w = 0.0, float(self._gpu_idle_w)
        idle_j = IDLE_W * wall
        energy_j = cpu_j + gpu_j + idle_j
        mean_w = energy_j / wall if wall > 0 else 0.0
        if mean_w > MAX_PLAUSIBLE_W:
            warnings.warn(f"{self.label}: implied {mean_w:.0f} W exceeds plausible range")
        self.result = dict(label=self.label, wall_s=wall, energy_j=energy_j, energy_kwh=energy_j / 3.6e6,
                           mean_w=mean_w, cpu_j=cpu_j, gpu_j=gpu_j, idle_j=idle_j,
                           n_samples=len(self._samples), source=source, energy_j_codecarbon=cc_j,
                           gpu_available=self._nvml is not None, gpu_idle_w=gpu_idle_w,
                           gpu_raw_max_w=gpu_raw_max_w, gpu_glitches=self._gpu_glitches)
        if self._nvml is not None:
            try: self._nvml.nvmlShutdown()
            except Exception: pass
        return False


def measure(fn, label, min_s=2.0, max_reps=5000, use_codecarbon=False):
    """Run fn() repeatedly inside one EnergyMeter until >= min_s has elapsed; return
    (last fn() result, per-call energy dict). Makes sub-second fits measurable."""
    reps = 0; out = None
    with EnergyMeter(label, use_codecarbon) as m:
        t0 = time.perf_counter()
        while reps < max_reps and (reps == 0 or time.perf_counter() - t0 < min_s):
            out = fn(); reps += 1
    r = dict(m.result)
    for k in ("wall_s", "energy_j", "energy_kwh", "cpu_j", "gpu_j", "idle_j"):
        r[k] = r[k] / reps
    r["reps_in_window"] = reps
    return out, r


# ---------------------------------------------------------------------------
# 2. Quantum resource -> energy cost model
# ---------------------------------------------------------------------------
# Per-shot energy on superconducting hardware, dominated by cryogenics + control
# electronics amortised over throughput. Treat these as *parameters* and cite
# e.g. IBM/Google system power (~15-25 kW) divided by shots/sec (~1e3-1e4 for
# short circuits).  J per shot = P_system / shots_per_second.
COST_MODEL = {
    "simulator": dict(joule_per_shot=0.0),   # simulator shots cost nothing extra;
                                             # their energy is captured by EnergyMeter
    "superconducting_low":  dict(system_power_w=15000, shots_per_s=10000),  # optimistic
    "superconducting_mid":  dict(system_power_w=20000, shots_per_s=3000),
    "superconducting_high": dict(system_power_w=25000, shots_per_s=1000),   # pessimistic
}

def quantum_energy_j(total_shots, scenario="superconducting_mid"):
    c = COST_MODEL[scenario]
    if "joule_per_shot" in c:
        return total_shots * c["joule_per_shot"]
    return total_shots * c["system_power_w"] / c["shots_per_s"]


class ShotCounter:
    """Counts circuit executions x shots. Wrap your QNode calls: counter.add(n_circuits)."""
    def __init__(self, shots):
        self.shots = shots
        self.circuits = 0
    def add(self, n=1):
        self.circuits += n
    @property
    def total_shots(self):
        return self.circuits * self.shots


def circuit_resources(qnode, *args, **kwargs):
    """Gate count and depth of a PennyLane QNode for given inputs."""
    import pennylane as qml
    specs = qml.specs(qnode, level="device")(*args, **kwargs)
    res = specs.resources if hasattr(specs, "resources") else specs["resources"]
    n_wires = getattr(specs, "num_device_wires", None) or getattr(res, "num_wires", None)
    return dict(num_wires=n_wires, num_gates=int(res.num_gates), depth=int(res.depth),
                gate_types={str(k): int(v) for k, v in dict(res.gate_types).items()})


def clf_metrics(y_true, y_pred, score=None):
    """acc, balanced acc, F1 (positive=1), and AUC if a continuous score is given."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    m = dict(acc=float(accuracy_score(y_true, y_pred)),
             bal_acc=float(balanced_accuracy_score(y_true, y_pred)),
             f1=float(f1_score(y_true, y_pred, zero_division=0)))
    if score is not None:
        try: m["auc"] = float(roc_auc_score(y_true, score))
        except ValueError: m["auc"] = float("nan")
    return m


# ---------------------------------------------------------------------------
# 3. Quantum models (PennyLane)
# ---------------------------------------------------------------------------
def make_vqc(n_qubits, n_layers, shots=None, device="lightning.qubit"):
    import pennylane as qml
    from pennylane import numpy as pnp
    dev = qml.device(device, wires=n_qubits, shots=shots)

    @qml.qnode(dev)
    def circuit(weights, x):
        qml.AngleEmbedding(x, wires=range(n_qubits))
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
    return circuit, shape


def train_vqc(X_tr, y_tr, X_te, y_te, n_qubits, n_layers=2, epochs=30, batch=16,
              lr=0.05, shots=None, seed=0, counter=None, class_weight="balanced"):
    """y in {0,1}. Returns acc / balanced acc / F1 / AUC on the test set and a training trace.
    class_weight="balanced" reweights the squared loss so the minority class is not ignored."""
    import pennylane as qml
    from pennylane import numpy as pnp
    rng = np.random.default_rng(seed)
    circuit, shape = make_vqc(n_qubits, n_layers, shots)
    weights = pnp.array(rng.uniform(0, 2 * np.pi, shape), requires_grad=True)
    bias = pnp.array(0.0, requires_grad=True)
    y_pm = 2 * y_tr - 1  # {-1,+1}
    if class_weight == "balanced":
        w_pos, w_neg = len(y_tr) / (2 * max(y_tr.sum(), 1)), len(y_tr) / (2 * max((1 - y_tr).sum(), 1))
    else:
        w_pos = w_neg = 1.0
    sw = np.where(y_tr == 1, w_pos, w_neg)
    opt = qml.AdamOptimizer(lr)

    def predict_raw(w, b, X):
        return pnp.array([circuit(w, x) for x in X]) + b

    def loss(w, b, Xb, yb, swb):
        return pnp.sum(swb * (predict_raw(w, b, Xb) - yb) ** 2) / pnp.sum(swb)

    trace = []
    for ep in range(epochs):
        idx = rng.permutation(len(X_tr))
        for i in range(0, len(idx), batch):
            bi = idx[i:i + batch]
            weights, bias, _, _, _ = opt.step(loss, weights, bias, X_tr[bi], y_pm[bi], sw[bi])
            if counter is not None:
                # parameter-shift: 2 circuits per parameter per sample, + 1 forward
                counter.add(len(bi) * (2 * weights.size + 1))
        if ep % 5 == 0 or ep == epochs - 1:
            trace.append((ep, float(loss(weights, bias, X_tr, y_pm, sw))))
    raw = np.asarray(predict_raw(weights, bias, X_te))
    pred = (raw > 0).astype(int)
    if counter is not None:
        counter.add(len(X_te))
    res = circuit_resources(circuit, weights, X_tr[0])
    return dict(**clf_metrics(y_te, pred, raw), trace=trace, resources=res)


def qsvm_kernel_matrix(XA, XB, n_qubits, shots=None, counter=None, device="lightning.qubit"):
    """Fidelity kernel K(a,b) = |<0|U(b)^dag U(a)|0>|^2 with angle embedding."""
    import pennylane as qml
    dev = qml.device(device, wires=n_qubits, shots=shots)
    proj = np.zeros((2 ** n_qubits, 2 ** n_qubits)); proj[0, 0] = 1

    @qml.qnode(dev)
    def kernel_circuit(a, b):
        qml.AngleEmbedding(a, wires=range(n_qubits))
        qml.adjoint(qml.AngleEmbedding)(b, wires=range(n_qubits))
        return qml.expval(qml.Hermitian(proj, wires=range(n_qubits)))

    K = np.zeros((len(XA), len(XB)))
    for i, a in enumerate(XA):
        for j, b in enumerate(XB):
            K[i, j] = kernel_circuit(a, b)
    if counter is not None:
        counter.add(len(XA) * len(XB))
    return K, circuit_resources(kernel_circuit, XA[0], XB[0])


def train_qsvm(X_tr, y_tr, X_te, y_te, n_qubits, C=1.0, shots=None, counter=None, class_weight="balanced"):
    from sklearn.svm import SVC
    K_tr, res = qsvm_kernel_matrix(X_tr, X_tr, n_qubits, shots, counter)
    K_te, _ = qsvm_kernel_matrix(X_te, X_tr, n_qubits, shots, counter)
    clf = SVC(kernel="precomputed", C=C, class_weight=class_weight).fit(K_tr, y_tr)
    return dict(**clf_metrics(y_te, clf.predict(K_te), clf.decision_function(K_te)), resources=res)


# ---------------------------------------------------------------------------
# 4. Classical baselines
# ---------------------------------------------------------------------------
def classical_models(seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    models = {
        "LogReg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "SVM-RBF": SVC(kernel="rbf", C=1.0, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=seed, class_weight="balanced"),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                          random_state=seed, verbosity=0)
    except ImportError:
        pass
    return models


def train_lstm(X_seq_tr, y_tr, X_seq_te, y_te, epochs=30, hidden=32, lr=1e-3, seed=0, batch=64):
    """Binary classification on sequences of shape (N, T, F). Mini-batch training on GPU if available."""
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr = torch.tensor(X_seq_tr, dtype=torch.float32, device=dev)
    ytr = torch.tensor(y_tr, dtype=torch.float32, device=dev)
    Xte = torch.tensor(X_seq_te, dtype=torch.float32, device=dev)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.lstm = nn.LSTM(Xtr.shape[-1], hidden, batch_first=True)
            s.fc = nn.Linear(hidden, 1)
        def forward(s, x):
            o, _ = s.lstm(x); return s.fc(o[:, -1]).squeeze(-1)

    net = Net().to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    N = len(Xtr); gen = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(N, generator=gen).split(batch):
            idx = idx.to(dev); opt.zero_grad()
            l = lossf(net(Xtr[idx]), ytr[idx]); l.backward(); opt.step()
    if dev == "cuda":
        torch.cuda.synchronize()
    net.eval()
    with torch.no_grad():
        raw = net(Xte).cpu().numpy()
    return dict(**clf_metrics(y_te, (raw > 0).astype(int), raw), device=dev)


def classical_metrics(model, X_te, y_te):
    """Metrics for a fitted sklearn model (AUC from decision_function/predict_proba if available)."""
    pred = model.predict(X_te); score = None
    if hasattr(model, "decision_function"):
        score = model.decision_function(X_te)
    elif hasattr(model, "predict_proba"):
        score = model.predict_proba(X_te)[:, 1]
    return clf_metrics(y_te, pred, score)


# ---------------------------------------------------------------------------
# 5. Data helpers
# ---------------------------------------------------------------------------
def load_german_credit():
    """Returns X (numeric, one-hot encoded), y in {0,1} where 1 = bad credit."""
    import pandas as pd
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=144)
    X = pd.get_dummies(ds.data.features, drop_first=True).astype(float)
    y = (ds.data.targets.iloc[:, 0].values == 2).astype(int)  # 2 = bad in Statlog coding
    return X.values, y


def load_german_numeric(path):
    """Load german.data-numeric (24 features + label). Returns X, y (1 = bad credit)."""
    d = np.loadtxt(path)
    return d[:, :-1], (d[:, -1] == 2).astype(int)


def _lagged_features(close, lags=5, start="2015-01-01"):
    import pandas as pd
    close = close[close.index >= start]
    r = np.log(close).diff().dropna()
    feats = pd.concat([r.shift(i) for i in range(1, lags + 1)], axis=1).dropna()
    feats.columns = [f"lag{i}" for i in range(1, lags + 1)]
    feats["vol10"] = r.rolling(10).std().reindex(feats.index)
    feats = feats.dropna()
    y = (r.reindex(feats.index) > 0).astype(int).values
    return feats.values, y, r


def price_features_csv(path, lags=5, start="2015-01-01"):
    """Daily lagged-return features from a Kaggle/Yahoo-style CSV (Date + Close columns).
    Intraday files are collapsed to the last close of each day."""
    import pandas as pd
    df = pd.read_csv(path)
    dcol = [c for c in df.columns if c.lower() in ("date", "datetime", "timestamp")][0]
    ccol = [c for c in df.columns if c.lower() in ("close", "adj close", "adj_close", "price", "value")][0]
    df[dcol] = pd.to_datetime(df[dcol], utc=True, errors="coerce").dt.tz_localize(None)
    df = df.dropna(subset=[dcol]).sort_values(dcol)
    close = df.groupby(df[dcol].dt.normalize())[ccol].last().astype(float)
    return _lagged_features(close, lags, start)


def price_features(ticker, start="2015-01-01", end=None, lags=5):
    """Daily lagged-return features; label = next-day up (1) / down (0)."""
    import yfinance as yf, pandas as pd
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    close = df["Close"].squeeze()
    return _lagged_features(close, lags, start)


def to_sequences(X, y, T=10):
    Xs = np.stack([X[i - T:i] for i in range(T, len(X))]); return Xs, y[T:]


def historical_var(returns, alpha=0.05, window=250):
    """Rolling historical VaR and exceedance (Kupiec) test inputs."""
    var = returns.rolling(window).quantile(alpha).shift(1)
    exceed = (returns < var).astype(int)
    return var.dropna(), exceed.loc[var.dropna().index]


def reduce_for_quantum(X_tr, X_te, n_qubits, seed=0):
    """Standardise -> PCA to n_qubits dims -> scale to [0, pi] for angle embedding."""
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.decomposition import PCA
    sc = StandardScaler().fit(X_tr)
    pca = PCA(n_components=n_qubits, random_state=seed).fit(sc.transform(X_tr))
    mm = MinMaxScaler((0, np.pi)).fit(pca.transform(sc.transform(X_tr)))
    f = lambda X: mm.transform(pca.transform(sc.transform(X)))
    return f(X_tr), f(X_te), float(pca.explained_variance_ratio_.sum())


# ---------------------------------------------------------------------------
# 6. Results bookkeeping
# ---------------------------------------------------------------------------
class ResultLog:
    def __init__(self, path="results/results.jsonl"):
        os.makedirs(os.path.dirname(path), exist_ok=True); self.path = path
    def add(self, **row):
        row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
    def frame(self):
        import pandas as pd
        return pd.read_json(self.path, lines=True) if os.path.exists(self.path) else pd.DataFrame()


def pareto_front(df, x="energy_j", y="acc"):
    """Rows not dominated: lower energy and higher accuracy."""
    d = df.sort_values(x).reset_index(drop=True); best = -np.inf; keep = []
    for i, row in d.iterrows():
        if row[y] > best: keep.append(i); best = row[y]
    return d.loc[keep]
