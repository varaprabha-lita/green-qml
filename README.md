# Green-QML: energy-aware benchmarking of quantum machine learning on financial prediction

Code and results for *Energy-Aware Benchmarking of Quantum Machine Learning for Financial
Prediction Tasks: An Accuracy-Sustainability Pareto Analysis of Hybrid Quantum-Classical Pipelines*
(Galiveeti Poornima, S-VYASA Deemed to be University, Bengaluru; Lincoln University, Malaysia).

**Question.** Does quantum machine learning earn its energy on standard financial prediction tasks?

## Contents

| File | Purpose |
|---|---|
| `01_data.py` | Prepare German Credit, S&P 500 and NIFTY 50 features (`data/prepared.npz`) |
| `02_classical.py` | Classical baselines (LogReg, RBF-SVM, random forest, XGBoost, GPU LSTM) with measured energy |
| `03_quantum.py` | VQC and fidelity-kernel QSVM on the PennyLane exact simulator, with shot counting |
| `04_analysis.py`, `05_significance.py` | Pareto analysis, sensitivity to per-shot energy, significance tests |
| `06_quantum_shots.py` | Re-run of the quantum models with 1,024-shot sampling |
| `07_ibm_hardware.py` | Inference check on IBM Quantum hardware (4 qubits, small test subsample) |
| `greenqml.py` | Helper library: energy meter, cost model, circuits, metrics |
| `results/` | Raw logs and summary tables |

## Energy model

`E_total = E_loop + E_hw`. `E_loop` (classical pre-processing, optimiser, simulator) is measured with a
10 Hz power sampler. `E_hw = N_circ x S x e_shot` is modelled from published system-power and
throughput ranges, not measured on a QPU.

## Data

Market and credit data are not included. Download them from the original sources (UCI Statlog German
Credit, S&P 500 daily ^GSPC, NSE Nifty 50), then run `01_data.py`.

## Run

```
pip install pennylane pennylane-lightning scikit-learn pandas numpy psutil pynvml xgboost torch
pip install qiskit qiskit-ibm-runtime qiskit-aer      # only for 07_ibm_hardware.py
python 01_data.py && python 02_classical.py && python 03_quantum.py
python 06_quantum_shots.py
python 07_ibm_hardware.py --dry-run
```
`07_ibm_hardware.py` needs your own IBM Quantum API key and instance. Never commit a key.

## Limitations

Quantum results come from simulation; hardware was checked on 4 qubits and 30 test samples only.
Hardware energy is modelled, not measured. The plain angle-embedding kernel is a product of cos^2
terms and is classically computable in closed form.

## Contact

Galiveeti Poornima, varaprabha.lita@gmail.com
