"""
01_data.py — load the three datasets from ./data and print sanity checks.
Also caches them to data/prepared.npz so the later scripts load instantly.

Run:  python 01_data.py
"""
import os, glob, numpy as np, pandas as pd
import greenqml as g

DATA_DIR = "data"
OUT = os.path.join(DATA_DIR, "prepared.npz")


def find(pattern):
    hits = glob.glob(os.path.join(DATA_DIR, "**", pattern), recursive=True)
    if not hits:
        raise FileNotFoundError(f"No file matching {pattern} under {DATA_DIR}")
    return hits


# ---------------- German credit ----------------
gpath = find("german.data-numeric")[0]
Xc, yc = g.load_german_numeric(gpath)
print(f"[German credit]  {os.path.relpath(gpath)}")
print(f"   X={Xc.shape}  bad-credit rate={yc.mean():.3f}  (expect (1000, 24), 0.300)")

# ---------------- S&P 500 ----------------
spx_files = [f for f in find("*.csv") if "s&p" in f.lower() or "gspc" in f.lower() or "sp500" in f.lower()]
spx_path = spx_files[0]
print(f"[S&P 500]        {os.path.relpath(spx_path)}")
print("   columns:", list(pd.read_csv(spx_path, nrows=1).columns))
Xs, ys, r_spx = g.price_features_csv(spx_path)
print(f"   X={Xs.shape}  up-day rate={ys.mean():.3f}  span {r_spx.index.min().date()} -> {r_spx.index.max().date()}")

# ---------------- NIFTY 50 ----------------
nifty_files = [f for f in find("*.csv") if "nifty" in f.lower()]
# the Kaggle folder holds many indices; pick the NIFTY 50 *daily* file specifically
import re
def is_nifty50_daily(f):
    b = os.path.basename(f).lower()
    return re.search(r"nifty\s?50[_ ]?(day|daily|1d)", b) is not None
cands = [f for f in nifty_files if is_nifty50_daily(f)]
if not cands:
    print("   NIFTY 50 daily file not found. Daily files present:",
          [os.path.basename(f) for f in nifty_files if "day" in os.path.basename(f).lower()])
    raise SystemExit("Set NIFTY_FILE manually in 01_data.py")
nifty_path = cands[0]
print(f"[NIFTY 50]       {os.path.relpath(nifty_path)}")
print("   columns:", list(pd.read_csv(nifty_path, nrows=1).columns))
Xn, yn, r_nifty = g.price_features_csv(nifty_path)
print(f"   X={Xn.shape}  up-day rate={yn.mean():.3f}  span {r_nifty.index.min().date()} -> {r_nifty.index.max().date()}")

# ---------------- cache ----------------
np.savez(OUT, Xc=Xc, yc=yc, Xs=Xs, ys=ys, Xn=Xn, yn=yn,
         r_spx_idx=r_spx.index.astype("int64").values, r_spx=r_spx.values,
         r_nifty_idx=r_nifty.index.astype("int64").values, r_nifty=r_nifty.values)
print(f"\nSaved -> {OUT}")
