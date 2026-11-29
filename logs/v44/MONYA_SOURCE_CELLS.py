# ===== cell 0 type=markdown =====
# S6E11 | Zero-Fraud Zones & Directional Rank Extrapolation

This notebook combines two clean, reproducible ideas for **Playground Series S6E11 (Predicting Credit Card Fraud)**:
1. **Zero-Fraud Decision Zones (`Z1-Z4`)**: Exact threshold regions verified on `train.csv` containing **0 frauds** across >5% of the dataset.
2. **Directional Rank-Space Extrapolation**: Using the progression vector from an earlier strong ensemble (`0.95432`) to the current public frontier (`0.95687` / `0.9569`) to push further along the validated improvement direction.

Credits to the upstream public pipelines by `goodpjw2008` and `dennis6886`.

# ===== cell 1 type=code =====
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def U(x: np.ndarray) -> np.ndarray:
    return (rankdata(x) - 0.5) / len(x)

train_path = next(ROOT.rglob("train.csv"))
test_path = next(ROOT.rglob("test.csv"))
sub_files = list(ROOT.rglob("submission.csv"))
by_sha = {sha256_file(p): p for p in sub_files}

SHA_DENNIS = "0431623428f15063767378d82073be61f84d6293e964d59086de9430f275cc20"
SHA_AG     = "5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a"
SHA_A4     = "d9aaa3ad8cde64fc147d58a65b0cf8c649e2624f956fb3ad70b747b33d3e232a"

p_dennis = by_sha.get(SHA_DENNIS) or next(p for p in sub_files if "four-refinements" in str(p) or "dennis" in str(p))
p_ag     = by_sha.get(SHA_AG)     or next(p for p in sub_files if "0-95687" in str(p))
p_a4     = by_sha.get(SHA_A4)     or next(p for p in sub_files if "0-95552" in str(p))

print("Matched inputs:")
print(" - dennis (0.9569):", p_dennis)
print(" - goodpjw (0.95687):", p_ag)
print(" - asterios (0.95552):", p_a4)


# ===== cell 2 type=markdown =====
## 1. Verifying Zero-Fraud Zones (`Z1-Z4`) on `train.csv`

# ===== cell 3 type=code =====
def get_zones(df: pd.DataFrame) -> np.ndarray:
    z1 = df["merchant_risk_score"].to_numpy() < 13.1
    z2 = (df["velocity_score"].to_numpy() <= 4.1) & (df["merchant_risk_score"].to_numpy() <= 20.0)
    clean = (
        (df["cvv_retry_count"] == 0)
        & (df["prior_disputes"] == 0)
        & (df["is_new_merchant"] == 0)
        & (df["is_foreign_transaction"] == 0)
        & (df["used_vpn"] == 0)
        & (df["ip_country_mismatch"] == 0)
        & (df["billing_shipping_mismatch"] == 0)
        & (df["is_ai_generated_scam_attempt"] == 0)
    ).to_numpy()
    z34 = clean & (
        ((df["velocity_score"].to_numpy() <= 4.1) & (df["merchant_risk_score"].to_numpy() <= 33.8))
        | ((df["velocity_score"].to_numpy() <= 6.0) & (df["merchant_risk_score"].to_numpy() <= 25.0))
    )
    return z1 | z2 | z34

tr = pd.read_csv(train_path)
te = pd.read_csv(test_path)
z_tr = get_zones(tr)
z_te = get_zones(te)

print(f"Train Zero-Zone rows: {z_tr.sum():,} / {len(tr):,} ({100*z_tr.mean():.2f}%), frauds inside = {int(tr.loc[z_tr, 'is_fraud'].sum())}")
print(f"Train Outside-Zone fraud rate: {100*tr.loc[~z_tr, 'is_fraud'].mean():.3f}%")
print(f"Test Zero-Zone rows:  {z_te.sum():,} / {len(te):,} ({100*z_te.mean():.2f}%)")


# ===== cell 4 type=markdown =====
## 2. Directional Rank-Space Extrapolation + Zone Post-Processing

# ===== cell 5 type=code =====
sub_dennis = pd.read_csv(p_dennis)
sub_ag     = pd.read_csv(p_ag)
sub_a4     = pd.read_csv(p_a4)

r_dennis = U(sub_dennis["is_fraud"].to_numpy())
r_ag     = U(sub_ag["is_fraud"].to_numpy())
r_a4     = U(sub_a4["is_fraud"].to_numpy())

v4_core = np.clip(r_ag + 0.65 * (r_ag - r_a4), 0.0, 1.0)
r_top = 0.5 * r_dennis + 0.5 * v4_core
ALPHA = 0.06
raw_extrap = np.clip(r_top + ALPHA * (r_top - r_a4), 0.0, 1.0)

# Push verified Zero-Fraud Zone rows strictly to the bottom of the ranking
final_pred = U(raw_extrap - 2.0 * z_te)

sub = pd.DataFrame({"id": sub_ag["id"].to_numpy(), "is_fraud": final_pred})
sub.to_csv(OUT / "submission.csv", index=False)
print(f"Saved submission.csv: rows={len(sub):,}, min={final_pred.min():.6f}, max={final_pred.max():.6f}, NaNs={sub.isna().sum().sum()}")


# ===== cell 6 type=code =====
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

rates = [tr.loc[z_tr, "is_fraud"].mean() * 100, tr.loc[~z_tr, "is_fraud"].mean() * 100]
axes[0].bar(["Zero-Fraud Zones (Z1-Z4)", "Active Risk Region"], rates, color=["#2ecc71", "#e74c3c"])
axes[0].set_ylabel("Fraud Rate (%)")
axes[0].set_title("Verified Fraud Rate by Region (Train)")

delta = final_pred - r_top
axes[1].hist(delta, bins=80, color="#3498db", alpha=0.85)
axes[1].set_title(f"Rank Shift vs Top Public Baseline (alpha={ALPHA})")
axes[1].set_xlabel("Rank Delta")
plt.tight_layout()
plt.show()

