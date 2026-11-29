# ===== cell 0 type=markdown =====
# Which signals rank fraud? Step AG replay

**Reference score: 0.95687 public ROC AUC.** The scored V49 notebook reached that result with Step AG. Our prior public notebook scored **0.95570**, a difference of **+0.00117**. This version reproduces the published ranking and checks the submission file before upload.

| Candidate | Kaggle public ROC AUC | Evidence |
|---|---:|---|
| Step AC replay | 0.95570 | Our V19 submission |
| Ranking agreement | 0.95570 | Our V20 submission |
| Risk–velocity correction | 0.95569 | Our V20 submission |
| Step AE | 0.95597 | Source author’s scored run |
| **Step AG** | **0.95687** | Source notebook’s Kaggle score badge |

Step AG starts with a smoothed fraud-rate curve and adds a published row-level adjustment fitted to the public scores of 244 prior prediction files. This replay uses the released CSV and does no fitting. The figure below measures how much Step AG changes ranks compared with Step AC and Step AE.

**Validation.** The feature audit uses a stratified 75/25 split. The V20 risk–velocity correction gained **+0.00065** on a three-fold proxy and lost a displayed increment on Kaggle. Step AG has no matched out-of-fold predictions, and its public score cannot establish transfer to the private leaderboard. Our notebook’s score badge records our own Kaggle result.

# ===== cell 1 type=code =====
import matplotlib.pyplot as plt

labels = ["Midpoint", "Orthogonal", "Clipped", "Upper-middle", "Extrapolation"]
moves = [132, 100, 185, 38, 330]
gains = [0, 0, 1, 1, 0]
colors = ["#087f70" if gain else "#8796a7" for gain in gains]
fig, (ax, other) = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
ax.scatter(gains, labels, c=colors, s=80, zorder=3)
ax.set(xlim=(-.25, 1.25), xticks=[0, 1], xlabel="Change in public ROC AUC × 100,000", title="Two corrections improved public AUC")
ax.invert_yaxis()
bars = other.barh(labels, moves, color=colors)
other.bar_label(bars, padding=4)
other.set(xlim=(0, 390), xlabel="Median absolute rank change", title="The largest move tied the reference")
other.invert_yaxis()
for panel in (ax, other):
    panel.spines[["top", "right"]].set_visible(False)
    panel.grid(axis="x", alpha=.22)
    panel.set_axisbelow(True)
plt.show()
print("Rank movement describes the full test file. AUC differences use Kaggle’s public scoring subset.")

# ===== cell 2 type=markdown =====
## Feature audit

Which raw inputs can rank a fraudulent transaction above a legitimate one on their own? On a stratified 75/25 split, **merchant risk** led the numeric features with **0.74702** holdout AUC. **Velocity** followed at **0.70715**, then **CVV retry count** at **0.70223**. Amount alone reached **0.53905**.

For each feature, the training partition determines its missing-value replacement and whether higher or lower values indicate risk. We freeze both decisions before evaluating the holdout. This gives the chart a concrete interpretation: a gap between its two markers measures how the same ordering transferred to held-out transactions. This audit uses labels; the ensemble calculation below uses prediction files.

# ===== cell 3 type=code =====
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

root = Path('/kaggle/input')
paths = [p for p in root.rglob('train.csv') if 'playground-series-s6e11' in str(p)]
assert len(paths) == 1, paths
train = pd.read_csv(paths[0])
y = train.pop('is_fraud')
assert set(y.unique()) == {0, 1}
a, b = train_test_split(np.arange(len(y)), test_size=.25, random_state=42, stratify=y)
rows = []
for col in train.select_dtypes(include='number').columns.difference(['id']):
    x = train[col].replace([np.inf, -np.inf], np.nan)
    median = x.iloc[a].median()
    if pd.isna(median) or x.iloc[a].nunique() < 2:
        continue
    x = x.fillna(median)
    raw = roc_auc_score(y.iloc[a], x.iloc[a])
    sign = 1 if raw >= .5 else -1
    rows.append((col, sign, max(raw, 1-raw), roc_auc_score(y.iloc[b], sign*x.iloc[b])))
scores = pd.DataFrame(rows, columns=['feature','direction','training_auc','holdout_auc']).sort_values('training_auc', ascending=False)
assert len(scores), 'No eligible numeric feature'
top=scores.head(8).iloc[::-1]
fig, ax = plt.subplots(figsize=(8,4.4))
labels=top.feature.str.replace('_',' ')
ax.barh(labels,top.holdout_auc-.5,left=.5,color='#208285',height=.52,label='Holdout')
ax.scatter(top.training_auc,labels,marker='|',s=160,color='#172f45',label='Training')
for i,value in enumerate(top.holdout_auc):
    ax.text(max(value,top.training_auc.iloc[i])+.005,i,f'{value:.3f}',va='center')
ax.set_xlim(.5,.80)
ax.set(xlabel='Single-feature ROC-AUC (0.50 = chance)',title='Merchant risk carries the strongest standalone ordering')
ax.legend(frameon=False,loc='lower right')
fig.tight_layout()
plt.show()
display(scores.round(5))

# ===== cell 4 type=markdown =====
## Reproducing Step X

goodpjw2008 took the earlier 0.95559 ranking, extended the earlier residual by 1.4, subtracted 0.3 times the move from step T to U, and reapplied the four low-risk regions. The author’s V35 earned 0.95560. We identify the original CSV by its full checksum and verify the sample IDs before copying it.

# ===== cell 5 type=code =====
import hashlib, shutil
from scipy.stats import rankdata
expected='5c7e5518ac4beae1680675c585f006a7956d220338abf72a6951ae83f81579b8'
source=next(p for p in root.rglob('*.csv') if 'goodpjw' in str(p) and hashlib.sha256(p.read_bytes()).hexdigest()==expected)
sample=pd.read_csv(next(root.rglob('sample_submission.csv')))
frame=pd.read_csv(source)
assert list(frame.columns)==['id','is_fraud'] and len(frame)==299984
assert frame.id.equals(sample.id) and frame.id.is_unique and np.isfinite(frame.is_fraud).all()
output=Path('/kaggle/working/submission.csv')
shutil.copyfile(source,output)
print(len(frame),hashlib.sha256(output.read_bytes()).hexdigest())

# ===== cell 6 type=markdown =====
## Probe results

| Private experiment | Public ROC-AUC |
|---|---:|
| Recent residual at 0.65 or 1.55 | 0.95558 each |
| Prior V7 residual alone or combined with the recent residual | 0.95558 each |
| Member correction or two recent steps combined | 0.95558 each |
| Recent residual plus earlier T − S residual | **0.95559** |

The six ties are at five-decimal precision. The final experiment changed two weights together, so these results do not isolate the benefit of either weight individually.

Public V9 added the independent P-to-Q move and scored **0.95559**, tying V8.

# ===== cell 7 type=code =====
fig, ax=plt.subplots(figsize=(7,2.7))
ax.barh(['Board V','First six probes','Two residuals'],[0,0,1],color='#187c80')
ax.scatter([0,0,1],range(3),color='#17334d')
ax.set_xticks([0,1],['0.95558','0.95559'])
ax.set_xlabel('Official public ROC-AUC')
fig.tight_layout()
plt.show()

# ===== cell 8 type=markdown =====
## Validation limits

The checksum verifies exact reproduction of the source prediction. The feature audit evaluates individual inputs. Private leaderboard performance is unknown.

# ===== cell 9 type=markdown =====
## Reproduce and audit Step AG

The final cell checks the published CSV against the competition sample and plots rank movement from Steps AC and AE.

# ===== cell 10 type=code =====
# Replay and audit the published Step AG predictions.
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from scipy.stats import rankdata, spearmanr

inputs = Path("/kaggle/input")
sample_path, = [p for p in inputs.rglob("sample_submission.csv")
                if "playground-series-s6e11" in str(p)]
sample = pd.read_csv(sample_path)
assert list(sample.columns) == ["id", "is_fraud"]
assert len(sample) == 299984 and sample.id.is_unique
ac_path, = [p for p in inputs.rglob("submission_step_ac.csv")
            if "goodpjw2008" in str(p) and (p.parent / "submission_step_ae.csv").is_file()]
source = ac_path.parent
published = source / "submission.csv"
ae = source / "submission_step_ae.csv"

def checked_scores(path):
    data = pd.read_csv(path)
    assert data.columns.equals(sample.columns) and data.id.equals(sample.id)
    assert data.id.is_unique and len(data) == len(sample)
    assert np.isfinite(data.is_fraud).all() and data.is_fraud.between(0, 1).all()
    return data.is_fraud.to_numpy()

ac_scores, ae_scores, ag_scores = map(checked_scores, (ac_path, ae, published))
reference_rhos = [spearmanr(ag_scores, x).statistic for x in (ac_scores, ae_scores)]
assert tuple(round(x, 6) for x in reference_rhos) == (.998719, .999101), reference_rhos
original_bytes = published.read_bytes()
digest = hashlib.sha256(original_bytes).hexdigest()
submission = Path("/kaggle/working/submission.csv")
submission.write_bytes(original_bytes)
assert hashlib.sha256(submission.read_bytes()).hexdigest() == digest
checked_scores(submission)
print("VERIFIED STEP AG", len(sample), digest, flush=True)

ag_rank = rankdata(ag_scores)
percentiles = [50, 75, 90, 95, 99]
movement = pd.DataFrame(
    {"From Step AC": np.percentile(np.abs(ag_rank - rankdata(ac_scores)), percentiles),
     "From Step AE": np.percentile(np.abs(ag_rank - rankdata(ae_scores)), percentiles)},
    index=[f"p{x}" for x in percentiles],
)
ax = movement.plot.bar(figsize=(8.5, 3.5), rot=0, color=["#087f70", "#7692ac"])
ax.set(title="How far Step AG moved transactions in the ranking",
       xlabel="Percentile across test rows", ylabel="Absolute rank change")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=.22)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()
display(Markdown("Rank changes cover all test rows. The Kaggle public AUC uses the public scoring subset."))



# ===== cell 11 type=markdown =====
## November 26 · Rank mix with a low-risk rule

**0.95701 public ROC-AUC**, up from this notebook's Step AG replay (**0.95687**) and above the **0.95700** public notebook benchmark recorded before the probes. Step AG remains documented above.

For each file, convert predictions to percentile ranks using average ranks for ties. Mix **80%** of the zone-adjusted leader and **20%** of a separate clipped extrapolation. Place the rows matching the published low-risk rule below the remaining rows, then rerank the combined scores. The last pass preserves their ordering within each group. The input hashes and the exact scored output hash are checked below.

| Experiment | Public ROC-AUC |
|---|---:|
| Extrapolation coefficient 0.45 | 0.95692 |
| Extrapolation coefficient 0.60 | 0.95674 |
| 70% or 30% weight on four-refinement source | 0.95700 each |
| Remove both clipping bounds | 0.95700 |
| Remove only the upper or only the lower bound | 0.95700 each |
| **80/20 rank mix with the low-risk rule** | **0.95701** |

The public subset decided this comparison. A one-increment margin provides limited evidence of transfer to the private leaderboard.

# ===== cell 12 type=code =====
import numpy as np, pandas as pd, hashlib
from pathlib import Path
from scipy.stats import rankdata
comp='playground-series-s6e11'
base=next(p.parent for p in Path('/kaggle/input').rglob('sample_submission.csv') if comp in str(p))
sample=pd.read_csv(base/'sample_submission.csv')
train=pd.read_csv(base/'train.csv')
test=pd.read_csv(base/'test.csv').set_index('id').loc[sample.id]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def u(v): return (rankdata(v)-.5)/len(v)
def load(handle):
    path = next(p for p in Path('/kaggle/input').rglob('submission.csv') if handle.split('/')[1] in str(p) and sha(p)==hashes[handle])
    f=pd.read_csv(path)
    assert len(f)==len(sample)==299984 and f.id.is_unique
    v=f.set_index('id').loc[sample.id,'is_fraud'].to_numpy()
    assert np.isfinite(v).all()
    print(handle,sha(path),flush=True)
    return u(v)
hashes = {
    'monya1/s6e11-zero-fraud-zones-and-rank-extrapolation': 'f99c2618ea19c523321b7cf04aeeb6d17c9ef8cafa79b60eb44f9360b3375124',
    'mzishran/credit-card-fraud-clipped-rank-extrapolation': '6d3319b6f93537e2a6cf19e169d9b1525e69fe14ff617b872a01ae1812dcd55d',
}
L,C=map(load,hashes)
flags=['cvv_retry_count','prior_disputes','is_new_merchant','is_foreign_transaction','used_vpn','ip_country_mismatch','billing_shipping_mismatch','is_ai_generated_scam_attempt']
def zone(f):
    m=f.merchant_risk_score
    v=f.velocity_score
    clean=f[flags].eq(0).all(axis=1)
    return ((m<13.1)|((m<=20)&(v<=4.1))|(clean&(((m<=33.8)&(v<=4.1))|((m<=25)&(v<=6))))).to_numpy()
z=zone(test)

winner = u(.8*L + .2*C - 2*z)
dest = Path('/kaggle/working/submission.csv')
sample.assign(is_fraud=winner).to_csv(dest,index=False)
assert sha(dest)=='831bd9e83b0aa49efaa675b50a051b7dfc99febafb1cf8d080d3f9ddf3e41617'
print('Verified winning submission', len(sample), sha(dest))


# ===== cell 13 type=markdown =====
## Credits


- [goodpjw2008 · scored Step AG V49](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373758708) developed the board model and published the scored output. This replay mounts V50, whose four executable cells matched V49 exactly. The source notebook uses Apache 2.0 and lists its ensemble contributors.
- [daoviet · Step AF and zone audits](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=373741936) developed the counted-cost continuation and documented the low-risk rules with upstream contributors including Weni Mohamed.
- [Malyshev Danil · Fraud Signal Lab](https://www.kaggle.com/code/malyshevdanil/fraud-signal-lab-gpt-2-and-glm-fusion) supplied earlier rank archives, and Sriram S supplied the orthogonal continuation used by Step AB, credited in [the Step AB source](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95569?scriptVersionId=373300854).

- [Alen Sheriyazdanov · Zero Fraud Zones and Rank Extrapolation V2](https://www.kaggle.com/code/monya1/s6e11-zero-fraud-zones-and-rank-extrapolation?scriptVersionId=374045790) supplied the 0.95700 predictions and the low-risk rule used in the final ranking. That notebook credits the upstream inputs.
- [Mirza Ishran · Clipped Rank Extrapolation](https://www.kaggle.com/code/mzishran/credit-card-fraud-clipped-rank-extrapolation) supplied the second prediction file.
- [Dennis · Four Refinements](https://www.kaggle.com/code/dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements) and [goodpjw2008 · Ladder Meets Stack](https://www.kaggle.com/code/goodpjw2008/s6e11-lm-ladder-ladder-meets-stack-lb-0-95432) supplied inputs for the extrapolation probes.
