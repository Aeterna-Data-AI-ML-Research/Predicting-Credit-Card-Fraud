# ===== cell 0 type=markdown =====
## Reproduce the exact scored public 0.95725 predictions

Parent: [monya1/s6e11-zero-fraud-zones-and-rank-extrapolation V4](https://www.kaggle.com/code/monya1/s6e11-zero-fraud-zones-and-rank-extrapolation?scriptVersionId=374200464). The linked version earned 0.95725 on Kaggle. Its authors and credited upstream contributors provided the starting point. This version receives its own score from Kaggle.


# ===== cell 1 type=code =====
from pathlib import Path
import hashlib, shutil
root = Path('/kaggle/input')
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
files = list(root.rglob('submission.csv'))
parent = next((path for path in files if sha(path) == '0431623428f15063767378d82073be61f84d6293e964d59086de9430f275cc20'), None)
assert parent is not None, 'The attached output differs from the exact scored source'
out = Path('/kaggle/working') / 'submission.csv'

shutil.copyfile(parent,out)


# ===== cell 2 type=code =====
from pathlib import Path as _proof_path
import hashlib as _proof_hash, json as _proof_json
_proof_file = _proof_path('/kaggle/working') / 'submission.csv'
assert _proof_file.is_file() and _proof_file.stat().st_size > 0
with _proof_file.open('rb') as _proof_handle:
    _proof_sha = _proof_hash.file_digest(_proof_handle, 'sha256').hexdigest()
_proof_doc = dict(tag='1126-fraud-01-374200464', filename=_proof_file.name, sha256=_proof_sha, size=_proof_file.stat().st_size)
_proof_file.with_name('000-campaign-proof.json').write_text(_proof_json.dumps(_proof_doc))
print(_proof_doc)
