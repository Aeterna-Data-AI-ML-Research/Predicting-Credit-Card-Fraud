"""Submit remaining dec6_late CSVs (02..20) sequentially to Kaggle and poll until all 20 are COMPLETE."""
import csv
import io
import json
import os
import shutil
import subprocess
import time

# Kaggle CLI: override with $KAGGLE_BIN, otherwise use whatever is on PATH.
KAGGLE_BIN = os.environ.get("KAGGLE_BIN") or shutil.which("kaggle") or "kaggle"
SUB_DIR = "submissions/dec6_late"
OUT_JSON = "logs/dec6/late_submissions_scores.json"

DESCRIPTIONS = {
    "01_pub_muhakabartay_own_only.csv": "dec6 late 01: pub muhakabartay own-only 5f CV 0.95135",
    "02_pub_nilanjansaha123_trie_gpt2.csv": "dec6 late 02: pub nilanjansaha123 96-key+GPT2 hybrid 0.95110",
    "03_pub_davutkursun_wall_92mem.csv": "dec6 late 03: pub davutkursun wall 92-mem stack 0.95261",
    "04_pub_davutkursun_what_worked.csv": "dec6 late 04: pub davutkursun what-worked wide+stack+Z12 0.95269",
    "05_pub_amanatar_sovereign_095340.csv": "dec6 late 05: pub amanatar sub_sovereign_095340_top7_reference",
    "06_own32_logit_rank_Z1_128.csv": "dec6 late 06: own 32 pure L1 LogitRank + Z1<12.8 (OOF 0.95190+Z1)",
    "07_pub348_logit_rank.csv": "dec6 late 07: pub 348 clean L1 LogitRank C=0.01 (OOF 0.952641)",
    "08_all380_uniform_rank.csv": "dec6 late 08: all 380 clean L1 UniformRank C=0.05 (OOF 0.951647)",
    "09_all380_native_logit_std.csv": "dec6 late 09: all 380 clean L1 NativeLogitStd C=0.02 (OOF 0.952627)",
    "10_all380_logit_rank.csv": "dec6 late 10: all 380 clean L1 LogitRank C=0.01 (OOF 0.952663)",
    "11_all380_tranbadat_cbag.csv": "dec6 late 11: all 380 clean L1 Tranbadat C-bag L (OOF 0.952674)",
    "12_laps16_uniformR.csv": "dec6 late 12: Altan 16-seed LAPS on UniformRank (OOF 0.952165)",
    "13_altan_fixed_S1_L.csv": "dec6 late 13: Altan S1 tight centroid clusters+sumcols L (OOF 0.952663)",
    "14_altan_85S1_15LAPS_L.csv": "dec6 late 14: Altan 85% S1 + 15% LAPS-L blend (OOF 0.952681)",
    "15_opp25_global75.csv": "dec6 late 15: Oppenheimer 25% hard-row + 75% global (OOF 0.952627)",
    "16_champ_noTab_orth37_cbag_noZ.csv": "dec6 late 16: Champ 377 noTabPFN + 37 partial + Cbag noZ (OOF 0.952726)",
    "17_champ_Z1_lt_128.csv": "dec6 late 17: Champ + conservative Z1<12.8 (OOF 0.952749)",
    "18_champ_Z1_lt_131.csv": "dec6 late 18: Champ + Georgy Z1<13.1 (OOF 0.952753)",
    "19_champ_Z1_128_hedge_ama30.csv": "dec6 late 19: D1P-hedge 70% Champ Z1<12.8 + 30% Amanatar (OOF 0.952853)",
    "20_quarantine_tainted_leak.csv": "dec6 late 20: Clean+83 Quarantine Stage2/WideLM leak (OOF 0.953299)",
}


def fetch_recent() -> dict[str, dict]:
    res = subprocess.run(
        [KAGGLE_BIN, "competitions", "submissions", "-c", "playground-series-s6e11", "--csv", "--page-size", "40"],
        capture_output=True, text=True, check=True,
    )
    lines = [ln for ln in res.stdout.splitlines() if not ln.startswith("Warning:") and ln.strip()]
    rows = list(csv.DictReader(io.StringIO("\n".join(lines))))
    out = {}
    for r in rows:
        fn = r["fileName"]
        if fn in DESCRIPTIONS and fn not in out:
            out[fn] = r
    return out


def main():
    existing = fetch_recent()
    print(f"Already found on Kaggle: {sorted(existing.keys())}", flush=True)

    for fname in sorted(DESCRIPTIONS.keys()):
        if fname in existing:
            print(f"Skipping {fname} (already submitted, status={existing[fname]['status']})", flush=True)
            continue
        fpath = os.path.join(SUB_DIR, fname)
        desc = DESCRIPTIONS[fname]
        res = subprocess.run(
            [KAGGLE_BIN, "competitions", "submit", "-c", "playground-series-s6e11", "-f", fpath, "-m", desc],
            capture_output=True, text=True,
        )
        ok = "Successfully submitted" in res.stdout
        print(f"SUBMIT {fname:38s} | ok={ok} | {(res.stdout + res.stderr).strip().splitlines()[-1]}", flush=True)
        if not ok:
            raise RuntimeError(f"Submit failed on {fname}: {res.stdout}\n{res.stderr}")
        time.sleep(2.0)

    # Poll until all 20 are COMPLETE (or ERROR)
    for attempt in range(30):
        cur = fetch_recent()
        done = sum(1 for fn in DESCRIPTIONS if fn in cur and "COMPLETE" in cur[fn]["status"])
        err = sum(1 for fn in DESCRIPTIONS if fn in cur and "ERROR" in cur[fn]["status"])
        print(f"Poll #{attempt+1}: {done}/20 COMPLETE, {err} ERROR", flush=True)
        if done + err >= len(DESCRIPTIONS):
            break
        time.sleep(10.0)

    final_rows = []
    for fn in sorted(DESCRIPTIONS.keys()):
        r = cur.get(fn, {})
        pub = float(r["publicScore"]) if r.get("publicScore") else None
        priv = float(r["privateScore"]) if r.get("privateScore") else None
        final_rows.append({
            "file": fn,
            "ref": r.get("ref"),
            "status": r.get("status"),
            "publicScore": pub,
            "privateScore": priv,
            "description": DESCRIPTIONS[fn],
        })
        print(f"  {fn:38s} | pub={pub} | priv={priv} | {r.get('status')}", flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(final_rows, f, indent=2)
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
