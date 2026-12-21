"""Train the head + report metrics from cached embeddings (run src/embed.py first).

Protocols:
  --protocol speaker   random split BY SPEAKER (no speaker in both train and test)
  --protocol logo      leave-one-generator-out: train on all fakes except G, test on G
                       (test reals AND test fakes come only from speakers unseen in training)

Metrics (per test set): ROC-AUC, EER, recall@FPR=1%/2%/5%, false-alarm rate on real at the
deployed thresholds. Results also written to docs/results.md for the slides.

  python src/train_eval.py --emb models/emb_xlsr.npz --protocol logo
  python src/train_eval.py --emb models/emb_xlsr.npz --fit_all     # final head for the bot
"""
import argparse
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

THRESH_FAKE = float(os.getenv("THRESH_FAKE", 0.65))


def new_clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))


def eer(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def recall_at_fpr(y, p, target):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def report(name, y, p):
    r = {"test": name, "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
         "AUC": roc_auc_score(y, p), "EER": eer(y, p),
         "R@1%": recall_at_fpr(y, p, .01), "R@2%": recall_at_fpr(y, p, .02),
         "R@5%": recall_at_fpr(y, p, .05),
         f"FA@{THRESH_FAKE}": float((p[y == 0] >= THRESH_FAKE).mean())}
    print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    return r


def split_speakers(spk, y, frac=0.2, seed=0):
    """Test speakers. Cloned and real-only speakers are sampled separately, so that a few cloned
    speakers among hundreds of real-only ones still end up in the test set."""
    rng = np.random.default_rng(seed)
    cloned = np.unique(spk[y == 1])
    test = set()
    for u in (cloned, np.setdiff1d(np.unique(spk), cloned)):
        if len(u):
            u = rng.permutation(u)
            test |= set(u[: max(1, int(len(u) * frac))])
    return test


def need_both(name, y):
    if len(set(y)) < 2:
        raise SystemExit(f"{name}: need both real and fake samples (real={int((y == 0).sum())}, "
                         f"fake={int((y == 1).sum())}). Add speakers/generators.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--protocol", choices=["speaker", "logo"], default="logo")
    ap.add_argument("--fit_all", action="store_true", help="train on everything, save head for the bot")
    a = ap.parse_args()
    d = np.load(a.emb, allow_pickle=True)
    X, y, gen, spk = d["X"], d["y"], d["gen"], d["spk"]
    backbone = os.path.basename(a.emb).replace("emb_", "").replace(".npz", "")

    if a.fit_all:
        clf = new_clf().fit(X, y)
        out = f"models/head_{backbone}.joblib"
        joblib.dump(clf, out); print("saved", out); return

    test_spk = split_speakers(spk, y)
    is_test_spk = np.array([s in test_spk for s in spk])
    rows = []
    if a.protocol == "speaker":
        need_both("train", y[~is_test_spk]); need_both("test", y[is_test_spk])
        clf = new_clf().fit(X[~is_test_spk], y[~is_test_spk])
        rows.append(report("speaker-split", y[is_test_spk], clf.predict_proba(X[is_test_spk])[:, 1]))
    else:
        for g in sorted(set(gen) - {"real"}):
            tr = (~is_test_spk) & (gen != g)
            te = is_test_spk & ((gen == "real") | (gen == g))
            need_both(f"train without {g}", y[tr]); need_both(f"test on {g}", y[te])
            clf = new_clf().fit(X[tr], y[tr])
            print(f"held-out generator: {g}")
            rows.append(report(f"unseen:{g}", y[te], clf.predict_proba(X[te])[:, 1]))

    os.makedirs("docs", exist_ok=True)
    with open("docs/results.md", "a", encoding="utf-8") as f:
        f.write(f"\n## {backbone} / {a.protocol}\n\n| " + " | ".join(rows[0]) + " |\n|"
                + "---|" * len(rows[0]) + "\n")
        for r in rows:
            f.write("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()) + " |\n")
    print("appended docs/results.md")


if __name__ == "__main__":
    main()
