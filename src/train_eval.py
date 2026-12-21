"""Tune + train the head and report metrics from cached embeddings (run src/embed.py first).

Protocols:
  --protocol speaker   known generator, unseen people
  --protocol logo      unseen generator: train without G, test on G. G = every TEST_ONLY generator (F5),
                       so this measures the same kind of model that --fit_all gives to the bot
In both, each cloned speaker is held out once and the results of all folds are combined.
                       (test reals AND test fakes come only from speakers unseen in training)

Tuning (C of the LogisticRegression + the bot's red/green thresholds) uses cross-validation over the
TRAINING speakers only; the test speakers never influence it. With 2+ generators in the training data
every fold is also scored on a generator it was not trained on.

All scores are per MESSAGE: windows are combined exactly like in Detector.predict. Metrics: ROC-AUC, EER,
recall@FPR=1%/2%/5%, and at the tuned thresholds: red_real (false alarms), red_own (false alarms on our own
Telegram voices), red_fake (caught clones), green_fake (missed clones). Results also appended to docs/results.md for the slides.

  python src/train_eval.py --emb models/emb_xlsr.npz --protocol logo
  python src/train_eval.py --emb models/emb_xlsr.npz --fit_all     # final head + thresholds for the bot
"""
import argparse
import json
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audio_utils import aggregate

TEST_ONLY = {"f5"}       # sounds unnatural in Uzbek: never trained on, only used as the unseen generator
C_GRID = (0.001, 0.01, 0.1, 1.0)
MAX_RED_REAL = 0.02      # T4: at most 2% of real voices may get the red verdict
MAX_GREEN_FAKE = 0.05    # at most 5% of clones may get the green verdict
MAX_GREEN_REAL = 0.90    # the top 10% of real voices are never green (8% yellow + 2% red)
DEFAULT = {"C": 0.01, "thresh_fake": 0.65, "thresh_real": 0.35}


def new_clf(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))


def message_scores(clf, X, src):
    """Window probabilities -> one score per file. Returns (files, scores)."""
    p = clf.predict_proba(X)[:, 1]
    files, inv = np.unique(src, return_inverse=True)
    return files, np.array([aggregate(p[inv == i]) for i in range(len(files))])


def eer(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def recall_at_fpr(y, p, target):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def report(name, y, p, cfg, own):
    red, green = p >= cfg["thresh_fake"], p <= cfg["thresh_real"]
    r = {"test": name, "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
         "AUC": roc_auc_score(y, p), "EER": eer(y, p),
         "R@1%": recall_at_fpr(y, p, .01), "R@2%": recall_at_fpr(y, p, .02),
         "R@5%": recall_at_fpr(y, p, .05),
         "red_real": float(red[y == 0].mean()),
         "red_own": float(red[(y == 0) & own].mean()) if ((y == 0) & own).any() else 0.0,     # our Telegram voices
         "n_own": int(((y == 0) & own).sum()), "red_fake": float(red[y == 1].mean()),
         "green_fake": float(green[y == 1].mean()),
         "C": str(cfg["C"]), "T_red": cfg["thresh_fake"], "T_green": cfg["thresh_real"]}
    print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    return r


def combine(rows):
    """One table row for all folds: counts are summed, rates are weighted by the number of messages."""
    weight = {"red_real": "n_real", "red_own": "n_own", "red_fake": "n_fake", "green_fake": "n_fake"}
    out = {"test": rows[0]["test"], "folds": len(rows)}
    for k in rows[0]:
        v = [r[k] for r in rows]
        if k.startswith("n_"):
            out[k] = sum(v)
        elif k in weight:
            out[k] = float(np.average(v, weights=[max(r[weight[k]], 1e-9) for r in rows]))
        elif k not in ("test", "C", "T_red", "T_green"):
            out[k] = float(np.mean(v))
    out["worst_red_fake"] = min(r["red_fake"] for r in rows)
    return out


def speaker_folds(spk, y, k, seed=0):
    """k disjoint speaker sets, cloned and real-only speakers spread evenly."""
    rng = np.random.default_rng(seed)
    cloned = np.unique(spk[y == 1])
    folds = [set() for _ in range(k)]
    for u in (cloned, np.setdiff1d(np.unique(spk), cloned)):
        for i, s in enumerate(rng.permutation(u)):
            folds[i % k].add(s)
    return folds


def fit_score(C, X, y, src, tr, te):
    files, p = message_scores(new_clf(C).fit(X[tr], y[tr]), X[te], src[te])
    return C, files, p


def tune(X, y, gen, spk, src):
    """Pick C and thresholds by cross-validation over the speakers of the given (training) data."""
    n_cloned = len(np.unique(spk[y == 1]))
    if n_cloned < 2:
        print("  WARNING: tuning needs 2+ cloned speakers in the training data, using defaults", DEFAULT)
        return dict(DEFAULT, tuned=False)
    gens = sorted(set(gen) - {"real"})
    splits = []
    for fold in speaker_folds(spk, y, min(4, n_cloned)):
        held = np.array([s in fold for s in spk])
        for g in gens:
            tr = ~held & ((gen != g) if len(gens) > 1 else True)
            te = held & ((gen == "real") | (gen == g))
            if len(set(y[tr])) == 2 and len(set(y[te])) == 2:
                splits.append((g, tr, te))
    if not splits:
        print("  WARNING: no usable tuning folds, using defaults", DEFAULT)
        return dict(DEFAULT, tuned=False)
    res = joblib.Parallel(n_jobs=min(4, os.cpu_count() or 1))(
        joblib.delayed(fit_score)(C, X, y, src, tr, te) for C in C_GRID for _, tr, te in splits)
    label = dict(zip(src, y))
    speaker = dict(zip(src, spk))
    best = None
    for C in sorted(C_GRID, key=lambda c: abs(np.log10(c / DEFAULT["C"]))):    # ties go to the default C
        rs = [r for r in res if r[0] == C]
        files = np.concatenate([r[1] for r in rs]); p = np.concatenate([r[2] for r in rs])
        yy = np.array([label[f] for f in files])
        # within a fold, so differences in scale between folds don't matter
        auc = np.mean([roc_auc_score([label[f] for f in r[1]], r[2]) for r in rs])
        print(f"  tune C={C:<7} AUC={auc:.4f}")
        if best is None or auc > best[0] + 1e-4:
            best = (auc, C, files, yy, p)
    _, C, files, yy, p = best
    real, fake = np.sort(p[yy == 0]), np.sort(p[yy == 1])
    own = np.array([label[f] == 0 and not speaker[f].startswith("uv_") for f in files])
    # smallest threshold that keeps false alarms within the limit (red is p >= threshold) ...
    t_fake = np.nextafter(real[-1 - int(MAX_RED_REAL * len(real))], 2)
    if own.sum() >= 50:        # the limit must also hold on our Telegram voices alone, not only on the public ones
        t_fake = max(t_fake, np.nextafter(np.sort(p[own])[-1 - int(MAX_RED_REAL * own.sum())], 2))
    # ... and largest one that keeps missed clones within the limit (green is p <= threshold)
    t_real = np.nextafter(fake[int(MAX_GREEN_FAKE * len(fake))], -1)
    # Clones from an unseen generator score lower than the ones we tune on. So both limits hug the REAL voices;
    # a limit in the middle of the gap looks perfect here and then misses every clone of a new generator.
    t_real = min(t_real, np.quantile(real, MAX_GREEN_REAL))
    t_real = np.clip(t_real, 1e-6, 1 - 2e-6)
    t_fake = np.clip(t_fake, t_real + 1e-6, 1 - 1e-6)
    # raw scores are not calibrated and may all sit far below 0.5; Detector rescales them for the bot
    cfg = {"C": C, "thresh_fake": float(t_fake), "thresh_real": float(t_real), "tuned": True}
    print(f"  tuned: {cfg}")
    print(f"  tuning folds: red on real {np.mean(real >= cfg['thresh_fake']):.1%}, "
          f"red on clones {np.mean(fake >= cfg['thresh_fake']):.1%}, "
          f"green on clones {np.mean(fake <= cfg['thresh_real']):.1%}")
    if own.any():                                  # our Telegram voices: closest to what the bot receives
        print(f"  red on our own real Telegram voices: {int((p[own] >= cfg['thresh_fake']).sum())} of {own.sum()} scores")
    return cfg


def need_both(name, y):
    if len(set(y)) < 2:
        raise SystemExit(f"{name}: need both real and fake samples (real={int((y == 0).sum())}, "
                         f"fake={int((y == 1).sum())}). Add speakers/generators.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--protocol", choices=["speaker", "logo"], default="logo")
    ap.add_argument("--fit_all", action="store_true", help="tune + train on everything, save head for the bot")
    a = ap.parse_args()
    d = np.load(a.emb, allow_pickle=True)
    X, y, gen, spk, src = d["X"].astype(np.float32), d["y"], d["gen"], d["spk"], d["src"]
    backbone = os.path.basename(a.emb).replace("emb_", "").replace(".npz", "")

    trainable = ~np.isin(gen, list(TEST_ONLY))

    if a.fit_all:
        X, y, gen, spk, src = (v[trainable] for v in (X, y, gen, spk, src))
        need_both(f"training data without {sorted(TEST_ONLY)}", y)
        print("training on:", {str(g): len(set(src[gen == g])) for g in sorted(set(gen))}, "files")
        cfg = tune(X, y, gen, spk, src)
        out = f"models/head_{backbone}.joblib"
        joblib.dump(new_clf(cfg["C"]).fit(X, y), out)
        with open(out.replace(".joblib", ".json"), "w") as f:
            json.dump(cfg, f, indent=1)
        print("saved", out, "+ .json with thresholds (the bot reads both)"); return

    # every cloned speaker is the unseen test speaker exactly once: with so few of them one split is luck
    folds = speaker_folds(spk, y, min(6, len(np.unique(spk[y == 1]))))
    if a.protocol == "speaker":
        tests = [("speaker-split", trainable)]
    else:
        tests = [(f"unseen:{g}", (gen == "real") | (gen == g)) for g in sorted(TEST_ONLY & set(gen))]
        if not tests:
            raise SystemExit(f"logo: no fakes from a test-only generator {sorted(TEST_ONLY)} in {a.emb}")
    label, rows = dict(zip(src, y)), []
    for name, use in tests:
        per_fold = []
        for i, fold in enumerate(folds):
            held = np.array([s in fold for s in spk])
            tr, te = ~held & trainable, held & use
            need_both(f"{name}, train", y[tr]); need_both(f"{name}, test", y[te])
            print(f"{name}, fold {i + 1}/{len(folds)}: test on {sorted(set(spk[te & (y == 1)]))}")
            cfg = tune(X[tr], y[tr], gen[tr], spk[tr], src[tr])
            files, p = message_scores(new_clf(cfg["C"]).fit(X[tr], y[tr]), X[te], src[te])
            own = np.array([not s.startswith("uv_") for s in map(dict(zip(src, spk)).get, files)])
            per_fold.append(report(name, np.array([label[f] for f in files]), p, cfg, own))
        rows.append(combine(per_fold))
        print("ALL FOLDS:", rows[-1])

    os.makedirs("docs", exist_ok=True)
    with open("docs/results.md", "a", encoding="utf-8") as f:
        f.write(f"\n## {backbone} / {a.protocol}\n\n| " + " | ".join(rows[0]) + " |\n|"
                + "---|" * len(rows[0]) + "\n")
        for r in rows:
            f.write("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()) + " |\n")
    print("appended docs/results.md")


if __name__ == "__main__":
    main()
