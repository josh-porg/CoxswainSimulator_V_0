"""Linear mixed-effects models of the boat's response to calls (CODEBOOK addendum of 8 Dec 2026).

    .venv/Scripts/python.exe research/coxing/experiment/mixed_models.py

M1, the class model: outcome ~ call-class indicators (morale the reference) + time in the piece, with a random
intercept and a random power-call slope for each crew-occasion and a random intercept for each piece.
M2, the study's joint model (Equation 3) with crew-occasion and piece as random effects in place of fixed piece effects.
Both fitted by REML (statsmodels MixedLM). Model-based p-values are reported, but the primary inference is the study's
shift null: every piece's call strokes shifted together, outcomes recomputed, the model refitted (1000 shifts per test).
A check beside the joint model and the meta-analysis over crew-occasions; it replaces neither.
Writes data/local/coxing/experiment/review/mixed_models.json. With --absolute, adds the power and morale calls' own
responses (intercept plus coefficient) under the shift null, the unplanned examination noted in the codebook.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import examiner_checks as X  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from statsmodels.regression.mixed_linear_model import MixedLM  # noqa: E402

warnings.filterwarnings("ignore")
CP = X.CP
EXP = X.EXP
NSHIFT = 1000
TECH = ["catch", "finish", "body", "set", "together"]
CLASSES = ["power", "rate", "length", "tech", "steer", "info", "tactic", "other"]      # morale is the reference
WINDOWS = {"3_5": (3, 5), "6_10": (6, 10), "template": "template"}
PRIMARY = [("H5 action specified", {"action": 1}), ("H6 self level", {"level:self": 1}),
           ("H11 internal minus external focus", {"focus:int": 1, "focus:ext": -1}), ("H12 named reference (strokes 6-10)", {"ref": 1}),
           ("H17 established cue", {"established": 1}), ("H18 analogy minus explicit", {"form:analog": 1, "form:expl": -1}),
           ("H19 arousal raised", {"arousal:up": 1}), ("H19 arousal lowered", {"arousal:down": 1}), ("appraisal: threat", {"appraisal:thr": 1}),
           ("appraisal: challenge", {"appraisal:chal": 1}), ("H9 discrepancy reported", {"discrep": 1}), ("H8 load (per log-word)", {"log_words": 1})]


def klass(r):
    t, dec = r.target, r.stage == "dec"
    if t in ("power", "rate", "length") and dec:
        return t
    if t in TECH and dec:
        return "tech"
    if t in ("steer", "info", "tactic", "morale"):
        return t
    return "other"


def m1_design(d):
    cols = {c: (d.klass == c).astype(float).to_numpy() for c in CLASSES}
    cols["time"] = (d.time_frac - 0.5).to_numpy()
    X_ = pd.DataFrame(cols)
    return sm.add_constant(X_, has_constant="add")


def m2_design(d):
    """run_experiment.design without the piece indicators."""
    c = {"time_frac": d.time_frac - 0.5}
    for tg in ["power", "rate", "length", "catch", "finish", "body", "set", "together", "steer", "morale", "tactic"]:
        c["target:" + tg] = d.target == tg
    c.update({"stage:ass": d.stage == "ass", "stage:dec": d.stage == "dec", "level:proc": d.level == "proc", "level:sreg": d.level == "sreg",
              "level:self": d.level == "self", "action": d.action == "y", "focus:int": d.focus.isin(["int", "mix"]), "focus:ext": d.focus.isin(["ext", "mix"]),
              "ref": d.ref == "y", "discrep": d.discrep == "y", "appraisal:chal": d.appraisal == "chal", "appraisal:thr": d.appraisal == "thr",
              "form:analog": d.form == "analog", "form:expl": d.form == "expl", "arousal:up": d.arousal == "up", "arousal:down": d.arousal == "down",
              "established": d.established, "log_words": np.log(d.words) - np.log(d.words).mean()})
    X_ = pd.DataFrame({k: np.asarray(v, float) for k, v in c.items()})
    return sm.add_constant(X_, has_constant="add")


def fit(y, Xf, d, slope):
    """REML fit; returns (fixed effects, their model-based se, cov_re, vcomp, scale) or None if both optimisers fail."""
    ok = ~np.isnan(y)
    exog_re = np.column_stack([np.ones(ok.sum()), Xf["power"].to_numpy()[ok]]) if slope else np.ones((ok.sum(), 1))
    piece = d.session.to_numpy()[ok]
    occ = d.occ.to_numpy()[ok]
    vc = {"piece": {}}
    for g in np.unique(occ):
        m = occ == g
        vc["piece"][g] = pd.get_dummies(piece[m]).to_numpy(float)
    mod = MixedLM(y[ok], Xf.to_numpy()[ok], groups=occ, exog_re=exog_re, exog_vc=vc)
    for method in ("lbfgs", "powell"):
        try:
            r = mod.fit(reml=True, method=method)
            if np.all(np.isfinite(r.fe_params)):
                return r
        except Exception:
            pass
    return None


def outcome(D, d, w, course):
    y = np.full(len(d), np.nan)
    for sid, g in d.groupby("session"):
        st = X.window_stat(D.R(sid, "speed", None, course), w)
        y[g.index] = st[g.j.to_numpy()]
    return y


def shifted(D, d, rng, local):
    j = d.j.to_numpy().copy()
    for sid, g in d.groupby("session"):
        lo, hi = D.valid(sid)
        j[g.index] = X.shift(rng, g.j.to_numpy(), lo, hi, local)
    return j


def shift_test(D, d, w, course, stat, seed):
    """stat(fit result) -> array. Observed, and under global and local shifts (model refitted each time)."""
    y = outcome(D, d, w, course)
    obs = stat(y)
    res = {}
    for null, local in (("global", False), ("local", True)):
        rng = np.random.default_rng(seed + local)
        draws, dropped = [], 0
        for _ in range(NSHIFT):
            dd = d.copy()
            dd["j"] = shifted(D, d, rng, local)
            v = stat(outcome(D, dd, w, course))
            if v is None:
                dropped += 1
                continue
            draws.append(v)
        draws = np.array(draws)
        mu = draws.mean(0)
        p = (np.sum(np.abs(draws - mu) >= np.abs(obs - mu), axis=0) + 1) / (len(draws) + 1)
        res[null] = dict(est=(obs - mu).tolist(), sd=draws.std(0).tolist(), p=p.tolist(), dropped=dropped)
    return obs, res


def absolute(D, d):
    """Unplanned examination (CODEBOOK note of 8 Dec): M1's power coefficient is a contrast with morale calls. The power
    calls' own response is the intercept plus the power coefficient (time at mid-piece), tested under the same shift null."""
    X1 = m1_design(d)
    ip, ic = list(X1.columns).index("power"), list(X1.columns).index("const")
    res = {}
    for wn in ("3_5", "6_10", "template"):
        w = WINDOWS[wn]
        stat = lambda y: (lambda f: None if f is None else np.array([f.fe_params[ic] + f.fe_params[ip], f.fe_params[ic]]))(fit(y, X1, d, slope=True))
        obs, sh = shift_test(D, d, w, False, stat, 8300 + list(WINDOWS).index(wn))
        res[wn] = sh
        g, l_ = sh["global"], sh["local"]
        print("M1 absolute %-9s power calls %+.1f (sd %.1f) p %.4f, local %+.1f p %.4f | morale calls %+.1f (sd %.1f) p %.4f, local %+.1f p %.4f [dropped %d/%d]" % (
            wn, 1000 * g["est"][0], 1000 * g["sd"][0], g["p"][0], 1000 * l_["est"][0], l_["p"][0],
            1000 * g["est"][1], 1000 * g["sd"][1], g["p"][1], 1000 * l_["est"][1], l_["p"][1], g["dropped"], l_["dropped"]))
    return res


def main():
    D = X.Data()
    d = pd.read_csv(os.path.join(EXP, "episodes.csv"))
    d = d[d.target != "count"].reset_index(drop=True)
    d["occ"] = d.session.map(X.OCC)
    d["klass"] = d.apply(klass, axis=1)
    if "--absolute" in sys.argv:
        path = os.path.join(EXP, "review", "mixed_models.json")
        out = json.load(open(path))
        out["m1_absolute"] = absolute(D, d)
        json.dump(out, open(path, "w"), indent=1)
        print("added m1_absolute to review/mixed_models.json")
        return
    out = dict(n_calls=int(len(d)), n_pieces=int(d.session.nunique()), n_occasions=int(d.occ.nunique()), n_power=int((d.klass == "power").sum()),
               nshift=NSHIFT, m1={}, m2={})
    print("%d calls, %d pieces, %d crew-occasions, %d directive power calls" % (out["n_calls"], out["n_pieces"], out["n_occasions"], out["n_power"]))
    # ---------------- M1
    X1 = m1_design(d)
    ip = list(X1.columns).index("power")
    for course in (False, True):
        for wn, w in WINDOWS.items():
            r = fit(outcome(D, d, w, course), X1, d, slope=True)
            cre = np.asarray(r.cov_re)
            v_occ, v_slope, v_piece, v_res = cre[0, 0], cre[1, 1], float(r.vcomp[0]), float(r.scale)
            tot = v_occ + v_piece + v_res
            key = ("course_" if course else "") + wn
            info = dict(power=float(r.fe_params[ip]), power_se=float(r.bse_fe[ip]), power_p=float(r.pvalues[ip]),
                        slope_sd=float(np.sqrt(max(v_slope, 0))), icc_occasion=float(v_occ / tot), icc_piece=float(v_piece / tot),
                        fixed={c: float(r.fe_params[k]) for k, c in enumerate(X1.columns)})
            stat = lambda y: (lambda f: None if f is None else np.array([f.fe_params[ip]]))(fit(y, X1, d, slope=True))
            obs, sh = shift_test(D, d, w, course, stat, 8100 + 10 * course + list(WINDOWS).index(wn))
            info["shift"] = sh
            out["m1"][key] = info
            g, l_ = sh["global"], sh["local"]
            print("M1 %-14s power %+.1f (model se %.1f, p %.4f) | shift: %+.1f (sd %.1f) p %.4f; local %+.1f (sd %.1f) p %.4f [dropped %d/%d] | slope sd %.1f, ICC occasion %.3f, piece %.3f" % (
                key, 1000 * info["power"], 1000 * info["power_se"], info["power_p"], 1000 * g["est"][0], 1000 * g["sd"][0], g["p"][0],
                1000 * l_["est"][0], 1000 * l_["sd"][0], l_["p"][0], g["dropped"], l_["dropped"], 1000 * info["slope_sd"], info["icc_occasion"], info["icc_piece"]))
    # ---------------- M2
    X2 = m2_design(d)
    names = list(X2.columns)
    C = np.zeros((len(PRIMARY), len(names)))
    for q, (_, wts) in enumerate(PRIMARY):
        for nm, v in wts.items():
            C[q, names.index(nm)] = v
    for course in (False, True):
        key = "course" if course else "momentum"
        res = {}
        for wn in ("3_5", "6_10"):
            r = fit(outcome(D, d, WINDOWS[wn], course), X2, d, slope=False)
            est = C @ np.asarray(r.fe_params)
            se = np.sqrt(np.diag(C @ np.asarray(r.cov_params())[:len(names), :len(names)] @ C.T))
            from scipy import stats
            pm = 2 * stats.norm.sf(np.abs(est / se))
            stat = lambda y: (lambda f: None if f is None else C @ np.asarray(f.fe_params))(fit(y, X2, d, slope=False))
            obs, sh = shift_test(D, d, WINDOWS[wn], course, stat, 8200 + 10 * course + (wn == "6_10"))
            res[wn] = dict(model_est=est.tolist(), model_se=se.tolist(), model_p=pm.tolist(), shift=sh)
        rows = []
        for q, (lab, _) in enumerate(PRIMARY):
            wn = "6_10" if "6-10" in lab else "3_5"
            x = res[wn]
            rows.append(dict(label=lab, outcome=wn, model_est=x["model_est"][q], model_se=x["model_se"][q], model_p=x["model_p"][q],
                             est=x["shift"]["global"]["est"][q], sd=x["shift"]["global"]["sd"][q], p=x["shift"]["global"]["p"][q],
                             est_local=x["shift"]["local"]["est"][q], sd_local=x["shift"]["local"]["sd"][q], p_local=x["shift"]["local"]["p"][q]))
        for r_, a, b, c_ in zip(rows, CP.holm([r["p"] for r in rows]), CP.holm([r["p_local"] for r in rows]), CP.holm([r["model_p"] for r in rows])):
            r_["p_holm"], r_["p_local_holm"], r_["model_p_holm"] = float(a), float(b), float(c_)
        out["m2"][key] = dict(rows=rows, dropped={wn: res[wn]["shift"]["global"]["dropped"] + res[wn]["shift"]["local"]["dropped"] for wn in res})
        print("M2 (%s): twelve primary contrasts, joint model with crew-occasion and piece as random effects" % key)
        for r_ in rows:
            print("   %-36s model %+6.1f (se %.1f) p %.3f (Holm %.2f) | shift %+6.1f (sd %.1f) p %.3f (Holm %.2f); local %+6.1f p %.3f (Holm %.2f)" % (
                r_["label"], 1000 * r_["model_est"], 1000 * r_["model_se"], r_["model_p"], r_["model_p_holm"], 1000 * r_["est"], 1000 * r_["sd"], r_["p"],
                r_["p_holm"], 1000 * r_["est_local"], r_["p_local"], r_["p_local_holm"]))
    json.dump(out, open(os.path.join(EXP, "review", "mixed_models.json"), "w"), indent=1)
    print("written review/mixed_models.json")


if __name__ == "__main__":
    main()
