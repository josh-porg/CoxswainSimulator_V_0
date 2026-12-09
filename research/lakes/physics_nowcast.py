"""A physics nowcast of lake fog for the next 1-3 hours, and statistical models with physics terms, tested at two lakes.

    .venv/Scripts/python.exe research/lakes/physics_nowcast.py data/local/sammamish/lake.json

The physics (no fitted constants in the projection):
  1. Project the shore station's air forward hour by hour from the issue hour.
     Night (sun below 0 deg): radiative cooling slows as the night goes on. Brunt (1939): a surface cooling by net
     longwave loss into a stable layer falls as sqrt(time since sunset), so the rate goes as 1/sqrt(tau). The last
     3 hours' measured cooling fixes the amplitude (a relative reading); low cloud cuts the longwave loss, so the rate
     scales with (1 - 0.8 N_low) from the forecast against its value now. Warming at night (cloud, wind) persists,
     halving each hour.
     Day: the forecast's own warming (it does the sun's heating; what it misses is the cold pool, held in the offset).
     Dew point: steady at night, the forecast's tendency by day, never above the air temperature (dew and fog
     deposit the excess).
  2. Saunders' mixing test against the lake's surface temperature at each hour ahead: the largest supersaturation (hPa)
     on the mixing line between the projected air and air saturated at the water (lake_fog_data.mixing_excess).
     Positive: mixing over the water makes fog by itself.

Tests (week-out cross-validation, practice-hour checks issued 4-9 h, fog at some point in the next 3 hours):
  Lake Sammamish north end: the river-station proxy label (north_end.fog), 2026-10-12 to now (as north_nowcast.py).
  Lake Washington south end: Renton airport's own visibility (fog = under 5/8 mile or FG), on the shore of the lake,
    with King County's Lake Washington buoy for the water, October-March 2023-2026. A real fog record, so the concept
    is tested on seen fog, not a proxy.
Models: the physics alone (supersaturation, calibrated with two numbers); statistical (current readings and their
3-h change); statistical + physics terms; and a two-expert mixture gated on the sun (night/dawn against after
sunrise), fitted jointly with a fixed soft gate. Writes fog/physics_nowcast.json (Sammamish) and
../washington/physics_nowcast.json.
"""
import csv, json, math, os, sys
from datetime import datetime, timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "sammamish"))
import lake_fog_data as LD                               # noqa: E402
H = timedelta(hours=1)
LEADS = (1, 2, 3)
ISSUE = range(4, 10)
WA = os.path.abspath(os.path.join(CODE, "..", "..", "data", "local", "washington"))
SAM = os.path.abspath(os.path.join(CODE, "..", "..", "data", "local", "sammamish"))


def td_from_rh(T, rh):
    e = LD.es(T) * max(min(rh, 100.0), 1.0) / 100.0
    l = math.log(e / 6.112); return 243.5 * l / (17.67 - l)


def rh_from(T, Td):
    return 100.0 * float(LD.es(Td) / LD.es(T))


def hours_since_sunset(t):
    k = 0
    while k < 18 and LD.sun(t - k * H)[0] < 0:
        k += 1
    return max(k - 0.5, 0.5)


def project(S, F, t):
    """Projected (T, Td) at t+1..t+3 from station S (hour -> T, Td) and forecast F (hour -> dict). None if data missing."""
    if t not in S or (t - 3 * H) not in S:
        return None
    T, Td = S[t]["T"], S[t]["Td"]
    r0 = (S[t - 3 * H]["T"] - T) / 3.0                       # measured cooling, C/h (positive = cooling)
    tau0 = hours_since_sunset(t)
    A = 2.0 * r0 * math.sqrt(max(tau0 - 1.5, 0.5)) if r0 > 0 else None
    f0 = F.get(t, {}); N0 = f0.get("cloud_cover_low") or 0.0
    out, warm = [], r0
    for k in LEADS:
        a, b = t + (k - 1) * H, t + k * H
        fa, fb = F.get(a, {}), F.get(b, {})
        if LD.sun(b)[0] < 0:
            if A is not None:
                Nb = fb.get("cloud_cover_low") or 0.0
                rate = A / (2.0 * math.sqrt(hours_since_sunset(b))) * (1 - 0.8 * Nb / 100) / max(1 - 0.8 * N0 / 100, 0.2)
                T -= rate
            else:
                warm *= 0.5; T -= warm
        else:
            if fa.get("temperature_2m") is None or fb.get("temperature_2m") is None:
                return None
            T += fb["temperature_2m"] - fa["temperature_2m"]
            if fa.get("dew_point_2m") is not None and fb.get("dew_point_2m") is not None:
                Td += fb["dew_point_2m"] - fa["dew_point_2m"]
        Td = min(Td, T)
        out.append((T, Td))
    return out


def phys_features(S, F, Tw, t):
    P = project(S, F, t)
    if P is None or not np.isfinite(Tw):
        return None
    sx = [LD.mixing_excess(T, Td, Tw) for T, Td in P]
    # radiation fog: how far the projected air cools below today's dew point (positive: it saturates by cooling alone)
    sat = S[t]["Td"] - min(T for T, _ in P)
    return dict(sat_margin=sat, sx_max=max(sx), sx1=sx[0], sx3=sx[2], gap_p3=Tw - P[2][0], rh_p3=rh_from(*P[2]), sx_now=LD.mixing_excess(S[t]["T"], S[t]["Td"], Tw))


# ---------- soundings (fetch_soundings.py): the model's lowest layers at each lake, Quillayute's 4 am balloon

SND = os.path.abspath(os.path.join(CODE, "..", "..", "data", "local", "soundings"))


def model_sounding(point):
    p = os.path.join(SND, "model_%s.csv" % point); out = {}
    if not os.path.exists(p):
        return out
    for r in csv.DictReader(open(p)):
        try:
            t = datetime.fromisoformat(r["time_local"]); T2 = float(r["temperature_2m"])
            out[t] = dict(inv975=float(r["temperature_975hPa"]) - T2, inv925=float(r["temperature_925hPa"]) - T2,
                          blh=float(r["boundary_layer_height"]) if r["boundary_layer_height"] not in ("", "None") else float("nan"))
        except (ValueError, KeyError, TypeError):
            pass
    return out


def raob_inversion(station="KUIL"):
    """Per local date: Quillayute's 12 UTC (4 am PST) temperature at ~300 m above the surface minus at the surface."""
    p = os.path.join(SND, "raob_%s.csv" % station); prof = {}
    if not os.path.exists(p):
        return {}
    for r in csv.DictReader(open(p)):
        try:
            prof.setdefault(r["valid_utc"], []).append((float(r["hght_m"]), float(r["tmpc"])))
        except ValueError:
            pass
    out = {}
    for ts, L in prof.items():
        L.sort(); z0, t0 = L[0]
        up = [t for z, t in L if z0 + 200 <= z <= z0 + 400]
        if up:
            out[datetime.fromisoformat(ts[:10]).date()] = float(np.mean(up)) - t0
    return out


def add_soundings(rows, point):
    M = model_sounding(point); R = raob_inversion()
    for r in rows:
        t = datetime.fromisoformat(r["t"]); m = M.get(t, {})
        r["inv975"] = m.get("inv975"); r["inv925"] = m.get("inv925"); r["blh"] = m.get("blh")
        r["raob_inv"] = R.get(t.date()) if t.hour >= 5 else R.get(t.date() - timedelta(days=1))
    return M, R


# ---------- the models

def cv_models(rows, label_key, specs, gate_key="el15"):
    y = np.array([r[label_key] for r in rows])
    wk = np.array([r["week"] for r in rows])
    g = np.array([1 / (1 + math.exp(-r[gate_key] / 3.0)) for r in rows])     # soft gate: 0 before sunrise, 1 after
    res = dict(n=len(rows), mornings=len({r["t"][:10] for r in rows}), observed=round(float(y.mean()), 3),
               persistence=round(float(np.mean((np.array([r["now"] for r in rows]) - y) ** 2)), 4),
               climatology_cv=round(float(np.mean((np.array([y[wk != k].mean() for k in wk]) - y) ** 2)), 4), models={})
    ch = np.array([r[label_key] != r["now"] for r in rows])
    for name, cols, kind in specs:
        X = np.column_stack([np.array([r[c] for r in rows], dtype=float) for c in cols])
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        if kind in ("moe", "moe_now"):
            gg = g if kind == "moe" else np.array([float(r["now"]) for r in rows])    # gate: the sun, or fog there now
            X = np.column_stack([X * (1 - gg)[:, None], X * gg[:, None], gg])
        p = np.zeros(len(y))
        for k in np.unique(wk):
            tr, te = wk != k, wk == k
            if len(set(y[tr])) < 2:
                p[te] = y[tr].mean(); continue
            p[te] = LogisticRegression(C=1.0, max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        res["models"][name] = dict(features=cols, kind=kind, brier=round(float(np.mean((p - y) ** 2)), 4),
                                   brier_state_changes=round(float(np.mean((p[ch] - y[ch]) ** 2)), 4) if ch.any() else None)
    res["state_changes"] = int(ch.sum())
    return res


def show(title, res):
    print("\n%s: %d checks on %d mornings, fog %.0f%%, state changes %d | persistence %.4f, usual rate %.4f" % (
        title, res["n"], res["mornings"], 100 * res["observed"], res["state_changes"], res["persistence"], res["climatology_cv"]))
    for k, v in res["models"].items():
        print("  %-44s %.4f   where it changes %s" % (k, v["brier"], v["brier_state_changes"]))


# ---------- Lake Sammamish, north end (river-station proxy label)

def sammamish():
    sys.argv = sys.argv[:2]
    import north_nowcast as NN
    FW, NE, LF = NN.FW, NN.NE, NN.LF
    C = json.load(open(os.path.join(LF.D, "fog_window.json")))["chain"]
    M = json.load(open(os.path.join(LF.D, "lake_fog_model_24h.json")))
    T = FW.hours_table(M)
    nf = LF.CFG["north_fog"]
    for q in T.values():
        q["zn"] = nf["a"] + nf["b"] * q["z"]
    N = NE.north_hourly()
    S = {k: dict(T=v["T"], Td=td_from_rh(v["T"], v["rh"])) for k, v in N.items()}
    F = LD.forecast(SAM, "airport"); W = LD.water(SAM)
    rows = []
    for r in NN.rows_table(C, T, N, {}):
        t = datetime.fromisoformat(r["t"])
        f = phys_features(S, F, LD.water_at(W, t), t)
        if f is None or (t - H) not in N:
            continue
        r.update(f); r["lp"] = NN.logit(r["p_any"]); r["d_gap1"] = r["gap"] - N[t - H]["gap"]
        r["week"] = (t.date() - datetime(2026, 10, 12).date()).days // 7; r["el15"] = LD.sun(t + 1.5 * H)[0]
        r["phys_det"] = int(any(f_ >= 0 for f_ in [r["sx_max"]]) and r["rh_p3"] >= 98 and r["gap_p3"] >= NE.MIN_GAP_C)
        rows.append(r)
    add_soundings(rows, "sammamish_north")
    snd = [r for r in rows if r["inv975"] is not None and np.isfinite(r["blh"] or float("nan"))]
    print("Sammamish rows with soundings: %d of %d" % (len(snd), len(rows)))
    specs = [("page (as is)", ["lp"], "plain"),
             ("physics alone: supersaturation ahead", ["sx_max"], "plain"),
             ("physics alone: projected gap and humidity", ["gap_p3", "rh_p3"], "plain"),
             ("physics alone: radiation (cooling to dew point)", ["sat_margin"], "plain"),
             ("statistical: page + gap + 1-h change", ["lp", "gap", "d_gap1"], "plain"),
             ("statistical + physics: + supersaturation", ["lp", "gap", "d_gap1", "sx_max"], "plain"),
             ("statistical + physics: + projected gap", ["lp", "gap", "d_gap1", "gap_p3"], "plain"),
             ("mixture of 2 experts (sun gate), stat+phys", ["lp", "gap", "d_gap1", "sx_max"], "moe"),
             ("mixture of 2 experts (fog-now gate), stat", ["lp", "gap", "d_gap1"], "moe_now"),
             ("mixture of 2 experts (fog-now gate), stat+phys", ["lp", "gap", "d_gap1", "gap_p3", "rh_p3"], "moe_now")]
    res = cv_models(rows, "y_any", specs)
    if len(snd) > 100:
        res["with_soundings"] = cv_models(snd, "y_any", [("statistical: page + gap + 1-h change", ["lp", "gap", "d_gap1"], "plain"),
                                                         ("+ model inversion (975 hPa - 2 m)", ["lp", "gap", "d_gap1", "inv975"], "plain"),
                                                         ("+ model inversion and mixing height", ["lp", "gap", "d_gap1", "inv975", "blh"], "plain"),
                                                         ] + ([("+ Quillayute 4 am balloon inversion", ["lp", "gap", "d_gap1", "raob_inv"], "plain")] if all(r["raob_inv"] is not None for r in snd) else []))
        show("  same, on checks with soundings", res["with_soundings"])
    rb = [r for r in snd if r["raob_inv"] is not None]
    if len(rb) > 100:
        res["with_balloon"] = cv_models(rb, "y_any", [("statistical: page + gap + 1-h change", ["lp", "gap", "d_gap1"], "plain"),
                                                      ("+ Quillayute 4 am balloon inversion", ["lp", "gap", "d_gap1", "raob_inv"], "plain")])
        show("  same, on checks with a Quillayute balloon", res["with_balloon"])
    res["models"]["page (as is)"]["brier_uncalibrated"] = round(float(np.mean([(r["p_any"] - r["y_any"]) ** 2 for r in rows])), 4)
    det = np.array([r["phys_det"] for r in rows]); y = np.array([r["y_any"] for r in rows])
    res["physics_deterministic_yes_no"] = dict(brier=round(float(np.mean((det - y) ** 2)), 4), hit_rate=round(float(det[y == 1].mean()), 3), false_alarm_share=round(float(det[y == 0].mean()), 3))
    show("Lake Sammamish north end (river-station proxy)", res)
    print("  physics yes/no (projected air saturated and >= %.0f C under the lake):" % NE.MIN_GAP_C, res["physics_deterministic_yes_no"])
    json.dump(dict(res=res), open(os.path.join(SAM, "fog", "physics_nowcast.json"), "w"), indent=1)


# ---------- Lake Washington, south end (Renton airport's seen fog)

def renton_obs():
    out = {}
    for r in csv.DictReader(open(os.path.join(SAM, "fog", "obs_KRNT.csv"))):
        try:
            t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M"); Tf, Df = float(r["tmpf"]), float(r["dwpf"])
        except ValueError:
            continue
        k = (t + timedelta(minutes=30)).replace(minute=0)
        try:
            vis = float(r["vsby"])
        except ValueError:
            vis = float("nan")
        wx = r.get("wxcodes") or ""
        rec = dict(T=(Tf - 32) / 1.8, Td=(Df - 32) / 1.8, vis=vis, fog=int(vis < 0.62 or "FG" in wx), rain=("RA" in wx or "SN" in wx or "DZ" in wx),
                   wind=float(r["sknt"]) if r["sknt"] not in ("", "M") else float("nan"))
        cur = out.get(k)
        if cur is None or (rec["fog"] and not cur["fog"]):
            out[k] = rec
    return out


def washington():
    S = renton_obs(); F = LD.forecast(SAM, "airport"); W = LD.water(WA)
    rows = []
    for t in sorted(S):
        if t.hour not in ISSUE or t.month not in (10, 11, 12, 1, 2, 3) or (t - 3 * H) not in S or (t - H) not in S:
            continue
        nxt = [S.get(t + k * H) for k in LEADS]
        if any(x is None for x in nxt) or S[t]["rain"] or sum(x["rain"] for x in nxt) > 1:
            continue
        Tw = LD.water_at(W, t)
        f = phys_features(S, F, Tw, t)
        if f is None:
            continue
        s, s3 = S[t], S[t - 3 * H]
        fc = F.get(t + 2 * H, {})
        r = dict(t=t.isoformat(), now=s["fog"], y_any=int(any(x["fog"] for x in nxt if not x["rain"])), week=(t.date() - datetime(2023, 1, 1).date()).days // 7,
                 el15=LD.sun(t + 1.5 * H)[0], lvis=math.log(max(min(s["vis"], 10.0), 0.06)) if np.isfinite(s["vis"]) else 0.0,
                 dpd=s["T"] - s["Td"], d_T3=s3["T"] - s["T"], d_dpd3=(s3["T"] - s3["Td"]) - (s["T"] - s["Td"]), gap=Tw - s["T"],
                 wind=s["wind"] if np.isfinite(s["wind"]) else 0.0, fvis=math.log(max(min((fc.get("visibility") or 24000) / 1609.0, 10.0), 0.06)),
                 low=(fc.get("cloud_cover_low") or 0.0) / 100)
        r.update(f); rows.append(r)
    specs = [("forecast visibility (HRRR/GFS) alone", ["fvis"], "plain"),
             ("statistical: fog now, visibility, dew-point spread", ["now", "lvis", "dpd"], "plain"),
             ("statistical + 3-h changes", ["now", "lvis", "dpd", "d_T3", "d_dpd3", "wind"], "plain"),
             ("physics alone: supersaturation ahead", ["sx_max"], "plain"),
             ("physics alone: supersaturation ahead + now", ["sx_max", "sx_now"], "plain"),
             ("physics alone: radiation (cooling to dew point)", ["sat_margin"], "plain"),
             ("physics alone: radiation + steam", ["sat_margin", "sx_max"], "plain"),
             ("statistical + forecast + radiation physics", ["now", "lvis", "dpd", "d_T3", "d_dpd3", "wind", "fvis", "low", "sat_margin"], "plain"),
             ("statistical + physics", ["now", "lvis", "dpd", "d_T3", "d_dpd3", "wind", "sx_max", "sx_now"], "plain"),
             ("statistical + physics + forecast", ["now", "lvis", "dpd", "d_T3", "d_dpd3", "wind", "sx_max", "sx_now", "fvis", "low"], "plain"),
             ("statistical + forecast (no physics)", ["now", "lvis", "dpd", "d_T3", "d_dpd3", "wind", "fvis", "low"], "plain"),
             ("mixture of 2 experts (sun gate), stat+phys", ["now", "lvis", "dpd", "d_T3", "d_dpd3", "wind", "sx_max", "sx_now"], "moe"),
             ("mixture of 2 experts (fog-now gate), stat+forecast", ["lvis", "dpd", "d_T3", "d_dpd3", "wind", "fvis", "low"], "moe_now"),
             ("mixture of 2 experts (fog-now gate), stat+phys+forecast", ["lvis", "dpd", "d_T3", "d_dpd3", "wind", "sx_max", "sx_now", "fvis", "low"], "moe_now")]
    res = cv_models(rows, "y_any", specs)
    add_soundings(rows, "washington_south")
    snd = [r for r in rows if r["inv975"] is not None and np.isfinite(r["blh"] or float("nan"))]
    if len(snd) > 300:
        base = ["now", "lvis", "dpd", "d_T3", "d_dpd3", "wind", "fvis", "low"]
        res["with_soundings"] = cv_models(snd, "y_any", [("statistical + forecast", base, "plain"),
                                                         ("+ model inversion (975 hPa - 2 m)", base + ["inv975"], "plain"),
                                                         ("+ model inversion and mixing height", base + ["inv975", "blh"], "plain"),
                                                         ] + ([("+ Quillayute 4 am balloon inversion", base + ["raob_inv"], "plain")] if sum(r["raob_inv"] is not None for r in snd) > 0.9 * len(snd) else []))
    show("Lake Washington south end (Renton's seen fog, Oct-Mar 2023-26)", res)
    if "with_soundings" in res:
        show("  same, on checks with soundings", res["with_soundings"])
    rb = [r for r in snd if r["raob_inv"] is not None]
    if len(rb) > 300:
        base = ["now", "lvis", "dpd", "d_T3", "d_dpd3", "wind", "fvis", "low"]
        res["with_balloon"] = cv_models(rb, "y_any", [("statistical + forecast", base, "plain"), ("+ model inversion", base + ["inv975"], "plain"),
                                                      ("+ Quillayute 4 am balloon inversion", base + ["raob_inv"], "plain"),
                                                      ("+ both", base + ["inv975", "raob_inv"], "plain")])
        show("  same, on checks with a Quillayute balloon", res["with_balloon"])
    os.makedirs(WA, exist_ok=True)
    json.dump(dict(res=res), open(os.path.join(WA, "physics_nowcast.json"), "w"), indent=1)


if __name__ == "__main__":
    washington()
    sammamish()
