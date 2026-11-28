# HandoverHarmony — B-01 · handoverharmony
# Predictive human-to-robot object handover with intent + timing awareness.
# Single-file Streamlit console: boots straight into a live, seeded simulation.
# No API keys · CPU-only · scripted minimum-jerk hand trajectories (no camera needed).

import html
import json
import math
import random
import time
from collections import deque

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------- constants
DT = 0.01                       # 100 Hz control loop
SC, OX, OY = 500.0, 56.0, 452.0 # world (m) -> SVG (px)
RS = (0.12, 0.42)               # robot shoulder
RL1, RL2 = 0.34, 0.30
HS = (1.18, 0.58)               # human shoulder
HL1, HL2 = 0.34, 0.30
HOME = (0.34, 0.56)

CYAN, AMBER, MAG, GRN = "#22d3ee", "#fbbf24", "#f471b5", "#34d399"
RED, BLU, VIOLET = "#fb7185", "#60a5fa", "#a78bfa"
INK, MUT, LINE, PANEL, SLATE = "#ece7db", "#8aa2c0", "#1d3050", "#0c1626", "#3b5375"

SCENARIOS = {
    "assembly": {"label": "Assembly · screwdriver hand-off", "mode": "give",    "object": "screwdriver", "zone": (0.63, 0.52)},
    "line":     {"label": "Line · receive PCB part",         "mode": "receive", "object": "pcb",         "zone": (0.62, 0.50)},
    "or":       {"label": "OR tray · forceps pass",          "mode": "give",    "object": "forceps",     "zone": (0.60, 0.56)},
}
PERSON_ORDER = ["ada", "mateo", "okafor"]
AGENT_COLORS = {
    "Hand Tracker": CYAN, "Intent Predictor": MAG, "Trajectory Adapter": AMBER,
    "Release Controller": BLU, "Safety Monitor": GRN, "Profile Learner": VIOLET,
}
PCONF = {"displayModeBar": False, "responsive": True}
esc = html.escape

_S = np.linspace(0.0, 1.0, 101)

# ----------------------------------------------------------------------------- math helpers
def clamp(v, a, b):
    return a if v < a else b if v > b else v

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def unit(v):
    l = math.hypot(v[0], v[1])
    return (v[0] / l, v[1] / l) if l > 1e-9 else (1.0, 0.0)

def mj(s):
    s = clamp(s, 0.0, 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

_MJ = np.array([mj(float(s)) for s in _S])

def mj_inv(f):
    return float(np.interp(clamp(f, 0.0, 1.0), _MJ, _S))

def X(x):
    return OX + x * SC

def Y(y):
    return OY - y * SC

def ik(sx, sy, tx, ty, l1, l2, sign):
    dx, dy = tx - sx, ty - sy
    d = clamp(math.hypot(dx, dy), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4)
    ang = math.atan2(dy, dx)
    c = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1.0, 1.0)
    a = ang + sign * math.acos(c)
    return (sx + l1 * math.cos(a), sy + l1 * math.sin(a),
            sx + d * math.cos(ang), sy + d * math.sin(ang))

def clamp_reach(p):
    dx, dy = p[0] - RS[0], p[1] - RS[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return [RS[0] + 0.15, RS[1]]
    d2 = clamp(d, 0.12, RL1 + RL2 - 0.025)
    return [RS[0] + dx / d * d2, RS[1] + dy / d * d2]

def grip_point(ee):
    u = unit((HS[0] - ee[0], HS[1] - ee[1]))
    return [ee[0] + u[0] * 0.07, ee[1] + u[1] * 0.07], u

# ----------------------------------------------------------------------------- streamlit compat helpers
def sbutton(label, key=None, type="secondary", help=None):
    try:
        return st.button(label, key=key, type=type, help=help, width="stretch")
    except TypeError:
        return st.button(label, key=key, type=type, help=help, use_container_width=True)

def sdownload(label, data, file_name, mime, key):
    try:
        return st.download_button(label, data=data, file_name=file_name, mime=mime, key=key, width="stretch")
    except TypeError:
        return st.download_button(label, data=data, file_name=file_name, mime=mime, key=key, use_container_width=True)

def schart(ph, fig):
    # No element key here: user keys must be unique per script run, and this
    # console re-renders on every animation tick. Position-based identity is enough.
    try:
        ph.plotly_chart(fig, config=PCONF, width="stretch")
    except TypeError:
        ph.plotly_chart(fig, config=PCONF, use_container_width=True)

def kcontainer(key):
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()

# ----------------------------------------------------------------------------- seeded state
def make_profiles():
    rng = random.Random(7)
    defs = [
        ("ada",    "Ada Reyes",        "Assembly technician", CYAN,  1.12,  0.02, 1.62, -6.0, 71.0, 214),
        ("mateo",  "Mateo Silva",      "Line operator",       AMBER, 0.92, -0.03, 1.98,  9.0, 88.0, 168),
        ("okafor", "Dr. Amara Okafor", "Surgical fellow",     MAG,   0.78,  0.05, 2.30, -3.0, 96.0,  96),
    ]
    out = {}
    for key, name, role, color, speed, hp, T, bias, ema, n in defs:
        out[key] = {
            "name": name, "role": role, "color": color, "speed": speed, "h_pref": hp,
            "T": T, "bias": bias, "ema": ema, "n": n,
            "spark": deque([max(24.0, rng.gauss(ema, 18.0)) for _ in range(12)], maxlen=24),
        }
    return out

def seed_history(rng):
    hist = []
    scs = list(SCENARIOS)
    for i in range(55):
        reach = rng.uniform(1.45, 2.25)
        err = clamp(rng.gauss(84.0, 26.0), 24.0, 170.0)
        if i == 11:
            err = 212.0
        if i == 38:
            err = 341.0
        drop = (i == 23)
        sc = SCENARIOS[scs[i % 3]]
        hist.append({
            "id": i + 1, "person": PERSON_ORDER[i % 3], "mode": sc["mode"], "obj": sc["object"],
            "err": err, "dur": reach + 0.28 + rng.uniform(0.0, 0.08),
            "base": reach + 1.23 + rng.uniform(0.0, 0.20),
            "ok": not drop, "drop": drop, "abort": False, "t": float(i) * 4.2,
        })
    return hist

def seed_audit():
    rows = [
        ("Safety Monitor",     "Hard limits armed · v ≤ 0.25 m/s near hand · F ≤ 6 N", "independent of learned components; e-stop path tested", None, "ok"),
        ("Hand Tracker",       "Landmark pipeline calibrated · 21 points · 30 fps",    "smoothed streams normalized to robot-base frame",     0.97, "info"),
        ("Intent Predictor",   "Kalman + GRU-style prior loaded (CPU)",                "deterministic fallback active; no LLM required",      0.90, "info"),
        ("Trajectory Adapter", "DMP library ready · minimum-jerk blending online",     "re-plans from current state, joint limits enforced",  None, "info"),
        ("Release Controller", "Impedance release rule armed · F ≥ 2.4 N / 60 ms",     "proximity + relative-speed envelope required",        None, "info"),
        ("Profile Learner",    "Consent recorded for 3 operator profiles",             "per-person timing stored locally, opt-in only",       None, "ok"),
        ("Safety Monitor",     "Golden set ingested · 55 seeded handovers",            "ground truth from synthetic min-jerk generator",      None, "info"),
        ("Profile Learner",    "Session S-0042 started · seed 42",                     "reproducible run; audit written at every step",       None, "ok"),
    ]
    return [{"agent": a, "msg": m, "why": w, "conf": c, "level": lv, "kind": None, "t": None}
            for a, m, w, c, lv in rows]

def new_sim(cfg):
    return {
        "t": 0.0, "acc": 0.0, "phase": "idle", "phase_t": 0.0, "idle_left": 0.0,
        "cycle": 0, "cfg": dict(cfg), "estop": False, "pending": False, "gate_ok": False,
        "mode": "give", "prior": [0.63, 0.52], "prog": 0.0,
        "hand": [1.06, 0.30], "hand_vel": [0.0, 0.0], "start": [1.06, 0.30], "target": [0.63, 0.52],
        "seg": None, "hes_done": False, "shift_done": False, "hes_active": False,
        "occ": False, "occ_left": 0.0,
        "kal": {"x": 1.06, "y": 0.30, "vx": 0.0, "vy": 0.0},
        "pt": [0.63, 0.52], "eta": 1.8, "conf": 0.2, "d0": 0.5,
        "committed": False, "commit_arr": None, "pred_hist": deque(maxlen=40),
        "paused_detect": 0.0, "pause_allow": False,
        "ee": list(HOME), "ee_vel": [0.0, 0.0], "ee_target": list(HOME),
        "capped": False, "esp": 0.0, "grip": list(HOME), "gopen": 0.05,
        "go_a": 0.05, "go_b": 0.05,
        "obj": {"kind": "screwdriver", "holder": "robot", "pos": list(HOME), "ang": 0.0,
                "vel": [0.0, 0.0], "spin": 0.0},
        "force": 0.0, "force_ok": 0.0, "prox": 1.0,
        "arrival_t": None, "cycle_start": 0.0,
        "hand_trail": deque(maxlen=70), "ee_trail": deque(maxlen=70), "trail_acc": 0.0,
        "fhist": deque(maxlen=260), "fx": [], "events": [],
        "result": None, "result_t": -9.0, "gate_ev": None,
        "drop_t": 0.0, "transfer_t": 0.0, "np1": 0.0, "np2": 0.0,
        "learn_flash": -9.0, "limit_count": 0, "replan_count": 0, "hes_count": 0,
    }

def ev(sim, agent, msg, why=None, conf=None, level="info", kind=None):
    sim["events"].append({"type": "ev", "agent": agent, "msg": msg, "why": why,
                          "conf": conf, "level": level, "kind": kind, "t": sim["t"]})

# ----------------------------------------------------------------------------- simulation core
def start_cycle(sim, profiles, rng):
    cfg = sim["cfg"]
    sc = SCENARIOS[cfg["scenario"]]
    p = profiles[cfg["person"]]
    sim["cycle"] += 1
    sim["mode"] = sc["mode"]
    zx, zy = sc["zone"]
    zy += p["h_pref"]
    tx = clamp(zx + rng.uniform(-0.05, 0.05), 0.56, 0.70)
    ty = clamp(zy + rng.uniform(-0.045, 0.045), 0.40, 0.64)
    if cfg["hand"] == "L":
        ty = clamp(ty + 0.06, 0.42, 0.66)
        start = [1.04, 0.76]
    else:
        start = [1.06, 0.30]
    sim["start"] = start
    sim["target"] = [tx, ty]
    sim["prior"] = [zx, zy]
    sim["hand"] = list(start)
    sim["hand_vel"] = [0.0, 0.0]
    T = rng.uniform(1.35, 2.05) / p["speed"]
    sim["seg"] = {"p0": list(start), "p1": [tx, ty], "T": T, "e": 0.0, "pause": 0.0}
    sim["kal"] = {"x": start[0], "y": start[1], "vx": 0.0, "vy": 0.0}
    sim["pt"] = [zx, zy]
    sim["d0"] = max(0.05, dist(start, [zx, zy]))
    sim["eta"] = T
    sim["conf"] = 0.2
    sim["prog"] = 0.0
    sim["committed"] = False
    sim["commit_arr"] = None
    sim["pred_hist"].clear()
    sim["arrival_t"] = None
    sim["cycle_start"] = sim["t"]
    sim["hes_done"] = False
    sim["shift_done"] = False
    sim["hes_active"] = False
    sim["occ"] = False
    sim["occ_left"] = 0.0
    sim["paused_detect"] = 0.0
    sim["pause_allow"] = False
    sim["force"] = 0.0
    sim["force_ok"] = 0.0
    sim["gate_ok"] = False
    sim["pending"] = False
    sim["gopen"] = 0.05 if sc["mode"] == "give" else 0.92
    gp, u = grip_point(sim["ee"])
    sim["obj"] = {"kind": sc["object"],
                  "holder": "robot" if sc["mode"] == "give" else "human",
                  "pos": gp if sc["mode"] == "give" else list(start),
                  "ang": math.atan2(u[1], u[0]), "vel": [0.0, 0.0], "spin": 0.0}
    sim["np1"] = rng.uniform(0, 6.283)
    sim["np2"] = rng.uniform(0, 6.283)
    sim["phase"] = "reach"
    sim["phase_t"] = 0.0
    hn = "left" if cfg["hand"] == "L" else "right"
    ev(sim, "Hand Tracker", f"Hand acquired · 21 landmarks · {hn} hand",
       "smoothed landmark stream, robot-base frame", 0.95, "info")
    ev(sim, "Intent Predictor", f"Prior loaded · {p['name']} · T {p['T']:.2f} s · bias {p['bias']:+.0f} ms",
       "scenario zone prior + learned timing profile", 0.4, "info")

def shift_target(sim, rng):
    tx, ty = sim["target"]
    nx = clamp(tx + rng.uniform(-0.07, 0.07), 0.56, 0.70)
    ny = clamp(ty + rng.uniform(-0.09, 0.09), 0.40, 0.64)
    sim["target"] = [nx, ny]
    seg = sim["seg"]
    tau = clamp(seg["e"] / seg["T"], 0.0, 1.0) if seg else 1.0
    rem = max(0.45, (seg["T"] * (1.0 - tau) if seg else 0.6) * 1.25)
    sim["seg"] = {"p0": list(sim["hand"]), "p1": [nx, ny], "T": rem, "e": 0.0, "pause": 0.0}
    sim["d0"] = max(0.05, dist(sim["hand"], sim["pt"]))
    sim["replan_count"] += 1
    dmm = math.hypot(nx - tx, ny - ty) * 1000.0
    ev(sim, "Trajectory Adapter", f"Re-planning · target shifted {dmm:.0f} mm",
       "minimum-jerk blend from current hand state", 0.7, "warn", "replan")
    ev(sim, "Intent Predictor", f"Intent updated · new target ({nx:.2f}, {ny:.2f}) m",
       "direction change absorbed online", 0.6, "info")

def update_prediction(sim, params, p, dt):
    k = sim["kal"]
    t = sim["t"]
    ext = [k["x"] + k["vx"] * 0.5, k["y"] + k["vy"] * 0.5]
    dcur = math.hypot(k["x"] - sim["pt"][0], k["y"] - sim["pt"][1])
    prog = clamp(1.0 - dcur / max(sim["d0"], 0.05), 0.0, 1.0)
    w = clamp(0.15 + prog * 1.1, 0.0, 1.0)
    nx = clamp(w * ext[0] + (1 - w) * sim["prior"][0], 0.50, 0.74)
    ny = clamp(w * ext[1] + (1 - w) * sim["prior"][1], 0.36, 0.68)
    sim["pt"] = [nx, ny]
    f = math.hypot(k["x"] - nx, k["y"] - ny) / max(sim["d0"], 0.05)
    tau_e = mj_inv(clamp(1.0 - f, 0.0, 1.0))
    eta = p["T"] * (1.0 - tau_e) - p["bias"] / 1000.0
    spd = math.hypot(k["vx"], k["vy"])
    if spd < 0.03 and prog > 0.15:
        sim["paused_detect"] += dt
        if sim["paused_detect"] > 0.15 and not sim["pause_allow"]:
            eta += 0.3
            sim["pause_allow"] = True
            ev(sim, "Intent Predictor", "Reach stalled — adding hesitation allowance",
               "coasting; +300 ms guard on ETA", 0.45, "warn", "hes")
    else:
        sim["paused_detect"] = 0.0
        sim["pause_allow"] = False
    sim["eta"] = clamp(eta, 0.0, 2.5)
    sim["conf"] = clamp(0.2 + 0.75 * prog - (0.35 if sim["occ"] else 0.0)
                        - (0.12 if sim["hes_active"] else 0.0), 0.05, 0.99)
    sim["prog"] = prog
    if not sim["committed"] and sim["eta"] <= params["lead"] and prog >= 0.55 and not sim["occ"]:
        sim["committed"] = True
        sim["commit_arr"] = t + sim["eta"]
        ev(sim, "Intent Predictor",
           f"Prediction locked · ETA {sim['eta']*1000:.0f} ms · target ({nx:.2f}, {ny:.2f}) m",
           f"commit lead {params['lead']:.2f} s · confidence {sim['conf']:.2f}", sim["conf"], "ok", "lock")
    sim["pred_hist"].append((t, t + sim["eta"]))

def finalize_result(sim, profiles, rng, ok, drop, abort=False):
    t = sim["t"]
    cfg = sim["cfg"]
    p = profiles[cfg["person"]]
    dur = t - sim["cycle_start"]
    arr = sim["arrival_t"]
    reach_el = (arr - sim["cycle_start"]) if arr is not None else dur
    base = reach_el + 1.23  # fixed-pose comparator: full reach + verify settle + transfer
    err = None
    signed = 0.0
    if arr is not None:
        if sim["committed"] and sim["commit_arr"] is not None:
            pa = sim["commit_arr"]
        else:
            target_t = arr - 0.15
            pa, best = None, 1e9
            for tt, aa in sim["pred_hist"]:
                dd = abs(tt - target_t)
                if dd < best:
                    best, pa = dd, aa
            if pa is None:
                pa = arr
        err = clamp(abs(pa - arr) * 1000.0, 0.0, 600.0)
        signed = (pa - arr) * 1000.0
    res = {"id": 0, "person": cfg["person"], "mode": sim["mode"], "obj": sim["obj"]["kind"],
           "err": err, "dur": dur, "base": base, "ok": ok, "drop": drop, "abort": abort, "t": t}
    sim["result"] = res
    sim["result_t"] = t
    sim["events"].append({"type": "result", "payload": res})
    p["n"] += 1
    if err is not None:
        p["bias"] = clamp(p["bias"] + 0.3 * clamp(signed, -40.0, 40.0), -120.0, 120.0)
        p["ema"] = 0.8 * p["ema"] + 0.2 * err
        p["spark"].append(err)
    p["T"] = clamp(0.85 * p["T"] + 0.15 * reach_el, 1.0, 3.5)
    sim["learn_flash"] = t
    if ok:
        sim["fx"].append({"kind": "ok", "x": sim["grip"][0], "y": sim["grip"][1], "t0": t})
        ev(sim, "Profile Learner",
           f"Timing profile updated · bias {p['bias']:+.0f} ms · T {p['T']:.2f} s",
           "signed arrival-error EMA; per-person adaptation", None, "ok", "profile")
    elif drop:
        sim["fx"].append({"kind": "drop", "x": sim["obj"]["pos"][0], "y": sim["obj"]["pos"][1], "t0": t})

def step(sim, params, profiles, rng, dt):
    if sim["estop"]:
        return
    sim["t"] += dt
    sim["phase_t"] += dt
    ph = sim["phase"]
    t = sim["t"]
    if ph == "idle":
        sim["idle_left"] -= dt
        if sim["idle_left"] <= 0.0:
            start_cycle(sim, profiles, rng)
        return
    cfg = sim["cfg"]
    p = profiles[cfg["person"]]
    # --- occlusion events
    if params["occ"] and ph == "reach" and not sim["occ"] and rng.random() < dt * 0.22:
        sim["occ"] = True
        sim["occ_left"] = rng.uniform(0.45, 0.8)
        ev(sim, "Hand Tracker", "Landmarks occluded — coasting on Kalman filter",
           "measurement gap; constant-velocity propagation", 0.35, "warn", "occ")
    if sim["occ"]:
        sim["occ_left"] -= dt
        if sim["occ_left"] <= 0.0:
            sim["occ"] = False
            ev(sim, "Hand Tracker", "Hand reacquired — track re-established", None, 0.9, "ok")
    seg = sim["seg"]
    # --- scripted human hand (minimum-jerk + noise + hesitation)
    if ph in ("reach", "retract") and seg:
        if seg["pause"] > 0.0:
            seg["pause"] -= dt
            sim["hes_active"] = True
        else:
            sim["hes_active"] = False
            seg["e"] += dt
        tau = clamp(seg["e"] / seg["T"], 0.0, 1.0)
        s = mj(tau)
        p0, p1 = seg["p0"], seg["p1"]
        bx = p0[0] + (p1[0] - p0[0]) * s
        by = p0[1] + (p1[1] - p0[1]) * s
        if ph == "reach":
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            L = math.hypot(dx, dy) or 1.0
            px_, py_ = -dy / L, dx / L
            amp = params["noise"] / 1000.0 * (0.35 + 0.65 * math.sin(math.pi * tau))
            w = amp * (0.6 * math.sin(6.283 * 1.3 * t + sim["np1"])
                       + 0.4 * math.sin(6.283 * 3.1 * t + sim["np2"]))
            bx += px_ * w
            by += py_ * w
            if tau >= 1.0:
                bx = sim["target"][0] + 0.0015 * math.sin(6.283 * 5.2 * t)
                by = sim["target"][1] + 0.0015 * math.cos(6.283 * 4.1 * t)
            if (not sim["hes_done"] and 0.3 < tau < 0.62 and seg["pause"] <= 0.0
                    and rng.random() < dt * params["hes"] * 2.4):
                seg["pause"] = rng.uniform(0.35, 0.8)
                sim["hes_done"] = True
                sim["hes_count"] += 1
                ev(sim, "Intent Predictor", "Hesitation detected — robot holding safely",
                   "hand speed < 3 cm/s; ETA coasting, no release", 0.5, "warn", "hes")
            if not sim["shift_done"] and 0.35 < tau < 0.6 and rng.random() < dt * params["shift"] * 2.4:
                shift_target(sim, rng)
                sim["shift_done"] = True
            if sim["arrival_t"] is None and tau > 0.9 and dist(sim["hand"], sim["target"]) < 0.025:
                sim["arrival_t"] = t
                ev(sim, "Hand Tracker", "Hand arrived at handover target", None, 0.95, "ok")
        prev = sim["hand"]
        sim["hand_vel"] = [(bx - prev[0]) / dt, (by - prev[1]) / dt]
        sim["hand"] = [bx, by]
    # --- Kalman (alpha-beta CV) tracker
    k = sim["kal"]
    k["x"] += k["vx"] * dt
    k["y"] += k["vy"] * dt
    if ph == "reach" and not sim["occ"]:
        a = clamp(0.5 - params["noise"] * 0.03, 0.15, 0.5)
        ix = sim["hand"][0] - k["x"]
        iy = sim["hand"][1] - k["y"]
        k["x"] += a * ix
        k["y"] += a * iy
        k["vx"] += 0.06 * ix / dt
        k["vy"] += 0.06 * iy / dt
    if ph == "reach":
        update_prediction(sim, params, p, dt)
    # --- online trajectory adapter
    give = sim["mode"] == "give"
    if ph == "reach":
        base = sim["hand"] if (sim["arrival_t"] is not None or sim["prog"] > 0.88) else sim["pt"]
        u = unit((HS[0] - base[0], HS[1] - base[1]))
        off = 0.07 if give else 0.0
        et = [base[0] - u[0] * off, base[1] - u[1] * off]
    elif ph in ("contact", "approval"):
        u = unit((HS[0] - sim["hand"][0], HS[1] - sim["hand"][1]))
        off = 0.07 if give else 0.0
        et = [sim["hand"][0] - u[0] * off, sim["hand"][1] - u[1] * off]
    elif ph in ("retract", "drop", "idle"):
        et = list(HOME)
    else:
        et = sim["ee_target"]
    sim["ee_target"] = clamp_reach(et)
    ex, ey = sim["ee"]
    vx, vy = sim["ee_vel"]
    w0 = 7.0
    ax = w0 * w0 * (sim["ee_target"][0] - ex) - 2 * w0 * vx
    ay = w0 * w0 * (sim["ee_target"][1] - ey) - 2 * w0 * vy
    vx += ax * dt
    vy += ay * dt
    gp, _u = grip_point(sim["ee"])
    near = dist(gp, sim["hand"]) < 0.18
    vmax = params["vnear"] if near else 1.0
    sp = math.hypot(vx, vy)
    capped = near and sp > vmax + 1e-9
    if sp > vmax:
        vx *= vmax / sp
        vy *= vmax / sp
        sp = vmax
    sim["ee"] = [ex + vx * dt, ey + vy * dt]
    sim["ee_vel"] = [vx, vy]
    sim["esp"] = sp
    if capped and not sim["capped"]:
        sim["limit_count"] += 1
        ev(sim, "Safety Monitor", f"Near-hand speed cap engaged · {vmax:.2f} m/s",
           "distance < 18 cm — hard limit independent of model", None, "warn", "limit")
    sim["capped"] = capped
    gp, u_ee = grip_point(sim["ee"])
    sim["grip"] = gp
    sim["prox"] = dist(gp, sim["hand"])
    # --- object attachment / presentation
    ob = sim["obj"]
    if ob["holder"] == "robot":
        ob["pos"] = list(gp)
        ob["ang"] = math.atan2(u_ee[1], u_ee[0])
    elif ob["holder"] == "human":
        ob["pos"] = list(sim["hand"])
        uh = unit((HS[0] - sim["hand"][0], HS[1] - sim["hand"][1]))
        ob["ang"] = math.atan2(uh[1], uh[0])
    # --- gripper / transfer / drop physics
    if ph == "transfer":
        sim["transfer_t"] += dt
        f = clamp(sim["transfer_t"] / 0.16, 0.0, 1.0)
        sim["gopen"] = sim["go_a"] + (sim["go_b"] - sim["go_a"]) * f
        if f >= 1.0:
            ob["holder"] = "human" if give else "robot"
            finalize_result(sim, profiles, rng, ok=True, drop=False)
            sim["phase"] = "retract"
            sim["phase_t"] = 0.0
            sim["seg"] = {"p0": list(sim["hand"]), "p1": list(sim["start"]), "T": 0.95, "e": 0.0, "pause": 0.0}
    elif ph == "drop":
        sim["gopen"] = 1.0
        ob["vel"][1] -= 6.0 * dt
        ob["pos"][0] += ob["vel"][0] * dt
        ob["pos"][1] += ob["vel"][1] * dt
        ob["ang"] += ob["spin"] * dt
        if ob["pos"][1] < 0.035:
            ob["pos"][1] = 0.035
            ob["vel"] = [0.0, 0.0]
            ob["spin"] *= 0.9
        sim["drop_t"] += dt
        if sim["drop_t"] > 0.85:
            finalize_result(sim, profiles, rng, ok=False, drop=True)
            sim["phase"] = "retract"
            sim["phase_t"] = 0.0
            sim["seg"] = {"p0": list(sim["hand"]), "p1": list(sim["start"]), "T": 0.9, "e": 0.0, "pause": 0.0}
    else:
        gt = 0.05 if give else 0.92
        sim["gopen"] += (gt - sim["gopen"]) * min(1.0, dt * 10.0)
    # --- force ramp + impedance release decision
    if ph == "contact":
        sim["force"] += (3.4 - sim["force"]) * min(1.0, dt * 16.0)
        sim["force_ok"] = sim["force_ok"] + dt if sim["force"] >= 2.4 else 0.0
        if sim["force_ok"] >= 0.06:
            if params["gate"] and not sim["gate_ok"]:
                sim["phase"] = "approval"
                sim["phase_t"] = 0.0
                sim["pending"] = True
                sim["gate_ev"] = {"eta": sim["eta"], "conf": sim["conf"],
                                  "F": sim["force"], "pt": list(sim["pt"])}
                ev(sim, "Release Controller", "Release gated — awaiting human approval",
                   "irreversible-action policy; evidence attached", sim["conf"], "warn", "approval")
            else:
                sim["phase"] = "transfer"
                sim["phase_t"] = 0.0
                sim["transfer_t"] = 0.0
                sim["go_a"] = sim["gopen"]
                sim["go_b"] = 1.0 if give else 0.05
                ev(sim, "Release Controller", f"Transfer initiated at F = {sim['force']:.1f} N",
                   "impedance rule: F ≥ 2.4 N sustained 60 ms", 0.9, "ok", "release")
    elif ph == "approval":
        sim["force"] += (1.1 - sim["force"]) * min(1.0, dt * 10.0)
    else:
        sim["force"] *= max(0.0, 1.0 - dt * 8.0)
    # --- contact entry
    if ph == "reach" and seg and seg["e"] >= seg["T"]:
        rel = math.hypot(sim["hand_vel"][0] - vx, sim["hand_vel"][1] - vy)
        if sim["prox"] <= params["prox"] / 1000.0 and rel < 0.25:
            sim["phase"] = "contact"
            sim["phase_t"] = 0.0
            ev(sim, "Release Controller",
               f"Contact · prox {sim['prox']*1000:.0f} mm · force ramping",
               "proximity + relative-speed envelope satisfied", 0.8, "info")
    if ph == "retract" and seg and seg["e"] >= seg["T"] and dist(sim["ee"], HOME) < 0.04:
        sim["phase"] = "idle"
        sim["phase_t"] = 0.0
        sim["idle_left"] = 0.45
    # --- trails / force history / fx
    sim["trail_acc"] += dt
    if sim["trail_acc"] >= 0.02:
        sim["trail_acc"] = 0.0
        sim["hand_trail"].append((t, sim["hand"][0], sim["hand"][1]))
        sim["ee_trail"].append((t, sim["ee"][0], sim["ee"][1]))
    sim["fhist"].append((t, sim["force"]))
    sim["fx"] = [f for f in sim["fx"] if t - f["t0"] < 1.0]

def advance(sim, dt, params, profiles, rng):
    sim["acc"] += dt
    n = 0
    while sim["acc"] >= DT and n < 80:
        step(sim, params, profiles, rng, DT)
        sim["acc"] -= DT
        n += 1

# ----------------------------------------------------------------------------- session state
ss = st.session_state

def init_state():
    if "sim" in ss:
        return
    ss.rng = random.Random(42)
    ss.profiles = make_profiles()
    ss.history = seed_history(ss.rng)
    ss.audit = deque(seed_audit(), maxlen=120)
    ss.sim = new_sim({"scenario": "assembly", "person": "ada", "hand": "R"})
    start_cycle(ss.sim, ss.profiles, ss.rng)
    ss.running = True
    ss.hist_ver = 1
    ss.audit_ver = 1
    ss.prof_ver = 1
    ss.cache = {}
    ss.last_wall = time.time()
    ss.report = None

def drain_events():
    sim = ss.sim
    for e in sim["events"]:
        if e["type"] == "result":
            r = e["payload"]
            r["id"] = len(ss.history) + 1
            ss.history.append(r)
            ss.hist_ver += 1
            ss.prof_ver += 1
            if r["drop"]:
                st.toast("Drop recorded — object released before contact", icon="⚠️")
        else:
            ss.audit.appendleft(e)
            ss.audit_ver += 1
    sim["events"].clear()

# ----------------------------------------------------------------------------- benchmark harness
def run_benchmark(params):
    ph = st.empty()
    bar = ph.progress(0.0, text="Benchmark · 0 / 100 handovers")
    bs = new_sim({"scenario": "assembly", "person": PERSON_ORDER[0], "hand": "R"})
    rngb = random.Random(4242)
    bp = dict(params)
    bp["gate"] = False
    results = []
    counts = {"replan": 0, "hes": 0, "limit": 0, "occ": 0}
    scs = list(SCENARIOS)
    steps, last_n = 0, -1
    while len(results) < 100 and steps < 240000:
        step(bs, bp, ss.profiles, rngb, DT)
        for e in bs["events"]:
            if e["type"] == "result":
                results.append(e["payload"])
                i = len(results)
                bs["cfg"] = {"scenario": scs[i % 3], "person": PERSON_ORDER[i % 3],
                             "hand": "R" if i % 2 else "L"}
            else:
                kd = e.get("kind")
                if kd in counts:
                    counts[kd] += 1
        bs["events"].clear()
        steps += 1
        if len(results) != last_n and len(results) % 5 == 0:
            last_n = len(results)
            bar.progress(len(results) / 100.0, text=f"Benchmark · {len(results)} / 100 handovers")
    ph.empty()
    ss.last_wall = time.time()
    if not results:
        st.toast("Benchmark produced no results", icon="⚠️")
        return
    errs = [r["err"] for r in results if r["err"] is not None]
    med = float(np.median(errs)) if errs else 999.0
    comp = 100.0 * sum(r["ok"] for r in results) / len(results)
    drop = 100.0 * sum(r["drop"] for r in results) / len(results)
    dur = float(np.mean([r["dur"] for r in results]))
    base = float(np.mean([r["base"] for r in results]))
    delta = 100.0 * (dur - base) / base
    per = {}
    for key in PERSON_ORDER:
        rr = [r for r in results if r["person"] == key]
        ee = [r["err"] for r in rr if r["err"] is not None]
        per[key] = {"n": len(rr), "med": float(np.median(ee)) if ee else 0.0,
                    "comp": 100.0 * sum(r["ok"] for r in rr) / max(1, len(rr))}
    checks = [med < 120.0, comp >= 95.0, drop < 2.0, delta <= -25.0]
    rep = {"n": len(results), "med": med, "comp": comp, "drop": drop, "dur": dur,
           "base": base, "delta": delta, "per": per, "counts": counts,
           "checks": checks, "met": int(sum(checks)), "ts": time.strftime("%H:%M:%S")}
    for r in results:
        r["id"] = len(ss.history) + 1
        ss.history.append(r)
    ss.hist_ver += 1
    ss.prof_ver += 1
    ss.audit_ver += 1
    ss.audit.appendleft({"agent": "Profile Learner",
                         "msg": f"Benchmark complete · {rep['met']}/4 targets met · {len(results)} handovers",
                         "why": "seeded synthetic set · ground truth from generator",
                         "conf": None, "level": "ok" if rep["met"] == 4 else "warn",
                         "kind": "info", "t": ss.sim["t"]})
    ss.report = rep
    st.toast(f"Benchmark complete — {rep['met']}/4 targets met", icon="✅" if rep["met"] == 4 else "⚠️")

# ----------------------------------------------------------------------------- scene rendering (SVG)
def trail_pts(dq, t, win=1.1):
    pts = [(X(x), Y(y)) for (tt, x, y) in dq if t - tt < win]
    return pts

def pts_str(pts):
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)

def obj_svg(ob):
    px_, py_ = X(ob["pos"][0]), Y(ob["pos"][1])
    deg = -math.degrees(ob["ang"])
    kind = ob["kind"]
    if kind == "screwdriver":
        body = ('<rect x="-30" y="-2" width="38" height="4" rx="1.5" fill="#94a3b8"/>'
                '<path d="M-30,-2 L-37,0 L-30,2 Z" fill="#cbd5e1"/>'
                '<rect x="8" y="-5.5" width="27" height="11" rx="4.5" fill="#fbbf24" stroke="#b45309" stroke-width="1"/>'
                '<path d="M13,-4 V4 M18,-4 V4 M23,-4 V4 M28,-4 V4" stroke="#b45309" stroke-width="1" opacity="0.55"/>')
    elif kind == "pcb":
        body = ('<rect x="-20" y="-13" width="40" height="26" rx="3" fill="#064e3b" stroke="#34d399" stroke-width="1.3"/>'
                '<rect x="-6" y="-5" width="12" height="10" fill="#0c1626" stroke="#22d3ee" stroke-width="0.9"/>'
                '<circle cx="-14" cy="-7" r="2" fill="#fbbf24"/><circle cx="-14" cy="7" r="2" fill="#fbbf24"/>'
                '<circle cx="14" cy="-7" r="2" fill="#fbbf24"/><circle cx="14" cy="7" r="2" fill="#fbbf24"/>'
                '<path d="M-12,0 H-6 M6,0 H12" stroke="#34d399" stroke-width="1" opacity="0.7"/>')
    else:
        body = ('<path d="M24,0 Q0,-7 -24,-2" stroke="#cbd5e1" stroke-width="2.6" fill="none" stroke-linecap="round"/>'
                '<path d="M24,0 Q0,7 -24,2" stroke="#94a3b8" stroke-width="2.6" fill="none" stroke-linecap="round"/>'
                '<circle cx="27" cy="-4" r="4" stroke="#94a3b8" stroke-width="2" fill="none"/>'
                '<circle cx="27" cy="4" r="4" stroke="#94a3b8" stroke-width="2" fill="none"/>')
    return f'<g transform="translate({px_:.1f},{py_:.1f}) rotate({deg:.1f})">{body}</g>'

def hand_glyph(hx, hy, dirx, diry, color, dashed=False, ghost=False):
    ang = math.atan2(diry, dirx)
    dash = ' stroke-dasharray="3 3"' if dashed else ""
    fill = f' fill="{color}"' if not ghost else f' fill="{color}" fill-opacity="0.14"'
    stroke = "" if not ghost else f' stroke="{color}" stroke-width="1.6"{dash}'
    r = 9 if not ghost else 10
    parts = [f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{r}"{fill}{stroke} opacity="0.95"/>']
    for da in (-0.45, 0.0, 0.45):
        a = ang + da
        x2 = hx + math.cos(a) * (r + 8)
        y2 = hy - math.sin(a) * (r + 8)
        x1 = hx + math.cos(a) * r * 0.7
        y1 = hy - math.sin(a) * r * 0.7
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                     f'stroke="{color}" stroke-width="2.6" stroke-linecap="round"{dash} opacity="0.9"/>')
    return "".join(parts)

def scene_svg(sim, params, person, running):
    t = sim["t"]
    ph = sim["phase"]
    hand, ee, pt = sim["hand"], sim["ee"], sim["pt"]
    hx, hy = X(hand[0]), Y(hand[1])
    ex, ey = X(ee[0]), Y(ee[1])
    ptx, pty = X(pt[0]), Y(pt[1])
    rex, rey, rwx, rwy = ik(RS[0], RS[1], ee[0], ee[1], RL1, RL2, 1)
    rex, rey, rwx, rwy = X(rex), Y(rey), X(rwx), Y(rwy)
    hex_, hey, hwx, hwy = ik(HS[0], HS[1], hand[0], hand[1], HL1, HL2, -1)
    hex_, hey, hwx, hwy = X(hex_), Y(hey), X(hwx), Y(hwy)
    gp, u = grip_point(ee)
    theta = math.atan2(u[1], u[0])
    gbx, gby = ee[0] + u[0] * 0.025, ee[1] + u[1] * 0.025
    op = sim["gopen"]
    fa, fb = theta + (0.22 + 0.55 * op), theta - (0.22 + 0.55 * op)
    f1x, f1y = X(gbx + 0.055 * math.cos(fa)), Y(gby + 0.055 * math.sin(fa))
    f2x, f2y = X(gbx + 0.055 * math.cos(fb)), Y(gby + 0.055 * math.sin(fb))
    rsx, rsy = X(RS[0]), Y(RS[1])
    hsx, hsy = X(HS[0]), Y(HS[1])
    P = []
    P.append(f'''<defs>
<linearGradient id="gBg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0b1526"/><stop offset="1" stop-color="#070d19"/></linearGradient>
<linearGradient id="gLink" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fcd34d"/><stop offset="1" stop-color="#b45309"/></linearGradient>
<linearGradient id="gPred" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#22d3ee"/><stop offset="1" stop-color="#f471b5"/></linearGradient>
<linearGradient id="gForce" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#fbbf24"/><stop offset="1" stop-color="#fb7185"/></linearGradient>
<linearGradient id="gCol" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1a2c49"/><stop offset="1" stop-color="#0c1626"/></linearGradient>
<pattern id="grid" width="50" height="50" patternUnits="userSpaceOnUse"><path d="M50 0H0V50" fill="none" stroke="#13233c" stroke-width="1"/></pattern>
<clipPath id="clipFloor"><rect x="0" y="0" width="800" height="452"/></clipPath>
<marker id="arr" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#f471b5"/></marker>
<filter id="fGlow" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="3.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
</defs>''')
    P.append('<rect x="0" y="0" width="800" height="520" fill="url(#gBg)"/>')
    P.append('<rect x="0" y="0" width="800" height="452" fill="url(#grid)" opacity="0.5"/>')
    for xm in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
        xx = X(xm)
        P.append(f'<line x1="{xx:.0f}" y1="452" x2="{xx:.0f}" y2="458" stroke="#223a5e" stroke-width="1.5"/>')
        if xm >= 0.6:
            P.append(f'<text x="{xx:.0f}" y="468" font-size="8" fill="#4d6584" text-anchor="middle" font-family="JetBrains Mono, monospace">{xm:.1f} m</text>')
    P.append('<line x1="0" y1="452" x2="800" y2="452" stroke="#223a5e" stroke-width="2"/>')
    P.append(f'<ellipse cx="{rsx:.0f}" cy="456" rx="62" ry="7" fill="#fbbf24" opacity="0.07"/>')
    P.append(f'<ellipse cx="{X(1.18):.0f}" cy="456" rx="55" ry="7" fill="#22d3ee" opacity="0.06"/>')
    arc_op = 0.4 if sim["capped"] else 0.15
    P.append(f'<circle cx="{rsx:.0f}" cy="{rsy:.0f}" r="240" fill="#fbbf24" fill-opacity="0.025" '
             f'stroke="#fbbf24" stroke-opacity="{arc_op}" stroke-width="1.5" stroke-dasharray="4 8" clip-path="url(#clipFloor)"/>')
    # trails
    if params["trails"]:
        hp = trail_pts(sim["hand_trail"], t)
        ep = trail_pts(sim["ee_trail"], t)
        if len(hp) > 3:
            mid = len(hp) // 2
            P.append(f'<polyline points="{pts_str(hp[:mid+1])}" fill="none" stroke="{CYAN}" stroke-width="2" opacity="0.12"/>')
            P.append(f'<polyline points="{pts_str(hp[mid:])}" fill="none" stroke="{CYAN}" stroke-width="2" opacity="0.32"/>')
        if len(ep) > 3:
            mid = len(ep) // 2
            P.append(f'<polyline points="{pts_str(ep[:mid+1])}" fill="none" stroke="{AMBER}" stroke-width="2" opacity="0.12"/>')
            P.append(f'<polyline points="{pts_str(ep[mid:])}" fill="none" stroke="{AMBER}" stroke-width="2" opacity="0.32"/>')
    # predicted path + ghost + countdown ring
    if params["ghost"] and ph == "reach" and sim["conf"] > 0.25:
        mx, my = (hx + ptx) / 2, (hy + pty) / 2
        bulge = 24 if sim["cfg"]["hand"] == "R" else -24
        dxl, dyl = ptx - hx, pty - hy
        ll = math.hypot(dxl, dyl) or 1.0
        cxq, cyq = mx - dyl / ll * bulge, my + dxl / ll * bulge
        dash = ' stroke-dasharray="7 5"'
        P.append(f'<path d="M{hx:.1f},{hy:.1f} Q{cxq:.1f},{cyq:.1f} {ptx:.1f},{pty:.1f}" fill="none" '
                 f'stroke="url(#gPred)" stroke-width="2.4"{dash} opacity="0.85" marker-end="url(#arr)"/>')
        P.append(hand_glyph(ptx, pty, HS[0] - pt[0], HS[1] - pt[1], MAG, dashed=True, ghost=True))
        frac = clamp(sim["eta"] / 1.2, 0.0, 1.0)
        C = 150.8
        ring_col = GRN if sim["eta"] < 0.15 else CYAN
        P.append(f'<circle cx="{ptx:.1f}" cy="{pty:.1f}" r="24" fill="none" stroke="{LINE}" stroke-width="4"/>')
        P.append(f'<circle cx="{ptx:.1f}" cy="{pty:.1f}" r="24" fill="none" stroke="{ring_col}" stroke-width="4" '
                 f'stroke-linecap="round" stroke-dasharray="{C*frac:.1f} {C:.1f}" '
                 f'transform="rotate(-90 {ptx:.1f} {pty:.1f})" filter="url(#fGlow)"/>')
        P.append(f'<text x="{ptx:.1f}" y="{pty-30:.1f}" font-size="7.5" fill="{MUT}" text-anchor="middle" font-family="JetBrains Mono, monospace" letter-spacing="2">ETA</text>')
        P.append(f'<text x="{ptx:.1f}" y="{pty+4:.1f}" font-size="12" fill="{ring_col}" text-anchor="middle" font-weight="700" font-family="JetBrains Mono, monospace">{sim["eta"]*1000:.0f}</text>')
        P.append(f'<text x="{ptx:.1f}" y="{pty+15:.1f}" font-size="7" fill="{MUT}" text-anchor="middle" font-family="JetBrains Mono, monospace">ms</text>')
        if sim["committed"]:
            P.append(f'<text x="{ptx:.1f}" y="{pty+40:.1f}" font-size="7.5" fill="{GRN}" text-anchor="middle" font-family="JetBrains Mono, monospace" letter-spacing="2">LOCKED</text>')
    if ph in ("reach", "contact"):
        etx, ety = X(sim["ee_target"][0]), Y(sim["ee_target"][1])
        P.append(f'<line x1="{ex:.1f}" y1="{ey:.1f}" x2="{etx:.1f}" y2="{ety:.1f}" stroke="{AMBER}" stroke-width="1.5" stroke-dasharray="2 5" opacity="0.4"/>')
    # human operator
    pc = person["color"]
    P.append(f'<path d="M{X(1.17):.0f} L{X(1.10):.0f},{Y(0.02):.0f}" stroke="#1a2a42" stroke-width="13" stroke-linecap="round"/>'.replace(f'M{X(1.17):.0f} L', f'M{X(1.17):.0f},{Y(0.24):.0f} L'))
    P.append(f'<path d="M{X(1.17):.0f},{Y(0.24):.0f} L{X(1.25):.0f},{Y(0.02):.0f}" stroke="#1a2a42" stroke-width="13" stroke-linecap="round"/>')
    P.append(f'<path d="M{X(1.20):.0f},{Y(0.73):.0f} Q{X(1.245):.0f},{Y(0.5):.0f} {X(1.17):.0f},{Y(0.24):.0f}" stroke="#22344f" stroke-width="26" stroke-linecap="round" fill="none"/>')
    P.append(f'<line x1="{X(1.195):.0f}" y1="{Y(0.66):.0f}" x2="{X(1.21):.0f}" y2="{Y(0.55):.0f}" stroke="{pc}" stroke-width="3" opacity="0.75" stroke-linecap="round"/>')
    P.append(f'<circle cx="{X(1.22):.0f}" cy="{Y(0.80):.0f}" r="33" fill="#22344f" stroke="#2e4568" stroke-width="2"/>')
    P.append(f'<path d="M{X(1.16):.0f},{Y(0.815):.0f} Q{X(1.22):.0f},{Y(0.85):.0f} {X(1.28):.0f},{Y(0.815):.0f}" stroke="{CYAN}" stroke-width="3" fill="none" opacity="0.8" stroke-linecap="round"/>')
    arm_dash = ' stroke-dasharray="6 5"' if sim["occ"] else ""
    arm_op = 0.5 if sim["occ"] else 1.0
    P.append(f'<line x1="{hsx:.1f}" y1="{hsy:.1f}" x2="{hex_:.1f}" y2="{hey:.1f}" stroke="#2e4568" stroke-width="11" stroke-linecap="round"{arm_dash} opacity="{arm_op}"/>')
    P.append(f'<line x1="{hex_:.1f}" y1="{hey:.1f}" x2="{hwx:.1f}" y2="{hwy:.1f}" stroke="#3a5578" stroke-width="8" stroke-linecap="round"{arm_dash} opacity="{arm_op}"/>')
    P.append(f'<circle cx="{hex_:.1f}" cy="{hey:.1f}" r="6" fill="#0c1626" stroke="#3a5578" stroke-width="2"/>')
    P.append(f'<circle cx="{hsx:.1f}" cy="{hsy:.1f}" r="8" fill="#0c1626" stroke="#2e4568" stroke-width="2.5"/>')
    hd = unit((sim["target"][0] - hand[0], sim["target"][1] - hand[1])) if ph == "reach" else unit((sim["start"][0] - hand[0], sim["start"][1] - hand[1]))
    P.append(hand_glyph(hx, hy, hd[0], hd[1], CYAN, dashed=sim["occ"]))
    if sim["occ"]:
        P.append(f'<rect x="{hx+12:.1f}" y="{hy-32:.1f}" width="152" height="18" rx="6" fill="#fbbf24" fill-opacity="0.12" stroke="#fbbf24" stroke-opacity="0.5"/>')
        P.append(f'<text x="{hx+20:.1f}" y="{hy-19:.1f}" font-size="8" fill="{AMBER}" font-family="JetBrains Mono, monospace">OCCLUDED · KALMAN COAST</text>')
    # robot arm
    led = RED if sim["estop"] else GRN
    P.append(f'<path d="M{rsx-38:.0f},{Y(0):.0f} L{rsx-26:.0f},{Y(0.07):.0f} L{rsx+26:.0f},{Y(0.07):.0f} L{rsx+38:.0f},{Y(0):.0f} Z" fill="#101d33" stroke="#223a5e" stroke-width="1.5"/>')
    P.append(f'<rect x="{rsx-13:.0f}" y="{rsy:.0f}" width="26" height="{Y(0.07)-rsy:.0f}" rx="6" fill="url(#gCol)" stroke="#223a5e" stroke-width="1.5"/>')
    P.append(f'<circle cx="{rsx:.0f}" cy="{Y(0.20):.0f}" r="4" fill="{led}" class="pulse" filter="url(#fGlow)"/>')
    P.append(f'<line x1="{rsx:.1f}" y1="{rsy:.1f}" x2="{rex:.1f}" y2="{rey:.1f}" stroke="url(#gLink)" stroke-width="15" stroke-linecap="round"/>')
    P.append(f'<line x1="{rex:.1f}" y1="{rey:.1f}" x2="{rwx:.1f}" y2="{rwy:.1f}" stroke="url(#gLink)" stroke-width="11" stroke-linecap="round"/>')
    P.append(f'<circle cx="{rsx:.1f}" cy="{rsy:.1f}" r="12" fill="#0c1626" stroke="{AMBER}" stroke-width="3"/>')
    P.append(f'<circle cx="{rsx:.1f}" cy="{rsy:.1f}" r="4" fill="{AMBER}"/>')
    P.append(f'<circle cx="{rex:.1f}" cy="{rey:.1f}" r="9" fill="#0c1626" stroke="{AMBER}" stroke-width="2.5"/>')
    P.append(f'<circle cx="{rwx:.1f}" cy="{rwy:.1f}" r="6" fill="#0c1626" stroke="{AMBER}" stroke-width="2"/>')
    if sim["capped"]:
        P.append(f'<circle cx="{rwx:.1f}" cy="{rwy:.1f}" r="18" fill="{AMBER}" opacity="0.14" class="pulse"/>')
        P.append(f'<rect x="{rwx-172:.1f}" y="{rwy-40:.1f}" width="158" height="18" rx="6" fill="#fbbf24" fill-opacity="0.12" stroke="#fbbf24" stroke-opacity="0.55"/>')
        P.append(f'<text x="{rwx-164:.1f}" y="{rwy-27:.1f}" font-size="8" fill="{AMBER}" font-family="JetBrains Mono, monospace">SPEED LIMITED {sim["esp"]:.2f} m/s</text>')
    gbx_s, gby_s = X(gbx), Y(gby)
    P.append(f'<line x1="{rwx:.1f}" y1="{rwy:.1f}" x2="{gbx_s:.1f}" y2="{gby_s:.1f}" stroke="#64748b" stroke-width="7" stroke-linecap="round"/>')
    P.append(f'<line x1="{gbx_s:.1f}" y1="{gby_s:.1f}" x2="{f1x:.1f}" y2="{f1y:.1f}" stroke="#cbd5e1" stroke-width="4.5" stroke-linecap="round"/>')
    P.append(f'<line x1="{gbx_s:.1f}" y1="{gby_s:.1f}" x2="{f2x:.1f}" y2="{f2y:.1f}" stroke="#cbd5e1" stroke-width="4.5" stroke-linecap="round"/>')
    P.append(obj_svg(sim["obj"]))
    # transient effects
    for f in sim["fx"]:
        age = t - f["t0"]
        fx_x, fx_y = X(f["x"]), Y(f["y"])
        if f["kind"] == "ok":
            rr = 12 + age * 85
            opac = max(0.0, 1.0 - age) * 0.85
            P.append(f'<circle cx="{fx_x:.1f}" cy="{fx_y:.1f}" r="{rr:.1f}" fill="none" stroke="{GRN}" stroke-width="3" opacity="{opac:.2f}"/>')
            P.append(f'<text x="{fx_x:.1f}" y="{fx_y-24-age*30:.1f}" font-size="11" fill="{GRN}" text-anchor="middle" font-weight="700" opacity="{opac:.2f}" font-family="JetBrains Mono, monospace">+1 HANDOVER</text>')
        else:
            opac = max(0.0, 1.0 - age) * 0.18
            P.append(f'<rect x="0" y="0" width="800" height="520" fill="{RED}" opacity="{opac:.2f}"/>')
            P.append(f'<text x="{fx_x:.1f}" y="{fx_y-20:.1f}" font-size="12" fill="{RED}" text-anchor="middle" font-weight="800" font-family="JetBrains Mono, monospace">DROP</text>')
    # force strip
    P.append(f'<rect x="56" y="462" width="212" height="46" rx="8" fill="{PANEL}" stroke="{LINE}"/>')
    P.append(f'<text x="66" y="476" font-size="7.5" fill="{MUT}" font-family="JetBrains Mono, monospace" letter-spacing="1.5">CONTACT FORCE</text>')
    fh = list(sim["fhist"])
    if len(fh) > 2:
        t0 = t - 2.5
        fp = [(66 + clamp((tt - t0) / 2.5, 0, 1) * 184, 502 - min(F, 6.0) / 6.0 * 24) for tt, F in fh if tt >= t0]
        if len(fp) > 1:
            P.append(f'<polyline points="{pts_str(fp)}" fill="none" stroke="url(#gForce)" stroke-width="2"/>')
    P.append(f'<line x1="66" y1="492.4" x2="250" y2="492.4" stroke="{RED}" stroke-width="1" stroke-dasharray="2 3" opacity="0.45"/>')
    P.append(f'<text x="258" y="478" font-size="11" fill="{AMBER}" text-anchor="end" font-weight="700" font-family="JetBrains Mono, monospace">{sim["force"]:.1f} N</text>')
    # readout
    eta_txt = f'{sim["eta"]*1000:4.0f}' if ph == "reach" else "   —"
    P.append(f'<text x="744" y="486" font-size="10.5" fill="{MUT}" text-anchor="end" font-family="JetBrains Mono, monospace">PROX {min(sim["prox"]*1000,999):4.0f} mm · ETA {eta_txt} ms · v {sim["esp"]:4.2f} m/s</text>')
    mode_txt = "GIVE" if sim["mode"] == "give" else "RECEIVE"
    P.append(f'<text x="744" y="502" font-size="9" fill="#67809f" text-anchor="end" font-family="JetBrains Mono, monospace">{esc(person["name"])} · {mode_txt} · {sim["cfg"]["hand"]} HAND</text>')
    # phase chip + clock
    if sim["estop"]:
        pinfo = ("E-STOP", "safety layer frozen", RED)
    elif ph == "idle":
        pinfo = ("STAGING", f"next handover in {max(0.0,sim['idle_left']):.1f}s", BLU)
    elif ph == "reach":
        if sim["hes_active"]:
            pinfo = ("SAFE WAIT", "human hesitation · holding", AMBER)
        elif sim["occ"]:
            pinfo = ("COASTING", "occluded · Kalman predict", AMBER)
        else:
            pinfo = ("PREDICTING", "intent + ETA online", CYAN)
    elif ph == "contact":
        pinfo = ("CONTACT", "force ramp · release armed", AMBER)
    elif ph == "approval":
        pinfo = ("APPROVAL GATE", "awaiting operator", MAG)
    elif ph == "transfer":
        pinfo = ("TRANSFER", "impedance release", GRN)
    elif ph == "retract":
        pinfo = ("RETRACT", "returning home", BLU)
    else:
        pinfo = ("DROP", "early release detected", RED)
    P.append(f'<rect x="56" y="14" width="300" height="36" rx="9" fill="{PANEL}" fill-opacity="0.94" stroke="{LINE}"/>')
    P.append(f'<circle cx="74" cy="32" r="5" fill="{pinfo[2]}" class="pulse"/>')
    P.append(f'<text x="88" y="29" font-size="11.5" fill="{INK}" font-weight="700" font-family="Space Grotesk, sans-serif" letter-spacing="1">{pinfo[0]}</text>')
    P.append(f'<text x="88" y="42" font-size="8.5" fill="{MUT}" font-family="JetBrains Mono, monospace">{pinfo[1]}</text>')
    P.append(f'<text x="744" y="30" font-size="10.5" fill="{MUT}" text-anchor="end" font-family="JetBrains Mono, monospace">t {t:7.2f} s · cycle {sim["cycle"]:03d}</text>')
    if not running:
        P.append(f'<rect x="352" y="60" width="96" height="26" rx="8" fill="{PANEL}" stroke="{LINE}"/>')
        P.append(f'<text x="400" y="77" font-size="10" fill="{AMBER}" text-anchor="middle" font-weight="700" font-family="JetBrains Mono, monospace" letter-spacing="2">PAUSED</text>')
    if sim["estop"]:
        P.append(f'<rect x="0" y="0" width="800" height="520" fill="{RED}" opacity="0.07"/>')
        P.append(f'<rect x="290" y="228" width="220" height="52" rx="10" fill="{PANEL}" stroke="{RED}" stroke-width="2"/>')
        P.append(f'<text x="400" y="250" font-size="14" fill="{RED}" text-anchor="middle" font-weight="800" font-family="Space Grotesk, sans-serif" letter-spacing="2" class="pulse">EMERGENCY STOP</text>')
        P.append(f'<text x="400" y="268" font-size="8" fill="{MUT}" text-anchor="middle" font-family="JetBrains Mono, monospace">arm frozen · limits independent of model</text>')
    return ('<svg viewBox="0 0 800 520" width="100%" xmlns="http://www.w3.org/2000/svg" '
            'style="display:block;border-radius:14px;border:1px solid #1d3050;background:#0a1424">'
            + "".join(P) + "</svg>")

# ----------------------------------------------------------------------------- HTML panels
def spark(vals, color, w=110, hh=30):
    vals = [v for v in vals if v is not None][-24:]
    if len(vals) < 2:
        return ""
    mn, mx = min(vals), max(vals)
    rng = (mx - mn) or 1.0
    pts = " ".join(f"{i/(len(vals)-1)*w:.1f},{hh-3-(v-mn)/rng*(hh-8):.1f}" for i, v in enumerate(vals))
    return (f'<svg class="spark" viewBox="0 0 {w} {hh}" preserveAspectRatio="none">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/></svg>')

def roll_rate(vals, w=10):
    out = []
    for i in range(len(vals)):
        seg = vals[max(0, i - w + 1):i + 1]
        out.append(100.0 * sum(seg) / len(seg))
    return out[-24:]

def kpi_html(history):
    n = len(history)
    errs = [r["err"] for r in history if r["err"] is not None]
    med = float(np.median(errs)) if errs else 0.0
    ok_n = sum(r["ok"] for r in history)
    drop_n = sum(r["drop"] for r in history)
    comp = 100.0 * ok_n / max(1, n)
    drop = 100.0 * drop_n / max(1, n)
    last = history[-40:]
    dur = float(np.mean([r["dur"] for r in last])) if last else 0.0
    base = float(np.mean([r["base"] for r in last])) if last else 1.0
    delta = 100.0 * (dur - base) / base if base else 0.0
    tiles = [
        ("ARRIVAL-TIME ERROR", f"{med:.0f}", "ms", f"median of {len(errs)} handovers", "target &lt; 120 ms", med < 120.0, CYAN, errs),
        ("COMPLETION RATE", f"{comp:.1f}", "%", f"{ok_n}/{n} completed", "target ≥ 95%", comp >= 95.0, GRN, roll_rate([1 if r["ok"] else 0 for r in history])),
        ("DROP RATE", f"{drop:.1f}", "%", f"{drop_n} dropped", "target &lt; 2%", drop < 2.0, RED, roll_rate([1 if r["drop"] else 0 for r in history])),
        ("HANDOVER DURATION", f"{dur:.2f}", "s", f"{delta:+.0f}% vs fixed-pose", "target ≤ −25%", delta <= -25.0, AMBER, [r["dur"] for r in last]),
    ]
    cards = []
    for label, val, unit_, sub, target, ok, color, sv in tiles:
        pill = "pass" if ok else "miss"
        stat = "PASS" if ok else "MISS"
        cards.append(
            f'<div class="kpi" style="--acc:{color}">'
            f'<div class="kpi-l">{label}</div>'
            f'<div class="kpi-v">{val}<span class="kpi-u"> {unit_}</span></div>'
            f'<div class="kpi-s">{sub}</div>'
            f'<div class="kpi-t"><span>{target}</span><span class="pill {pill}">{stat}</span></div>'
            f'{spark(sv, color)}</div>')
    return '<div class="kpi-grid">' + "".join(cards) + "</div>"

def steps_html(sim):
    ph = sim["phase"]
    res = sim["result"]
    recent = res is not None and sim["t"] - sim["result_t"] < 1.4
    states = [
        "done" if sim["cycle"] > 0 else "act",
        "act" if ph == "reach" else ("done" if sim["arrival_t"] else "todo"),
        "act" if ph == "reach" and sim["prog"] > 0.25 else ("done" if sim["arrival_t"] else "todo"),
        "act" if ph in ("contact", "transfer", "approval") else ("done" if recent and res["ok"] else "todo"),
        "act" if sim["hes_active"] or ph == "approval" or sim["capped"] else ("done" if sim["hes_count"] > 0 or sim["limit_count"] > 0 else "todo"),
        "act" if recent else "todo",
    ]
    labels = ["1 · Spawn", "2 · Reach + predict", "3 · Adapt online", "4 · Timed release", "5 · Safe wait", "6 · Metrics"]
    chips = "".join(f'<span class="step {s}">{l}</span>' for s, l in zip(states, labels))
    return f'<div class="steps">{chips}</div>'

def tele_html(sim, person):
    ph = sim["phase"]
    eta_v = f'{sim["eta"]*1000:.0f} ms' if ph == "reach" else "—"
    eta_f = clamp(sim["eta"] / 1.2, 0, 1) if ph == "reach" else 0.0
    rows = [
        ("ETA", eta_v, eta_f, CYAN),
        ("CONFIDENCE", f'{sim["conf"]*100:.0f}%', sim["conf"], MAG),
        ("FORCE", f'{sim["force"]:.1f} N', clamp(sim["force"] / 6.0, 0, 1), AMBER),
        ("PROXIMITY", f'{min(sim["prox"]*1000,999):.0f} mm', clamp(1.0 - sim["prox"] / 0.12, 0, 1), GRN),
        ("EE SPEED", f'{sim["esp"]:.2f} m/s', clamp(sim["esp"], 0, 1), AMBER if sim["capped"] else BLU),
    ]
    body = []
    for label, val, frac, color in rows:
        body.append(f'<div class="tr-row"><span class="tr-l">{label}</span>'
                    f'<span class="tr-bar"><span class="tr-fill" style="width:{frac*100:.0f}%;background:{color}"></span></span>'
                    f'<span class="tr-v">{val}</span></div>')
    mode = "GIVE" if sim["mode"] == "give" else "RECEIVE"
    mc = AMBER if mode == "GIVE" else CYAN
    last = ""
    r = sim["result"]
    if r:
        st_txt = "OK" if r["ok"] else ("DROP" if r["drop"] else "ABORT")
        st_col = GRN if r["ok"] else RED
        err_txt = f'{r["err"]:.0f} ms' if r["err"] is not None else "—"
        last = (f'<div class="p-stats" style="margin-top:8px;padding-top:8px;border-top:1px dashed #16263f">'
                f'last · err {err_txt} · {r["dur"]:.2f} s · <span style="color:{st_col}">{st_txt}</span></div>')
    cap = '<span class="pill miss" style="margin-left:6px">LIMITED</span>' if sim["capped"] else ""
    return (f'<div class="hh-card"><div class="card-h">LIVE TELEMETRY'
            f'<span><span class="pill" style="background:rgba(34,211,238,.1);color:{mc};border:1px solid {mc}55">{mode}</span>{cap}</span></div>'
            + "".join(body) + last + "</div>")

def pipe_html(sim, person):
    ph = sim["phase"]
    t = sim["t"]
    if sim["occ"]:
        tracker = ("COAST", AMBER, "Kalman propagation", 0.35)
    elif ph == "reach":
        tracker = ("TRACKING", CYAN, "21 landmarks · 30 fps", 0.95)
    else:
        tracker = ("IDLE", MUT, "stream armed", 0.2)
    if ph == "reach":
        if sim["hes_active"]:
            intent = ("HESITATION", AMBER, f'ETA {sim["eta"]*1000:.0f} ms', sim["conf"])
        elif sim["committed"]:
            intent = ("LOCKED", GRN, f'ETA {sim["eta"]*1000:.0f} ms', sim["conf"])
        else:
            intent = ("FORECAST", CYAN, f'ETA {sim["eta"]*1000:.0f} ms', sim["conf"])
    else:
        intent = ("STANDBY", MUT, "prior cached", 0.3)
    if ph in ("reach", "contact"):
        dmm = dist(sim["ee"], sim["ee_target"]) * 1000
        adapter = ("ADAPTING", AMBER, f'Δ {dmm:.0f} mm', clamp(1 - dmm / 500, 0, 1))
    elif ph == "retract":
        adapter = ("RETURN", BLU, "min-jerk home", 0.6)
    else:
        adapter = ("READY", MUT, "DMP blended", 0.3)
    if ph == "contact":
        release = ("ARMED", AMBER, f'F {sim["force"]:.1f} N', clamp(sim["force"] / 6, 0, 1))
    elif ph == "transfer":
        release = ("RELEASE", GRN, "impedance rule", 0.95)
    elif ph == "approval":
        release = ("GATED", MAG, "human gate", 0.5)
    else:
        release = ("IDLE", MUT, "F ≥ 2.4 N / 60 ms", 0.15)
    if sim["estop"]:
        safety = ("E-STOP", RED, "arm frozen", 1.0)
    elif sim["capped"]:
        safety = ("LIMITING", AMBER, f'cap engaged ×{sim["limit_count"]}', 0.8)
    else:
        safety = ("ARMED", GRN, "hard limits OK", 0.9)
    if t - sim["learn_flash"] < 1.2:
        learner = ("LEARNING", GRN, f'bias {person["bias"]:+.0f} ms', 0.9)
    else:
        learner = ("READY", VIOLET, f'bias {person["bias"]:+.0f} ms', clamp(1 - abs(person["bias"]) / 120, 0, 1))
    rows = [("Hand Tracker", tracker), ("Intent Predictor", intent), ("Trajectory Adapter", adapter),
            ("Release Controller", release), ("Safety Monitor", safety), ("Profile Learner", learner)]
    body = []
    for name, (stt, col, sub, frac) in rows:
        body.append(f'<div class="pp-row"><span class="pp-dot pulse" style="background:{col}"></span>'
                    f'<span class="pp-name">{name}</span>'
                    f'<span class="pp-st" style="color:{col};background:{col}18;border:1px solid {col}44">{stt}</span>'
                    f'<span class="pp-sub">{esc(sub)}</span></div>')
    return ('<div class="hh-card"><div class="card-h">AGENT PIPELINE<span>typed I/O · audit on</span></div>'
            + "".join(body) + "</div>")

def log_html(audit):
    rows = []
    for e in list(audit)[:16]:
        col = AGENT_COLORS.get(e["agent"], MUT)
        tt = f't={e["t"]:7.2f}' if e.get("t") is not None else " pre-run"
        conf = f'{e["conf"]:.2f}' if e.get("conf") is not None else ""
        why = esc(e.get("why") or "")
        rows.append(f'<div class="lr lv-{e["level"]}" title="{why}">'
                    f'<span class="lt">{tt}</span><span class="ld" style="background:{col}"></span>'
                    f'<span class="la">{esc(e["agent"])}</span>'
                    f'<span class="lm">{esc(e["msg"])}</span><span class="lc">{conf}</span></div>')
    return ('<div class="hh-card"><div class="card-h">AUDIT LOG · EVIDENCE + RATIONALE'
            '<span>hover a row for rationale</span></div><div class="log-wrap">'
            + "".join(rows) + "</div></div>")

def prof_html(profiles, active):
    cards = []
    for key in PERSON_ORDER:
        p = profiles[key]
        initials = "".join(w[0] for w in p["name"].replace("Dr. ", "").split()[:2])
        act = " active" if key == active else ""
        border = f'border-color:{p["color"]};' if key == active else ""
        chip = '<span class="pill pass" style="margin-left:6px">ACTIVE</span>' if key == active else ""
        cards.append(
            f'<div class="prof{act}" style="--pc:{p["color"]};{border}">'
            f'<div class="avatar" style="background:{p["color"]}">{esc(initials)}</div>'
            f'<div style="flex:1"><div class="p-name">{esc(p["name"])}{chip}</div>'
            f'<div class="p-role">{esc(p["role"])}</div>'
            f'<div class="p-stats">{p["n"]} handovers · bias {p["bias"]:+.0f} ms · ema {p["ema"]:.0f} ms · T {p["T"]:.2f} s</div></div>'
            f'{spark(list(p["spark"]), p["color"], 84, 26)}</div>')
    return ('<div class="hh-card"><div class="card-h">PER-PERSON TIMING PROFILES'
            '<span>consent-based · on-device</span></div>' + "".join(cards) + "</div>")

def report_html(rep, profiles):
    labels = ["Arrival-time error (median)", "Handover completion", "Drops", "Duration vs fixed-pose"]
    targets = ["&lt; 120 ms", "≥ 95%", "&lt; 2%", "≤ −25%"]
    vals = [f'{rep["med"]:.0f} ms', f'{rep["comp"]:.1f}%', f'{rep["drop"]:.1f}%', f'{rep["delta"]:+.1f}%']
    rows = []
    for l, tg, v, ok in zip(labels, targets, vals, rep["checks"]):
        pill = "pass" if ok else "miss"
        stat = "PASS" if ok else "MISS"
        rows.append(f"<tr><td>{l}</td><td>{tg}</td><td>{v}</td>"
                    f'<td><span class="pill {pill}">{stat}</span></td></tr>')
    met = rep["met"]
    hcol = GRN if met == 4 else AMBER
    per = []
    for key in PERSON_ORDER:
        pp = rep["per"][key]
        per.append(f'<span class="rc">{esc(profiles[key]["name"])} · {pp["n"]}× · median {pp["med"]:.0f} ms · {pp["comp"]:.0f}%</span>')
    c = rep["counts"]
    return (f'<div class="hh-card"><div class="card-h">BENCHMARK REPORT · {rep["n"]} SEEDED HANDOVERS · {rep["ts"]}'
            f'<span class="pill" style="color:{hcol};background:{hcol}18;border:1px solid {hcol}55">{met}/4 TARGETS MET</span></div>'
            f'<table class="rep-table"><tr><th>METRIC</th><th>TARGET</th><th>RESULT</th><th>STATUS</th></tr>'
            + "".join(rows) + "</table>"
            f'<div class="rep-counts"><span class="rc">replans {c["replan"]}</span>'
            f'<span class="rc">hesitations absorbed {c["hes"]}</span>'
            f'<span class="rc">speed-limit engagements {c["limit"]}</span>'
            f'<span class="rc">occlusion windows {c["occ"]}</span>'
            f'<span class="rc">predictive {rep["dur"]:.2f} s vs baseline {rep["base"]:.2f} s</span></div>'
            f'<div class="rep-counts">' + "".join(per) + "</div>"
            f'<div class="p-stats" style="margin-top:8px">seeded synthetic set · ground truth from the min-jerk generator · results appended to live KPIs</div></div>')

def masthead_html(running, estop, n):
    if estop:
        live = '<span class="chip chip-estop"><span class="dot"></span>E-STOP</span>'
    elif running:
        live = '<span class="chip chip-live"><span class="dot"></span>LIVE · 100 Hz</span>'
    else:
        live = '<span class="chip chip-paused"><span class="dot"></span>PAUSED</span>'
    logo = ('<svg width="46" height="46" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">'
            '<defs><linearGradient id="lg1" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="0" stop-color="#22d3ee"/><stop offset="1" stop-color="#f471b5"/></linearGradient></defs>'
            '<circle cx="20" cy="20" r="17" fill="none" stroke="url(#lg1)" stroke-width="2" stroke-dasharray="60 12" stroke-linecap="round"/>'
            '<path d="M8 25 Q13 12 20 20" stroke="#22d3ee" stroke-width="3" fill="none" stroke-linecap="round"/>'
            '<path d="M32 15 Q27 28 20 20" stroke="#fbbf24" stroke-width="3" fill="none" stroke-linecap="round"/>'
            '<circle cx="20" cy="20" r="3.2" fill="#f471b5"/></svg>')
    return (f'<div class="hh-mast"><div style="display:flex;gap:14px;align-items:center">{logo}'
            f'<div><div class="hh-title">HandoverHarmony</div>'
            f'<div class="hh-sub">Predictive human-to-robot handover · intent + timing aware · B-01 <span style="font-family:\'JetBrains Mono\',monospace">handoverharmony</span></div></div></div>'
            f'<div class="chipset">{live}<span class="chip">CPU-only · no keys</span>'
            f'<span class="chip">seed 42 · S-0042</span><span class="chip">{n} handovers</span></div></div>')

def build_figs(history):
    h = history[-30:]
    ids = [r["id"] for r in h]
    errs = [r["err"] for r in h]
    cols = [MAG if (e is not None and e > 120) else CYAN for e in errs]
    f1 = go.Figure()
    f1.add_trace(go.Scatter(x=ids, y=errs, mode="lines+markers",
                            line=dict(color=CYAN, width=2), connectgaps=False,
                            marker=dict(color=cols, size=7, line=dict(color=PANEL, width=1)),
                            hovertemplate="#%{x} · %{y:.0f} ms<extra></extra>"))
    f1.add_hline(y=120, line_dash="dash", line_color=RED, line_width=1.5,
                 annotation_text="target 120 ms", annotation_position="top right",
                 annotation_font=dict(color=RED, size=10))
    f1.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                     font=dict(family="JetBrains Mono", color=MUT, size=10),
                     margin=dict(l=44, r=12, t=36, b=28), height=252, showlegend=False,
                     title=dict(text="ARRIVAL-TIME ERROR (ms)", x=0.01,
                                font=dict(size=12, color=INK, family="Space Grotesk")),
                     xaxis=dict(gridcolor="#14243c", zeroline=False),
                     yaxis=dict(gridcolor="#14243c", zeroline=False, rangemode="tozero"),
                     hoverlabel=dict(bgcolor=PANEL, font=dict(family="JetBrains Mono", size=11)))
    h2 = history[-14:]
    f2 = go.Figure()
    f2.add_trace(go.Bar(x=[r["id"] for r in h2], y=[r["dur"] for r in h2], name="Predictive",
                        marker_color=AMBER, marker_line_width=0,
                        hovertemplate="#%{x} · %{y:.2f} s<extra>predictive</extra>"))
    f2.add_trace(go.Bar(x=[r["id"] for r in h2], y=[r["base"] for r in h2], name="Fixed-pose",
                        marker_color=SLATE, marker_line_width=0,
                        hovertemplate="#%{x} · %{y:.2f} s<extra>fixed-pose</extra>"))
    f2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                     font=dict(family="JetBrains Mono", color=MUT, size=10),
                     margin=dict(l=44, r=12, t=36, b=28), height=252, barmode="group", bargap=0.35,
                     title=dict(text="HANDOVER DURATION (s) · PREDICTIVE VS FIXED-POSE", x=0.01,
                                font=dict(size=12, color=INK, family="Space Grotesk")),
                     legend=dict(orientation="h", y=1.14, x=0, font=dict(size=10)),
                     xaxis=dict(gridcolor="#14243c", zeroline=False),
                     yaxis=dict(gridcolor="#14243c", zeroline=False),
                     hoverlabel=dict(bgcolor=PANEL, font=dict(family="JetBrains Mono", size=11)))
    return f1, f2

def render_static(kpi_ph, c1_ph, c2_ph, log_ph, prof_ph):
    c = ss.cache
    if c.get("hver") != ss.hist_ver:
        c["kpi"] = kpi_html(ss.history)
        c["f1"], c["f2"] = build_figs(ss.history)
        c["hver"] = ss.hist_ver
    if c.get("aver") != ss.audit_ver:
        c["log"] = log_html(ss.audit)
        c["aver"] = ss.audit_ver
    if c.get("pver") != ss.prof_ver:
        c["prof"] = prof_html(ss.profiles, ss.sim["cfg"]["person"])
        c["pver"] = ss.prof_ver
    kpi_ph.markdown(c["kpi"], unsafe_allow_html=True)
    schart(c1_ph, c["f1"])
    schart(c2_ph, c["f2"])
    log_ph.markdown(c["log"], unsafe_allow_html=True)
    prof_ph.markdown(c["prof"], unsafe_allow_html=True)

# ----------------------------------------------------------------------------- visual language (CSS)
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
html, body, [data-testid="stAppViewContainer"] { font-family:'Space Grotesk', ui-sans-serif, system-ui, sans-serif; color:#ece7db; }
[data-testid="stAppViewContainer"] {
  background:
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='120' height='120' filter='url(%23n)' opacity='0.045'/%3E%3C/svg%3E"),
    radial-gradient(1100px 750px at 88% -10%, rgba(34,211,238,.09), transparent 60%),
    radial-gradient(950px 700px at -8% 108%, rgba(244,113,181,.08), transparent 55%),
    radial-gradient(700px 500px at 55% 115%, rgba(251,191,36,.05), transparent 60%),
    linear-gradient(180deg, #070d1a 0%, #060b16 100%);
}
[data-testid="stMainBlockContainer"], section[data-testid="stMain"] .block-container { padding:1.1rem 2rem 3rem; max-width:1460px; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility:hidden; height:0; }
header[data-testid="stHeader"] { background:transparent; }
[data-testid="stMarkdownContainer"] p { margin:0; }
* { scrollbar-width:thin; scrollbar-color:#1f4b63 #0a1424; }
*::-webkit-scrollbar { width:10px; height:10px; }
*::-webkit-scrollbar-track { background:#0a1424; }
*::-webkit-scrollbar-thumb { background:linear-gradient(180deg,#0e7490,#a21caf); border-radius:8px; border:2px solid #0a1424; }
*::-webkit-scrollbar-thumb:hover { background:linear-gradient(180deg,#22d3ee,#f471b5); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0a1424,#070f1d); border-right:1px solid #13233c; min-width:300px; max-width:330px; }
[data-testid="stSidebar"] p { color:#c7d3e6; }
[data-testid="stWidgetLabel"] p { color:#8aa2c0 !important; font-size:.78rem !important; letter-spacing:.02em; }
[data-testid="stSlider"] [role="slider"] { background-color:#22d3ee !important; border-color:#22d3ee !important; box-shadow:0 0 10px rgba(34,211,238,.55); }
[data-testid="stThumbValue"] { color:#22d3ee !important; font-family:'JetBrains Mono', monospace !important; }
[data-testid="stToggle"] [role="switch"][aria-checked="true"] { background:linear-gradient(90deg,#0891b2,#22d3ee) !important; }
[data-baseweb="select"] > div { background-color:#101d33 !important; border-color:#223a5e !important; color:#ece7db !important; border-radius:10px !important; }
[data-baseweb="popover"] ul { background-color:#0c1626 !important; border:1px solid #1d3050 !important; }
[data-baseweb="popover"] li { color:#ece7db !important; }
[data-baseweb="popover"] li:hover { background-color:#13233c !important; }
[data-testid="stRadio"] label p { color:#ece7db; font-size:.85rem; }
[data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button {
  background:#101d33 !important; border:1px solid #223a5e !important; color:#dbe6f5 !important;
  border-radius:10px !important; font-weight:600 !important; transition:all .18s ease !important; }
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover {
  border-color:#22d3ee !important; color:#22d3ee !important; box-shadow:0 0 14px rgba(34,211,238,.2); transform:translateY(-1px); }
[data-testid="stBaseButton-primary"] { background:linear-gradient(90deg,#0891b2,#2563eb) !important; border:none !important;
  color:#fff !important; font-weight:700 !important; border-radius:10px !important; box-shadow:0 4px 18px rgba(37,99,235,.35); }
[data-testid="stBaseButton-primary"]:hover { filter:brightness(1.15); box-shadow:0 6px 22px rgba(34,211,238,.4); }
.st-key-estop button { background:linear-gradient(90deg,#be123c,#f43f5e) !important; color:#fff !important; border:none !important;
  font-weight:800 !important; letter-spacing:.08em !important; border-radius:10px !important; box-shadow:0 4px 20px rgba(244,63,94,.4); }
.st-key-estop button:hover { filter:brightness(1.15); }
.st-key-estoprel button { background:linear-gradient(90deg,#059669,#34d399) !important; color:#04121c !important; border:none !important;
  font-weight:800 !important; letter-spacing:.06em !important; border-radius:10px !important; }
.st-key-appr { background:linear-gradient(120deg,rgba(251,191,36,.10),rgba(244,113,181,.08)); border:1px solid rgba(251,191,36,.45);
  border-radius:14px; padding:14px 16px; margin:6px 0 12px; }
.st-key-estopban { background:rgba(244,63,94,.10); border:1px solid rgba(244,63,94,.5); border-radius:14px; padding:14px 16px; margin:6px 0 12px; }
[data-testid="stProgress"] > div > div > div { background-image:linear-gradient(90deg,#22d3ee,#f471b5) !important; }
@keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.35; } }
@keyframes fadein { from { opacity:0; transform:translateY(-3px); } to { opacity:1; transform:none; } }
.pulse { animation:pulse 1.5s ease-in-out infinite; }
.hh-mast { display:flex; justify-content:space-between; align-items:flex-end; gap:14px; flex-wrap:wrap; margin-bottom:12px; }
.hh-title { font-size:1.9rem; font-weight:700; letter-spacing:-.02em; line-height:1.1;
  background:linear-gradient(90deg,#22d3ee,#f471b5 55%,#fbbf24); -webkit-background-clip:text; background-clip:text; color:transparent; }
.hh-sub { font-size:.76rem; color:#8aa2c0; margin-top:2px; }
.chipset { display:flex; gap:6px; flex-wrap:wrap; }
.chip { font-family:'JetBrains Mono', monospace; font-size:.64rem; color:#8aa2c0; background:#0c1626; border:1px solid #1d3050;
  padding:5px 10px; border-radius:99px; display:inline-flex; align-items:center; gap:6px; }
.chip .dot { width:7px; height:7px; border-radius:50%; }
.chip-live { color:#34d399; border-color:rgba(52,211,153,.4); } .chip-live .dot { background:#34d399; animation:pulse 1.4s infinite; }
.chip-paused { color:#fbbf24; border-color:rgba(251,191,36,.4); } .chip-paused .dot { background:#fbbf24; }
.chip-estop { color:#fb7185; border-color:rgba(251,113,133,.5); } .chip-estop .dot { background:#fb7185; animation:pulse .8s infinite; }
.b-title { font-weight:800; font-size:.85rem; letter-spacing:.06em; margin-bottom:4px; }
.b-appr .b-title { color:#fbbf24; } .b-estop .b-title { color:#fb7185; }
.b-body { font-size:.72rem; color:#c7d3e6; line-height:1.5; margin-bottom:8px; }
.hh-card { background:linear-gradient(165deg,#0e1a2e,#0b1424); border:1px solid #1d3050; border-radius:14px; padding:12px 14px; margin-bottom:12px; }
.card-h { font-size:.66rem; letter-spacing:.16em; color:#8aa2c0; font-weight:700; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
.card-h span { color:#67809f; font-weight:500; letter-spacing:.02em; }
.steps { display:flex; gap:6px; flex-wrap:wrap; margin:8px 0 10px; }
.step { font-size:.66rem; font-family:'JetBrains Mono', monospace; padding:4px 9px; border-radius:99px; border:1px solid #1d3050; color:#67809f; background:#0c1626; }
.step.act { color:#22d3ee; border-color:rgba(34,211,238,.5); background:rgba(34,211,238,.08); animation:pulse 1.6s infinite; }
.step.done { color:#34d399; border-color:rgba(52,211,153,.35); }
.kpi-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:4px 0 12px; }
.kpi { background:linear-gradient(165deg,#0f1c31,#0b1424); border:1px solid #1d3050; border-top:2px solid var(--acc);
  border-radius:14px; padding:12px 14px; position:relative; overflow:hidden; }
.kpi::after { content:""; position:absolute; right:-30px; top:-30px; width:90px; height:90px; border-radius:50%; background:var(--acc); opacity:.07; }
.kpi-l { font-size:.64rem; letter-spacing:.14em; color:#8aa2c0; font-weight:600; }
.kpi-v { font-family:'JetBrains Mono', monospace; font-size:1.7rem; color:#ece7db; font-weight:700; margin-top:2px; }
.kpi-u { font-size:.85rem; color:#8aa2c0; }
.kpi-s { font-size:.66rem; color:#8aa2c0; font-family:'JetBrains Mono', monospace; margin:1px 0 4px; }
.kpi-t { display:flex; justify-content:space-between; align-items:center; font-size:.62rem; color:#67809f; gap:6px; }
.pill { padding:2px 8px; border-radius:99px; font-weight:700; font-size:.58rem; letter-spacing:.08em; white-space:nowrap; }
.pass { background:rgba(52,211,153,.15); color:#34d399; border:1px solid rgba(52,211,153,.4); }
.miss { background:rgba(251,113,133,.15); color:#fb7185; border:1px solid rgba(251,113,133,.4); }
.spark { display:block; margin-top:6px; width:100%; height:30px; }
.tr-row { display:flex; align-items:center; gap:8px; margin:8px 0; }
.tr-l { width:82px; font-size:.62rem; letter-spacing:.08em; color:#8aa2c0; }
.tr-v { width:76px; text-align:right; font-family:'JetBrains Mono', monospace; font-size:.78rem; color:#ece7db; }
.tr-bar { flex:1; height:6px; background:#13233c; border-radius:99px; overflow:hidden; display:block; }
.tr-fill { height:100%; border-radius:99px; display:block; transition:width .12s linear; }
.pp-row { display:flex; align-items:center; gap:8px; padding:7px 0; border-bottom:1px dashed #16263f; }
.pp-row:last-child { border-bottom:none; }
.pp-dot { width:8px; height:8px; border-radius:50%; flex:none; }
.pp-name { font-size:.7rem; color:#dbe6f5; font-weight:600; width:116px; flex:none; }
.pp-st { font-size:.56rem; font-family:'JetBrains Mono', monospace; padding:2px 7px; border-radius:99px; flex:none; }
.pp-sub { font-size:.6rem; color:#67809f; font-family:'JetBrains Mono', monospace; flex:1; text-align:right; }
.log-wrap { max-height:430px; overflow-y:auto; padding-right:4px; }
.lr { display:flex; gap:7px; align-items:baseline; padding:5px 8px; border-left:2px solid transparent; border-radius:6px;
  margin:2px 0; background:rgba(15,28,49,.5); animation:fadein .4s ease; }
.lv-info { border-left-color:#60a5fa; } .lv-ok { border-left-color:#34d399; }
.lv-warn { border-left-color:#fbbf24; } .lv-danger { border-left-color:#fb7185; }
.lt { font-family:'JetBrains Mono', monospace; font-size:.58rem; color:#67809f; min-width:64px; flex:none; }
.ld { width:6px; height:6px; border-radius:50%; flex:none; position:relative; top:-1px; }
.la { font-size:.6rem; color:#8aa2c0; min-width:102px; flex:none; font-weight:600; }
.lm { font-size:.68rem; color:#dbe6f5; flex:1; }
.lc { font-family:'JetBrains Mono', monospace; font-size:.58rem; color:#f471b5; flex:none; }
.prof { display:flex; gap:10px; align-items:center; padding:10px; border:1px solid #1d3050; border-radius:12px; margin:8px 0;
  background:linear-gradient(160deg,#0f1c31,#0b1424); }
.prof.active { box-shadow:0 0 16px rgba(34,211,238,.12); }
.avatar { width:40px; height:40px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  font-weight:800; font-size:.8rem; color:#06121f; flex:none; }
.p-name { font-size:.76rem; font-weight:700; color:#ece7db; }
.p-role { font-size:.6rem; color:#8aa2c0; }
.p-stats { font-family:'JetBrains Mono', monospace; font-size:.6rem; color:#8aa2c0; margin-top:3px; }
.rep-table { width:100%; border-collapse:collapse; font-size:.72rem; }
.rep-table th { color:#8aa2c0; text-align:left; font-size:.6rem; letter-spacing:.1em; padding:6px 8px; border-bottom:1px solid #1d3050; }
.rep-table td { padding:7px 8px; border-bottom:1px dashed #16263f; color:#dbe6f5; font-family:'JetBrains Mono', monospace; }
.rep-counts { display:flex; gap:8px; flex-wrap:wrap; margin-top:10px; }
.rc { font-size:.62rem; font-family:'JetBrains Mono', monospace; color:#8aa2c0; background:#0c1626; border:1px solid #1d3050; padding:4px 9px; border-radius:99px; }
.sb-brand { font-size:1.05rem; font-weight:700; background:linear-gradient(90deg,#22d3ee,#f471b5); -webkit-background-clip:text; background-clip:text; color:transparent; }
.sb-tag { font-family:'JetBrains Mono', monospace; font-size:.58rem; color:#67809f; letter-spacing:.18em; margin:2px 0 8px; }
.sb-h { font-size:.6rem; letter-spacing:.18em; color:#67809f; font-weight:700; margin:14px 0 2px; padding-top:10px; border-top:1px solid #13233c; }
.foot { margin-top:16px; padding-top:12px; border-top:1px solid #13233c; font-size:.66rem; color:#67809f; line-height:1.6; }
.foot-chips { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:6px; }
@media (max-width: 900px) {
  [data-testid="stHorizontalBlock"] { flex-wrap:wrap; }
  [data-testid="column"], [data-testid="stColumn"] { min-width:100% !important; flex:1 1 100% !important; }
  .kpi-grid { grid-template-columns:repeat(2,1fr); }
  .hh-title { font-size:1.5rem; }
  [data-testid="stMainBlockContainer"], section[data-testid="stMain"] .block-container { padding:1rem 1rem 2rem; }
}
</style>
"""

# ----------------------------------------------------------------------------- page + main loop
st.set_page_config(page_title="HandoverHarmony · Predictive Handover Console",
                   page_icon="🤝", layout="wide", initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)
init_state()

# ---- sidebar: permanently visible mission control
with st.sidebar:
    st.markdown('<div class="sb-brand">HandoverHarmony</div><div class="sb-tag">MISSION CONTROL · B-01</div>',
                unsafe_allow_html=True)
    run_label = "⏸ Pause simulation" if ss.running else "▶ Resume simulation"
    if sbutton(run_label, key="run_btn", type="primary"):
        ss.running = not ss.running
        ss.last_wall = time.time()
    speed = st.slider("Simulation speed ×", 0.25, 3.0, 1.0, 0.05, key="w_speed")
    st.markdown('<div class="sb-h">SCENARIO</div>', unsafe_allow_html=True)
    scenario = st.selectbox("Scenario", list(SCENARIOS), format_func=lambda k: SCENARIOS[k]["label"], key="w_sc")
    person_key = st.selectbox("Operator profile", PERSON_ORDER, format_func=lambda k: ss.profiles[k]["name"], key="w_person")
    hand = st.radio("Hand", ["R", "L"], horizontal=True,
                    format_func=lambda h: "Right" if h == "R" else "Left", key="w_hand")
    st.markdown('<div class="sb-h">HUMAN FACTORS</div>', unsafe_allow_html=True)
    hes = st.slider("Hesitation probability (%)", 0, 80, 30, 5, key="w_hes")
    shift = st.slider("Direction-change probability (%)", 0, 80, 35, 5, key="w_shift")
    noise = st.slider("Sensor noise (mm)", 0, 10, 3, 1, key="w_noise")
    occ = st.toggle("Occlusion events", False, key="w_occ")
    st.markdown('<div class="sb-h">PREDICTION &amp; SAFETY</div>', unsafe_allow_html=True)
    lead = st.slider("Prediction commit lead (s)", 0.20, 0.80, 0.45, 0.05, key="w_lead")
    vnear = st.slider("Near-hand speed cap (m/s)", 0.10, 0.60, 0.25, 0.05, key="w_vnear")
    proxmm = st.slider("Release proximity (mm)", 8, 40, 18, 1, key="w_prox")
    gate = st.toggle("Human approval gate", False, key="w_gate")
    ghost = st.toggle("Prediction ghost + path", True, key="w_ghost")
    trails = st.toggle("Motion trails", True, key="w_trails")
    st.markdown('<div class="sb-h">INTERVENE (LIVE)</div>', unsafe_allow_html=True)
    c_a, c_b = st.columns(2)
    with c_a:
        inj_hes = sbutton("✋ Hesitate", key="inj_hes", help="Inject a 0.65 s hesitation into the current reach")
    with c_b:
        inj_shift = sbutton("↪ Shift target", key="inj_shift", help="Move the handover target mid-reach")
    inj_rel = sbutton("⚠ Force release (fail-inject)", key="inj_rel",
                      help="Override the release envelope — demonstrates drop detection")
    with kcontainer("estop" if not ss.sim["estop"] else "estoprel"):
        estop_click = sbutton("■ EMERGENCY STOP" if not ss.sim["estop"] else "● RELEASE E-STOP", key="estop_btn")
    st.markdown('<div class="sb-h">SESSION</div>', unsafe_allow_html=True)
    bench = sbutton("▶ Run 100× benchmark", key="bench_btn", type="primary",
                    help="Headless seeded evaluation against the four KPI targets")
    reset = sbutton("↺ Reset demo", key="reset_btn")
    csv_bytes = pd.DataFrame(ss.history).to_csv(index=False).encode()
    sdownload("⬇ Session results (CSV)", csv_bytes, "handoverharmony_session.csv", "text/csv", "dl_csv")
    sdownload("⬇ Audit log (JSON)", json.dumps(list(ss.audit), indent=2, default=str).encode(),
              "handoverharmony_audit.json", "application/json", "dl_audit")
    if ss.report:
        sdownload("⬇ Benchmark report (JSON)", json.dumps(ss.report, indent=2).encode(),
                  "handoverharmony_benchmark.json", "application/json", "dl_rep")
    st.markdown('<div class="p-stats" style="margin-top:10px">camera data stays on-device · no face storage · hard limits independent of the model · no API keys</div>',
                unsafe_allow_html=True)

params = {"hes": hes / 100.0, "shift": shift / 100.0, "noise": float(noise), "occ": occ,
          "lead": lead, "vnear": vnear, "prox": float(proxmm), "gate": gate,
          "ghost": ghost, "trails": trails}
cfg = {"scenario": scenario, "person": person_key, "hand": hand}
sim = ss.sim
person = ss.profiles[person_key]

# ---- operator actions
if reset:
    ss.clear()
    st.rerun()
if estop_click:
    sim["estop"] = not sim["estop"]
    if sim["estop"]:
        ev(sim, "Safety Monitor", "EMERGENCY STOP — arm frozen",
           "hard e-stop path independent of model", None, "danger")
    else:
        ev(sim, "Safety Monitor", "E-stop released — resuming", None, None, "ok")
    ss.audit_ver += 1
if inj_hes:
    if sim["phase"] == "reach" and sim["seg"] and sim["seg"]["pause"] <= 0:
        sim["seg"]["pause"] = 0.65
        sim["hes_done"] = True
        sim["hes_count"] += 1
        ev(sim, "Intent Predictor", "Operator injected hesitation (0.65 s)",
           "robot must hold safely — no release", 0.5, "warn", "hes")
    else:
        ev(sim, "Intent Predictor", "Hesitation injection ignored — not in reach phase", None, None, "info")
if inj_shift:
    if sim["phase"] == "reach":
        shift_target(sim, ss.rng)
        ev(sim, "Trajectory Adapter", "Operator forced a target shift", "online re-plan requested", None, "info", "replan")
    else:
        ev(sim, "Trajectory Adapter", "Target shift ignored — not in reach phase", None, None, "info")
if inj_rel:
    if sim["obj"]["holder"] == "robot" and sim["phase"] in ("reach", "contact", "approval"):
        sim["obj"]["holder"] = "free"
        sim["obj"]["pos"] = list(sim["grip"])
        sim["obj"]["vel"] = [0.2, 0.0]
        sim["obj"]["spin"] = 6.0
        sim["phase"] = "drop"
        sim["phase_t"] = 0.0
        sim["drop_t"] = 0.0
        sim["pending"] = False
        sim["gopen"] = 1.0
        ev(sim, "Safety Monitor", "DROP — object released before contact",
           "operator override outside the release envelope", None, "danger", "drop")
    else:
        ev(sim, "Release Controller", "Force-release ignored — no object in gripper", None, None, "info")
if cfg != sim["cfg"]:
    if sim["phase"] not in ("idle",):
        ev(sim, "Trajectory Adapter", "Operator reconfigured — cycle restarted",
           "scenario / profile / handedness applied live", None, "info")
    sim["cfg"] = dict(cfg)
    start_cycle(sim, ss.profiles, ss.rng)
    ss.prof_ver += 1
if bench:
    run_benchmark(params)

# ---- masthead + safety banners
st.markdown(masthead_html(ss.running, sim["estop"], len(ss.history)), unsafe_allow_html=True)
if sim["estop"]:
    with kcontainer("estopban"):
        st.markdown('<div class="b-estop"><div class="b-title">■ EMERGENCY STOP ENGAGED</div>'
                    '<div class="b-body">Arm frozen by the independent safety layer. Motion resumes only after the operator releases the stop.</div></div>',
                    unsafe_allow_html=True)
        if sbutton("● Release E-Stop and resume", key="estop_rel", type="primary"):
            sim["estop"] = False
            ev(sim, "Safety Monitor", "E-stop released — resuming", None, None, "ok")
            ss.audit_ver += 1
if sim["pending"] and sim["gate_ev"]:
    g = sim["gate_ev"]
    with kcontainer("appr"):
        st.markdown(
            '<div class="b-appr"><div class="b-title">⏸ HUMAN APPROVAL GATE — RELEASE PENDING</div>'
            f'<div class="b-body">Predicted target ({g["pt"][0]:.2f}, {g["pt"][1]:.2f}) m · confidence {g["conf"]*100:.0f}% · '
            f'contact force {g["F"]:.1f} N · {esc(person["name"])} · {esc(sim["obj"]["kind"])} ({sim["mode"]}). '
            'Simulation clock is held at the decision point. Approve to execute the timed release, or abort safely.</div></div>',
            unsafe_allow_html=True)
        ca, cb, _ = st.columns([1, 1, 2.4])
        with ca:
            approve = sbutton("✓ Approve release", key="appr_ok", type="primary")
        with cb:
            abort = sbutton("✕ Abort handover", key="appr_no")
        if approve:
            sim["pending"] = False
            sim["gate_ok"] = True
            sim["phase"] = "contact"
            ev(sim, "Safety Monitor", "Operator approved release", "human-approval gate satisfied", None, "ok", "approval")
            ss.audit_ver += 1
        if abort:
            sim["pending"] = False
            finalize_result(sim, ss.profiles, ss.rng, ok=False, drop=False, abort=True)
            sim["phase"] = "retract"
            sim["seg"] = {"p0": list(sim["hand"]), "p1": list(sim["start"]), "T": 0.9, "e": 0.0, "pause": 0.0}
            ev(sim, "Safety Monitor", "Handover aborted by operator — no transfer", None, None, "warn")
            ss.audit_ver += 1

# ---- layout placeholders
col_scene, col_tele = st.columns([2.6, 1.0], gap="medium")
with col_scene:
    scene_ph = st.empty()
    steps_ph = st.empty()
with col_tele:
    tele_ph = st.empty()
    pipe_ph = st.empty()
kpi_ph = st.empty()
ch1, ch2 = st.columns(2, gap="medium")
with ch1:
    c1_ph = st.empty()
with ch2:
    c2_ph = st.empty()
col_log, col_prof = st.columns([1.55, 1.0], gap="medium")
with col_log:
    log_ph = st.empty()
with col_prof:
    prof_ph = st.empty()
if ss.report:
    rep_ph = st.empty()
    rd1, rd2 = st.columns([6, 1])
    with rd2:
        dismiss = sbutton("Dismiss", key="rep_dismiss")
    if dismiss:
        ss.report = None
        rep_ph.empty()
    else:
        rep_ph.markdown(report_html(ss.report, ss.profiles), unsafe_allow_html=True)
st.markdown(
    '<div class="foot"><div class="foot-chips">'
    '<span class="rc">Kalman-smoothed landmarks</span><span class="rc">GRU-style intent prior</span>'
    '<span class="rc">DMP + minimum-jerk blending</span><span class="rc">impedance release</span>'
    '<span class="rc">independent safety layer</span><span class="rc">100 Hz control · 30 fps perception</span></div>'
    'Live scripted simulation (CPU-friendly alternative to camera + PyBullet): seeded min-jerk hand trajectories with noise, '
    'hesitation and direction changes · camera data stays on-device · no face storage · consent-based profiles · no API keys.<br>'
    'HandoverHarmony · B-01 — Predictive human-to-robot object handover with intent and timing awareness · Humanoid Robotics, Embodied AI &amp; HRI.</div>',
    unsafe_allow_html=True)

# ---- live loop: advance physics, render frames, keep widgets responsive.
# Static panels (KPIs / charts / log / profiles) render exactly once per script run;
# any version bump from the second frame is picked up on the next rerun (~0.1 s).
now = time.time()
dtw = clamp(now - ss.last_wall, 0.0, 0.25)
ss.last_wall = now
frames = 2 if ss.running else 1
for i in range(frames):
    if ss.running and not sim["pending"] and not sim["estop"]:
        advance(sim, dtw * speed / frames, params, ss.profiles, ss.rng)
    drain_events()
    scene_ph.markdown(scene_svg(sim, params, person, ss.running), unsafe_allow_html=True)
    steps_ph.markdown(steps_html(sim), unsafe_allow_html=True)
    tele_ph.markdown(tele_html(sim, person), unsafe_allow_html=True)
    pipe_ph.markdown(pipe_html(sim, person), unsafe_allow_html=True)
    if i == 0:
        render_static(kpi_ph, c1_ph, c2_ph, log_ph, prof_ph)
    if ss.running:
        time.sleep(0.045)
if ss.running:
    st.rerun()