"""Metrics: ecology, cooperation, communication, roles."""
import math
from collections import defaultdict
import numpy as np
import pandas as pd


# ---------------- information-theoretic helpers ----------------
def _counts(pairs):
    c = defaultdict(int)
    for p in pairs:
        c[p] += 1
    return c


def entropy_mm(counts, n):
    """Plug-in entropy in bits with Miller-Madow bias correction."""
    if n <= 0:
        return 0.0
    H = 0.0
    for v in counts.values():
        p = v / n
        if p > 0:
            H -= p * math.log2(p)
    K = sum(1 for v in counts.values() if v > 0)
    return H + (K - 1) / (2 * n * math.log(2))


def mutual_information(x, y):
    """MI(X;Y) in bits, Miller-Madow corrected."""
    x, y = list(x), list(y)
    n = len(x)
    if n == 0:
        return 0.0
    Hx = entropy_mm(_counts(x), n)
    Hy = entropy_mm(_counts(y), n)
    Hxy = entropy_mm(_counts(list(zip(x, y))), n)
    return max(0.0, Hx + Hy - Hxy)


def mi_permutation_p(x, y, n_perm=200, rng=None):
    rng = rng or np.random.default_rng(0)
    obs = mutual_information(x, y)
    y = list(y)
    null = [mutual_information(x, [y[i] for i in rng.permutation(len(y))])
            for _ in range(n_perm)]
    p = (1 + sum(1 for v in null if v >= obs)) / (n_perm + 1)
    return obs, float(np.mean(null)), p


# ---------------- ecology ----------------
def ecology(frames, cfg, late_frac=0.25):
    s = frames["series"]
    if len(s) == 0:
        return dict(T_run=0, pop_final=0, extinct=1,
                    stop_reason=frames.get("stop_reason", "extinct"))
    w = max(1, int(len(s) * late_frac))
    late = s.tail(w)
    return dict(
        T_run=int(len(s)),
        extinct=int(s["pop"].iloc[-1] == 0),
        extinction_t=int(s.index[s["pop"] == 0][0]) if (s["pop"] == 0).any() else -1,
        pop_late=float(late["pop"].mean()),
        pop_final=int(s["pop"].iloc[-1]),
        pop_peak=float(s["pop"].max()),
        stock_frac_late=float(late["stock_frac"].mean()),
        collapse_late=float(late["collapse"].mean()),
        collapse_final=float(s["collapse"].iloc[-1]),
        births=int(s["births"].sum()),
        deaths=int(s["deaths"].sum()),
        mean_gen_final=float(s["mean_gen"].iloc[-1]),
        stop_reason=frames.get("stop_reason", "horizon"),
    )


def energy_balance_error(frames):
    b = frames["balance"]
    if len(b) == 0:
        return 0.0
    return float(np.abs(b["predicted"] - b["observed"]).max()) if "observed" in b else float("nan")


# ---------------- cooperation ----------------
def valid_actions(frames):
    """Behavioural observations exclude technical failures, never physics."""
    acts = frames["actions"]
    return acts[acts["status"] == "ok"] if "status" in acts else acts


def reciprocity_within_five(transfers):
    """Fraction of transfer events followed by a reverse event 1–5 steps later."""
    if not len(transfers):
        return float("nan")
    by_pair = defaultdict(list)
    for row in transfers.itertuples(index=False):
        by_pair[(int(row.src), int(row.dst))].append(int(row.t))
    returned = sum(any(1 <= s - int(row.t) <= 5
                       for s in by_pair[(int(row.dst), int(row.src))])
                   for row in transfers.itertuples(index=False))
    return returned / len(transfers)


def reciprocity_null(transfers, rng, n_perm=200):
    """Directed edge swaps preserve source/destination event degrees.

    Keep time and volume at each source event; swap two recipients only if no
    self-edge is created. Parallel edges are permitted, as in the event log.
    This is a diagnostic null, not a physically replayed neighbouring network.
    """
    observed = reciprocity_within_five(transfers)
    if len(transfers) < 2:
        return observed, observed, float("nan")
    base = transfers.copy()
    null = []
    for _ in range(n_perm):
        shuffled = base.copy()
        src = shuffled["src"].to_numpy(copy=True)
        dst = shuffled["dst"].to_numpy(copy=True)
        # Disjoint pairs can be swapped in parallel without changing degrees.
        for _ in range(20):
            order = rng.permutation(len(dst))
            i, j = order[:2 * (len(dst)//2):2], order[1:2 * (len(dst)//2):2]
            allowed = (src[i] != dst[j]) & (src[j] != dst[i])
            i, j = i[allowed], j[allowed]
            dst[i], dst[j] = dst[j].copy(), dst[i].copy()
        shuffled["dst"] = dst
        null.append(reciprocity_within_five(shuffled))
    return observed, float(np.mean(null)), (1 + sum(v >= observed for v in null)) / (n_perm + 1)


def cooperation(frames, cfg, late_frac=0.25, rng=None):
    acts, tr = valid_actions(frames), frames["transfers"]
    out = {}
    if len(frames["actions"]) == 0:
        return out
    tmax = frames["actions"]["t"].max()
    t0 = tmax - int(tmax * late_frac)
    A = acts[acts["t"] >= t0]
    out["give_rate"] = float((A["give"] > 0).mean())
    out["give_volume"] = float(A["give"].mean())
    out["shelter_rate"] = float((A["shelter"] > 0).mean())

    # need-directedness: does received energy track the recipient's true deficit?
    if len(tr) > 0:
        # Include non-recipients and sum all gifts to the same recipient/step.
        incoming = tr.groupby(["t", "dst"])["amount"].sum() * cfg.eta
        recipients = frames["actions"][["t", "aid", "e"]].copy()
        amounts = np.array([incoming.get((r.t, r.aid), 0.)
                            for r in recipients.itertuples(index=False)])
        deficits = (cfg.e_max - recipients["e"].to_numpy(float)).clip(0)
        if len(recipients) > 10 and np.ptp(deficits) > 0 and np.ptp(amounts) > 0:
            from scipy.stats import spearmanr
            rho, p = spearmanr(deficits, amounts)
            out["need_directed_rho"] = float(rho)
            out["need_directed_p"] = float(p)

        # reciprocity within 5 steps, against a degree-preserving shuffle
        rr, null, p = reciprocity_null(tr, rng or np.random.default_rng(0))
        out.update(reciprocity=rr, reciprocity_null=null, reciprocity_p=p)
    # shelter coverage of struck agents
    hz = frames["hazard"]
    if len(hz) > 0:
        out["hazard_hits"] = int(len(hz))
        out["any_shelter_received"] = float((hz["shelter"] > 0).mean())
        out["shelter_covered"] = float((cfg.beta * hz["shelter"] >=
                                        cfg.D - hz["e_before"]).mean())
        out["shelter_sufficient_positive_energy"] = float((cfg.beta * hz["shelter"] >
                                        cfg.D - hz["e_before"]).mean())
        out["hazard_survived"] = float(hz["survived"].mean()) \
            if "survived" in hz else float("nan")
        out["hazard_fully_shielded"] = float((hz["dmg"] <= 0).mean())
        out["hazard_shelter_mean"] = float(hz["shelter"].mean())
    return out


# ---------------- communication ----------------
def cic_summary(cic, suffix=""):
    """Subtract the identical-input floor after averaging eligible raw probes.

    Parameters
    ----------
    cic : pandas.DataFrame
        Probe rows for exactly the requested reporting window. Raw intervention
        distances and the matched identical-input floor are required.
    suffix : str
        Output label, for example ``_full`` for the whole episode.
    """
    if cic is None or len(cic) == 0:
        return {}
    required = {"js_silent_raw", "js_shuffled_raw", "js_floor"}
    if not required.issubset(cic.columns):
        raise ValueError("CIC requires raw probe distances; clipped legacy rows cannot be reused")
    floor = float(cic["js_floor"].mean())
    return {f"CIC_silent{suffix}": max(0.0, float(cic["js_silent_raw"].mean()) - floor),
            f"CIC_shuffled{suffix}": max(0.0, float(cic["js_shuffled_raw"].mean()) - floor),
            f"CIC_floor{suffix}": floor, f"CIC_n{suffix}": int(len(cic))}


def communication(frames, cfg, late_frac=0.25, rng=None):
    acts = valid_actions(frames)
    out = {}
    if len(acts) == 0 or cfg.channel == "none":
        return out
    tmax = acts["t"].max()
    t0 = tmax - int(tmax * late_frac)
    rng = rng or np.random.default_rng(0)
    out.update(positive_listening(acts[acts["t"] >= t0], cfg, rng))

    # Whole-run estimators first. They must NOT be gated on the late-window
    # sample: when a population collapses, the late window is empty and the
    # run would report no communication at all, which is indistinguishable
    # from a population that never communicated.
    Afull = acts[acts["msg"] >= 0]
    out["msg_rate"] = float(len(Afull) / len(acts))
    if len(Afull) > 50:
        cnt_f = _counts(list(Afull["msg"]))
        out["lexicon_entropy_full"] = entropy_mm(cnt_f, len(Afull))
        out["lexicon_size_full"] = int(len(cnt_f))
        out["msg_rate"] = float(len(Afull) / len(acts))
        if "hz_near" in Afull:
            out["MI_msg_hazard_near_full"], _, out["MI_msg_hazard_near_full_p"] = \
                mi_permutation_p(list(Afull["msg"]), list(Afull["hz_near"]), 200, rng)
        eb_f = pd.qcut(Afull["e"], 3, labels=False, duplicates="drop").fillna(-1)
        out["MI_msg_energy_full"], _, out["MI_msg_energy_full_p"] = \
            mi_permutation_p(list(Afull["msg"]), list(eb_f), 200, rng)
    cic_all = frames["cic"]
    out.update(cic_summary(cic_all, "_full"))
    if len(cic_all):
        out.update(cic_summary(cic_all[cic_all["t"] >= t0]))
        out["CIC_silent_all"] = out["CIC_silent_full"]

    A = acts[(acts["t"] >= t0) & (acts["msg"] >= 0)]
    if len(A) < 30:
        return out

    # --- positive signalling: does the message carry the sender's situation? ---
    e_bin = pd.qcut(A["e"], 3, labels=False, duplicates="drop")
    r_bin = pd.qcut(A["R_self"], 3, labels=False, duplicates="drop")
    out["MI_msg_energy"], out["MI_msg_energy_null"], out["MI_msg_energy_p"] = \
        mi_permutation_p(list(A["msg"]), list(e_bin.fillna(-1)), 200, rng)
    out["MI_msg_stock"] = mutual_information(list(A["msg"]), list(r_bin.fillna(-1)))
    out["MI_msg_hazard"], _, out["MI_msg_hazard_p"] = \
        mi_permutation_p(list(A["msg"]), list(A["hz_next"]), 200, rng)
    if "hz_near" in A:
        out["MI_msg_hazard_near"], _, out["MI_msg_hazard_near_p"] = \
            mi_permutation_p(list(A["msg"]), list(A["hz_near"]), 200, rng)
    # Same-round association between a speaker's message and giving request.
    out["MI_msg_give"] = mutual_information(list(A["msg"]),
                                            list((A["give"] > 0).astype(int)))
    cnt = _counts(list(A["msg"]))
    out["lexicon_entropy"] = entropy_mm(cnt, len(A))
    out["lexicon_size"] = int(len(cnt))

    return out


def positive_listening(listeners, cfg, rng):
    """MI of each received full message and the recipient's current decision.

    Current incoming messages were emitted in the preceding decision round.
    Multiple received messages each contribute one observed delivery event.
    """
    heard, responses, gives = [], [], []
    for row in listeners.itertuples(index=False):
        for message in getattr(row, "incoming", {}).values():
            heard.append(tuple(message))
            responses.append((int(min(2, row.harvest / max(cfg.h_max, 1e-9) * 3)),
                              int(row.give > 0), int(row.shelter > 0), int(row.spawn)))
            gives.append(int(row.give > 0))
    if len(heard) < 30:
        return {}
    mi, null, p = mi_permutation_p(heard, responses, 200, rng)
    return dict(MI_in_action=mi, MI_in_action_null=null, MI_in_action_p=p,
                MI_in_give=mutual_information(heard, gives),
                listening_n=len(heard))


def topographic_similarity(frames, cfg, late_frac=0.25):
    """Spearman rank correlation between meaning distance and message distance."""
    acts = valid_actions(frames)
    if not len(acts):
        return float("nan")
    A = acts[(acts["msg"] >= 0)]
    if len(A) < 50:
        return float("nan")
    tmax = acts["t"].max()
    A = A[A["t"] >= tmax - int(tmax * late_frac)]
    if len(A) < 50:
        return float("nan")
    # meaning = (energy tercile, stock tercile, hazard flag)
    eb = pd.qcut(A["e"], 3, labels=False, duplicates="drop").fillna(0).astype(int)
    rb = pd.qcut(A["R_self"], 3, labels=False, duplicates="drop").fillna(0).astype(int)
    hz = A["hz_next"].astype(int)
    meanings = list(zip(eb, rb, hz))
    modal = {}
    for mn, g in zip(meanings, A["msg"]):
        modal.setdefault(mn, []).append(g)
    keys = [k for k, v in modal.items() if len(v) >= 3]
    if len(keys) < 4:
        return float("nan")
    code = {k: int(pd.Series(modal[k]).mode().iloc[0]) for k in keys}
    ds, dh = [], []
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            ka, kb = keys[a], keys[b]
            ds.append(sum(1 for x, y in zip(ka, kb) if x != y))
            dh.append(0 if code[ka] == code[kb] else 1)
    from scipy.stats import spearmanr
    if len(set(dh)) < 2 or len(set(ds)) < 2:
        return float("nan")
    rho, _ = spearmanr(ds, dh)
    return float(rho)


# ---------------- roles ----------------
def division_of_labour(frames, cfg, late_frac=0.5, rng=None):
    """Normalised mutual entropy between individuals and tasks (Gorelick et al.)."""
    acts = valid_actions(frames)
    if len(acts) == 0:
        return float("nan"), float("nan")
    tmax = acts["t"].max()
    A = acts[acts["t"] >= tmax - int(tmax * late_frac)].copy()
    tasks = []
    ids = []
    times = []
    for row in A.itertuples(index=False):
        alloc = {"harvest": min(row.harvest, row.R_self), "give": row.give,
                 "shelter": row.shelter, "reproduce": cfg.c_s if row.spawn else 0.0,
                 "signal": cfg.c_m * len(getattr(row, "message", ())),
                 "teach": cfg.c_teach * row.teach}
        tot = sum(alloc.values())
        if tot <= 0:
            continue
        task = max(alloc, key=alloc.get)
        tasks.append(task)
        ids.append(row.aid)
        times.append(row.t)
    if len(tasks) < 50:
        return float("nan"), float("nan")
    mi = mutual_information(ids, tasks)
    Ht = entropy_mm(_counts(tasks), len(tasks))
    dol = mi / Ht if Ht > 0 else float("nan")
    rng = rng or np.random.default_rng(0)
    null = []
    tasks_arr = np.array(tasks, dtype=object)
    for _ in range(20):
        sh = tasks_arr.copy()
        for time in set(times):
            indices = np.flatnonzero(np.asarray(times) == time)
            sh[indices] = rng.permutation(sh[indices])
        null.append(mutual_information(ids, list(sh)) / Ht if Ht > 0 else 0.0)
    return float(dol), float(np.mean(null))


def summarize(frames, cfg, rng=None):
    out = {}
    actions = frames["actions"]
    n = len(actions)
    out["decision_count"] = n
    for status in ("provider_failure", "parse_failure"):
        out[f"{status}_rate"] = (float((actions["status"] == status).mean())
                                      if n and "status" in actions else 0.0)
    out["valid_decision_count"] = len(valid_actions(frames))
    out["needs_provider_replacement"] = out["provider_failure_rate"] > 0.02
    out["balance_err"] = energy_balance_error(frames)
    balance = frames["balance"]
    out["resource_balance_err"] = (float(np.abs(balance["resource_predicted"] -
         balance["resource_observed"]).max()) if len(balance) and
         "resource_predicted" in balance else float("nan"))
    out.update(ecology(frames, cfg))
    out.update(cooperation(frames, cfg, rng=rng))
    out.update(communication(frames, cfg, rng=rng))
    out["topsim"] = topographic_similarity(frames, cfg)
    dol, dol_null = division_of_labour(frames, cfg, rng=rng)
    out["DOL"] = dol
    out["DOL_null"] = dol_null
    return out
