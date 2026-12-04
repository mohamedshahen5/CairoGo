"""CairoGo V4 decision policy  (contract: DECISION_NOTES.md)

    python policy.py --input requests.csv --predictions predictions.csv --output decisions.csv [--policy proposed] [--summary dashboard/summary.json]

  requests.csv     columns of holdout_inputs.csv (raw requests, any number of rows)
  predictions.csv  trip_id,p_fail  = the output of YOUR predict.py on the same requests
  decisions.csv    trip_id,action,p_fail,completed_trips,est_loss,est_benefit   (one row per request)

Reads only files next to this script: DECISION_RULES.json (copy it unchanged from the common zip) and
customer_history.csv (customer_id,completed_trips) that you build from trips.csv + recent_labelled.csv.
No network, no installs, no writes except --output / --summary. Must be deterministic.
"""
import argparse, json, math, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = json.load(open(os.path.join(HERE, "DECISION_RULES.json")))
ACTIONS = list(RULES["actions"])
REAL_ACTIONS = [a for a in ACTIONS if a != "NO_ACTION"]
COST = {a: RULES["actions"][a]["cost"] for a in ACTIONS}
EFF = {a: RULES["actions"][a]["effectiveness"] for a in ACTIONS}


def capacity(n): return int(math.floor(RULES["capacity_share"] * n + 1e-9))      # complete - do not change
def budget(n): return RULES["budget_per_request"] * n                              # complete - do not change


def eligible(req, action):                                                         # complete - do not change
    if action == "REASSIGN_DRIVER":
        e = pd.to_numeric(req.eta_estimate_min, errors="coerce"); return (e.notna() & (e > 5)).to_numpy()
    return np.ones(len(req), dtype=bool)


def order(score, trip_id):                                                          # complete: published tie-break
    return np.lexsort((np.asarray(trip_id), -np.asarray(score)))


def est_loss(req, history):
    """Estimated failure loss in EGP for every request (see DECISION_RULES.json 'loss')."""
    loss_cfg = RULES["loss"]
    trips = req["customer_id"].map(history).fillna(0).to_numpy(dtype=int)
    capped = np.minimum(trips, int(loss_cfg["trip_cap"]))
    loss = float(loss_cfg["base_loss"]) + float(loss_cfg["per_completed_trip"]) * capped
    return trips, loss


def eib(p, loss, action):
    """Estimated incremental benefit of one action: p_fail * effectiveness * loss - cost (NO_ACTION = 0)."""
    p_arr = np.asarray(p, dtype=float)
    l_arr = np.asarray(loss, dtype=float)
    if action == "NO_ACTION":
        return np.zeros_like(p_arr, dtype=float)
    return p_arr * float(EFF[action]) * l_arr - float(COST[action])


def no_action(req, p, loss): return np.array(["NO_ACTION"] * len(req), dtype=object)   # baseline 1 (complete)


def top_risk_contact(req, p, loss):
    """Baseline 2: the floor(15% N) highest p_fail requests get CONTACT_CUSTOMER, everything else NO_ACTION."""
    n = len(req)
    out = np.array(["NO_ACTION"] * n, dtype=object)
    cap = capacity(n)
    if cap <= 0:
        return out
    idx = order(p, req["trip_id"])[:cap]
    out[idx] = "CONTACT_CUSTOMER"
    return out


def _best_action_details(req, p, loss, lam=0.0):
    n = len(req)
    best_act = np.array(["NO_ACTION"] * n, dtype=object)
    best_eib = np.zeros(n, dtype=float)
    best_score = np.zeros(n, dtype=float)
    for a in REAL_ACTIONS:
        elig = eligible(req, a)
        b = eib(p, loss, a)
        score = b - lam * float(COST[a])
        better = elig & (b > 0.0) & (score > best_score)
        best_act[better] = a
        best_eib[better] = b[better]
        best_score[better] = score[better]
    return best_act, best_eib, best_score


def best_action(req, p, loss, lam=0.0):
    """For each request: the eligible action with the highest positive EIB - lam * cost (NO_ACTION if none)."""
    actions, _, _ = _best_action_details(req, p, loss, lam=lam)
    return actions


def cost_aware(req, p, loss):
    """Baseline 3: each request's best positive-EIB action; take requests by that EIB (published order) until capacity;
    skip a request whose action no longer fits the remaining budget (no downgrade)."""
    n = len(req)
    out = np.array(["NO_ACTION"] * n, dtype=object)
    cap = capacity(n)
    rem_budget = float(budget(n))
    if cap <= 0 or rem_budget <= 0:
        return out
    best_act, best_b, _ = _best_action_details(req, p, loss, lam=0.0)
    idx = order(best_b, req["trip_id"])
    used = 0
    for i in idx:
        if used >= cap:
            break
        a = best_act[i]
        if a == "NO_ACTION" or best_b[i] <= 0.0:
            continue
        c = float(COST[a])
        if c <= rem_budget + 1e-9:
            out[i] = a
            rem_budget -= c
            used += 1
    return out


def _greedy_upgrade(req, p, loss, init_actions, cap, max_budget):
    """Deterministically upgrade actions or fill unused slots using highest marginal EIB per extra EGP."""
    n = len(req)
    actions = init_actions.copy()
    elig_map = {a: eligible(req, a) for a in ACTIONS}
    eib_map = {a: eib(p, loss, a) for a in ACTIONS}

    used = int((actions != "NO_ACTION").sum())
    rem_budget = max_budget - float(sum(COST[a] for a in actions))
    cur_eib = np.array([eib_map[actions[i]][i] for i in range(n)], dtype=float)
    cur_cost = np.array([float(COST[actions[i]]) for i in range(n)], dtype=float)
    trip_ids = req["trip_id"].to_numpy()

    min_step = 5.0
    while rem_budget >= min_step - 1e-9:
        best_ratio = 0.0
        best_delta = 0.0
        best_move = None
        best_tid = None

        for a in REAL_ACTIONS:
            c_new = float(COST[a])
            dc = c_new - cur_cost
            can_slot = (actions != "NO_ACTION") | (used < cap)
            cand = elig_map[a] & can_slot & (dc > 0) & (dc <= rem_budget + 1e-9)
            if not cand.any():
                continue
            db = eib_map[a] - cur_eib
            cand = cand & (db > 0.0)
            if not cand.any():
                continue
            ratios = np.divide(db, dc, out=np.full_like(db, -1.0), where=cand & (dc > 0))
            # Pick best candidate for action a using published tie-break on ratio, then trip_id
            top_idx = int(np.lexsort((trip_ids, -ratios))[0])
            r = float(ratios[top_idx])
            d = float(db[top_idx])
            tid = trip_ids[top_idx]
            if (r > best_ratio + 1e-12) or (
                abs(r - best_ratio) <= 1e-12 and (d > best_delta + 1e-12 or (abs(d - best_delta) <= 1e-12 and (best_tid is None or tid < best_tid)))
            ):
                best_ratio = r
                best_delta = d
                best_move = (top_idx, a, c_new)
                best_tid = tid

        if best_move is None:
            break
        i, new_a, c_new = best_move
        if actions[i] == "NO_ACTION":
            used += 1
        rem_budget -= (c_new - cur_cost[i])
        actions[i] = new_a
        cur_cost[i] = c_new
        cur_eib[i] = eib_map[new_a][i]

    return actions, float(cur_eib.sum())


def proposed(req, p, loss):
    """Lagrangian budget-priced policy with deterministic marginal-efficiency upgrade.
    Sweeps shadow price lam >= 0 on budget (maximizing EIB - lam * cost per request), selects
    requests in published order within capacity and budget (allowing downgrade to cheaper positive-EIB
    actions when budget is tight), and runs a marginal EIB/EGP upgrade pass on the top candidate."""
    n = len(req)
    cap = capacity(n)
    max_budget = float(budget(n))
    if n == 0 or cap <= 0 or max_budget <= 0:
        return no_action(req, p, loss)

    elig_map = {a: eligible(req, a) for a in ACTIONS}
    eib_map = {a: eib(p, loss, a) for a in ACTIONS}
    cheaper_order = sorted(REAL_ACTIONS, key=lambda a: COST[a], reverse=True)
    trip_ids = req["trip_id"].to_numpy()

    best_actions = no_action(req, p, loss)
    best_total = 0.0

    # Sweep shadow prices lam >= 0 (EGP penalty per unit budget)
    lams = np.concatenate([[0.0], np.linspace(0.05, 1.50, 30), np.linspace(1.60, 6.00, 23)])
    top_candidates = []
    for lam in lams:
        act_cand, _, score = _best_action_details(req, p, loss, lam=float(lam))
        idx = order(score, trip_ids)
        out = np.array(["NO_ACTION"] * n, dtype=object)
        rem_b = max_budget
        used = 0
        total_b = 0.0
        for i in idx:
            if used >= cap or rem_b < 5.0 - 1e-9:
                break
            a = act_cand[i]
            if a == "NO_ACTION" or score[i] <= 0.0:
                continue
            if float(COST[a]) <= rem_b + 1e-9:
                chosen = a
            else:
                # Try best eligible positive-EIB action that fits remaining budget
                chosen = "NO_ACTION"
                chosen_b = 0.0
                for alt in cheaper_order:
                    if elig_map[alt][i] and float(COST[alt]) <= rem_b + 1e-9 and eib_map[alt][i] > chosen_b:
                        chosen = alt
                        chosen_b = float(eib_map[alt][i])
            if chosen != "NO_ACTION":
                out[i] = chosen
                rem_b -= float(COST[chosen])
                used += 1
                total_b += float(eib_map[chosen][i])
        top_candidates.append((total_b, out))
        if total_b > best_total:
            best_total = total_b
            best_actions = out

    # Also build pure marginal benefit-per-EGP baseline from empty plan and polish top candidates
    top_candidates.sort(key=lambda x: -x[0])
    seeds = [no_action(req, p, loss)] + [c[1] for c in top_candidates[:3]]
    for seed in seeds:
        upgraded, tot = _greedy_upgrade(req, p, loss, seed, cap, max_budget)
        if tot > best_total + 1e-9:
            best_total = tot
            best_actions = upgraded

    return best_actions


POLICIES = {"no_action": no_action, "top_risk_contact": top_risk_contact, "cost_aware": cost_aware, "proposed": proposed}


def check(req, actions):                                                              # complete - do not change
    a = pd.Series(actions, dtype=object); bad = []
    if not a.isin(ACTIONS).all(): bad.append("unknown action")
    for x in ACTIONS:
        if ((a == x).to_numpy() & ~eligible(req, x)).any(): bad.append(f"{x} used on an ineligible request")
    if (a != "NO_ACTION").sum() > capacity(len(req)): bad.append("over capacity")
    if sum(COST.get(x, 0) for x in a) > budget(len(req)) + 1e-9: bad.append("over budget")
    if bad: raise SystemExit("policy violates constraints: " + "; ".join(bad))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--policy", default="proposed", choices=list(POLICIES)); ap.add_argument("--summary")
    x = ap.parse_args()
    req = pd.read_csv(x.input).reset_index(drop=True); pr = pd.read_csv(x.predictions)
    p = req[["trip_id"]].merge(pr, on="trip_id", how="left").p_fail.to_numpy(float)
    if np.isnan(p).any() or not ((p >= 0) & (p <= 1)).all(): raise SystemExit("predictions must give a p_fail in [0,1] for every request")
    hist = pd.read_csv(os.path.join(HERE, "customer_history.csv")).set_index("customer_id").completed_trips
    trips, loss = est_loss(req, hist)
    actions = POLICIES[x.policy](req, p, loss); check(req, actions)
    ben = np.array([0.0 if a == "NO_ACTION" else float(eib([p[i]], [loss[i]], a)[0]) for i, a in enumerate(actions)])
    out = pd.DataFrame({"trip_id": req.trip_id, "action": actions, "p_fail": p, "completed_trips": trips.astype(int), "est_loss": loss, "est_benefit": ben.round(6)})
    out.to_csv(x.output, index=False)
    if x.summary:
        s = {"n_requests": int(len(out)), "capacity": capacity(len(out)), "budget": budget(len(out)),
             "n_actions": int((out.action != "NO_ACTION").sum()), "actions_by_type": {a: int((out.action == a).sum()) for a in ACTIONS},
             "total_cost": float(sum(COST[a] for a in out.action)), "est_benefit_total": round(float(out.est_benefit.sum()), 2),
             "note": "estimated benefit under published assumptions - simulated, not observed profit"}
        json.dump(s, open(x.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
