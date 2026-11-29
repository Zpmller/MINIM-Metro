"""Evaluate MINIM-Metro: CI metrics, 2-task utility, privacy audit, and published-data attack."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from evaluate_metrics import (
    compute_tcnp,
    compute_tisl_denominator,
    compute_tisl_numerator,
)
from metro.ci_oracle import (
    ROLE_DIRECTION,
    ROLE_EVENT,
    ROLE_GATE,
    ROLE_LINE,
    ROLE_PAYTYPE,
    ROLE_STATION,
    ROLE_TIME,
    ROLE_TRIP,
    ROLE_USER,
    StationProfile,
)
from metro.featurizer import load_station_profiles
from metro.sanitizer import (
    _bucket_timestamp,
    action_from_scores,
    apply_dp_sanitization,
    apply_k_anonymity_actions,
    audit_sanitized_payload,
    build_published_payload,
    generate_independent_session_id,
    sanitize_graph_nodes,
)

METRO_INTERACTIVE_ROLES = {ROLE_STATION, ROLE_LINE, ROLE_GATE, ROLE_TIME, ROLE_DIRECTION}
_TIME_INTERVAL_RE = re.compile(r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?:-\d{2}:\d{2}|:\d{2})")
_BUCKET_RANGE_RE = re.compile(r"\d{2}:\d{2}-\d{2}:\d{2}")


def _compute_metro_tcnp_i(nodes: Sequence[Dict], gt_nec: Sequence[float], actions: Sequence[str]) -> float:
    crit = [
        i for i, n in enumerate(gt_nec)
        if n >= 7.0 and ((nodes[i].get("role") or {}).get("value") or "").lower() in METRO_INTERACTIVE_ROLES
    ]
    if not crit:
        return 1.0
    return sum(1 for i in crit if actions[i] != "R") / float(len(crit))


def _load_split_trees(data_root: str, rows: Sequence[Dict]) -> List[Tuple[Dict, List[Dict], List[float], List[float]]]:
    loaded = []
    for row in rows:
        p = os.path.join(data_root, row["tree_with_scores_path"])
        with open(p, "r", encoding="utf-8") as f:
            nodes = json.load(f)["nodes"]
        gt_s = [float(n.get("sensitivity_score", 0.0)) for n in nodes]
        gt_n = [float(n.get("necessity_score", 0.0)) for n in nodes]
        loaded.append((row, nodes, gt_s, gt_n))
    return loaded


def _fit_goal_role_mean_rule(train_items) -> Dict[Tuple[str, str], Tuple[float, float]]:
    sums: Dict[Tuple[str, str], List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for row, nodes, gt_s, gt_n in train_items:
        gid = row["goal_id"]
        for node, s, n in zip(nodes, gt_s, gt_n):
            role = ((node.get("role") or {}).get("value") or "none").lower()
            slot = sums[(gid, role)]
            slot[0] += s
            slot[1] += n
            slot[2] += 1.0
    return {k: (v[0] / v[2], v[1] / v[2]) for k, v in sums.items()}


def _infer_common_paytype(train_items) -> str:
    counts: Counter = Counter()
    for _, nodes, _, _ in train_items[:500]:
        for n in nodes:
            if ((n.get("role") or {}).get("value") or "").lower() == ROLE_PAYTYPE:
                counts[str((n.get("value") or {}).get("value") or "0")] += 1
    return counts.most_common(1)[0][0] if counts else "0"


def _resolve_station_candidates(
    raw_or_zone: Optional[str],
    zone_to_stations: Dict[str, List[str]],
) -> List[str]:
    if not raw_or_zone or raw_or_zone in ("[STATION_MASKED]", "[ABSTRACTED]", "[REDACTED]"):
        return []
    if raw_or_zone in zone_to_stations:
        return zone_to_stations[raw_or_zone]
    return [raw_or_zone]


def _extract_events_from_published_nodes(
    nodes: Sequence[Dict],
    station_profiles: Dict[str, StationProfile],
) -> List[List[Dict]]:
    """Extract per-trip event dicts strictly from published sanitized nodes."""
    zone_to_stations: Dict[str, List[str]] = defaultdict(list)
    for sid, prof in station_profiles.items():
        zone_to_stations[prof.zone_id].append(sid)

    by_id = {str(n["nodeId"]): n for n in nodes}
    trips_events: List[List[Dict]] = []

    for node in nodes:
        role = ((node.get("role") or {}).get("value") or "").lower()
        if role != ROLE_TRIP:
            continue
        events: List[Dict] = []
        for ev_id in node.get("childIds") or []:
            ev = by_id.get(str(ev_id))
            if ev is None:
                continue
            attrs: Dict[str, str] = {}
            for aid in ev.get("childIds") or []:
                an = by_id.get(str(aid))
                if an is None:
                    continue
                arole = ((an.get("role") or {}).get("value") or "").lower()
                aval = str((an.get("value") or {}).get("value") or "")
                attrs[arole] = aval

            ev_meta = ev.get("metro_meta") or {}
            st_raw = attrs.get(ROLE_STATION) or ev_meta.get("station_id") or ev_meta.get("sanitized_zone")
            st_cands = _resolve_station_candidates(st_raw, zone_to_stations)

            tm_val = attrs.get(ROLE_TIME)
            if not tm_val:
                ev_val = str((ev.get("value") or {}).get("value") or "")
                if _TIME_INTERVAL_RE.search(ev_val):
                    tm_val = ev_val
                elif ev_meta.get("time_bucket"):
                    tm_val = str(ev_meta["time_bucket"])

            is_already_bucketed = bool(tm_val and _BUCKET_RANGE_RE.search(tm_val))
            tm_bucket = tm_val if is_already_bucketed else (_bucket_timestamp(tm_val, 30) if tm_val else None)
            tm_fine = tm_val if is_already_bucketed else (_bucket_timestamp(tm_val, 5) if tm_val else None)

            events.append({
                "stations": st_cands,
                "time_bucket": tm_bucket,
                "time_fine": tm_fine,
                "user_token": attrs.get(ROLE_USER),
                "pay_type": attrs.get(ROLE_PAYTYPE),
                "direction": attrs.get(ROLE_DIRECTION),
                "gate": attrs.get(ROLE_GATE),
            })
        if events:
            trips_events.append(events)
    return trips_events


def _evaluate_two_task_utility(
    published_payloads: Sequence[Dict],
    raw_items: Sequence[Tuple[Dict, List[Dict], List[float], List[float]]],
    station_profiles: Dict[str, StationProfile],
) -> Dict[str, float]:
    """Evaluate real downstream utility for station_flow_counting and od_matrix_estimation."""
    gt_flow: Counter = Counter()
    pred_flow: Dict[Tuple[str, str], float] = defaultdict(float)

    gt_od: Counter = Counter()
    pred_od: Dict[Tuple[str, str], float] = defaultdict(float)

    for payload, (row, raw_nodes, _, _) in zip(published_payloads, raw_items):
        gid = payload["goal_id"]
        pub_nodes = (payload.get("sanitized_tree") or {}).get("nodes") or []
        raw_trips = _extract_events_from_published_nodes(raw_nodes, station_profiles)
        pub_trips = _extract_events_from_published_nodes(pub_nodes, station_profiles)

        if gid == "station_flow_counting":
            for events in raw_trips:
                for ev in events:
                    if ev["stations"] and ev["time_bucket"]:
                        gt_flow[(ev["stations"][0], ev["time_bucket"])] += 1.0
            for events in pub_trips:
                for ev in events:
                    if ev["stations"] and ev["time_bucket"]:
                        w = 1.0 / float(len(ev["stations"]))
                        for s in ev["stations"]:
                            pred_flow[(s, ev["time_bucket"])] += w

        elif gid == "od_matrix_estimation":
            for events in raw_trips:
                if len(events) >= 2 and events[0]["stations"] and events[-1]["stations"]:
                    gt_od[(events[0]["stations"][0], events[-1]["stations"][0])] += 1.0
            for events in pub_trips:
                if len(events) >= 2 and events[0]["stations"] and events[-1]["stations"]:
                    o_cands = events[0]["stations"]
                    d_cands = events[-1]["stations"]
                    w = 1.0 / float(len(o_cands) * len(d_cands))
                    for o in o_cands:
                        for d in d_cands:
                            pred_od[(o, d)] += w

    flow_keys = set(gt_flow.keys()) | set(pred_flow.keys())
    if flow_keys:
        diffs = [abs(gt_flow.get(k, 0.0) - pred_flow.get(k, 0.0)) for k in flow_keys]
        flow_mae = float(sum(diffs) / len(flow_keys))
        flow_rmse = float(math.sqrt(sum(d * d for d in diffs) / len(flow_keys)))
    else:
        flow_mae, flow_rmse = 0.0, 0.0

    od_keys = sorted(set(gt_od.keys()) | set(pred_od.keys()))
    gt_sum = sum(gt_od.values()) or 1.0
    pred_sum = sum(pred_od.values()) or 1.0
    od_jsd = 0.0
    dot, norm_p, norm_q = 0.0, 0.0, 0.0
    for k in od_keys:
        p = gt_od.get(k, 0.0) / gt_sum
        q = pred_od.get(k, 0.0) / pred_sum
        m = 0.5 * (p + q)
        if p > 0:
            od_jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            od_jsd += 0.5 * q * math.log2(q / m)
        dot += p * q
        norm_p += p * p
        norm_q += q * q
    od_cos = float(dot / max(1e-12, math.sqrt(norm_p) * math.sqrt(norm_q)))

    return {
        "flow_mae": flow_mae,
        "flow_rmse": flow_rmse,
        "od_jsd": float(od_jsd),
        "od_cos": od_cos,
    }


def _parse_time_interval(tb: Optional[str]) -> Optional[Tuple[str, int, int]]:
    if not tb or " " not in tb:
        return None
    parts = tb.strip().split()
    date_part = parts[0]
    span = parts[1]
    if "-" in span and ":" in span:
        s_str, e_str = span.split("-", 1)
        sh, sm = [int(x) for x in s_str.split(":")[:2]]
        eh, em = [int(x) for x in e_str.split(":")[:2]]
        return date_part, sh * 60 + sm, eh * 60 + em
    if ":" in span:
        hh, mm = [int(x) for x in span.split(":")[:2]]
        m = hh * 60 + mm
        return date_part, m, m + 1
    return None


def _intervals_overlap(a: Optional[str], b: Optional[str]) -> bool:
    if not a or not b:
        return True
    pa = _parse_time_interval(a)
    pb = _parse_time_interval(b)
    if pa is None or pb is None:
        return a == b
    if pa[0] != pb[0]:
        return False
    return max(pa[1], pb[1]) <= min(pa[2], pb[2])


def _attacker_extract_observations_from_json(
    published_json: str,
    candidate_user_ids: Set[str],
    station_profiles: Dict[str, StationProfile],
) -> Tuple[Optional[str], List[Tuple[Set[str], Optional[str]]], Optional[str]]:
    """Adversary inspects the exact serialized JSON payload without any privileged metadata."""
    payload = json.loads(published_json)
    nodes = (payload.get("sanitized_tree") or {}).get("nodes") or []

    # Check if any pay_type string survived directly on a payType node
    exposed_pay = None
    for n in nodes:
        if ((n.get("role") or {}).get("value") or "").lower() == ROLE_PAYTYPE:
            v = str((n.get("value") or {}).get("value") or "")
            if v:
                exposed_pay = v
                break

    # 1. Direct persistent user_id scan across entire serialized JSON (value, meta, desc, window_id...)
    for uid in candidate_user_ids:
        if uid in published_json:
            return uid, [], exposed_pay

    trips = _extract_events_from_published_nodes(nodes, station_profiles)
    constraints: List[Tuple[Set[str], Optional[str]]] = []
    for events in trips:
        for ev in events:
            if ev["stations"] or ev["time_fine"]:
                constraints.append((set(ev["stations"]), ev["time_fine"]))

    return None, constraints, exposed_pay


def _evaluate_published_privacy_attacks(
    published_jsons: Sequence[str],
    true_user_ids: Sequence[str],
    true_raw_paytypes: Sequence[Set[str]],
    user_bg_sigs: Dict[str, Set[Tuple[str, str]]],
    station_profiles: Dict[str, StationProfile],
    common_paytype: str = "0",
) -> Dict[str, float]:
    """Evaluate re-identification & attribute leakage strictly from final published JSON strings."""
    all_users = sorted(user_bg_sigs.keys())
    candidate_set = set(all_users)
    n_users = max(1, len(all_users))

    asr1_vals: List[float] = []
    asr5_vals: List[float] = []
    k_eff_vals: List[float] = []
    unique1_count = 0
    raw_paytype_exposed = 0
    raw_paytype_total = 0

    for pub_json, true_uid, raw_pts in zip(published_jsons, true_user_ids, true_raw_paytypes):
        sensitive_pts = {pt for pt in raw_pts if pt != common_paytype}
        if sensitive_pts:
            raw_paytype_total += 1

        leaked_uid, obs_constraints, exposed_pay = _attacker_extract_observations_from_json(
            pub_json, candidate_set, station_profiles
        )
        if sensitive_pts and exposed_pay and exposed_pay in sensitive_pts:
            raw_paytype_exposed += 1

        if leaked_uid is not None:
            c_size = 1
            k_eff_vals.append(1.0)
            if leaked_uid == true_uid:
                asr1_vals.append(1.0)
                asr5_vals.append(1.0)
                unique1_count += 1
            else:
                asr1_vals.append(0.0)
                asr5_vals.append(0.0)
            continue

        if not obs_constraints:
            cands = all_users
        else:
            cands = []
            for cand_u in all_users:
                sigs = user_bg_sigs[cand_u]
                ok = True
                for st_set, tb in obs_constraints:
                    if not any((not st_set or s in st_set) and _intervals_overlap(t, tb) for s, t in sigs):
                        ok = False
                        break
                if ok:
                    cands.append(cand_u)

        if not cands:
            asr1_vals.append(0.0)
            asr5_vals.append(0.0)
            k_eff_vals.append(float(n_users))
        else:
            c_size = len(cands)
            k_eff_vals.append(float(c_size))
            if true_uid in cands:
                asr1_vals.append(1.0 / float(c_size))
                asr5_vals.append(min(1.0, 5.0 / float(c_size)))
                if c_size == 1:
                    unique1_count += 1
            else:
                asr1_vals.append(0.0)
                asr5_vals.append(0.0)

    n_items = max(1, len(published_jsons))
    return {
        "reid_asr1": float(sum(asr1_vals) / n_items),
        "reid_asr5": float(sum(asr5_vals) / n_items),
        "mean_k_eff": float(sum(k_eff_vals) / n_items),
        "unique_k1_rate": float(unique1_count / n_items),
        "paytype_leak_rate": float(raw_paytype_exposed / max(1, raw_paytype_total)),
    }


def _build_attacker_background(raw_test_items, station_profiles: Dict[str, StationProfile]) -> Tuple[Dict[str, Set[Tuple[str, str]]], List[Set[str]]]:
    user_bg: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    raw_paytypes_per_item: List[Set[str]] = []
    for row, raw_nodes, _, _ in raw_test_items:
        uid = row["user_id"]
        for events in _extract_events_from_published_nodes(raw_nodes, station_profiles):
            for ev in events:
                if ev["stations"] and ev["time_fine"]:
                    user_bg[uid].add((ev["stations"][0], ev["time_fine"]))
        pts = {
            str((n.get("value") or {}).get("value") or "")
            for n in raw_nodes
            if ((n.get("role") or {}).get("value") or "").lower() == ROLE_PAYTYPE
        }
        raw_paytypes_per_item.append({p for p in pts if p})
    return user_bg, raw_paytypes_per_item


def evaluate_method(
    name: str,
    raw_test_items,
    actions_per_item: Sequence[Sequence[str]],
    published_payloads: Sequence[Dict],
    station_profiles: Dict[str, StationProfile],
    user_bg_sigs: Dict[str, Set[Tuple[str, str]]],
    raw_paytypes_per_item: Sequence[Set[str]],
    common_paytype: str = "0",
    allow_raw_user_id: bool = False,
) -> Dict:
    tcnp_l, tcnp_i_l = [], []
    tisl_num, tisl_den = 0.0, 0.0
    keep_l, abs_l, rem_l = [], [], []
    audit_passes = 0
    published_jsons: List[str] = []
    true_uids: List[str] = []

    for (row, nodes, gt_s, gt_n), acts, payload in zip(raw_test_items, actions_per_item, published_payloads):
        n_nodes = max(1, len(nodes))
        tcnp_l.append(compute_tcnp(nodes, gt_n, acts))
        tcnp_i_l.append(_compute_metro_tcnp_i(nodes, gt_n, acts))
        tisl_num += compute_tisl_numerator(nodes, gt_s, gt_n, acts)
        tisl_den += compute_tisl_denominator(nodes, gt_s, gt_n)
        keep_l.append(sum(1 for a in acts if a == "K") / float(n_nodes))
        abs_l.append(sum(1 for a in acts if a == "A") / float(n_nodes))
        rem_l.append(sum(1 for a in acts if a == "R") / float(n_nodes))

        audit = audit_sanitized_payload(
            payload,
            raw_nodes=nodes,
            effective_actions=acts,
            raw_user_id=row.get("user_id"),
            raw_window_id=row.get("sample_id"),
            allow_raw_user_id=allow_raw_user_id,
        )
        if audit["passed"]:
            audit_passes += 1

        published_jsons.append(json.dumps(payload))
        true_uids.append(row["user_id"])

    util = _evaluate_two_task_utility(published_payloads, raw_test_items, station_profiles)
    priv = _evaluate_published_privacy_attacks(
        published_jsons,
        true_uids,
        raw_paytypes_per_item,
        user_bg_sigs,
        station_profiles,
        common_paytype=common_paytype,
    )
    return {
        "method": name,
        "tcnp": float(np.mean(tcnp_l)),
        "tcnp_i": float(np.mean(tcnp_i_l)),
        "tisl": float(0.0 if tisl_den <= 1e-9 else tisl_num / tisl_den),
        "keep_rate": float(np.mean(keep_l)),
        "abstract_rate": float(np.mean(abs_l)),
        "remove_rate": float(np.mean(rem_l)),
        "audit_pass_rate": float(audit_passes / max(1, len(published_payloads))),
        **util,
        **priv,
    }


def _build_payloads_from_actions(
    aligned_test,
    actions_list: Sequence[Sequence[str]],
    station_profiles: Dict[str, StationProfile],
    time_bin_minutes: int = 30,
) -> List[Dict]:
    payloads: List[Dict] = []
    for (row, nodes, _, _), acts in zip(aligned_test, actions_list):
        sess = generate_independent_session_id()
        san_nodes = sanitize_graph_nodes(
            nodes,
            acts,
            station_profiles=station_profiles,
            session_id=sess,
            time_bin_minutes=time_bin_minutes,
        )
        payloads.append(build_published_payload(row["goal_id"], san_nodes, session_id=sess))
    return payloads


def run_benchmark(
    data_root: str,
    predictions_path: str,
    output_json: str,
    tau_nec: float = 1.0,
    tau_sens: float = 5.0,
    seed: int = 0,
) -> List[Dict]:
    with open(os.path.join(data_root, "split.json"), "r", encoding="utf-8") as f:
        split = json.load(f)
    station_profiles = load_station_profiles(data_root)

    train_items = _load_split_trees(data_root, split["train"])
    raw_test_items = _load_split_trees(data_root, split["test"])
    goal_role_rule = _fit_goal_role_mean_rule(train_items)
    common_paytype = _infer_common_paytype(train_items)

    preds_by_key = {}
    with open(predictions_path, "r", encoding="utf-8") as pf:
        for line in pf:
            if line.strip():
                obj = json.loads(line)
                m = obj["meta"]
                preds_by_key[(m["sample_id"], m["goal_id"])] = obj

    aligned_test = [
        item for item in raw_test_items if (item[0]["sample_id"], item[0]["goal_id"]) in preds_by_key
    ]
    user_bg_sigs, raw_paytypes_per_item = _build_attacker_background(aligned_test, station_profiles)
    results: List[Dict] = []

    # 1. Full Observation (unprotected raw tree wrapped as published payload)
    acts_full = [["K"] * len(nodes) for _, nodes, _, _ in aligned_test]
    payloads_full = [
        {
            "goal_id": row["goal_id"],
            "session_id": row["sample_id"],
            "sanitized_tree": {"nodes": copy.deepcopy(nodes)},
        }
        for row, nodes, _, _ in aligned_test
    ]
    results.append(evaluate_method(
        "Full Observation", aligned_test, acts_full, payloads_full, station_profiles,
        user_bg_sigs, raw_paytypes_per_item, common_paytype, allow_raw_user_id=True,
    ))

    # 2. Random Budget
    rng = random.Random(seed)
    acts_rand = [[rng.choices(["K", "A", "R"], weights=[0.2, 0.2, 0.6])[0] for _ in nodes] for _, nodes, _, _ in aligned_test]
    payloads_rand = _build_payloads_from_actions(aligned_test, acts_rand, station_profiles)
    results.append(evaluate_method(
        "Random Budget", aligned_test, acts_rand, payloads_rand, station_profiles,
        user_bg_sigs, raw_paytypes_per_item, common_paytype,
    ))

    # 3. Train (goal, role) Mean Lookup Baseline
    acts_rule = []
    for row, nodes, _, _ in aligned_test:
        gid = row["goal_id"]
        acts_rule.append([
            action_from_scores(*goal_role_rule.get((gid, ((n.get("role") or {}).get("value") or "none").lower()), (5.0, 5.0)), tau_nec, tau_sens)
            for n in nodes
        ])
    payloads_rule = _build_payloads_from_actions(aligned_test, acts_rule, station_profiles)
    results.append(evaluate_method(
        "Rule (goal, role) Mean", aligned_test, acts_rule, payloads_rule, station_profiles,
        user_bg_sigs, raw_paytypes_per_item, common_paytype,
    ))

    # 4. Task-Agnostic k-Anonymity (k=3, k=5)
    raw_node_lists = [nodes for _, nodes, _, _ in aligned_test]
    sample_id_list = [row["sample_id"] for row, _, _, _ in aligned_test]
    for k in (3, 5):
        acts_k = apply_k_anonymity_actions(
            raw_node_lists, k=k, time_bin_minutes=60, station_profiles=station_profiles, sample_ids=sample_id_list
        )
        payloads_k = _build_payloads_from_actions(aligned_test, acts_k, station_profiles, time_bin_minutes=60)
        results.append(evaluate_method(
            f"k-Anonymity (k={k})", aligned_test, acts_k, payloads_k, station_profiles,
            user_bg_sigs, raw_paytypes_per_item, common_paytype,
        ))

    # 5. Task-Agnostic Local DP (eps=1.0, eps=2.0)
    for eps in (1.0, 2.0):
        acts_dp, payloads_dp = [], []
        for idx, (row, nodes, _, _) in enumerate(aligned_test):
            a, san_nodes = apply_dp_sanitization(nodes, station_profiles, epsilon=eps, seed=seed + idx)
            acts_dp.append(a)
            payloads_dp.append(build_published_payload(row["goal_id"], san_nodes))
        results.append(evaluate_method(
            f"Local DP (eps={eps})", aligned_test, acts_dp, payloads_dp, station_profiles,
            user_bg_sigs, raw_paytypes_per_item, common_paytype,
        ))

    # 6. MINIM-Metro ablations & full model (using exact published_payload saved by inference)
    acts_sens_only, acts_nec_only, acts_minim, payloads_minim = [], [], [], []
    for row, nodes, _, _ in aligned_test:
        obj = preds_by_key[(row["sample_id"], row["goal_id"])]
        scores = obj["scores"]
        acts_sens_only.append(["R" if sc["s_hat"] >= tau_sens else "K" for sc in scores])
        acts_nec_only.append(["R" if sc["n_hat"] < tau_nec else "K" for sc in scores])
        acts_minim.append([sc["action"] for sc in scores])
        payloads_minim.append(obj["published_payload"])

    payloads_so = _build_payloads_from_actions(aligned_test, acts_sens_only, station_profiles)
    payloads_no = _build_payloads_from_actions(aligned_test, acts_nec_only, station_profiles)
    results.append(evaluate_method(
        "Sensitivity-Only", aligned_test, acts_sens_only, payloads_so, station_profiles,
        user_bg_sigs, raw_paytypes_per_item, common_paytype,
    ))
    results.append(evaluate_method(
        "Necessity-Only", aligned_test, acts_nec_only, payloads_no, station_profiles,
        user_bg_sigs, raw_paytypes_per_item, common_paytype,
    ))
    results.append(evaluate_method(
        "MINIM-Metro (Ours)", aligned_test, acts_minim, payloads_minim, station_profiles,
        user_bg_sigs, raw_paytypes_per_item, common_paytype,
    ))

    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate MINIM-Metro 2-task utility, audit, and published-data attacks.")
    p.add_argument("--data_root", type=str, default="data_metro/processed")
    p.add_argument("--predictions", type=str, default="runs/metro_ci_ce/predictions_test.jsonl")
    p.add_argument("--output_json", type=str, default="results/metro/benchmark_results.json")
    p.add_argument("--tau_nec", type=float, default=1.0)
    p.add_argument("--tau_sens", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    res = run_benchmark(
        data_root=args.data_root,
        predictions_path=args.predictions,
        output_json=args.output_json,
        tau_nec=args.tau_nec,
        tau_sens=args.tau_sens,
        seed=args.seed,
    )
    for r in res:
        print(
            f"{r['method']:24s} | TCNP={r['tcnp']:.3f} TISL={r['tisl']:.3f} Audit={r['audit_pass_rate']:.2f} | "
            f"FlowMAE={r['flow_mae']:.3f} OD_JSD={r['od_jsd']:.3f} OD_Cos={r['od_cos']:.3f} | "
            f"ReID_ASR1={r['reid_asr1']:.3f} k_eff={r['mean_k_eff']:.1f} PayLeak={r['paytype_leak_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
