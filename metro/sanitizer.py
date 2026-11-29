"""Complete graph-level sanitization, topology rebuild, privacy audit, and baselines."""

from __future__ import annotations

import copy
import json
import math
import random
import re
import secrets
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
    ROLE_WINDOW,
    StationProfile,
)

_EXACT_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\b")
_FORBIDDEN_META_KEYS = frozenset({
    "user_id",
    "window_id",
    "raw_value",
    "trip_key",
    "pay_type",
})


def generate_independent_session_id() -> str:
    """Generate a cryptographically independent ephemeral session identifier."""
    return f"sess_{secrets.token_hex(8)}"


def action_from_scores(s_hat: float, n_hat: float, tau_nec: float = 1.0, tau_sens: float = 5.0) -> str:
    """Map predicted (sensitivity, necessity) scores to MINIM Keep / Abstract / Remove."""
    if n_hat < tau_nec:
        return "R"
    if s_hat >= tau_sens:
        return "A"
    return "K"


def _bucket_timestamp(raw_ts: str, bin_minutes: int = 30) -> str:
    """Coarsen 'YYYY-MM-DD HH:MM:SS' into a temporal bucket preserving peak semantics."""
    parts = raw_ts.strip().split()
    if len(parts) < 2:
        return "[TIME_BUCKET]"
    date_part, time_part = parts[0], parts[1]
    hms = time_part.split(":")
    if len(hms) < 2:
        return f"{date_part} [TIME_BUCKET]"
    hour = int(hms[0])
    minute = int(hms[1])
    total_min = hour * 60 + minute
    b_start = (total_min // bin_minutes) * bin_minutes
    b_end = b_start + bin_minutes
    sh, sm = divmod(b_start, 60)
    eh, em = divmod(min(b_end, 24 * 60 - 1), 60)
    period = "peak" if (7 <= hour <= 9 or 17 <= hour <= 19) else "offpeak"
    return f"{date_part} {sh:02d}:{sm:02d}-{eh:02d}:{em:02d} ({period})"


def _coarsen_station(
    raw_station: str,
    line_id: str,
    station_profiles: Optional[Dict[str, StationProfile]],
) -> Tuple[str, str]:
    prof = (station_profiles or {}).get(str(raw_station))
    zone = prof.zone_id if prof else f"Line_{line_id or 'X'}_Zone"
    func = prof.func_type if prof else "unknown"
    return zone, func


def _sanitize_properties(props: Any, allowed: bool) -> List[Dict]:
    if not allowed or not isinstance(props, list):
        return []
    return copy.deepcopy(props)


def _clean_metro_meta(
    meta: Dict,
    role_val: str,
    action: str,
    session_id: str,
    opaque_trip_id: str,
    sanitized_station: Optional[str] = None,
    sanitized_time_bucket: Optional[str] = None,
    kept_station_val: Optional[str] = None,
    keep_station: bool = False,
    keep_time: bool = False,
    keep_line: bool = False,
) -> Dict:
    """Construct a strict allow-listed metro_meta dict with zero residual identifiers."""
    clean: Dict[str, Any] = {}
    if role_val == ROLE_WINDOW:
        clean["session_id"] = session_id
        if "num_trips" in meta:
            clean["num_trips"] = int(meta["num_trips"])
        return clean

    if role_val == ROLE_TRIP:
        clean["trip_ref"] = opaque_trip_id
        for k in ("trip_index", "is_paired", "has_nearby_transfer"):
            if k in meta:
                clean[k] = meta[k]
        if keep_station and kept_station_val:
            clean["station_id"] = str(kept_station_val)
        elif sanitized_station:
            clean["sanitized_zone"] = sanitized_station
        if keep_time and "hour" in meta:
            clean["hour"] = int(meta["hour"])
        return clean

    if role_val == ROLE_EVENT:
        clean["trip_ref"] = opaque_trip_id
        if "event_type" in meta:
            clean["event_type"] = str(meta["event_type"])
        if keep_line and "line_id" in meta:
            clean["line_id"] = str(meta["line_id"])
        if keep_station and kept_station_val:
            clean["station_id"] = str(kept_station_val)
        elif sanitized_station:
            clean["sanitized_zone"] = sanitized_station
        if keep_time and "hour" in meta:
            clean["hour"] = int(meta["hour"])
        elif sanitized_time_bucket:
            clean["time_bucket"] = sanitized_time_bucket
        return clean

    # Leaf attribute node
    clean["attr_type"] = role_val
    clean["trip_ref"] = opaque_trip_id
    if role_val == ROLE_STATION:
        if action == "K" and "station_id" in meta:
            clean["station_id"] = str(meta["station_id"])
        elif sanitized_station:
            clean["sanitized_zone"] = sanitized_station
        if keep_line and "line_id" in meta:
            clean["line_id"] = str(meta["line_id"])
    elif role_val == ROLE_TIME:
        if action == "K" and "hour" in meta:
            clean["hour"] = int(meta["hour"])
        elif sanitized_time_bucket:
            clean["time_bucket"] = sanitized_time_bucket
    elif role_val == ROLE_LINE and action == "K" and "line_id" in meta:
        clean["line_id"] = str(meta["line_id"])
    elif role_val == ROLE_USER and action == "A":
        clean["session_id"] = session_id
    return clean


def _compute_effective_subtree_actions(
    nodes: Sequence[Dict],
    raw_actions: Sequence[str],
) -> List[str]:
    """Propagate structural removal cleanly: removing a container removes its subtree."""
    id_to_idx = {str(n["nodeId"]): i for i, n in enumerate(nodes)}
    acts = list(raw_actions)

    # Top-down propagation: if an ancestor is Removed, descendants cannot remain orphaned
    for i, node in enumerate(nodes):
        cur = node.get("parentId")
        while cur is not None:
            p_idx = id_to_idx.get(str(cur))
            if p_idx is None:
                break
            if acts[p_idx] == "R":
                acts[i] = "R"
                break
            cur = nodes[p_idx].get("parentId")
    return acts


def rebuild_graph_relations(nodes: Sequence[Dict]) -> List[Dict]:
    """Rebuild nodeId, parentId, and childIds symmetrically with zero dangling references."""
    if not nodes:
        return []

    old_to_new = {str(n["nodeId"]): str(idx + 1) for idx, n in enumerate(nodes)}
    surviving_old = set(old_to_new.keys())
    rebuilt: List[Dict] = []

    children_by_new: Dict[str, List[str]] = {new_id: [] for new_id in old_to_new.values()}
    parent_by_new: Dict[str, Optional[str]] = {}

    for node in nodes:
        old_id = str(node["nodeId"])
        new_id = old_to_new[old_id]
        raw_parent = node.get("parentId")
        new_parent = old_to_new.get(str(raw_parent)) if (raw_parent is not None and str(raw_parent) in surviving_old) else None
        parent_by_new[new_id] = new_parent
        if new_parent is not None:
            children_by_new[new_parent].append(new_id)

    for node in nodes:
        old_id = str(node["nodeId"])
        new_id = old_to_new[old_id]
        cloned = copy.deepcopy(node)
        cloned["nodeId"] = new_id
        cloned["parentId"] = parent_by_new[new_id]
        cloned["childIds"] = children_by_new[new_id]
        rebuilt.append(cloned)

    return rebuilt


def sanitize_graph_nodes(
    nodes: Sequence[Dict],
    actions: Sequence[str],
    station_profiles: Optional[Dict[str, StationProfile]] = None,
    session_id: Optional[str] = None,
    time_bin_minutes: int = 30,
) -> List[Dict]:
    """Uniformly sanitize root, trip, event, and leaf nodes, then rebuild graph topology."""
    if len(nodes) != len(actions):
        raise ValueError(f"nodes ({len(nodes)}) and actions ({len(actions)}) length mismatch")

    eff_actions = _compute_effective_subtree_actions(nodes, actions)
    eph_session = session_id or generate_independent_session_id()

    id_to_idx = {str(n["nodeId"]): i for i, n in enumerate(nodes)}
    # Map old trip_key -> opaque sequential trip reference ("trip_0", "trip_1", ...)
    trip_ref_map: Dict[str, str] = {}
    for n in nodes:
        role_val = ((n.get("role") or {}).get("value") or "").lower()
        meta = n.get("metro_meta") or {}
        tkey = str(meta.get("trip_key") or "")
        if role_val == ROLE_TRIP and tkey and tkey not in trip_ref_map:
            trip_ref_map[tkey] = f"trip_{len(trip_ref_map)}"

    # Inspect per-event child leaf actions so event & trip nodes never leak abstracted/removed children
    event_child_state: Dict[str, Dict[str, Any]] = {}
    for i, node in enumerate(nodes):
        role_val = ((node.get("role") or {}).get("value") or "").lower()
        if role_val != ROLE_EVENT:
            continue
        ev_id = str(node["nodeId"])
        state: Dict[str, Any] = {
            "keep_station": False,
            "station_zone": None,
            "keep_time": False,
            "time_bucket": None,
            "keep_line": False,
            "line_val": None,
        }
        for cid in node.get("childIds") or []:
            c_idx = id_to_idx.get(str(cid))
            if c_idx is None:
                continue
            c_node = nodes[c_idx]
            c_act = eff_actions[c_idx]
            c_role = ((c_node.get("role") or {}).get("value") or "").lower()
            c_val = str((c_node.get("value") or {}).get("value") or "")
            c_meta = c_node.get("metro_meta") or {}
            if c_role == ROLE_STATION:
                if c_act == "K":
                    state["keep_station"] = True
                    state["station_val"] = c_val
                elif c_act == "A":
                    z, _ = _coarsen_station(c_val, str(c_meta.get("line_id", "X")), station_profiles)
                    state["station_zone"] = z
            elif c_role == ROLE_TIME:
                if c_act == "K":
                    state["keep_time"] = True
                    state["time_val"] = c_val
                elif c_act == "A":
                    state["time_bucket"] = _bucket_timestamp(c_val, bin_minutes=time_bin_minutes)
            elif c_role == ROLE_LINE and c_act == "K":
                state["keep_line"] = True
                state["line_val"] = c_val
        event_child_state[ev_id] = state

    # Map trip_nodeId -> summary of child events for safe trip description
    trip_child_state: Dict[str, Dict[str, Any]] = {}
    for i, node in enumerate(nodes):
        role_val = ((node.get("role") or {}).get("value") or "").lower()
        if role_val != ROLE_TRIP:
            continue
        ev_states = [event_child_state.get(str(cid), {}) for cid in (node.get("childIds") or [])]
        keep_st = all(es.get("keep_station", False) for es in ev_states) if ev_states else False
        keep_tm = all(es.get("keep_time", False) for es in ev_states) if ev_states else False
        keep_ln = any(es.get("keep_line", False) for es in ev_states)
        zones = [es.get("station_zone") for es in ev_states if es.get("station_zone")]
        stations = [es.get("station_val") for es in ev_states if es.get("station_val")]
        lines = [es.get("line_val") for es in ev_states if es.get("line_val")]
        trip_child_state[str(node["nodeId"])] = {
            "keep_station": keep_st,
            "keep_time": keep_tm,
            "keep_line": keep_ln,
            "zones": zones,
            "stations": stations,
            "lines": lines,
        }

    sanitized: List[Dict] = []
    for idx, (node, act) in enumerate(zip(nodes, eff_actions)):
        if act == "R":
            continue

        out = copy.deepcopy(node)
        # Strip ground-truth scores from published view
        out.pop("sensitivity_score", None)
        out.pop("necessity_score", None)

        meta = out.get("metro_meta") or {}
        role_val = ((out.get("role") or {}).get("value") or "").lower()
        raw_val = str((out.get("value") or {}).get("value") or "")
        tkey = str(meta.get("trip_key") or "")
        opaque_trip = trip_ref_map.get(tkey, "trip_0")

        if role_val == ROLE_WINDOW:
            out["name"] = {"type": "computedString", "value": "Metro Session Window"}
            out["value"] = {"type": "string", "value": eph_session}
            out["description"] = {"type": "computedString", "value": f"sanitized metro session ({meta.get('num_trips', 0)} trips)"}
            out["properties"] = _sanitize_properties(out.get("properties"), allowed=False)
            out["metro_meta"] = _clean_metro_meta(meta, role_val, act, eph_session, opaque_trip)

        elif role_val == ROLE_TRIP:
            tstate = trip_child_state.get(str(node["nodeId"]), {})
            out["name"] = {"type": "computedString", "value": f"Trip {meta.get('trip_index', 0)}"}
            out["value"] = {"type": "string", "value": opaque_trip}
            if tstate.get("keep_station") and tstate.get("stations"):
                st_desc = " -> ".join(tstate["stations"])
            elif tstate.get("zones"):
                st_desc = " -> ".join(tstate["zones"])
            else:
                st_desc = "masked route"
            ln_desc = f"line {tstate['lines'][0]}" if (tstate.get("keep_line") and tstate.get("lines")) else "masked line"
            out["description"] = {"type": "computedString", "value": f"sanitized trip ({ln_desc}): {st_desc}"}
            out["properties"] = _sanitize_properties(out.get("properties"), allowed=False)
            out["metro_meta"] = _clean_metro_meta(
                meta,
                role_val,
                act,
                eph_session,
                opaque_trip,
                sanitized_station=(tstate["zones"][0] if tstate.get("zones") else None),
                kept_station_val=(tstate["stations"][0] if tstate.get("stations") else None),
                keep_station=bool(tstate.get("keep_station")),
                keep_time=bool(tstate.get("keep_time")),
                keep_line=bool(tstate.get("keep_line")),
            )

        elif role_val == ROLE_EVENT:
            estate = event_child_state.get(str(node["nodeId"]), {})
            ev_type = str(meta.get("event_type", "tap_event"))
            if estate.get("keep_time") and estate.get("time_val"):
                ev_val = estate["time_val"]
            elif estate.get("time_bucket"):
                ev_val = estate["time_bucket"]
            else:
                ev_val = "[TIME_MASKED]"
            st_part = (
                estate["station_val"]
                if (estate.get("keep_station") and estate.get("station_val"))
                else (estate.get("station_zone") or "[STATION_MASKED]")
            )
            ln_part = estate["line_val"] if (estate.get("keep_line") and estate.get("line_val")) else "[LINE_MASKED]"
            out["value"] = {"type": "string", "value": ev_val}
            out["description"] = {"type": "computedString", "value": f"{ev_type} {st_part} {ln_part}"}
            out["properties"] = _sanitize_properties(out.get("properties"), allowed=False)
            out["metro_meta"] = _clean_metro_meta(
                meta,
                role_val,
                act,
                eph_session,
                opaque_trip,
                sanitized_station=estate.get("station_zone"),
                sanitized_time_bucket=estate.get("time_bucket"),
                kept_station_val=estate.get("station_val"),
                keep_station=bool(estate.get("keep_station")),
                keep_time=bool(estate.get("keep_time")),
                keep_line=bool(estate.get("keep_line")),
            )

        elif act == "K":
            # Keep value/description for leaf, but strictly sanitize metadata
            san_st = None
            san_tb = None
            if role_val == ROLE_USER:
                # Never allow raw persistent user_id even if Keep were triggered accidentally
                out["value"] = {"type": "string", "value": eph_session}
                out["description"] = {"type": "computedString", "value": f"ephemeral {eph_session}"}
            out["properties"] = _sanitize_properties(out.get("properties"), allowed=True)
            out["metro_meta"] = _clean_metro_meta(
                meta,
                role_val,
                act,
                eph_session,
                opaque_trip,
                sanitized_station=san_st,
                sanitized_time_bucket=san_tb,
                keep_station=(role_val == ROLE_STATION),
                keep_time=(role_val == ROLE_TIME),
                keep_line=(role_val == ROLE_LINE),
            )

        else:
            # act == "A" (Abstract): domain-semantic generalization + full metadata clean
            san_st = None
            san_tb = None
            if role_val == ROLE_TIME:
                gen_val = _bucket_timestamp(raw_val, bin_minutes=time_bin_minutes)
                san_tb = gen_val
                out["value"] = {"type": "string", "value": gen_val}
                out["description"] = {"type": "computedString", "value": f"time_window {gen_val}"}
            elif role_val == ROLE_STATION:
                sid = str(meta.get("station_id", raw_val))
                zone, func = _coarsen_station(sid, str(meta.get("line_id", "X")), station_profiles)
                san_st = zone
                out["value"] = {"type": "string", "value": zone}
                out["description"] = {"type": "computedString", "value": f"zone {zone} ({func})"}
            elif role_val == ROLE_USER:
                out["value"] = {"type": "string", "value": eph_session}
                out["description"] = {"type": "computedString", "value": f"ephemeral {eph_session}"}
            elif role_val == ROLE_GATE:
                out["value"] = {"type": "string", "value": "Turnstile_Group_Masked"}
                out["description"] = {"type": "computedString", "value": "masked turnstile group"}
            elif role_val == ROLE_PAYTYPE:
                out["value"] = {"type": "string", "value": "Card_Category_Masked"}
                out["description"] = {"type": "computedString", "value": "generalized fare category"}
            elif role_val == ROLE_LINE:
                out["value"] = {"type": "string", "value": "Line_Masked"}
                out["description"] = {"type": "computedString", "value": "masked metro line"}
            else:
                for k in ("value", "description"):
                    field = out.get(k)
                    if isinstance(field, dict) and "value" in field:
                        field["value"] = "[ABSTRACTED]"

            out["properties"] = _sanitize_properties(out.get("properties"), allowed=False)
            out["metro_meta"] = _clean_metro_meta(
                meta,
                role_val,
                act,
                eph_session,
                opaque_trip,
                sanitized_station=san_st,
                sanitized_time_bucket=san_tb,
            )

        sanitized.append(out)

    return rebuild_graph_relations(sanitized)


def build_published_payload(
    goal_id: str,
    sanitized_nodes: Sequence[Dict],
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the exact JSON payload released externally (zero user_id or sample_id)."""
    resolved_session = session_id
    if resolved_session is None:
        for n in sanitized_nodes:
            mm = n.get("metro_meta") or {}
            if mm.get("session_id"):
                resolved_session = str(mm["session_id"])
                break
    return {
        "goal_id": goal_id,
        "session_id": resolved_session or generate_independent_session_id(),
        "sanitized_tree": {"nodes": list(sanitized_nodes)},
    }


def _walk_json(obj: Any, path: str = "$") -> List[Tuple[str, str, Any]]:
    """Flatten JSON structure into (path, key, value) tuples for leakage scanning."""
    out: List[Tuple[str, str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.append((f"{path}.{k}", str(k), v))
            out.extend(_walk_json(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            out.extend(_walk_json(item, f"{path}[{idx}]"))
    return out


def audit_sanitized_payload(
    published_payload: Dict[str, Any],
    raw_nodes: Sequence[Dict],
    effective_actions: Sequence[str],
    raw_user_id: Optional[str] = None,
    raw_window_id: Optional[str] = None,
    allow_raw_user_id: bool = False,
) -> Dict[str, Any]:
    """Scan final serialized JSON for residual identifiers, exact timestamps, protected stations, and dangling refs."""
    violations: List[str] = []
    serialized = json.dumps(published_payload, ensure_ascii=False)

    # 1. Check graph integrity (zero dangling parentId / childIds)
    nodes = (published_payload.get("sanitized_tree") or {}).get("nodes") or []
    node_ids = {str(n.get("nodeId")) for n in nodes}
    children_actual: Dict[str, Set[str]] = {nid: set() for nid in node_ids}
    for n in nodes:
        nid = str(n.get("nodeId"))
        pid = n.get("parentId")
        if pid is not None:
            if str(pid) not in node_ids:
                violations.append(f"dangling_parent:{nid}->{pid}")
            else:
                children_actual[str(pid)].add(nid)
        for cid in n.get("childIds") or []:
            if str(cid) not in node_ids:
                violations.append(f"dangling_child:{nid}->{cid}")
    for n in nodes:
        nid = str(n.get("nodeId"))
        declared = {str(c) for c in (n.get("childIds") or [])}
        if declared != children_actual[nid]:
            violations.append(f"asymmetric_edges:{nid}")

    # 2. Check forbidden metadata keys everywhere in serialized tree
    for path, key, val in _walk_json(published_payload):
        if not allow_raw_user_id and key in _FORBIDDEN_META_KEYS:
            violations.append(f"forbidden_key:{path}")
        if not allow_raw_user_id and key in ("sensitivity_score", "necessity_score"):
            violations.append(f"leaked_gt_score:{path}")

    # 3. Check persistent user_id / window_id string leakage
    if not allow_raw_user_id:
        if raw_user_id and raw_user_id in serialized:
            violations.append("leaked_raw_user_id")
        if raw_window_id and raw_window_id in serialized:
            violations.append("leaked_raw_window_id")

    # 4. Collect protected exact timestamps, gates, and non-kept stations from raw_nodes
    any_time_kept = False
    protected_timestamps: Set[str] = set()
    protected_gates: Set[str] = set()
    protected_paytypes: Set[str] = set()
    protected_stations: Set[str] = set()
    kept_stations: Set[str] = set()

    for rnode, act in zip(raw_nodes, effective_actions):
        role = ((rnode.get("role") or {}).get("value") or "").lower()
        val = str((rnode.get("value") or {}).get("value") or "")
        if role == ROLE_TIME:
            if act == "K":
                any_time_kept = True
            elif val:
                protected_timestamps.add(val)
        elif role == ROLE_GATE and act != "K" and val:
            protected_gates.add(val)
        elif role == ROLE_PAYTYPE and act != "K" and val:
            protected_paytypes.add(val)
        elif role == ROLE_STATION and val:
            if act == "K":
                kept_stations.add(val)
            else:
                protected_stations.add(val)

    if not any_time_kept:
        if _EXACT_TS_RE.search(serialized):
            violations.append("leaked_exact_timestamp_pattern")
        for ts in protected_timestamps:
            if ts in serialized:
                violations.append(f"leaked_exact_timestamp:{ts}")

    for pt in protected_paytypes:
        for n in nodes:
            n_role = ((n.get("role") or {}).get("value") or "").lower()
            if n_role == ROLE_PAYTYPE:
                n_val = str((n.get("value") or {}).get("value") or "")
                if n_val == pt:
                    violations.append(f"leaked_paytype:{pt}")
                    break

    for gate in protected_gates:
        gate_pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(gate)}(?![A-Za-z0-9_])")
        for n in nodes:
            n_role = ((n.get("role") or {}).get("value") or "").lower()
            meta = n.get("metro_meta") or {}
            if str(meta.get("device_id", "")) == gate or str(meta.get("gate_id", "")) == gate:
                violations.append(f"leaked_gate:{gate}")
                break
            if n_role == ROLE_GATE:
                val_s = str((n.get("value") or {}).get("value") or "")
                desc_s = str((n.get("description") or {}).get("value") or "")
                if gate_pat.search(val_s) or gate_pat.search(desc_s):
                    violations.append(f"leaked_gate:{gate}")
                    break
            elif n_role in (ROLE_EVENT, ROLE_TRIP) and gate not in kept_stations:
                val_s = str((n.get("value") or {}).get("value") or "")
                desc_s = str((n.get("description") or {}).get("value") or "")
                # Ignore synthetic opaque trip references like 'trip_1' or 'Trip 1'
                desc_clean = re.sub(r"\btrip_\d+\b", "", desc_s, flags=re.IGNORECASE)
                if gate_pat.search(val_s) or gate_pat.search(desc_clean):
                    violations.append(f"leaked_gate:{gate}")
                    break

    # Protected stations that were NOT also legitimately kept elsewhere in the same graph
    strictly_protected_stations = protected_stations - kept_stations
    for st in strictly_protected_stations:
        for n in nodes:
            n_role = ((n.get("role") or {}).get("value") or "").lower()
            if n_role in (ROLE_STATION, ROLE_EVENT, ROLE_TRIP):
                val_s = str((n.get("value") or {}).get("value") or "")
                desc_s = str((n.get("description") or {}).get("value") or "")
                meta_st = str((n.get("metro_meta") or {}).get("station_id") or "")
                if (
                    val_s == st
                    or meta_st == st
                    or re.search(rf"(?<![A-Za-z0-9_]){re.escape(st)}(?![A-Za-z0-9_])", desc_s)
                ):
                    violations.append(f"leaked_protected_station:{st}")
                    break

    return {
        "passed": len(violations) == 0,
        "num_violations": len(violations),
        "violations": sorted(set(violations)),
    }


def apply_k_anonymity_actions(
    variants_nodes: Sequence[Sequence[Dict]],
    k: int = 5,
    time_bin_minutes: int = 60,
    station_profiles: Optional[Dict[str, StationProfile]] = None,
    sample_ids: Optional[Sequence[str]] = None,
) -> List[List[str]]:
    """Task-agnostic trajectory k-anonymity baseline."""
    traj_samples: Dict[Tuple[Tuple[str, str], ...], Set[str]] = {}
    per_variant_sig: List[Tuple[Tuple[str, str], ...]] = []

    for idx, nodes in enumerate(variants_nodes):
        by_trip: Dict[str, Dict[str, str]] = {}
        for node in nodes:
            meta = node.get("metro_meta") or {}
            tid = str(meta.get("trip_key", ""))
            if not tid:
                continue
            role_val = ((node.get("role") or {}).get("value") or "").lower()
            raw_val = str((node.get("value") or {}).get("value") or "")
            slot = by_trip.setdefault(tid, {})
            if role_val == ROLE_STATION and "station" not in slot:
                sid = str(meta.get("station_id", raw_val))
                slot["station"], _ = _coarsen_station(sid, str(meta.get("line_id", "X")), station_profiles)
            elif role_val == ROLE_TIME and "time" not in slot:
                slot["time"] = _bucket_timestamp(raw_val, bin_minutes=time_bin_minutes)

        traj_sig = tuple(sorted((v.get("station", "?"), v.get("time", "?")) for v in by_trip.values()))
        sid_key = sample_ids[idx] if sample_ids is not None else str(idx)
        traj_samples.setdefault(traj_sig, set()).add(sid_key)
        per_variant_sig.append(traj_sig)

    all_actions: List[List[str]] = []
    for nodes, traj_sig in zip(variants_nodes, per_variant_sig):
        suppress_traj = len(traj_samples.get(traj_sig, set())) < k
        acts: List[str] = []
        for node in nodes:
            role_val = ((node.get("role") or {}).get("value") or "").lower()
            if role_val in (ROLE_USER, ROLE_GATE, ROLE_PAYTYPE):
                acts.append("R")
            elif suppress_traj and role_val in (ROLE_TRIP, ROLE_EVENT, ROLE_STATION, ROLE_TIME):
                acts.append("R")
            elif role_val in (ROLE_TIME, ROLE_STATION):
                acts.append("A")
            else:
                acts.append("K")
        all_actions.append(acts)
    return all_actions


def apply_dp_sanitization(
    nodes: Sequence[Dict],
    station_profiles: Dict[str, StationProfile],
    epsilon: float = 1.0,
    seed: int = 0,
) -> Tuple[List[str], List[Dict]]:
    """Task-agnostic Local Differential Privacy baseline producing clean sanitized nodes."""
    rng = random.Random(seed)
    line_stations: Dict[str, List[str]] = {}
    for sid, prof in station_profiles.items():
        line_stations.setdefault(prof.line_id, []).append(sid)
    all_sids = sorted(station_profiles.keys())

    p_keep = math.exp(epsilon) / (math.exp(epsilon) + max(1.0, 5.0))
    lap_scale = 30.0 / max(0.05, epsilon)

    # First perturb station/time on a copy of raw nodes, then run full uniform sanitization!
    perturbed_raw = copy.deepcopy(list(nodes))
    actions: List[str] = []
    for node in perturbed_raw:
        role_val = ((node.get("role") or {}).get("value") or "").lower()
        meta = node.get("metro_meta") or {}
        if role_val in (ROLE_USER, ROLE_GATE, ROLE_PAYTYPE):
            actions.append("R")
        elif role_val == ROLE_TIME:
            raw_ts = str((node.get("value") or {}).get("value") or "")
            u = rng.random() - 0.5
            noise_min = -lap_scale * math.copysign(1.0, u) * math.log(1.0 - 2.0 * abs(u) + 1e-12)
            parts = raw_ts.split()
            if len(parts) >= 2 and ":" in parts[1]:
                hh, mm = [int(x) for x in parts[1].split(":")[:2]]
                total_m = max(0, min(24 * 60 - 1, int(round(hh * 60 + mm + noise_min))))
                nh, nm = divmod(total_m, 60)
                node["value"] = {"type": "string", "value": f"{parts[0]} {nh:02d}:{nm:02d}:00"}
            actions.append("A")
        elif role_val == ROLE_STATION:
            sid = str(meta.get("station_id", ""))
            lid = str(meta.get("line_id", ""))
            cands = line_stations.get(lid, all_sids) or [sid]
            if rng.random() > p_keep and len(cands) > 1:
                alt = rng.choice([c for c in cands if c != sid])
                meta["station_id"] = alt
                node["value"] = {"type": "string", "value": alt}
                node["metro_meta"] = meta
            actions.append("A")
        else:
            actions.append("K")

    # Apply uniform container + metadata sanitization with Keep on perturbed station/time?
    # Keep perturbed station IDs as exact perturbed values while bucketing perturbed timestamps
    dp_actions = ["K" if a == "A" and ((n.get("role") or {}).get("value") or "").lower() == ROLE_STATION else a
                  for n, a in zip(perturbed_raw, actions)]
    sanitized_nodes = sanitize_graph_nodes(
        perturbed_raw,
        dp_actions,
        station_profiles=station_profiles,
        session_id=generate_independent_session_id(),
        time_bin_minutes=30,
    )
    return actions, sanitized_nodes
