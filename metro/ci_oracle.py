"""Contextual Integrity (CI) rule oracle and empirical risk profiler for Metro AFC graphs.

Restricted to the two core transit analytics tasks:
1. station_flow_counting: Station-level inflow/outflow counting per time bucket.
2. od_matrix_estimation: Origin-Destination matrix estimation over paired trips.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

METRO_GOALS: Tuple[str, ...] = (
    "station_flow_counting",
    "od_matrix_estimation",
)

ROLE_WINDOW = "metro_window"
ROLE_TRIP = "metro_trip"
ROLE_EVENT = "tap_event"
ROLE_USER = "user_token"
ROLE_TIME = "timestamp"
ROLE_STATION = "station"
ROLE_LINE = "line"
ROLE_GATE = "turnstile_gate"
ROLE_DIRECTION = "direction"
ROLE_PAYTYPE = "payment_type"


@dataclass
class StationProfile:
    """Empirical station statistics computed from training records only."""

    station_id: str
    line_id: str
    total_taps: int
    rarity_score: float  # 0..1, higher means sparser / easier to re-identify
    peak_ratio: float    # fraction of taps during morning/evening rush hours
    func_type: str       # residential / cbd_work / hub / leisure_medical
    zone_id: str         # coarsened spatial zone for Abstract policy


def _clamp_score(val: float) -> int:
    return int(max(0, min(10, round(val))))


def _is_peak_hour(hour: int) -> bool:
    return (7 <= hour <= 9) or (17 <= hour <= 19)


def compute_station_profiles(records: Iterable[Dict]) -> Dict[str, StationProfile]:
    """Compute empirical station rarity, peak ratio, and zone grouping from train records."""
    counts: Dict[str, int] = {}
    morning_in: Dict[str, int] = {}
    evening_in: Dict[str, int] = {}
    peak_taps: Dict[str, int] = {}
    line_of: Dict[str, str] = {}

    for rec in records:
        sid = str(rec["stationID"])
        lid = str(rec["lineID"])
        hour = int(rec["hour"])
        status = int(rec["status"])
        counts[sid] = counts.get(sid, 0) + 1
        line_of.setdefault(sid, lid)
        if _is_peak_hour(hour):
            peak_taps[sid] = peak_taps.get(sid, 0) + 1
        if 7 <= hour <= 9 and status == 1:
            morning_in[sid] = morning_in.get(sid, 0) + 1
        if 17 <= hour <= 19 and status == 1:
            evening_in[sid] = evening_in.get(sid, 0) + 1

    if not counts:
        return {}

    max_log = max(math.log1p(c) for c in counts.values()) or 1.0
    profiles: Dict[str, StationProfile] = {}
    for sid, total in counts.items():
        rarity = 1.0 - (math.log1p(total) / max_log)
        p_ratio = peak_taps.get(sid, 0) / float(max(1, total))
        m_in = morning_in.get(sid, 0)
        e_in = evening_in.get(sid, 0)
        if p_ratio < 0.28:
            func_type = "leisure_medical"
        elif m_in > 1.4 * max(1, e_in):
            func_type = "residential"
        elif e_in > 1.4 * max(1, m_in):
            func_type = "cbd_work"
        else:
            func_type = "hub"

        lid = line_of[sid]
        sid_num = int(sid) if sid.isdigit() else abs(hash(sid)) % 100
        zone_id = f"Line_{lid}_Zone_{sid_num // 6}"
        profiles[sid] = StationProfile(
            station_id=sid,
            line_id=lid,
            total_taps=total,
            rarity_score=float(max(0.0, min(1.0, rarity))),
            peak_ratio=float(p_ratio),
            func_type=func_type,
            zone_id=zone_id,
        )
    return profiles


def _base_sensitivity(
    attr_type: str,
    meta: Dict,
    station_profiles: Dict[str, StationProfile],
    paytype_rarity: Optional[Dict[str, float]] = None,
) -> float:
    """Compute empirical sensitivity in [0, 10] from attribute type and rarity."""
    sid = str(meta.get("station_id", ""))
    prof = station_profiles.get(sid)
    st_rarity = prof.rarity_score if prof else 0.5
    hour = int(meta.get("hour", 12))
    off_peak_risk = 1.0 if (hour < 6 or hour >= 22) else (0.5 if not _is_peak_hour(hour) else 0.0)

    if attr_type == ROLE_WINDOW:
        return 0.0
    if attr_type == ROLE_TRIP:
        return 3.0 + 3.0 * st_rarity + 1.5 * off_peak_risk
    if attr_type == ROLE_EVENT:
        return 2.0 + 2.0 * st_rarity
    if attr_type == ROLE_USER:
        return 10.0
    if attr_type == ROLE_GATE:
        return 7.0 + 2.0 * st_rarity
    if attr_type == ROLE_TIME:
        return 5.5 + 3.0 * off_peak_risk + 1.0 * st_rarity
    if attr_type == ROLE_STATION:
        func_bonus = 2.5 if (prof and prof.func_type == "leisure_medical") else 0.0
        return 2.5 + 5.5 * st_rarity + func_bonus
    if attr_type == ROLE_PAYTYPE:
        pt = str(meta.get("pay_type", "0"))
        pt_rare = (paytype_rarity or {}).get(pt, 0.3)
        return 4.0 + 5.0 * pt_rare
    if attr_type == ROLE_LINE:
        return 2.0 + 1.5 * st_rarity
    if attr_type == ROLE_DIRECTION:
        return 0.0
    return 0.0


def _trip_relevance_for_goal(goal_id: str, trip_meta: Dict) -> bool:
    """Determine instance-level trip necessity for the two metro tasks."""
    if goal_id == "station_flow_counting":
        # Station inflow/outflow counting includes both paired trips and single taps
        return True
    if goal_id == "od_matrix_estimation":
        # OD estimation requires valid paired origin-destination trips
        return bool(trip_meta.get("is_paired", True))
    return True


def score_metro_node(
    goal_id: str,
    attr_type: str,
    node_meta: Dict,
    trip_meta: Dict,
    window_meta: Dict,
    station_profiles: Dict[str, StationProfile],
    paytype_rarity: Optional[Dict[str, float]] = None,
) -> Tuple[int, int]:
    """Return integer (sensitivity_score, necessity_score) in [0, 10] for a metro graph node."""
    if goal_id not in METRO_GOALS:
        raise ValueError(f"Unsupported metro goal_id: {goal_id}")

    sens = _base_sensitivity(attr_type, node_meta, station_profiles, paytype_rarity)
    if attr_type == ROLE_WINDOW:
        return _clamp_score(sens), 4

    relevant_trip = _trip_relevance_for_goal(goal_id, trip_meta)

    if attr_type == ROLE_TRIP:
        return _clamp_score(sens), (8 if relevant_trip else 0)

    if attr_type == ROLE_EVENT:
        return _clamp_score(sens), (7 if relevant_trip else 0)

    if not relevant_trip:
        return _clamp_score(sens), 0

    nec_table: Dict[str, Dict[str, int]] = {
        "station_flow_counting": {
            ROLE_STATION: 10,
            ROLE_DIRECTION: 10,
            ROLE_TIME: 8,
            ROLE_LINE: 0,
            ROLE_USER: 0,
            ROLE_GATE: 0,
            ROLE_PAYTYPE: 0,
        },
        "od_matrix_estimation": {
            ROLE_STATION: 10,
            ROLE_DIRECTION: 9,
            ROLE_TIME: 7,
            ROLE_LINE: 8,
            ROLE_USER: 0,
            ROLE_GATE: 0,
            ROLE_PAYTYPE: 0,
        },
    }
    nec = nec_table[goal_id].get(attr_type, 0)
    return _clamp_score(sens), nec
