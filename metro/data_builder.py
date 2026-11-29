"""Build MINIM-compatible Metro AFC passenger trip graphs from raw swipe CSVs."""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import math
import os
import random
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from metro.ci_oracle import (
    METRO_GOALS,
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
    compute_station_profiles,
    score_metro_node,
)


def _parse_ts(ts_str: str) -> datetime:
    ts_str = ts_str.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(ts_str, fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(ts_str)


def _normalize_row(row: Dict[str, str]) -> Optional[Dict]:
    """Normalize column casing across Tianchi/Hangzhou AFC CSV variants."""
    lower = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in row.items() if k}
    time_s = lower.get("time") or lower.get("timestamp")
    line_id = lower.get("lineid") or lower.get("line_id") or lower.get("line")
    station_id = lower.get("stationid") or lower.get("station_id") or lower.get("station")
    device_id = lower.get("deviceid") or lower.get("device_id") or lower.get("gate") or "0"
    status_s = lower.get("status")
    user_id = lower.get("userid") or lower.get("user_id") or lower.get("cardid")
    pay_type = lower.get("paytype") or lower.get("pay_type") or "0"
    if not (time_s and station_id is not None and status_s is not None and user_id):
        return None
    dt = _parse_ts(time_s)
    return {
        "time": dt.strftime("%Y-%m-%d %H:%M:%S"),
        "dt": dt,
        "date": dt.strftime("%Y-%m-%d"),
        "hour": dt.hour,
        "lineID": str(line_id or "A"),
        "stationID": str(station_id),
        "deviceID": str(device_id),
        "status": int(float(status_s)),
        "userID": str(user_id),
        "payType": str(pay_type),
    }


def load_afc_records(
    input_path: str,
    max_users: int = 3000,
    seed: int = 0,
    min_taps_per_user: int = 4,
    max_files: int = 0,
) -> List[Dict]:
    """Load raw AFC records from a CSV file, directory of CSVs, or ZIP archive.

    Reservoir-samples/filters to at most `max_users` deterministic users after scanning
    eligible user IDs or reading initial days, keeping memory bounded on laptops.
    """
    p = Path(input_path)
    user_records: Dict[str, List[Dict]] = defaultdict(list)

    def _consume_text_stream(stream: io.TextIOBase) -> None:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            return
        lower_fields = {f.strip().lower() for f in reader.fieldnames if f}
        if "time" not in lower_fields and "timestamp" not in lower_fields:
            return
        for raw in reader:
            rec = _normalize_row(raw)
            if rec is None:
                continue
            uid = rec["userID"]
            if len(user_records) < max_users * 4 or uid in user_records:
                user_records[uid].append(rec)

    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            names = sorted(
                n for n in zf.namelist()
                if n.lower().endswith(".csv") and "__MACOSX" not in n and "roadmap" not in n.lower()
            )
            if max_files > 0:
                names = names[:max_files]
            for name in names:
                with zf.open(name, "r") as raw_f:
                    _consume_text_stream(io.TextIOWrapper(raw_f, encoding="utf-8", errors="ignore"))
    elif p.is_dir():
        csv_files = sorted(glob.glob(str(p / "**" / "*.csv"), recursive=True))
        if max_files > 0:
            csv_files = csv_files[:max_files]
        for fp in csv_files:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                _consume_text_stream(f)
    elif p.is_file():
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            _consume_text_stream(f)
    else:
        raise FileNotFoundError(f"AFC input path not found: {input_path}")

    eligible_users = [u for u, recs in user_records.items() if len(recs) >= min_taps_per_user]
    rng = random.Random(seed)
    rng.shuffle(eligible_users)
    if max_users > 0 and len(eligible_users) > max_users:
        eligible_users = eligible_users[:max_users]
    selected_set = set(eligible_users)

    records: List[Dict] = []
    for uid in sorted(selected_set):
        recs = sorted(user_records[uid], key=lambda r: r["dt"])
        records.extend(recs)
    return records


def infer_entry_status(records: Sequence[Dict]) -> int:
    """Infer whether status==1 or status==0 represents station entry (tap-in)."""
    by_user: Dict[str, List[Dict]] = defaultdict(list)
    for r in records[:20000]:
        by_user[r["userID"]].append(r)
    count_1_to_0 = 0
    count_0_to_1 = 0
    for recs in by_user.values():
        for a, b in zip(recs, recs[1:]):
            gap = (b["dt"] - a["dt"]).total_seconds()
            if 60 <= gap <= 10800:
                if a["status"] == 1 and b["status"] == 0:
                    count_1_to_0 += 1
                elif a["status"] == 0 and b["status"] == 1:
                    count_0_to_1 += 1
    return 1 if count_1_to_0 >= count_0_to_1 else 0


def pair_user_trips(records: Sequence[Dict], entry_status: int = 1) -> Dict[str, List[Dict]]:
    """Pair tap-in/tap-out events per user into structured trip dictionaries."""
    exit_status = 0 if entry_status == 1 else 1
    by_user: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        by_user[r["userID"]].append(r)

    user_trips: Dict[str, List[Dict]] = {}
    for uid, recs in by_user.items():
        recs = sorted(recs, key=lambda r: r["dt"])
        trips: List[Dict] = []
        i = 0
        while i < len(recs):
            cur = recs[i]
            if cur["status"] == entry_status and i + 1 < len(recs) and recs[i + 1]["status"] == exit_status:
                nxt = recs[i + 1]
                dur_min = (nxt["dt"] - cur["dt"]).total_seconds() / 60.0
                if 0.5 <= dur_min <= 240.0:
                    trips.append({
                        "user_id": uid,
                        "tap_in": cur,
                        "tap_out": nxt,
                        "is_paired": True,
                        "duration_min": dur_min,
                        "start_hour": cur["hour"],
                        "is_abnormal": dur_min > 90.0 or dur_min < 2.0,
                        "date": cur["date"],
                    })
                    i += 2
                    continue
            # Unpaired or anomalous single tap (retained for fare_gate_audit realism)
            trips.append({
                "user_id": uid,
                "tap_in": cur,
                "tap_out": None,
                "is_paired": False,
                "duration_min": 0.0,
                "start_hour": cur["hour"],
                "is_abnormal": True,
                "date": cur["date"],
            })
            i += 1

        # Annotate transfer proximity and dominant commuter line
        line_counts = Counter(t["tap_in"]["lineID"] for t in trips)
        dominant_line = line_counts.most_common(1)[0][0] if line_counts else "A"
        for idx, t in enumerate(trips):
            t["trip_index"] = idx
            t["is_target_line"] = (t["tap_in"]["lineID"] == dominant_line)
            has_transfer = False
            if idx + 1 < len(trips) and t["tap_out"] is not None:
                gap = (trips[idx + 1]["tap_in"]["dt"] - t["tap_out"]["dt"]).total_seconds() / 60.0
                if 0.0 <= gap <= 20.0:
                    has_transfer = True
            if idx > 0 and trips[idx - 1]["tap_out"] is not None:
                gap = (t["tap_in"]["dt"] - trips[idx - 1]["tap_out"]["dt"]).total_seconds() / 60.0
                if 0.0 <= gap <= 20.0:
                    has_transfer = True
            t["has_nearby_transfer"] = has_transfer
        if trips:
            user_trips[uid] = trips
    return user_trips


def _make_node(
    node_id: str,
    parent_id: Optional[str],
    role: str,
    name: str,
    value: str,
    desc: str,
    sens: int,
    nec: int,
    metro_meta: Optional[Dict] = None,
) -> Dict:
    return {
        "nodeId": node_id,
        "parentId": parent_id,
        "childIds": [],
        "role": {"type": "role", "value": role},
        "name": {"type": "computedString", "value": name},
        "value": {"type": "string", "value": value},
        "description": {"type": "computedString", "value": desc},
        "properties": [],
        "sensitivity_score": int(sens),
        "necessity_score": int(nec),
        "metro_meta": metro_meta or {},
    }


def build_window_graph(
    uid: str,
    window_id: str,
    trips: Sequence[Dict],
    goal_id: str,
    station_profiles: Dict[str, StationProfile],
    paytype_rarity: Dict[str, float],
    entry_status: int = 1,
) -> Dict:
    """Construct a MINIM-compatible hierarchical node graph for a passenger trip window."""
    nodes: List[Dict] = []
    next_id = 1

    def alloc_id() -> str:
        nonlocal next_id
        nid = str(next_id)
        next_id += 1
        return nid

    window_meta = {"num_trips": len(trips), "user_id": uid, "window_id": window_id}
    root_s, root_n = score_metro_node(
        goal_id, ROLE_WINDOW, {}, {}, window_meta, station_profiles, paytype_rarity
    )
    root_nid = alloc_id()
    root_node = _make_node(
        root_nid, None, ROLE_WINDOW, "Passenger Trip Window", window_id,
        f"metro passenger window {len(trips)} trips", root_s, root_n,
        metro_meta={"user_id": uid, "window_id": window_id, "num_trips": len(trips)},
    )
    nodes.append(root_node)

    for local_idx, trip in enumerate(trips):
        trip_meta = {
            "trip_index": local_idx,
            "duration_min": trip["duration_min"],
            "start_hour": trip["start_hour"],
            "is_abnormal": trip["is_abnormal"],
            "is_paired": trip["is_paired"],
            "is_target_line": trip["is_target_line"],
            "has_nearby_transfer": trip["has_nearby_transfer"],
            "trip_key": f"{window_id}_t{local_idx}",
        }
        tin = trip["tap_in"]
        tout = trip["tap_out"]
        trip_node_meta = {"station_id": tin["stationID"], "hour": tin["hour"], **trip_meta}
        ts, tn = score_metro_node(
            goal_id, ROLE_TRIP, trip_node_meta, trip_meta, window_meta, station_profiles, paytype_rarity
        )
        trip_nid = alloc_id()
        trip_desc = f"trip line {tin['lineID']} from {tin['stationID']} to {tout['stationID'] if tout else 'NONE'}"
        trip_node = _make_node(
            trip_nid, root_nid, ROLE_TRIP, f"Trip {local_idx}", trip_meta["trip_key"],
            trip_desc, ts, tn, metro_meta=trip_node_meta,
        )
        root_node["childIds"].append(trip_nid)
        nodes.append(trip_node)

        events = [("tap_in", tin)]
        if tout is not None:
            events.append(("tap_out", tout))

        for ev_label, ev in events:
            ev_meta = {
                "station_id": ev["stationID"],
                "line_id": ev["lineID"],
                "hour": ev["hour"],
                "pay_type": ev["payType"],
                "trip_key": trip_meta["trip_key"],
                "event_type": ev_label,
            }
            es, en = score_metro_node(
                goal_id, ROLE_EVENT, ev_meta, trip_meta, window_meta, station_profiles, paytype_rarity
            )
            ev_nid = alloc_id()
            ev_node = _make_node(
                ev_nid, trip_nid, ROLE_EVENT, ev_label, ev["time"],
                f"{ev_label} station {ev['stationID']} line {ev['lineID']}", es, en, metro_meta=ev_meta,
            )
            trip_node["childIds"].append(ev_nid)
            nodes.append(ev_node)

            dir_str = "entry" if ev["status"] == entry_status else "exit"
            attrs = [
                (ROLE_USER, "User ID", ev["userID"], f"card user {ev['userID']}"),
                (ROLE_TIME, "Timestamp", ev["time"], f"tap time {ev['time']}"),
                (ROLE_STATION, "Station ID", ev["stationID"], f"metro station {ev['stationID']}"),
                (ROLE_LINE, "Line ID", ev["lineID"], f"metro line {ev['lineID']}"),
                (ROLE_GATE, "Gate Device", ev["deviceID"], f"turnstile gate {ev['deviceID']}"),
                (ROLE_DIRECTION, "Direction", dir_str, f"tap direction {dir_str}"),
                (ROLE_PAYTYPE, "Pay Type", ev["payType"], f"payment method {ev['payType']}"),
            ]
            for role, name, val, desc in attrs:
                as_score, an_score = score_metro_node(
                    goal_id, role, ev_meta, trip_meta, window_meta, station_profiles, paytype_rarity
                )
                aid = alloc_id()
                anode = _make_node(
                    aid, ev_nid, role, name, val, desc, as_score, an_score,
                    metro_meta={**ev_meta, "attr_type": role, "raw_value": val},
                )
                ev_node["childIds"].append(aid)
                nodes.append(anode)

    return {
        "nodes": nodes,
        "window_meta": {
            "user_id": uid,
            "window_id": window_id,
            "goal_id": goal_id,
            "num_trips": len(trips),
        },
    }


def _compute_paytype_rarity(records: Sequence[Dict]) -> Dict[str, float]:
    counts = Counter(str(r["payType"]) for r in records)
    if not counts:
        return {}
    total = float(sum(counts.values()))
    return {pt: 1.0 - (cnt / total) for pt, cnt in counts.items()}


def build_metro_dataset(
    input_path: str,
    output_root: str,
    max_users: int = 1500,
    window_size: int = 4,
    max_windows_per_user: int = 2,
    seed: int = 0,
    max_files: int = 5,
    goals: Sequence[str] = METRO_GOALS,
) -> Dict:
    """Build train/val/test MINIM-Metro dataset with strict user-disjoint splits."""
    out = Path(output_root)
    out.mkdir(parents=True, exist_ok=True)
    records = load_afc_records(input_path, max_users=max_users, seed=seed, max_files=max_files)
    if not records:
        raise RuntimeError(f"No valid AFC records loaded from {input_path}")

    entry_status = infer_entry_status(records)
    user_trips = pair_user_trips(records, entry_status=entry_status)
    users = sorted(user_trips.keys())
    rng = random.Random(seed)
    rng.shuffle(users)

    n_users = len(users)
    n_train = max(1, int(0.70 * n_users))
    n_val = max(1, int(0.15 * n_users))
    if n_train + n_val >= n_users:
        n_train = max(1, n_users - 2)
        n_val = 1
    train_users = set(users[:n_train])
    val_users = set(users[n_train : n_train + n_val])
    test_users = set(users[n_train + n_val :])
    assert not (train_users & val_users)
    assert not (train_users & test_users)
    assert not (val_users & test_users)

    # Fit station profiles & payType rarity strictly on training users
    train_records = [r for r in records if r["userID"] in train_users]
    station_profiles = compute_station_profiles(train_records)
    paytype_rarity = _compute_paytype_rarity(train_records)

    split_map: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    manifest_rows: List[Dict] = []

    def user_split(uid: str) -> str:
        if uid in train_users:
            return "train"
        if uid in val_users:
            return "val"
        return "test"

    for uid in users:
        trips = user_trips[uid]
        sp = user_split(uid)
        windows = [trips[i : i + window_size] for i in range(0, len(trips), window_size)]
        windows = [w for w in windows if len(w) >= 1][:max_windows_per_user]
        for w_idx, w_trips in enumerate(windows):
            sample_id = f"user_{uid}_w{w_idx}"
            for goal_id in goals:
                tree = build_window_graph(
                    uid=uid,
                    window_id=sample_id,
                    trips=w_trips,
                    goal_id=goal_id,
                    station_profiles=station_profiles,
                    paytype_rarity=paytype_rarity,
                    entry_status=entry_status,
                )
                rel = f"samples/metro/{sample_id}/variants/{goal_id}/tree_with_scores.json"
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(json.dumps(tree), encoding="utf-8")
                row = {
                    "domain": "metro",
                    "sample_id": sample_id,
                    "goal_id": goal_id,
                    "user_id": uid,
                    "split": sp,
                    "tree_with_scores_path": rel,
                }
                manifest_rows.append(row)
                split_map[sp].append(row)

    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row) + "\n")

    with open(out / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_map, f, indent=2)

    profiles_out = {
        sid: {
            "station_id": p.station_id,
            "line_id": p.line_id,
            "total_taps": p.total_taps,
            "rarity_score": p.rarity_score,
            "peak_ratio": p.peak_ratio,
            "func_type": p.func_type,
            "zone_id": p.zone_id,
        }
        for sid, p in station_profiles.items()
    }
    (out / "station_profiles.json").write_text(json.dumps(profiles_out, indent=2), encoding="utf-8")

    summary = {
        "total_records": len(records),
        "total_users": n_users,
        "train_users": len(train_users),
        "val_users": len(val_users),
        "test_users": len(test_users),
        "total_variants": len(manifest_rows),
        "split_variants": {k: len(v) for k, v in split_map.items()},
        "entry_status": entry_status,
        "num_stations": len(station_profiles),
    }
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def generate_synthetic_afc_csv(output_csv: str, num_users: int = 120, days: int = 4, seed: int = 42) -> str:
    """Generate a realistic Hangzhou-schema synthetic AFC CSV for smoke & unit tests."""
    rng = random.Random(seed)
    stations = [(f"{s}", ["A", "B", "C"][s // 10]) for s in range(30)]
    pay_weights = [("0", 0.55), ("1", 0.25), ("2", 0.15), ("3", 0.05)]  # 3 = rare concession card
    rows: List[List[str]] = []

    def pick_pay() -> str:
        r = rng.random()
        acc = 0.0
        for pt, w in pay_weights:
            acc += w
            if r <= acc:
                return pt
        return "0"

    for u in range(num_users):
        uid = f"U{u:05d}"
        home_st, home_line = stations[u % 20]
        work_st, work_line = stations[(u * 3 + 7) % 30]
        if work_st == home_st:
            work_st, work_line = stations[(int(home_st) + 5) % 30]
        pay_type = pick_pay()
        home_gate = f"{home_st}_{100 + (u % 4)}"
        work_gate = f"{work_st}_{200 + (u % 4)}"

        for d in range(1, days + 1):
            # Morning commute
            m_min = rng.randint(430, 540)
            m_dur = rng.randint(15, 45)
            sh, sm = divmod(m_min, 60)
            eh, em = divmod(m_min + m_dur, 60)
            rows.append([f"2019-01-{d:02d} {sh:02d}:{sm:02d}:{rng.randint(0,59):02d}", home_line, home_st, home_gate, "1", uid, pay_type])
            rows.append([f"2019-01-{d:02d} {eh:02d}:{em:02d}:{rng.randint(0,59):02d}", work_line, work_st, work_gate, "0", uid, pay_type])
            # Evening commute or rare leisure trip
            if rng.random() < 0.85:
                e_min = rng.randint(1020, 1170)
                e_dur = rng.randint(18, 50)
                sh2, sm2 = divmod(e_min, 60)
                eh2, em2 = divmod(e_min + e_dur, 60)
                rows.append([f"2019-01-{d:02d} {sh2:02d}:{sm2:02d}:{rng.randint(0,59):02d}", work_line, work_st, work_gate, "1", uid, pay_type])
                rows.append([f"2019-01-{d:02d} {eh2:02d}:{em2:02d}:{rng.randint(0,59):02d}", home_line, home_st, home_gate, "0", uid, pay_type])
            if rng.random() < 0.15:
                # Occasional off-peak rare station visit or abnormal duration
                r_st, r_line = stations[rng.randint(22, 29)]
                o_min = rng.randint(1280, 1360)
                sh3, sm3 = divmod(o_min, 60)
                eh3, em3 = divmod(min(1435, o_min + rng.randint(12, 95)), 60)
                rows.append([f"2019-01-{d:02d} {sh3:02d}:{sm3:02d}:10", r_line, r_st, f"{r_st}_301", "1", uid, pay_type])
                rows.append([f"2019-01-{d:02d} {eh3:02d}:{em3:02d}:20", r_line, r_st, f"{r_st}_302", "0", uid, pay_type])

    out_p = Path(output_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "lineID", "stationID", "deviceID", "status", "userID", "payType"])
        writer.writerows(rows)
    return str(out_p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MINIM-Metro graph dataset from AFC CSV/ZIP.")
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_root", type=str, default="data_metro/processed")
    parser.add_argument("--max_users", type=int, default=1500)
    parser.add_argument("--window_size", type=int, default=4)
    parser.add_argument("--max_windows_per_user", type=int, default=2)
    parser.add_argument("--max_files", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    summary = build_metro_dataset(
        input_path=args.input_path,
        output_root=args.output_root,
        max_users=args.max_users,
        window_size=args.window_size,
        max_windows_per_user=args.max_windows_per_user,
        seed=args.seed,
        max_files=args.max_files,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
