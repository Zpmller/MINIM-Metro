"""Domain-aware graph featurization for MINIM-Metro."""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from metro.ci_oracle import METRO_GOALS, StationProfile
from train_minim_scorer import (
    GAT_NODE_DIM,
    MINILM_DIM,
    UI_STRUCT_DIM,
    VariantData,
    build_depth_map,
    build_edge_index,
    hash_bow,
    minilm_embeddings,
    node_text,
    stable_hash,
    tokenize,
)


def build_metro_task_vocab(goals: Sequence[str] = METRO_GOALS) -> Dict[str, int]:
    """Deterministic consecutive task vocabulary for unique goal encoding."""
    return {g: i for i, g in enumerate(sorted(goals))}


def _metro_structural_features(
    node: Dict,
    goal_id: str,
    task_vocab: Dict[str, int],
    depth: int,
    max_depth: int,
    station_profiles: Optional[Dict[str, StationProfile]] = None,
) -> np.ndarray:
    """Build 128-d structural + spatiotemporal privacy risk vector for one node."""
    vec = np.zeros(UI_STRUCT_DIM, dtype=np.float32)
    role = ((node.get("role") or {}).get("value") or "none").lower()
    vec[stable_hash(role) % 64] = 1.0

    if goal_id not in task_vocab:
        raise ValueError(f"Unknown goal_id {goal_id!r}; expected one of {list(task_vocab.keys())}")
    task_idx = task_vocab[goal_id]
    offset = 64 + len(task_vocab)
    if offset + 14 > UI_STRUCT_DIM:
        raise ValueError("Task vocab + metro scalars exceed UI_STRUCT_DIM")
    vec[64 + task_idx] = 1.0

    meta = node.get("metro_meta") or {}
    children = node.get("childIds") or []
    sid = str(meta.get("station_id", ""))
    prof = (station_profiles or {}).get(sid)
    st_rarity = prof.rarity_score if prof else 0.5
    hour = float(meta.get("hour", meta.get("start_hour", 12)))
    off_peak = 1.0 if (hour < 6 or hour >= 22) else (0.5 if not (7 <= hour <= 9 or 17 <= hour <= 19) else 0.0)
    dur = float(meta.get("duration_min", 20.0))

    scalars = [
        float(depth) / float(max_depth + 1e-6),
        min(1.0, math.log1p(len(children)) / 5.0),
        1.0 if not children else 0.0,
        1.0 if node.get("parentId") is None else 0.0,
        st_rarity,
        off_peak,
        hour / 23.0,
        min(1.0, dur / 120.0),
        1.0 if meta.get("is_abnormal") else 0.0,
        1.0 if meta.get("is_paired", True) else 0.0,
        1.0 if meta.get("has_nearby_transfer") else 0.0,
        1.0 if meta.get("is_target_line") else 0.0,
        min(1.0, float(meta.get("num_trips", 1)) / 8.0),
        min(1.0, float(meta.get("trip_index", 0)) / 8.0),
    ]
    vec[offset : offset + len(scalars)] = np.array(scalars, dtype=np.float32)
    return vec


def featurize_metro_variant(
    row: Dict,
    data_root: str,
    task_vocab: Dict[str, int],
    station_profiles: Optional[Dict[str, StationProfile]] = None,
    cache_dir: Optional[str] = None,
) -> VariantData:
    """Featurize one metro graph variant into a GATv2-ready VariantData object."""
    rel = row["tree_with_scores_path"]
    tree_path = os.path.join(data_root, rel)

    if cache_dir:
        mtime = int(os.path.getmtime(tree_path))
        key = hashlib.sha256(f"metro_v2\0{rel}\0{len(task_vocab)}\0{mtime}".encode("utf-8")).hexdigest()
        cpath = os.path.join(cache_dir, key[:2], key + ".npz")
        if os.path.isfile(cpath):
            with np.load(cpath, allow_pickle=False) as arr:
                return VariantData(
                    variant_id=f"{row['domain']}/{row['sample_id']}/{row['goal_id']}",
                    goal_id=row["goal_id"],
                    domain=row["domain"],
                    tree_path=tree_path,
                    role_ids=torch.from_numpy(arr["role_ids"].copy()),
                    goal_ids=torch.from_numpy(arr["goal_ids"].copy()),
                    name_hash=torch.from_numpy(arr["name_hash"].copy()),
                    extras=torch.from_numpy(arr["extras"].copy()),
                    node_features=torch.from_numpy(arr["node_features"].copy()),
                    edge_index=torch.from_numpy(arr["edge_index"].copy()),
                    sens=torch.from_numpy(arr["sens"].copy()),
                    nec=torch.from_numpy(arr["nec"].copy()),
                )

    with open(tree_path, "r", encoding="utf-8") as f:
        tree = json.load(f)
    nodes = tree["nodes"]
    depth_map = build_depth_map(nodes)
    max_depth = max(depth_map.values()) if depth_map else 1

    role_ids: List[int] = []
    goal_ids: List[int] = []
    hashes: List[np.ndarray] = []
    extras: List[List[float]] = []
    sens: List[float] = []
    nec: List[float] = []
    texts: List[str] = []
    struct_feats: List[np.ndarray] = []

    goal_idx = task_vocab[row["goal_id"]]
    for node in nodes:
        role = ((node.get("role") or {}).get("value") or "none").lower()
        txt = node_text(node)
        toks = tokenize(txt)
        nid = str(node.get("nodeId"))
        depth = depth_map.get(nid, 0)
        children = node.get("childIds") or []

        role_ids.append(stable_hash(role) % 256)
        goal_ids.append(goal_idx)
        hashes.append(hash_bow(toks, 128))
        extras.append([
            float(depth) / float(max_depth + 1e-6),
            math.log1p(len(children)),
            1.0 if not children else 0.0,
            1.0 if ((node.get("value") or {}).get("value")) else 0.0,
        ])
        texts.append(txt)
        struct_feats.append(
            _metro_structural_features(
                node=node,
                goal_id=row["goal_id"],
                task_vocab=task_vocab,
                depth=depth,
                max_depth=max_depth,
                station_profiles=station_profiles,
            )
        )
        sens.append(float(node.get("sensitivity_score", 0.0)))
        nec.append(float(node.get("necessity_score", 0.0)))

    text_emb = minilm_embeddings(texts)
    assert text_emb.shape == (len(nodes), MINILM_DIM)
    node_features = np.concatenate([text_emb, np.stack(struct_feats)], axis=1).astype(np.float32)
    assert node_features.shape == (len(nodes), GAT_NODE_DIM)

    variant = VariantData(
        variant_id=f"{row['domain']}/{row['sample_id']}/{row['goal_id']}",
        goal_id=row["goal_id"],
        domain=row["domain"],
        tree_path=tree_path,
        role_ids=torch.tensor(role_ids, dtype=torch.long),
        goal_ids=torch.tensor(goal_ids, dtype=torch.long),
        name_hash=torch.tensor(np.stack(hashes), dtype=torch.float32),
        extras=torch.tensor(np.array(extras), dtype=torch.float32),
        node_features=torch.tensor(node_features, dtype=torch.float32),
        edge_index=build_edge_index(nodes),
        sens=torch.tensor(sens, dtype=torch.float32),
        nec=torch.tensor(nec, dtype=torch.float32),
    )

    if cache_dir:
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        np.savez(
            cpath,
            role_ids=variant.role_ids.numpy(),
            goal_ids=variant.goal_ids.numpy(),
            name_hash=variant.name_hash.numpy(),
            extras=variant.extras.numpy(),
            node_features=variant.node_features.numpy(),
            edge_index=variant.edge_index.numpy(),
            sens=variant.sens.numpy(),
            nec=variant.nec.numpy(),
        )
    return variant


def load_station_profiles(data_root: str) -> Dict[str, StationProfile]:
    """Load StationProfile dictionary saved alongside a processed metro dataset."""
    path = os.path.join(data_root, "station_profiles.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {sid: StationProfile(**vals) for sid, vals in raw.items()}
