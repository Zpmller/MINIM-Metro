"""Train and infer MINIM-Metro GATv2 scorers with strict user-disjoint splits."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from metro.ci_oracle import METRO_GOALS
from metro.featurizer import (
    build_metro_task_vocab,
    featurize_metro_variant,
    load_station_profiles,
)
from metro.sanitizer import (
    action_from_scores,
    audit_sanitized_payload,
    build_published_payload,
    generate_independent_session_id,
    sanitize_graph_nodes,
)
from train_minim_scorer import (
    balanced_score_loss,
    build_scorer,
    ci_cross_entropy,
    ci_loss,
    collate_variants,
    evaluate_variant_policy,
    label_balance_weights,
    score_batch,
    score_variant,
    set_seed,
)


def _compute_loss(args, model, batch, class_weights):
    if args.loss_type == "ci_l1":
        s_hat, n_hat = score_batch(model, batch)
        return ci_loss(
            batch["sens"], batch["nec"], s_hat, n_hat,
            alpha=args.alpha, ci_lambda=args.ci_lambda,
            sens_high_boost=args.sens_high_boost,
            nec_low_boost=args.nec_low_boost,
            nec_high_boost=args.nec_high_boost,
        )
    s_logits, n_logits = model.forward_logits(batch["node_features"], batch["edge_index"])
    if args.loss_type == "ci_ce":
        return ci_cross_entropy(
            batch["sens"], batch["nec"], s_logits, n_logits,
            alpha=args.alpha, ci_lambda=args.ci_lambda,
            sens_high_boost=args.sens_high_boost,
            nec_low_boost=args.nec_low_boost,
            nec_high_boost=args.nec_high_boost,
        )
    return balanced_score_loss(
        batch["sens"], batch["nec"], s_logits, n_logits,
        class_weights=class_weights, loss_type=args.loss_type,
        alpha=args.alpha, ci_lambda=args.ci_lambda,
    )


def train_and_evaluate(args: argparse.Namespace) -> Dict:
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(Path(args.data_root) / "feature_cache")

    with open(os.path.join(args.data_root, "split.json"), "r", encoding="utf-8") as f:
        split = json.load(f)

    tr_u = {r["user_id"] for r in split["train"]}
    va_u = {r["user_id"] for r in split["val"]}
    te_u = {r["user_id"] for r in split["test"]}
    assert not (tr_u & va_u) and not (tr_u & te_u) and not (va_u & te_u), "User leakage across splits!"

    task_vocab = build_metro_task_vocab(METRO_GOALS)
    station_profiles = load_station_profiles(args.data_root)

    train_rows = split["train"][: args.max_variants] if args.max_variants > 0 else split["train"]
    val_rows = split["val"][: args.max_variants] if args.max_variants > 0 else split["val"]
    test_rows = split["test"][: args.max_variants] if args.max_variants > 0 else split["test"]

    train_vars = [featurize_metro_variant(r, args.data_root, task_vocab, station_profiles, cache_dir) for r in train_rows]
    val_vars = [featurize_metro_variant(r, args.data_root, task_vocab, station_profiles, cache_dir) for r in val_rows]

    device = torch.device(args.device)
    model = build_scorer("gatv2", gat_hidden=args.gat_hidden, gat_heads=args.gat_heads).to(device)
    model.task_vocab = task_vocab

    class_weights = None
    if args.loss_type in ("balanced_l1", "balanced_ce"):
        class_weights = label_balance_weights(train_vars)
        if args.prior_correction:
            model.set_class_prior_correction(class_weights)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = -1e9
    best_state = None
    best_epoch = 0
    history: List[Dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_vars)))
        random.shuffle(order)
        tr_losses: List[float] = []
        for i in range(0, len(order), args.batch_size):
            batch_list = [train_vars[j] for j in order[i : i + args.batch_size]]
            batch = collate_variants(batch_list, device)
            loss, _, _ = _compute_loss(args, model, batch, class_weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_tcnps: List[float] = []
        val_tisls: List[float] = []
        with torch.no_grad():
            for v in val_vars:
                s_hat, n_hat = score_variant(model, v, device)
                tcnp, tisl = evaluate_variant_policy(v, s_hat, n_hat)
                val_tcnps.append(tcnp)
                val_tisls.append(tisl)

        mean_tcnp = float(np.mean(val_tcnps)) if val_tcnps else 0.0
        mean_tisl = float(np.mean(val_tisls)) if val_tisls else 0.0
        val_obj = mean_tcnp - 0.5 * mean_tisl
        rec = {
            "epoch": epoch,
            "train_loss": float(np.mean(tr_losses)),
            "val_tcnp": mean_tcnp,
            "val_tisl": mean_tisl,
            "val_objective": val_obj,
        }
        history.append(rec)
        print(
            f"[MINIM-Metro] epoch {epoch}/{args.epochs} | "
            f"loss={rec['train_loss']:.4f} | val_tcnp={mean_tcnp:.4f} | val_tisl={mean_tisl:.4f}",
            flush=True,
        )
        if val_obj > best_score:
            best_score = val_obj
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ckpt_path = out_dir / "model.pt"
    torch.save(
        {
            "model_type": "gatv2",
            "model_state": model.state_dict(),
            "config": {
                **vars(args),
                "task_vocab": task_vocab,
                "best_epoch": best_epoch,
                "class_weights": [w.tolist() for w in class_weights] if class_weights else None,
            },
        },
        ckpt_path,
    )
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Run test inference, build clean published payloads, and audit zero residual leakage
    model.eval()
    pred_path = out_dir / "predictions_test.jsonl"
    pub_path = out_dir / "published_test.jsonl"
    audit_failures = 0
    with open(pred_path, "w", encoding="utf-8") as pf, open(pub_path, "w", encoding="utf-8") as pubf:
        for row in test_rows:
            v = featurize_metro_variant(row, args.data_root, task_vocab, station_profiles, cache_dir)
            with torch.no_grad():
                s_hat, n_hat = score_variant(model, v, device)
            s_l = s_hat.cpu().tolist()
            n_l = n_hat.cpu().tolist()
            acts = [action_from_scores(s, n, args.tau_nec, args.tau_sens) for s, n in zip(s_l, n_l)]
            with open(v.tree_path, "r", encoding="utf-8") as tf:
                raw_tree = json.load(tf)
            nodes = raw_tree["nodes"]
            sess_id = generate_independent_session_id()
            san_nodes = sanitize_graph_nodes(
                nodes, acts, station_profiles=station_profiles, session_id=sess_id
            )
            payload = build_published_payload(row["goal_id"], san_nodes, session_id=sess_id)
            audit = audit_sanitized_payload(
                payload,
                raw_nodes=nodes,
                effective_actions=acts,
                raw_user_id=row.get("user_id"),
                raw_window_id=row.get("sample_id"),
            )
            if not audit["passed"]:
                audit_failures += 1

            pubf.write(json.dumps(payload) + "\n")
            pf.write(json.dumps({
                "meta": row,
                "scores": [
                    {"nodeId": str(nodes[i]["nodeId"]), "s_hat": s_l[i], "n_hat": n_l[i], "action": acts[i]}
                    for i in range(len(nodes))
                ],
                "published_payload": payload,
                "audit": audit,
            }) + "\n")

    assert audit_failures == 0, f"Privacy audit failed on {audit_failures} test variants!"
    return {
        "best_epoch": best_epoch,
        "best_val_objective": best_score,
        "audit_failures": audit_failures,
        "checkpoint": str(ckpt_path),
        "predictions": str(pred_path),
        "published": str(pub_path),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train MINIM-Metro GATv2 scorer.")
    p.add_argument("--data_root", type=str, default="data_metro/processed")
    p.add_argument("--output_dir", type=str, default="runs/metro_ci_ce")
    p.add_argument("--cache_dir", type=str, default="")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--gat_hidden", type=int, default=256)
    p.add_argument("--gat_heads", type=int, default=4)
    p.add_argument("--loss_type", choices=("ci_l1", "ci_ce", "balanced_l1", "balanced_ce"), default="ci_ce")
    p.add_argument("--prior_correction", action="store_true")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--ci_lambda", type=float, default=1.0)
    p.add_argument("--sens_high_boost", type=float, default=0.0)
    p.add_argument("--nec_low_boost", type=float, default=0.0)
    p.add_argument("--nec_high_boost", type=float, default=0.0)
    p.add_argument("--tau_nec", type=float, default=1.0)
    p.add_argument("--tau_sens", type=float, default=5.0)
    p.add_argument("--max_variants", type=int, default=0)
    return p


if __name__ == "__main__":
    res = train_and_evaluate(build_parser().parse_args())
    print(json.dumps(res, indent=2))
