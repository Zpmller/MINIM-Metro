"""Unit, topology, privacy audit, and attacker-model tests for MINIM-Metro."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from metro.ci_oracle import METRO_GOALS, ROLE_STATION, ROLE_TIME, ROLE_USER
from metro.data_builder import build_metro_dataset, generate_synthetic_afc_csv
from metro.eval_utility_and_attack import _evaluate_published_privacy_attacks
from metro.featurizer import build_metro_task_vocab, featurize_metro_variant, load_station_profiles
from metro.sanitizer import (
    apply_dp_sanitization,
    apply_k_anonymity_actions,
    audit_sanitized_payload,
    build_published_payload,
    generate_independent_session_id,
    sanitize_graph_nodes,
)


class TestMetroPipeline(unittest.TestCase):
    def test_two_tasks_disjoint_split_topology_and_privacy_audit(self):
        self.assertEqual(METRO_GOALS, ("station_flow_counting", "od_matrix_estimation"))

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "synthetic_afc.csv")
            generate_synthetic_afc_csv(csv_path, num_users=40, days=3, seed=123)
            out_root = os.path.join(tmp, "processed")
            summary = build_metro_dataset(
                input_path=csv_path,
                output_root=out_root,
                max_users=40,
                window_size=4,
                max_windows_per_user=1,
                seed=0,
            )
            self.assertEqual(summary["total_users"], 40)
            self.assertEqual(summary["total_variants"], 80)

            split = json.loads((Path(out_root) / "split.json").read_text(encoding="utf-8"))
            tr_u = {r["user_id"] for r in split["train"]}
            va_u = {r["user_id"] for r in split["val"]}
            te_u = {r["user_id"] for r in split["test"]}
            self.assertEqual(len(tr_u & va_u), 0)
            self.assertEqual(len(tr_u & te_u), 0)
            self.assertEqual(len(va_u & te_u), 0)

            # Label-blind featurization
            row = split["test"][0]
            vocab = build_metro_task_vocab(METRO_GOALS)
            profiles = load_station_profiles(out_root)
            v1 = featurize_metro_variant(row, out_root, vocab, profiles)

            tree_p = Path(out_root) / row["tree_with_scores_path"]
            tree = json.loads(tree_p.read_text(encoding="utf-8"))
            raw_nodes = copy.deepcopy(tree["nodes"])
            for n in tree["nodes"]:
                n["sensitivity_score"] = 10
                n["necessity_score"] = 10
            tree_p.write_text(json.dumps(tree), encoding="utf-8")
            v2 = featurize_metro_variant(row, out_root, vocab, profiles)
            self.assertTrue((v1.node_features == v2.node_features).all().item())
            self.assertTrue((v1.edge_index == v2.edge_index).all().item())

            # Test uniform sanitization across root, trip, event, and leaf nodes
            acts = []
            for n in raw_nodes:
                role = n["role"]["value"]
                if role in (ROLE_USER, "turnstile_gate", "payment_type"):
                    acts.append("R")
                elif role in (ROLE_TIME, ROLE_STATION):
                    acts.append("A")
                else:
                    acts.append("K")

            s1 = generate_independent_session_id()
            s2 = generate_independent_session_id()
            self.assertNotEqual(s1, s2)
            self.assertNotIn(row["user_id"], s1)

            san = sanitize_graph_nodes(raw_nodes, acts, station_profiles=profiles, session_id=s1)
            payload = build_published_payload(row["goal_id"], san, session_id=s1)

            # Privacy audit must pass with 0 violations (including zero dangling refs & zero raw meta)
            audit = audit_sanitized_payload(
                payload,
                raw_nodes=raw_nodes,
                effective_actions=acts,
                raw_user_id=row["user_id"],
                raw_window_id=row["sample_id"],
            )
            self.assertTrue(audit["passed"], msg=f"Unexpected audit violations: {audit['violations']}")

            # Verify audit catches intentional leakage in metro_meta or description
            leaky_payload = copy.deepcopy(payload)
            leaky_payload["sanitized_tree"]["nodes"][0]["metro_meta"]["user_id"] = row["user_id"]
            bad_audit = audit_sanitized_payload(
                leaky_payload,
                raw_nodes=raw_nodes,
                effective_actions=acts,
                raw_user_id=row["user_id"],
                raw_window_id=row["sample_id"],
            )
            self.assertFalse(bad_audit["passed"])
            self.assertIn("leaked_raw_user_id", bad_audit["violations"])

            # Verify attacker reading ONLY serialized JSON exploits leaked user_id vs clean payload
            uid = row["user_id"]
            clean_res = _evaluate_published_privacy_attacks(
                [json.dumps(payload)], [uid], [set()], {uid: set(), "U_other": set()}, profiles
            )
            leaky_res = _evaluate_published_privacy_attacks(
                [json.dumps(leaky_payload)], [uid], [set()], {uid: set(), "U_other": set()}, profiles
            )
            self.assertEqual(leaky_res["reid_asr1"], 1.0)
            self.assertLess(clean_res["reid_asr1"], 1.0)

            # Baselines
            ka_acts = apply_k_anonymity_actions([raw_nodes, raw_nodes], k=2)
            self.assertEqual(len(ka_acts), 2)
            dp_acts, dp_nodes = apply_dp_sanitization(raw_nodes, profiles, epsilon=1.0, seed=0)
            self.assertEqual(len(dp_acts), len(raw_nodes))
            self.assertGreater(len(dp_nodes), 0)


if __name__ == "__main__":
    unittest.main()
