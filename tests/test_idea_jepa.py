from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from noema.idea_jepa import (
    ARTIFACT_VERSION,
    OBSERVATION_RELATIONS,
    OBSERVATION_TYPES,
    Observation,
    audit_corpus,
    corpus_digest,
    load_corpus,
    load_fidelity_protocol,
    observation_features,
    run_idea_jepa,
    source_masks,
)

CORPUS = Path(__file__).parents[1] / "data" / "ideas"
PROTOCOL = CORPUS.parent / "idea_fidelity_protocol_v1.json"


class IdeaCorpusTests(unittest.TestCase):
    def test_real_corpus_and_source_masks(self) -> None:
        bundles = load_corpus(CORPUS)
        masks = source_masks(bundles, seed=7)

        self.assertGreaterEqual(len(bundles), 8)
        self.assertTrue(all(len(bundle.sources) >= 4 for bundle in bundles))
        self.assertTrue(all(len(bundle.observations) >= 12 for bundle in bundles))
        self.assertEqual(masks, source_masks(bundles, seed=7))
        self.assertTrue(all(observation.type in OBSERVATION_TYPES for bundle in bundles for observation in bundle.observations))
        self.assertTrue(all(observation.relation in OBSERVATION_RELATIONS for bundle in bundles for observation in bundle.observations))
        self.assertTrue(all(len({card.id for card in bundle.observations}) == len(bundle.observations) for bundle in bundles))
        audit = audit_corpus(bundles)
        self.assertEqual((audit["ideas"], audit["sources"], audit["observations"]), (8, 34, 102))
        self.assertTrue(audit["provenance_complete"])
        protocol = load_fidelity_protocol(PROTOCOL, bundles)
        self.assertEqual(protocol.version, "1")
        self.assertEqual(len(protocol.digest), 64)
        for bundle in bundles:
            idea_masks = [mask for mask in masks if mask.idea_id == bundle.id]
            validation_source = next(mask.target_source_id for mask in idea_masks if mask.split == "validation")
            for mask in idea_masks:
                self.assertNotIn(mask.target_source_id, mask.context_source_ids)
                if mask.split == "train":
                    self.assertNotIn(validation_source, (*mask.context_source_ids, mask.target_source_id))

    def test_hash_features_ignore_sampler_and_provenance_metadata(self) -> None:
        card = Observation("card-a", "idea-a", "source-a", "Evidence", "supports", "A source-grounded scientific claim.", "Results", "page 1")
        renamed = Observation("card-b", "idea-b", "source-b", "Limitation", "qualifies", card.text, "Other", "page 9")

        self.assertEqual(observation_features((card,)), observation_features((renamed,)))
        self.assertEqual(len(observation_features((card,))[0]), 1024)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires the jepa extra")
    def test_scientific_idea_jepa_regression(self) -> None:
        import torch

        bundles = load_corpus(CORPUS)
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = [Path(tmpdir) / name for name in ("first", "second")]
            results = [
                run_idea_jepa(
                    CORPUS,
                    output,
                    steps=80,
                    split_seed=7,
                    init_seed=7,
                    protocol=PROTOCOL,
                )
                for output in outputs
            ]
            other_init = Path(tmpdir) / "other-init"
            run_idea_jepa(
                CORPUS,
                other_init,
                steps=80,
                split_seed=7,
                init_seed=8,
                protocol=PROTOCOL,
            )

            metrics = results[0].metrics
            self.assertTrue(all(math.isfinite(value) for value in metrics.values() if isinstance(value, float)))
            self.assertLess(metrics["train_final_loss"], metrics["train_initial_loss"])
            for baseline in ("mean_hashing", "untrained", "type_only"):
                self.assertTrue(any(baseline in name for name in metrics))
            self.assertFalse(metrics["target_has_grad"])
            self.assertGreater(metrics["ema_delta"], 0)
            self.assertGreater(metrics["target_variance"], 1e-6)
            self.assertGreater(metrics["effective_rank"], 1)
            self.assertTrue(results[0].acceptance_passed)
            self.assertGreater(metrics["trained_retrieval_mrr"], metrics["mean_hashing_retrieval_mrr"])
            for name in (
                "fidelity_identity_accuracy",
                "fidelity_confusion_accuracy",
                "fidelity_evidence_recall5",
                "fidelity_evidence_ndcg5",
                "fidelity_relationship_accuracy",
                "fidelity_source_addition_accuracy",
                "fidelity_source_ablation_neighbor_jaccard3_floor",
                "fidelity_provenance_coverage",
            ):
                self.assertIn(name, metrics)

            checkpoint = torch.load(outputs[0] / "model.pt", map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["artifact_version"], ARTIFACT_VERSION)
            self.assertEqual(checkpoint["corpus_digest"], corpus_digest(bundles))
            self.assertEqual((checkpoint["split_seed"], checkpoint["init_seed"]), (7, 7))
            self.assertEqual(checkpoint["evaluation_protocol"]["version"], "1")
            self.assertTrue({"context_encoder", "predictor", "target_encoder"} <= checkpoint.keys())
            ideas = json.loads((outputs[0] / "ideas.json").read_text(encoding="utf-8"))
            self.assertEqual(ideas["artifact_version"], ARTIFACT_VERSION)
            self.assertEqual(len(ideas["artifact_id"]), 64)
            self.assertEqual(checkpoint["artifact_id"], ideas["artifact_id"])
            self.assertEqual(set(ideas["ideas"]), {bundle.id for bundle in bundles})
            self.assertTrue(all(len(value["vector"]) == 128 for value in ideas["ideas"].values()))
            self.assertTrue(all(math.isfinite(item) for value in ideas["ideas"].values() for item in value["vector"]))
            self.assertTrue(all(value["observations"] and value["sources"] for value in ideas["ideas"].values()))
            self.assertTrue(all("unstable_neighbors" in value for value in ideas["ideas"].values()))
            self.assertTrue(all("provenance" in card for value in ideas["ideas"].values() for card in value["observations"]))
            evaluation = json.loads((outputs[0] / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(evaluation["artifact_id"], ideas["artifact_id"])
            self.assertEqual(evaluation["seeds"], {"split": 7, "initialization": 7})
            self.assertEqual(evaluation["fidelity_status"], "development_diagnostic_failed")
            self.assertFalse(metrics["fidelity_development_diagnostic_passed"])
            self.assertEqual(len(evaluation["fidelity_diagnostics"]["identity_queries"]), 24)
            self.assertEqual(len(evaluation["fidelity_diagnostics"]["evidence_queries"]), 24)
            other_evaluation = json.loads((other_init / "evaluation.json").read_text(encoding="utf-8"))
            other_ideas = json.loads((other_init / "ideas.json").read_text(encoding="utf-8"))
            self.assertEqual(evaluation["masks"], other_evaluation["masks"])
            self.assertNotEqual(ideas["ideas"]["jepa"]["vector"], other_ideas["ideas"]["jepa"]["vector"])
            diagnostic = (outputs[0] / "jepa.html").read_text(encoding="utf-8")
            for label in ("source and claim map", "source-held-out", "baselines", "similarity graph", "PCA", "two nearest", "effective rank", "Limitations"):
                self.assertIn(label, diagnostic)
            for source in next(bundle for bundle in bundles if bundle.id == "jepa").sources:
                self.assertIn(source.url, diagnostic)
            self.assertEqual(results[0].metrics, results[1].metrics)
            for name in ("model.pt", "ideas.json", "evaluation.json", "jepa.html"):
                hashes = [hashlib.sha256((output / name).read_bytes()).digest() for output in outputs]
                self.assertEqual(hashes[0], hashes[1])


if __name__ == "__main__":
    unittest.main()
