from __future__ import annotations

import unittest
from pathlib import Path

from noema.idea_jepa import OBSERVATION_TYPES, Observation, load_corpus, observation_features, source_masks

CORPUS = Path(__file__).parents[1] / "data" / "ideas"


class IdeaCorpusTests(unittest.TestCase):
    def test_real_corpus_and_source_masks(self) -> None:
        bundles = load_corpus(CORPUS)
        masks = source_masks(bundles, seed=7)

        self.assertGreaterEqual(len(bundles), 8)
        self.assertTrue(all(len(bundle.sources) >= 4 for bundle in bundles))
        self.assertTrue(all(len(bundle.observations) >= 12 for bundle in bundles))
        self.assertEqual(masks, source_masks(bundles, seed=7))
        self.assertTrue(all(observation.type in OBSERVATION_TYPES for bundle in bundles for observation in bundle.observations))
        for bundle in bundles:
            idea_masks = [mask for mask in masks if mask.idea_id == bundle.id]
            validation_source = next(mask.target_source_id for mask in idea_masks if mask.split == "validation")
            for mask in idea_masks:
                self.assertNotIn(mask.target_source_id, mask.context_source_ids)
                if mask.split == "train":
                    self.assertNotIn(validation_source, (*mask.context_source_ids, mask.target_source_id))

    def test_hash_features_ignore_sampler_and_provenance_metadata(self) -> None:
        card = Observation("idea-a", "source-a", "Evidence", "A source-grounded scientific claim.", "Results", "page 1")
        renamed = Observation("idea-b", "source-b", "Limitation", card.text, "Other", "page 9")

        self.assertEqual(observation_features((card,)), observation_features((renamed,)))
        self.assertEqual(len(observation_features((card,))[0]), 1024)


if __name__ == "__main__":
    unittest.main()
