"""Map-elites taxonomy tests (GPU-free)."""

import unittest

from optimizer_agent.candidates import MapElitesCandidates


class DynamicTaxonomyTests(unittest.TestCase):
    def test_new_class_is_added_even_without_new_flag(self):
        # Qwen3-Coder sometimes returns new=false for a fresh class; dynamic
        # mode must still create the cell instead of collapsing to one cell.
        population = MapElitesCandidates(
            num_map_elites=3,
            method="dynamic",
            taxonomy={},
            classify=lambda artifact, taxonomy, method: {
                "class": "matrix_ops",
                "new": False,
                "description": "matrix operations",
            },
        )
        key, _ = population.get_key("artifact", None)
        self.assertEqual(key, "matrix_ops")
        self.assertEqual(population.taxonomy["matrix_ops"], "matrix operations")

    def test_fixed_mode_rejects_unknown_classes(self):
        population = MapElitesCandidates(
            num_map_elites=2,
            method="fixed",
            taxonomy={"known": "known class"},
            classify=lambda artifact, taxonomy, method: {"class": "unknown"},
        )
        key, _ = population.get_key("artifact", None)
        self.assertEqual(key, "unclassified")

    def test_empty_class_stays_unclassified(self):
        population = MapElitesCandidates(
            num_map_elites=2,
            method="dynamic",
            taxonomy={},
            classify=lambda artifact, taxonomy, method: {"class": ""},
        )
        key, _ = population.get_key("artifact", None)
        self.assertEqual(key, "unclassified")


if __name__ == "__main__":
    unittest.main()
