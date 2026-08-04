from __future__ import annotations

import unittest

from data_pipeline.mathscavator9000.teleop.teleop_quality import retention_metrics


def row(phase: str, bucket_kg: float, delivered_kg: float) -> dict[str, object]:
    return {
        "phase": phase,
        "bucket_mass_kg": bucket_kg,
        "delivered_mass_kg": delivered_kg,
    }


class TeleopQualityTests(unittest.TestCase):
    def test_transition_load_and_existing_bed_mass_are_accounted_for(self):
        metrics = retention_metrics(
            [
                row("dig", 100.0, 10.0),
                row("carry", 98.0, 10.0),
                row("dump", 0.0, 91.0),
            ]
        )
        # 98 kg, not 100: the reference is the load at the carry step, not the
        # larger of the dig/carry pair. The 2 kg lost between them shed during
        # breakout and was never carried.
        self.assertEqual(metrics["load_reference_source"], "carry_start")
        self.assertEqual(int(metrics["carry_start_step"]), 1)
        self.assertAlmostEqual(float(metrics["bucket_load_reference_kg"]), 98.0)
        self.assertAlmostEqual(float(metrics["retained_bed_mass_kg"]), 81.0)
        self.assertAlmostEqual(float(metrics["retention_ratio"]), 81.0 / 98.0)
        self.assertAlmostEqual(float(metrics["spillage_ratio"]), 1.0 - 81.0 / 98.0)
        self.assertAlmostEqual(float(metrics["in_progress_spillage_ratio"]), 1.0 - 81.0 / 98.0)

    def test_carry_spillage_excludes_material_still_in_bucket(self):
        """Material still in the bucket is not yet spilled, nor yet delivered.

        Mid-carry with nothing dropped, in-progress spillage is zero while the
        final ratio is 1.0, because nothing has reached the bed.
        """

        metrics = retention_metrics(
            [
                row("dig", 100.0, 10.0),
                row("carry", 98.0, 10.0),
                row("carry", 98.0, 10.0),
            ]
        )
        self.assertAlmostEqual(float(metrics["in_progress_spillage_ratio"]), 0.0)
        self.assertAlmostEqual(float(metrics["spillage_ratio"]), 1.0)

    def test_in_progress_spillage_counts_material_dropped_while_carrying(self):
        """Load that leaves the bucket without reaching the bed is spillage."""

        metrics = retention_metrics(
            [
                row("dig", 100.0, 10.0),
                row("carry", 100.0, 10.0),
                row("carry", 100.0, 10.0),
                row("carry", 75.0, 10.0),
            ]
        )
        self.assertAlmostEqual(float(metrics["bucket_load_reference_kg"]), 100.0)
        self.assertAlmostEqual(float(metrics["in_progress_spillage_ratio"]), 0.25)

    def test_exactly_eighty_percent_has_twenty_percent_spillage(self):
        metrics = retention_metrics([row("dig", 100.0, 0.0), row("carry", 100.0, 0.0), row("return", 0.0, 80.0)])
        self.assertAlmostEqual(float(metrics["retention_ratio"]), 0.80)
        self.assertAlmostEqual(float(metrics["spillage_ratio"]), 0.20)

    def test_unlabeled_capture_still_resolves_carry(self):
        """Absent phase labels the carry search runs from the pre-delivery peak.

        The reference stays the carried load; there is no separate fallback
        metric to fall into.
        """

        metrics = retention_metrics(
            [
                row("dig", 20.0, 0.0),
                row("dig", 100.0, 0.0),
                row("dig", 0.0, 85.0),
            ]
        )
        self.assertEqual(metrics["load_reference_source"], "carry_start")
        self.assertEqual(int(metrics["carry_start_step"]), 1)
        self.assertAlmostEqual(float(metrics["retention_ratio"]), 0.85)

    def test_carry_label_raised_while_still_digging_is_advanced(self):
        """A carry label raised mid-dig must not become the load reference.

        The bucket holds 50 kg when the label appears but keeps filling to
        500 kg before anything is delivered, so 50 kg was never the carried
        load. The reference advances in time rather than switching to a
        different quantity, and the source label stays the same.
        """

        metrics = retention_metrics(
            [
                row("dig", 40.0, 0.0),
                row("carry", 50.0, 0.0),
                row("carry", 500.0, 0.0),
                row("dump", 0.0, 300.0),
                row("return", 0.0, 300.0),
            ]
        )
        self.assertEqual(metrics["load_reference_source"], "carry_start")
        self.assertEqual(int(metrics["carry_start_step"]), 2)
        self.assertAlmostEqual(float(metrics["bucket_load_reference_kg"]), 500.0)
        self.assertAlmostEqual(float(metrics["retention_ratio"]), 0.60)
        self.assertAlmostEqual(float(metrics["spillage_ratio"]), 0.40)

    def test_pile_contact_peak_is_not_the_denominator(self):
        """Material that sheds at breakout is not spillage.

        The bucket touches 2000 kg while buried, settles to 1000 kg once clear
        of the pile, and delivers all 1000 kg. That is a clean cycle, not 50%
        spill, so the reference must be the settled carried load.
        """

        rows = [
            row("dig", 400.0, 0.0),
            row("dig", 2000.0, 0.0),
            row("carry", 1000.0, 0.0),
            row("carry", 1000.0, 0.0),
            row("carry", 1000.0, 0.0),
            row("dump", 0.0, 1000.0),
        ]
        metrics = retention_metrics(rows)
        self.assertEqual(int(metrics["carry_start_step"]), 2)
        self.assertAlmostEqual(float(metrics["bucket_load_reference_kg"]), 1000.0)
        self.assertAlmostEqual(float(metrics["retention_ratio"]), 1.0)
        self.assertAlmostEqual(float(metrics["spillage_ratio"]), 0.0)

    def test_empty_capture_is_total_spillage(self):
        metrics = retention_metrics([])
        self.assertEqual(float(metrics["retention_ratio"]), 0.0)
        self.assertEqual(float(metrics["spillage_ratio"]), 1.0)


if __name__ == "__main__":
    unittest.main()
