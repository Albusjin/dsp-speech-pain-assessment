"""Acceptance checks for the synthetic M0 data-to-metrics pipeline."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.models.cohort import TASKS, build_cohort, read_features, read_inputs
from src.models.evaluation import evaluate, score
from src.models.folds import audit_folds, fold_version, make_folds
from src.models.synthetic import generate


class BaselineAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name) / "inputs"
        generate(root)
        cls.manifest, cls.features = read_inputs(root / "manifest.csv", root / "features.parquet")
        cls.dev = (root / "dev_pids.txt").read_text().split()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_cohort_and_boundaries(self):
        rows, funnel = build_cohort(self.manifest, self.features)
        self.assertEqual(len(rows), 360)
        self.assertEqual(funnel.rating_batches.iloc[-1], 180)
        self.assertEqual(funnel.removed.tolist(), [0, 1, 1, 0, 1, 1, 1, 1])
        self.assertTrue(rows.hnr_db.isna().any())
        self.assertTrue(rows.duplicated("pcm_hash").any())
        for task, expected in (("nrs", [1, 2, 4, 7, 3, 8]), ("ge4", [0, 0, 1, 1, 0, 1]),
                               ("three", [0, 0, 1, 2, 0, 2]), ("legacy_ge1", [0, 1, 1, 1, 1, 1]),
                               ("legacy_four", [0, 1, 2, 3, 1, 3])):
            rows, _ = build_cohort(self.manifest, self.features, task=task)
            self.assertEqual(rows.loc[rows.pid.eq("tame_p00"), "target"].tolist(), np.repeat(expected, 2).tolist())

    def test_a_contract_aliases_ratings_and_quality(self):
        frame = self.manifest.drop(columns="foreground_disturbance").rename(
            columns={"uttid": "prompt_id", "pain_score_revised": "pain_score"})
        frame["noise_relation"] = ""
        frame["pain_binary_ge4"] = frame["pain_score"].ge(4).where(frame.pain_score.notna())
        frame["pain_class_3"] = np.searchsorted([4, 7], frame["pain_score"], side="right")
        frame["pain_class_3"] = frame.pain_class_3.where(frame.pain_score.notna())
        source = frame.index[frame.prompt_id.eq("99999")][0]
        frame.loc[:1, "rating_source"] = "direct_block"
        frame.loc[:1, "rating_source_id"] = frame.loc[source, "sample_id"]
        frame.loc[source, "rating_block_id"] = frame.loc[0, "rating_block_id"]
        frame["action_label"] = frame.action_label.astype(float)
        frame.loc[2, "action_label"] = 4
        frame.loc[3, "action_label"] = np.nan
        frame.loc[4, ["external_disturbance", "noise_relation"]] = [True, "foreground"]
        rows, _ = build_cohort(frame, self.features, task="ge4")
        self.assertEqual(len(rows), 357)
        frame.loc[source, "hand"] = "R"
        with self.assertRaisesRegex(ValueError, "disagrees with its 99999"):
            build_cohort(frame, self.features, task="ge4")
        frame.loc[source, "hand"] = "L"
        frame.loc[4, "pain_class_3"] = 0
        with self.assertRaisesRegex(ValueError, "disagrees with the 4/7"):
            build_cohort(frame, self.features, task="three")

    def test_producer_partition_mixed_files_and_variant_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for variant in ("16k_full", "8k_lp35"):
                target = root / variant
                target.mkdir()
                self.features.loc[self.features.variant_id.eq(variant)].to_parquet(
                    target / "features.parquet", index=False)
            native = root / "16k_full" / "log_mel_by_pid"
            native.mkdir()
            np.savez(native / "test.npz", example=np.zeros((64, 1)))
            (root / "extraction_audit_summary.json").write_text("{}", encoding="utf8")
            self.assertEqual(set(read_features(root).variant_id), {"16k_full", "8k_lp35"})
            self.assertEqual(set(read_features(root / "16k_full").variant_id), {"16k_full"})
            self.features.iloc[:1].assign(variant_id="8k_lp35").to_parquet(
                root / "16k_full" / "features.parquet", index=False)
            with self.assertRaisesRegex(ValueError, "variant_id differs from partition"):
                read_features(root)

    def test_producer_partial_status_keeps_available_values(self):
        part = self.features.copy()
        part.loc[0, "feature_status"] = "insufficient_cycles_lt10;clipped_gt_0.1pct"
        part.loc[3, "feature_status"] = "no_voiced_frames"
        part.loc[6, "feature_status"] = "all_zero_or_constant"
        part.loc[6, "speech_frames"] = 0
        part.loc[9, "feature_status"] = "unknown_failure"
        cohort, funnel = build_cohort(self.manifest, part)
        self.assertEqual(len(cohort), 358)
        self.assertTrue(cohort.loc[cohort.sample_id.eq(part.loc[0, "sample_id"]), "hnr_db"].isna().all())
        self.assertTrue({part.loc[0, "sample_id"], part.loc[3, "sample_id"]} <= set(cohort.sample_id))
        self.assertEqual(funnel.set_index("stage").loc["not_silent", "removed"], 2)
        self.assertEqual(funnel.set_index("stage").loc["feature_ok", "removed"], 2)

    def test_bad_join_and_source_leakage(self):
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            build_cohort(self.manifest, pd.concat([self.features, self.features.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "mismatched pid"):
            build_cohort(self.manifest, self.features.assign(pid="tame_invalid"))
        with self.assertRaisesRegex(ValueError, "missing columns .*uttid"):
            build_cohort(self.manifest.drop(columns="uttid"), self.features)
        frame = self.manifest.copy()
        frame.loc[12, "pcm_hash"] = frame.loc[0, "pcm_hash"]
        with self.assertRaisesRegex(ValueError, "cross-PID source leakage.*pcm_hash"):
            build_cohort(frame, self.features)
        frame = self.manifest.copy()
        frame.loc[12, "recording_id"] = frame.loc[0, "recording_id"]
        with self.assertRaisesRegex(ValueError, "cross-PID source leakage.*recording_id"):
            build_cohort(frame, self.features)

    def test_fold_relink_and_variants(self):
        rows, _ = build_cohort(self.manifest, self.features, task="three")
        eval_rows, folds = make_folds(rows, self.dev, TASKS["three"], 42)
        self.assertEqual(len(eval_rows), 300)
        self.assertFalse(set(self.dev) & set(eval_rows.pid))
        _, shuffled = make_folds(rows.sample(frac=1, random_state=19), self.dev, TASKS["three"], 42)
        self.assertEqual(fold_version(folds), fold_version(shuffled))
        for variant in ("16k_lp35", "8k_lp35"):
            alt, _ = build_cohort(self.manifest, self.features, variant, "three")
            alt = alt.loc[alt.pid.isin(eval_rows.pid)]
            self.assertEqual(set(alt.sample_id), set(eval_rows.sample_id))
            audit = audit_folds(alt, folds, TASKS["three"])
            self.assertEqual(len(audit), 20)
            self.assertFalse(audit.filter(like="_overlap").to_numpy().any())
        tampered = folds.copy()
        tampered.loc[tampered.inner_fold.eq(-1).idxmax(), "inner_fold"] = 1
        with self.assertRaisesRegex(ValueError, "tested once"):
            audit_folds(eval_rows, tampered, TASKS["three"])

    def test_four_and_three_fold_fallback(self):
        rows, _ = build_cohort(self.manifest, self.features, task="ge4")
        eligible = sorted(set(rows.pid) - set(self.dev))
        for count in (4, 3):
            limited = rows.loc[rows.target.eq(0) | rows.pid.isin(eligible[:count])]
            _, folds = make_folds(limited, self.dev, TASKS["ge4"], 42)
            self.assertEqual(folds.outer_fold.nunique(), count)

    def test_hand_calculated_metrics_and_paired_bootstrap(self):
        example = pd.DataFrame({"pid": ["a", "a", "a", "b"],
                                "y_true": [0, 0, 1, 1], "y_pred": [0, 1, 1, 0]})
        self.assertAlmostEqual(score(example, ()), 2 / 3)
        self.assertAlmostEqual(score(example, (0, 1)), (1 / 2 + 1 / 4) / 2)
        three = pd.concat([example, pd.DataFrame({"pid": ["c"], "y_true": [2], "y_pred": [2]})])
        self.assertAlmostEqual(score(three, (0, 1, 2)), (1 / 3 + 1 / 3 + 1) / 3)
        self.assertTrue(np.isnan(score(example, (0, 1, 2))))
        rows = example.assign(task="ge4", sample_id=list("1234"), outer_fold=[0, 0, 0, 1],
                              decision_score=0., variant_id="16k_full", model="a")
        pair = pd.concat([rows, rows.assign(model="b")])
        _, differences = evaluate(pair)
        mixed = pd.concat([rows.assign(y_true=["False", "False", "True", "True"]),
                           rows.assign(model="b")])
        _, legacy_differences = evaluate(mixed)
        pd.testing.assert_frame_equal(differences, legacy_differences)
        self.assertEqual(differences.iloc[0].bootstrap_requested, 2000)
        self.assertTrue((differences[["difference", "ci_low", "ci_high"]] == 0).all().all())
        with self.assertRaisesRegex(ValueError, "unpaired"):
            evaluate(pair.iloc[:-1])


if __name__ == "__main__":
    unittest.main()
