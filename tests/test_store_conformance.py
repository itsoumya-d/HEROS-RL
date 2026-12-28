import unittest
from heros_rl.crawl_index import ManifestStaticAnalyzer
from heros_rl.targets import (
    CAPABILITY_MATRIX,
    InvalidRecordError,
    TelemetryDataStore,
    UnsupportedCapabilityError,
    get_store,
    list_targets,
)
from heros_rl.targets.benchmark import run_store_benchmark


class TestStoreConformance(unittest.TestCase):
    ALL_TARGETS = ("postgres", "mysql", "databricks")

    def setUp(self):
        self.analyzer = ManifestStaticAnalyzer()
        self.sample_record = self.analyzer.analyze(
            {
                "package": "com.example.voice",
                "version_code": 42,
                "version_name": "2.4.0",
                "min_sdk": 24,
                "target_sdk": 34,
                "permissions": [
                    "android.permission.INTERNET",
                    "android.permission.RECORD_AUDIO",
                ],
                "components": [{"name": "com.example.voice.CallReceiver", "exported": True}],
            },
            class_dump=["com.appsflyer.AFKeystore"],
        )

    def test_protocol_and_capability_table_contract(self):
        self.assertEqual(set(list_targets()), set(self.ALL_TARGETS))
        for target_name in self.ALL_TARGETS:
            with self.subTest(target=target_name):
                store = get_store(target_name)
                self.assertIsInstance(store, TelemetryDataStore)
                self.assertEqual(store.dialect, target_name)
                self.assertEqual(store.capabilities.to_dict(), CAPABILITY_MATRIX[target_name])
                if target_name in ("mysql", "databricks"):
                    self.assertFalse(store.supports("returning_clause"))
                    self.assertFalse(store.supports("transactional_ddl"))
                else:
                    self.assertTrue(store.supports("returning_clause"))
                    self.assertTrue(store.supports("transactional_ddl"))

    def test_valid_manifest_upsert_parameters_and_syntax(self):
        for target_name in self.ALL_TARGETS:
            with self.subTest(target=target_name):
                store = get_store(target_name)
                result = store.build_upsert_sql(self.sample_record)
                self.assertEqual(len(result["params"]), 10)
                self.assertEqual(result["params"][0], "com.example.voice")
                self.assertEqual(result["params"][1], 42)
                if target_name == "postgres":
                    self.assertIn("$1, $2", result["query"])
                    self.assertIn("ON CONFLICT (package_name, version_code) DO UPDATE", result["query"])
                elif target_name == "databricks":
                    self.assertIn("MERGE INTO `app_manifest_telemetry`", result["query"])
                    self.assertEqual(result["query"].count("?"), 10)
                    self.assertNotIn("$1", result["query"])
                    self.assertNotIn("%s", result["query"])
                else:
                    self.assertIn("%s, %s", result["query"])
                    self.assertIn("AS incoming ON DUPLICATE KEY UPDATE", result["query"])
                    self.assertNotIn("$1", result["query"])

    def test_postgres_delegation_preserves_crawl_index_output(self):
        pg_store = get_store("postgres")
        expected = self.analyzer.generate_postgres_upsert_sql(self.sample_record)
        actual = pg_store.build_upsert_sql(self.sample_record, returning=False)
        self.assertEqual(actual, expected)

    def test_returning_capability_enforced_per_target(self):
        for target_name in self.ALL_TARGETS:
            with self.subTest(target=target_name):
                store = get_store(target_name)
                if store.supports("returning_clause"):
                    out = store.build_upsert_sql(self.sample_record, returning=True)
                    self.assertIn("RETURNING package_name, version_code;", out["query"])
                else:
                    with self.assertRaises(UnsupportedCapabilityError):
                        store.build_upsert_sql(self.sample_record, returning=True)

    def test_invalid_record_rejected_uniformly(self):
        bad_name = self.analyzer.analyze({"package": "   ", "version_code": 1})
        bad_version = self.analyzer.analyze({"package": "com.example.app", "version_code": -3})
        for target_name in self.ALL_TARGETS:
            with self.subTest(target=target_name):
                store = get_store(target_name)
                with self.assertRaises(InvalidRecordError):
                    store.build_upsert_sql(bad_name)
                with self.assertRaises(InvalidRecordError):
                    store.build_upsert_sql(bad_version)

    def test_batch_bounded_and_unknown_target_rejected(self):
        with self.assertRaises(KeyError):
            get_store("oracle")

        for target_name in self.ALL_TARGETS:
            with self.subTest(target=target_name):
                store = get_store(target_name)
                with self.assertRaises(InvalidRecordError):
                    store.build_batch_upsert([])
                batch = store.build_batch_upsert([self.sample_record, self.sample_record])
                self.assertEqual(batch["record_count"], 2)
                self.assertEqual(len(batch["statements"]), 2)

    def test_benchmark_reports_measurable_metrics(self):
        report = run_store_benchmark(records_per_batch=100, iterations=3)
        self.assertEqual(report["baseline_targets_passed"], 2)
        self.assertEqual(report["after_targets_passed"], 3)
        self.assertEqual(report["after_checks_passed"], 18)
        self.assertGreater(report["p95_ms"], 0.0)
        self.assertGreater(report["databricks_p95_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
