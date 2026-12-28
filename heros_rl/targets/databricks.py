"""Databricks SQL (Delta Lake) telemetry store adapter behind TelemetryDataStore."""
from typing import Any, Dict, Sequence

from ..crawl_index import AppManifestRecord
from .base import (
    StoreCapabilities,
    UnsupportedCapabilityError,
    build_batch_for_store,
    serialize_manifest_params,
    validate_record,
)

# Databricks SQL Language Reference:
# - MERGE INTO: docs.databricks.com/en/sql/language-manual/delta-merge-into.html (no RETURNING clause)
# - Parameter markers: docs.databricks.com/en/sql/language-manual/sql-ref-parameter-marker.html (unnamed `?`)
# - Delta Lake ACID is single-statement table-scoped (no multi-statement transactional DDL or partial unique index)
DATABRICKS_CAPABILITIES = StoreCapabilities(
    target_name="databricks",
    placeholder_style="?",
    upsert_syntax="MERGE INTO ... WHEN MATCHED THEN UPDATE SET ... WHEN NOT MATCHED THEN INSERT",
    returning_clause=False,
    transactional_ddl=False,
    jsonb_binary_ops=False,
    partial_unique_index=False,
    atomic_ddl_single_stmt=True,
)


class DatabricksTelemetryStore:
    """Databricks SQL target implementing TelemetryDataStore with explicit capability limits."""

    dialect = "databricks"
    capabilities = DATABRICKS_CAPABILITIES

    def supports(self, capability: str) -> bool:
        return self.capabilities.supports(capability)

    def build_upsert_sql(self, record: AppManifestRecord, returning: bool = False) -> Dict[str, Any]:
        validate_record(record)
        if returning:
            raise UnsupportedCapabilityError(
                "databricks target does not support returning_clause (Databricks SQL MERGE INTO)"
            )
        query = (
            "MERGE INTO `app_manifest_telemetry` AS t "
            "USING (SELECT "
            "? AS `package_name`, ? AS `version_code`, ? AS `version_name`, "
            "? AS `min_sdk`, ? AS `target_sdk`, ? AS `permissions`, "
            "? AS `exported_components`, ? AS `detected_sdks`, "
            "? AS `dangerous_count`, ? AS `attack_surface_score`"
            ") AS s "
            "ON t.`package_name` = s.`package_name` AND t.`version_code` = s.`version_code` "
            "WHEN MATCHED THEN UPDATE SET "
            "t.`version_name` = s.`version_name`, "
            "t.`target_sdk` = s.`target_sdk`, "
            "t.`permissions` = s.`permissions`, "
            "t.`exported_components` = s.`exported_components`, "
            "t.`detected_sdks` = s.`detected_sdks`, "
            "t.`dangerous_count` = s.`dangerous_count`, "
            "t.`attack_surface_score` = s.`attack_surface_score`, "
            "t.`ingested_at` = current_timestamp() "
            "WHEN NOT MATCHED THEN INSERT ("
            "`package_name`, `version_code`, `version_name`, `min_sdk`, `target_sdk`, "
            "`permissions`, `exported_components`, `detected_sdks`, `dangerous_count`, "
            "`attack_surface_score`, `ingested_at`"
            ") VALUES ("
            "s.`package_name`, s.`version_code`, s.`version_name`, s.`min_sdk`, s.`target_sdk`, "
            "s.`permissions`, s.`exported_components`, s.`detected_sdks`, s.`dangerous_count`, "
            "s.`attack_surface_score`, current_timestamp()"
            ");"
        )
        return {"query": query, "params": serialize_manifest_params(record)}

    def build_batch_upsert(self, records: Sequence[AppManifestRecord], returning: bool = False) -> Dict[str, Any]:
        return build_batch_for_store(self, records, returning=returning)
