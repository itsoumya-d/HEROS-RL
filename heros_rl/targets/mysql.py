"""MySQL 8.4 telemetry store adapter behind the shared TelemetryDataStore protocol."""
from typing import Any, Dict, Sequence

from ..crawl_index import AppManifestRecord
from .base import (
    StoreCapabilities,
    UnsupportedCapabilityError,
    build_batch_for_store,
    serialize_manifest_params,
    validate_record,
)

# MySQL 8.4 Reference Manual:
# - INSERT ... ON DUPLICATE KEY UPDATE: dev.mysql.com/doc/refman/8.4/en/insert-on-duplicate.html (no RETURNING clause)
# - Atomic Data Definition Statement Support: dev.mysql.com/doc/refman/8.4/en/atomic-ddl.html (no multi-DDL transaction rollback)
# - The JSON Data Type: dev.mysql.com/doc/refman/8.4/en/json.html (no PostgreSQL JSONB containment ops)
MYSQL_CAPABILITIES = StoreCapabilities(
    target_name="mysql",
    placeholder_style="%s",
    upsert_syntax="AS incoming ON DUPLICATE KEY UPDATE",
    returning_clause=False,
    transactional_ddl=False,
    jsonb_binary_ops=False,
    partial_unique_index=False,
    atomic_ddl_single_stmt=True,
)


class MySQLTelemetryStore:
    """MySQL 8.4 target implementing TelemetryDataStore with explicit capability limits."""

    dialect = "mysql"
    capabilities = MYSQL_CAPABILITIES

    def supports(self, capability: str) -> bool:
        return self.capabilities.supports(capability)

    def build_upsert_sql(self, record: AppManifestRecord, returning: bool = False) -> Dict[str, Any]:
        validate_record(record)
        if returning:
            raise UnsupportedCapabilityError(
                "mysql target does not support returning_clause (MySQL 8.4 INSERT ... ON DUPLICATE KEY UPDATE)"
            )
        query = (
            "INSERT INTO `app_manifest_telemetry` ("
            "`package_name`, `version_code`, `version_name`, `min_sdk`, `target_sdk`, "
            "`permissions`, `exported_components`, `detected_sdks`, `dangerous_count`, `attack_surface_score`, `ingested_at`"
            ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW()) AS incoming "
            "ON DUPLICATE KEY UPDATE "
            "`version_name` = incoming.`version_name`, "
            "`target_sdk` = incoming.`target_sdk`, "
            "`permissions` = incoming.`permissions`, "
            "`exported_components` = incoming.`exported_components`, "
            "`detected_sdks` = incoming.`detected_sdks`, "
            "`dangerous_count` = incoming.`dangerous_count`, "
            "`attack_surface_score` = incoming.`attack_surface_score`, "
            "`ingested_at` = NOW();"
        )
        return {"query": query, "params": serialize_manifest_params(record)}

    def build_batch_upsert(self, records: Sequence[AppManifestRecord], returning: bool = False) -> Dict[str, Any]:
        return build_batch_for_store(self, records, returning=returning)
