"""PostgreSQL telemetry store adapter wrapping ManifestStaticAnalyzer unchanged."""
from typing import Any, Dict, Sequence

from ..crawl_index import AppManifestRecord, ManifestStaticAnalyzer
from .base import StoreCapabilities, build_batch_for_store, validate_record

# PostgreSQL 16 docs: postgresql.org/docs/16/sql-insert.html & ddl.html
POSTGRES_CAPABILITIES = StoreCapabilities(
    target_name="postgres",
    placeholder_style="$1..$N",
    upsert_syntax="ON CONFLICT DO UPDATE",
    returning_clause=True,
    transactional_ddl=True,
    jsonb_binary_ops=True,
    partial_unique_index=True,
    atomic_ddl_single_stmt=True,
)


class PostgresTelemetryStore:
    """PostgreSQL target implementing TelemetryDataStore via ManifestStaticAnalyzer."""

    dialect = "postgres"
    capabilities = POSTGRES_CAPABILITIES

    def __init__(self, analyzer: ManifestStaticAnalyzer | None = None) -> None:
        self._analyzer = analyzer or ManifestStaticAnalyzer()

    def supports(self, capability: str) -> bool:
        return self.capabilities.supports(capability)

    def build_upsert_sql(self, record: AppManifestRecord, returning: bool = False) -> Dict[str, Any]:
        validate_record(record)
        payload = self._analyzer.generate_postgres_upsert_sql(record)
        if not returning:
            return payload
        query = payload["query"].rstrip(";") + " RETURNING package_name, version_code;"
        return {"query": query, "params": list(payload["params"])}

    def build_batch_upsert(self, records: Sequence[AppManifestRecord], returning: bool = False) -> Dict[str, Any]:
        return build_batch_for_store(self, records, returning=returning)
