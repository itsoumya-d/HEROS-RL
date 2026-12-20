"""Shared protocol, capability declaration, and validation for telemetry data store targets."""
from dataclasses import asdict, dataclass
import json
from typing import Any, Dict, List, Protocol, Sequence, runtime_checkable

from ..crawl_index import AppManifestRecord

MAX_BATCH_SIZE = 1000


class InvalidRecordError(ValueError):
    """Raised when an app manifest telemetry record fails uniform validation."""


class UnsupportedCapabilityError(NotImplementedError):
    """Raised when a requested SQL feature is explicitly unsupported by a target store."""


@dataclass(frozen=True)
class StoreCapabilities:
    """Explicit dialect capabilities derived from official engine documentation."""

    target_name: str
    placeholder_style: str
    upsert_syntax: str
    returning_clause: bool
    transactional_ddl: bool
    jsonb_binary_ops: bool
    partial_unique_index: bool
    atomic_ddl_single_stmt: bool

    def supports(self, capability: str) -> bool:
        if not hasattr(self, capability):
            return False
        value = getattr(self, capability)
        return bool(value) if isinstance(value, bool) else True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_record(record: AppManifestRecord) -> None:
    """Validate required key constraints before emitting parameterized SQL for any store."""
    if not record.package_name or not record.package_name.strip():
        raise InvalidRecordError("package_name must be a non-empty string")
    if record.version_code < 0:
        raise InvalidRecordError("version_code must be non-negative")


def serialize_manifest_params(record: AppManifestRecord) -> List[Any]:
    """Serialize AppManifestRecord into ordered 10-column parameter values."""
    return [
        record.package_name,
        record.version_code,
        record.version_name,
        record.min_sdk,
        record.target_sdk,
        json.dumps(record.permissions),
        json.dumps(record.exported_components),
        json.dumps(record.detected_sdks),
        record.dangerous_permissions_count,
        record.attack_surface_score,
    ]


def build_batch_for_store(
    store: "TelemetryDataStore",
    records: Sequence[AppManifestRecord],
    returning: bool = False,
) -> Dict[str, Any]:
    """Build bounded parameterized upsert statements for a batch of telemetry records."""
    if not records:
        raise InvalidRecordError("batch must contain at least one record")
    if len(records) > MAX_BATCH_SIZE:
        raise InvalidRecordError(f"batch exceeds bounded limit of {MAX_BATCH_SIZE} records")
    statements = [store.build_upsert_sql(record, returning=returning) for record in records]
    return {
        "target": store.dialect,
        "record_count": len(statements),
        "statements": statements,
    }


@runtime_checkable
class TelemetryDataStore(Protocol):
    """Protocol satisfied by all app telemetry storage backends."""

    dialect: str
    capabilities: StoreCapabilities

    def supports(self, capability: str) -> bool: ...

    def build_upsert_sql(self, record: AppManifestRecord, returning: bool = False) -> Dict[str, Any]: ...

    def build_batch_upsert(self, records: Sequence[AppManifestRecord], returning: bool = False) -> Dict[str, Any]: ...
