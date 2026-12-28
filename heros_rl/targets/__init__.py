"""Target telemetry store registry and shared protocol exports."""
from typing import Callable, Dict, List

from .base import (
    InvalidRecordError,
    StoreCapabilities,
    TelemetryDataStore,
    UnsupportedCapabilityError,
)
from .databricks import DATABRICKS_CAPABILITIES, DatabricksTelemetryStore
from .mysql import MYSQL_CAPABILITIES, MySQLTelemetryStore
from .postgres import POSTGRES_CAPABILITIES, PostgresTelemetryStore

TARGET_REGISTRY: Dict[str, Callable[[], TelemetryDataStore]] = {
    "postgres": PostgresTelemetryStore,
    "mysql": MySQLTelemetryStore,
    "databricks": DatabricksTelemetryStore,
}

CAPABILITY_MATRIX: Dict[str, Dict[str, object]] = {
    "postgres": POSTGRES_CAPABILITIES.to_dict(),
    "mysql": MYSQL_CAPABILITIES.to_dict(),
    "databricks": DATABRICKS_CAPABILITIES.to_dict(),
}


def list_targets() -> List[str]:
    """Return supported telemetry store target identifiers."""
    return list(TARGET_REGISTRY.keys())


def get_store(target: str) -> TelemetryDataStore:
    """Instantiate a registered TelemetryDataStore by target name."""
    key = target.strip().lower()
    if key not in TARGET_REGISTRY:
        supported = ", ".join(list_targets())
        raise KeyError(f"Unknown target store '{target}'. Supported targets: {supported}")
    return TARGET_REGISTRY[key]()


__all__ = [
    "CAPABILITY_MATRIX",
    "DATABRICKS_CAPABILITIES",
    "DatabricksTelemetryStore",
    "InvalidRecordError",
    "MYSQL_CAPABILITIES",
    "MySQLTelemetryStore",
    "POSTGRES_CAPABILITIES",
    "PostgresTelemetryStore",
    "StoreCapabilities",
    "TARGET_REGISTRY",
    "TelemetryDataStore",
    "UnsupportedCapabilityError",
    "get_store",
    "list_targets",
]
