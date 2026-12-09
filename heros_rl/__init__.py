# SPDX-License-Identifier: MIT
"""HEROS-RL: critic-free GRPO for zero-downtime PostgreSQL migrations."""

from .crawl_index import AppManifestRecord, ManifestStaticAnalyzer
from .grpo import GRPOLossResult, group_relative_advantages, grpo_loss
from .mining import (
    CorpusDocument,
    DomainResult,
    HashedNgramClassifier,
    IterationResult,
    MiningRun,
    SeedDocument,
    mine_domains,
    path_pattern,
    tokenize,
)
from .packs import (
    RulePack,
    UnknownCountryPackError,
    check_pack_freshness,
    evaluate_country_compliance,
    list_countries,
    load_pack,
)
from .prompts import SYSTEM_PROMPT, build_prompt
from .pipeline import (
    DataSchemaContract,
    EmbeddingClusterAnalyzer,
    FieldSpec,
    PipelineSanitizer,
    ValidationReport,
)
from .pov_discovery import (
    ControlResult,
    DiscoveryBackendError,
    PovEvaluationReport,
    WorkloadSpec,
    evaluate_pov_readiness,
    measure_pov_coverage_benchmark,
)
from .rewards import (
    RewardBreakdown,
    RewardFunction,
    extract_sections,
    format_reward,
    split_sql,
)

__all__ = [
    "ControlResult",
    "CorpusDocument",
    "DiscoveryBackendError",
    "DomainResult",
    "DataSchemaContract",
    "EmbeddingClusterAnalyzer",
    "FieldSpec",
    "PipelineSanitizer",
    "PovEvaluationReport",
    "ValidationReport",
    "WorkloadSpec",
    "evaluate_pov_readiness",
    "measure_pov_coverage_benchmark",
    "GRPOLossResult",
    "HashedNgramClassifier",
    "IterationResult",
    "MiningRun",
    "SeedDocument",
    "mine_domains",
    "path_pattern",
    "tokenize",
    "RewardBreakdown",
    "RewardFunction",
    "RulePack",
    "SYSTEM_PROMPT",
    "UnknownCountryPackError",
    "build_prompt",
    "check_pack_freshness",
    "evaluate_country_compliance",
    "extract_sections",
    "format_reward",
    "group_relative_advantages",
    "grpo_loss",
    "list_countries",
    "load_pack",
    "split_sql",
]
