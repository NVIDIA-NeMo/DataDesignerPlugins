# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed configuration and file loading for retrieval SDG runs."""

from __future__ import annotations

import copy
import hashlib
import os
import re
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Generic, Literal, Mapping, TypeVar

import data_designer.config as dd
import yaml
from data_designer.config.base import ConfigBase
from pydantic import ConfigDict, Field, model_validator
from pydantic_settings import CliApp, CliSettingsSource, CliSuppress

from data_designer_retrieval_sdg.text_qa.seed_source import DocumentChunkerSeedSource

DEFAULT_CHAT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_EMBED_MODEL = "nvidia/nemotron-3-embed-1b"
DEFAULT_PROVIDER = "nvidia"
DEFAULT_ARTIFACT_PATH = Path("./artifacts")
DEFAULT_BUFFER_SIZE = 200
DEFAULT_MAX_ARTIFACTS_PER_TYPE = 2
DEFAULT_NUM_PAIRS = 7
DEFAULT_MIN_HOPS = 1
DEFAULT_MAX_HOPS = 3
DEFAULT_MIN_COMPLEXITY = 2
DEFAULT_SIMILARITY_THRESHOLD = 0.9
DEFAULT_QUERY_COUNTS: dict[str, int] = {"multi_hop": 3, "structural": 2, "contextual": 2}
DEFAULT_REASONING_COUNTS: dict[str, int] = {
    "factual": 1,
    "relational": 1,
    "inferential": 1,
    "temporal": 1,
    "procedural": 1,
    "causal": 1,
    "visual": 1,
}
_REDACTED_VALUE = "<redacted>"
_SAFE_EXTRA_BODY_FIELD_TYPES: dict[str, type[Any]] = {
    "input_type": str,
    "truncate": str,
}

NonNegativeInt = Annotated[int, Field(ge=0)]
_QUERY_COUNT_KEYS = frozenset(DEFAULT_QUERY_COUNTS)
_REASONING_COUNT_KEYS = frozenset(DEFAULT_REASONING_COUNTS)
RunConfigT = TypeVar("RunConfigT", bound=ConfigBase)


def _validate_count_distribution(
    name: str,
    counts: dict[str, int],
    expected_keys: frozenset[str],
    num_pairs: int,
) -> None:
    """Validate one complete question-distribution mapping."""
    actual_keys = set(counts)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise ValueError(f"{name} keys must match the expected set; missing={missing}, unexpected={unexpected}")

    total = sum(counts.values())
    if total != num_pairs:
        raise ValueError(f"{name} must sum to num_pairs ({num_pairs}); got {total}")


def _is_sensitive_key(key: str) -> bool:
    """Return whether a serialized configuration key can contain a credential."""
    normalized = key.lower().replace("-", "_")
    if normalized.endswith("_env"):
        return False
    exact_sensitive_keys = {
        "access_token",
        "api_key",
        "apikey",
        "authorization",
        "password",
        "proxy_authorization",
        "refresh_token",
        "secret",
        "token",
    }
    sensitive_suffixes = (
        "_access_token",
        "_api_key",
        "_password",
        "_refresh_token",
        "_secret",
    )
    return normalized in exact_sensitive_keys or normalized.endswith(sensitive_suffixes)


def _redact_header_values(value: Any) -> Any:
    """Redact every custom provider header value while preserving its name."""
    if value is None:
        return None
    if not isinstance(value, dict):
        return _REDACTED_VALUE
    return {str(header): _REDACTED_VALUE for header in value}


def _redact_extra_body_values(value: Any) -> Any:
    """Retain only known-safe custom provider body fields and value types."""
    if value is None:
        return None
    if not isinstance(value, dict):
        return _REDACTED_VALUE

    redacted: dict[str, Any] = {}
    for key, nested_value in value.items():
        serialized_key = str(key)
        expected_type = _SAFE_EXTRA_BODY_FIELD_TYPES.get(serialized_key)
        redacted[serialized_key] = (
            _redact_sensitive_values(nested_value)
            if expected_type is not None and isinstance(nested_value, expected_type)
            else _REDACTED_VALUE
        )
    return redacted


def _redact_sensitive_values(value: Any) -> Any:
    """Return a recursively redacted copy of serialized configuration data."""
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, nested_value in value.items():
            serialized_key = str(key)
            if serialized_key == "extra_headers":
                redacted[serialized_key] = _redact_header_values(nested_value)
            elif serialized_key == "extra_body":
                redacted[serialized_key] = _redact_extra_body_values(nested_value)
            elif _is_sensitive_key(serialized_key) and nested_value is not None:
                redacted[serialized_key] = _REDACTED_VALUE
            else:
                redacted[serialized_key] = _redact_sensitive_values(nested_value)
        return redacted
    if isinstance(value, list):
        return [_redact_sensitive_values(item) for item in value]
    return value


@dataclass(frozen=True)
class ConfigSource:
    """One configuration document that contributed to a resolved run."""

    location: str
    sha256: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serializable provenance record."""
        return {"location": self.location, "sha256": self.sha256}


@dataclass(frozen=True)
class LoadedRunConfig(Generic[RunConfigT]):
    """A validated run config plus non-secret resolution provenance."""

    config: RunConfigT
    sources: tuple[ConfigSource, ...]
    override_paths: tuple[str, ...]
    environment_variables: tuple[str, ...]


class RunConfigBase(ConfigBase):
    """Shared behavior for top-level generation and conversion configs."""

    model_config = ConfigDict(frozen=True)

    def to_redacted_dict(self) -> dict[str, Any]:
        """Serialize all effective settings without exposing credential values."""
        return _redact_sensitive_values(self.model_dump(mode="json"))


class GenerationPipelineConfig(ConfigBase):
    """Explicit settings for the four-column retrieval generation pipeline."""

    model_config = ConfigDict(frozen=True)

    max_artifacts_per_type: int = Field(default=DEFAULT_MAX_ARTIFACTS_PER_TYPE, ge=1)
    num_pairs: int = Field(default=DEFAULT_NUM_PAIRS, ge=1)
    query_counts: dict[str, NonNegativeInt] = Field(default=DEFAULT_QUERY_COUNTS)
    min_hops: int = Field(default=DEFAULT_MIN_HOPS, ge=1)
    max_hops: int = Field(default=DEFAULT_MAX_HOPS, ge=1)
    reasoning_counts: dict[str, NonNegativeInt] = Field(default=DEFAULT_REASONING_COUNTS)
    min_complexity: int = Field(default=DEFAULT_MIN_COMPLEXITY, ge=1, le=5)
    similarity_threshold: float = Field(default=DEFAULT_SIMILARITY_THRESHOLD, ge=0.0, le=1.0)
    max_parallel_requests_for_gen: int | None = Field(default=None, ge=1)
    artifact_extraction_model: str = Field(default=DEFAULT_CHAT_MODEL, min_length=1)
    artifact_extraction_provider: str = Field(default=DEFAULT_PROVIDER, min_length=1)
    qa_generation_model: str = Field(default=DEFAULT_CHAT_MODEL, min_length=1)
    qa_generation_provider: str = Field(default=DEFAULT_PROVIDER, min_length=1)
    quality_judge_model: str = Field(default=DEFAULT_CHAT_MODEL, min_length=1)
    quality_judge_provider: str = Field(default=DEFAULT_PROVIDER, min_length=1)
    embed_model: str = Field(default=DEFAULT_EMBED_MODEL, min_length=1)
    embed_provider: str = Field(default=DEFAULT_PROVIDER, min_length=1)

    @model_validator(mode="after")
    def validate_pipeline_settings(self) -> GenerationPipelineConfig:
        """Reject inconsistent hop and question-distribution settings."""
        if self.min_hops > self.max_hops:
            raise ValueError("min_hops must be less than or equal to max_hops")
        _validate_count_distribution("query_counts", self.query_counts, _QUERY_COUNT_KEYS, self.num_pairs)
        _validate_count_distribution("reasoning_counts", self.reasoning_counts, _REASONING_COUNT_KEYS, self.num_pairs)
        return self

    def to_pipeline_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments accepted by ``build_qa_generation_pipeline``."""
        return self.model_dump(mode="python")


class InlineModelProviderConfig(ConfigBase):
    """Legacy single-provider shorthand accepted by generation config and CLI."""

    model_config = ConfigDict(frozen=True)

    endpoint: str = Field(min_length=1)
    name: str = Field(default="custom", min_length=1)
    provider_type: str = Field(default="openai", min_length=1)
    api_key: str | None = None


class GenerationRunConfig(RunConfigBase):
    """Complete typed input for one resumable retrieval generation run."""

    schema_version: Literal[1] = 1
    seed_source: DocumentChunkerSeedSource = DocumentChunkerSeedSource(
        path=".",
        file_extensions=[".txt", ".md", ".text"],
        min_text_length=50,
    )
    output_dir: Path = Path("./generated")
    artifact_path: Path = DEFAULT_ARTIFACT_PATH
    dataset_name: str | None = None
    buffer_size: int = Field(default=DEFAULT_BUFFER_SIZE, ge=1)
    resume: Literal["never", "always", "if_possible"] = "never"
    model_providers: list[dd.ModelProvider] | None = None
    custom_provider: InlineModelProviderConfig | None = Field(default=None, exclude=True)
    model_providers_file: Path | None = Field(default=None, exclude=True)
    pipeline: GenerationPipelineConfig = Field(default_factory=GenerationPipelineConfig)
    num_records: int | None = Field(
        default=None,
        ge=1,
        description="Maximum seed records to process; null processes all available records",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class ConversionRunConfig(RunConfigBase):
    """Complete typed input for one retrieval data conversion run."""

    schema_version: Literal[1] = 1
    input_path: Path = Path("./generated/retrieval_sdg.jsonl")
    corpus_id: str = Field(default="retrieval_sdg", min_length=1)
    output_dir: Path | None = None
    eval_only: bool = False
    train_ratio: float = Field(default=0.8, ge=0.0, le=1.0)
    val_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    seed: int = 42
    quality_threshold: float = 7.0
    max_pos_docs: int = Field(default=5, ge=1)
    use_group_id_in_eval: bool = False
    split_strategy: Literal["random", "dedupped", "cluster"] = "random"
    groups_json: CliSuppress[list[Path] | None] = None

    @model_validator(mode="after")
    def validate_split_ratios(self) -> ConversionRunConfig:
        """Reject split ratios that exceed the available dataset fraction."""
        if self.train_ratio + self.val_ratio > 1.0:
            raise ValueError("train_ratio plus val_ratio must be less than or equal to 1.0")
        return self

    def to_conversion_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments accepted by ``run_conversion``."""
        return {
            "input_path": str(self.input_path),
            "corpus_id": self.corpus_id,
            "output_dir": str(self.output_dir) if self.output_dir is not None else None,
            "eval_only": self.eval_only,
            "train_ratio": self.train_ratio,
            "val_ratio": self.val_ratio,
            "seed": self.seed,
            "quality_threshold": self.quality_threshold,
            "max_pos_docs": self.max_pos_docs,
            "use_group_id_in_eval": self.use_group_id_in_eval,
            "split_strategy": self.split_strategy,
            "groups_json": [str(path) for path in self.groups_json] if self.groups_json is not None else None,
        }


def _sha256(raw: bytes) -> str:
    """Return a stable hexadecimal SHA-256 digest."""
    return hashlib.sha256(raw).hexdigest()


def config_source_from_path(path: str | Path) -> ConfigSource:
    """Build provenance for an auxiliary configuration file."""
    path = Path(path)
    raw = path.read_bytes()
    return ConfigSource(location=str(path.resolve()), sha256=_sha256(raw))


def _load_mapping(raw: bytes, location: str) -> dict[str, Any]:
    """Parse one YAML/JSON document and require a mapping at its root."""
    try:
        loaded = yaml.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not parse configuration {location}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration {location} must contain a mapping at its root")
    return loaded


def _load_user_mapping(path: Path) -> tuple[dict[str, Any], ConfigSource]:
    """Load a user YAML/JSON config and record its absolute location and hash."""
    raw = path.read_bytes()
    location = str(path.resolve())
    return _load_mapping(raw, location), ConfigSource(location=location, sha256=_sha256(raw))


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings while replacing scalar and list values."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, Mapping):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _leaf_paths(value: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Return dotted paths for every explicitly supplied leaf value."""
    paths: list[str] = []
    for key, nested_value in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(nested_value, Mapping):
            paths.extend(_leaf_paths(nested_value, path))
        else:
            paths.append(path)
    return paths


def _resolve_provider_environment(
    provider: dd.ModelProvider | InlineModelProviderConfig,
) -> tuple[dd.ModelProvider | InlineModelProviderConfig, list[str]]:
    """Resolve explicit ``${VAR}`` references in one typed provider."""
    updates: dict[str, str] = {}
    environment_variables: list[str] = []
    pattern = re.compile(r"^\$\{([A-Z_][A-Z0-9_]*)\}$")
    for key in ("endpoint", "api_key"):
        value = getattr(provider, key)
        match = pattern.fullmatch(value) if isinstance(value, str) else None
        if match is None:
            continue
        environment_variable = match.group(1)
        if environment_variable not in os.environ:
            raise ValueError(
                f"Configuration references unset environment variable {environment_variable!r} "
                f"for model_providers.{key}"
            )
        updates[key] = environment_variable if key == "api_key" else os.environ[environment_variable]
        environment_variables.append(environment_variable)
    return provider.model_copy(update=updates), environment_variables


def resolve_generation_provider_environment(
    config: GenerationRunConfig,
) -> tuple[GenerationRunConfig, tuple[str, ...]]:
    """Resolve provider environment references and return their variable names."""
    providers: list[dd.ModelProvider] | None = None
    environment_variables: list[str] = []
    if config.model_providers is not None:
        providers = []
        for provider in config.model_providers:
            resolved_provider, provider_variables = _resolve_provider_environment(provider)
            providers.append(resolved_provider)
            environment_variables.extend(provider_variables)

    custom_provider = config.custom_provider
    if custom_provider is not None:
        resolved_custom_provider, provider_variables = _resolve_provider_environment(custom_provider)
        custom_provider = resolved_custom_provider
        environment_variables.extend(provider_variables)

    resolved = config.model_copy(
        update={
            "model_providers": providers,
            "custom_provider": custom_provider,
        }
    )
    return resolved, tuple(dict.fromkeys(environment_variables))


def _load_run_config(
    model: type[RunConfigT],
    *,
    config_path: str | Path | None,
    cli_overrides: Mapping[str, Any] | None,
    cli_args: Namespace | dict[str, Any] | None,
    cli_settings_source: CliSettingsSource[Any] | None,
) -> LoadedRunConfig[RunConfigT]:
    """Resolve Pydantic defaults, a user file, and typed CLI values."""
    resolved = model.model_validate({}).model_dump(mode="python")
    if model is GenerationRunConfig:
        # Select the legacy five-sentence default only after applying user settings.
        resolved["seed_source"].pop("sentences_per_chunk", None)
    sources: list[ConfigSource] = []
    override_paths: list[str] = []

    if config_path is not None:
        user_config, user_source = _load_user_mapping(Path(config_path))
        resolved = _deep_merge(resolved, user_config)
        sources.append(user_source)

    if cli_overrides:
        resolved = _deep_merge(resolved, cli_overrides)
        override_paths.extend(_leaf_paths(cli_overrides))

    if cli_settings_source is None:
        if cli_args is not None:
            raise ValueError("cli_args requires cli_settings_source")
        config = model.model_validate(resolved)
    else:
        if cli_args is None:
            raise ValueError("cli_settings_source requires cli_args")
        cli_values = cli_settings_source(parsed_args=cli_args)()
        override_paths.extend(_leaf_paths(cli_values))
        if model is GenerationRunConfig:
            # CliApp merges nested model defaults back in, so make the missing cap explicit.
            seed = resolved["seed_source"] | cli_values.get("seed_source", {})
            if seed.get("max_tokens_per_chunk") or seed.get("chunk_strategy") or seed.get("text_chunking"):
                resolved["seed_source"].setdefault("sentences_per_chunk", None)
        config = CliApp.run(
            model,
            cli_args=cli_args,
            cli_settings_source=cli_settings_source,
            **resolved,
        )

    environment_variables: tuple[str, ...] = ()
    if isinstance(config, GenerationRunConfig):
        config, environment_variables = resolve_generation_provider_environment(config)
    return LoadedRunConfig(
        config=config,
        sources=tuple(sources),
        override_paths=tuple(dict.fromkeys(override_paths)),
        environment_variables=environment_variables,
    )


def load_generation_config(
    config_path: str | Path | None = None,
    *,
    cli_overrides: Mapping[str, Any] | None = None,
    cli_args: Namespace | dict[str, Any] | None = None,
    cli_settings_source: CliSettingsSource[Any] | None = None,
) -> LoadedRunConfig[GenerationRunConfig]:
    """Load and validate one generation config using documented precedence."""
    return _load_run_config(
        GenerationRunConfig,
        config_path=config_path,
        cli_overrides=cli_overrides,
        cli_args=cli_args,
        cli_settings_source=cli_settings_source,
    )


def load_conversion_config(
    config_path: str | Path | None = None,
    *,
    cli_overrides: Mapping[str, Any] | None = None,
    cli_args: Namespace | dict[str, Any] | None = None,
    cli_settings_source: CliSettingsSource[Any] | None = None,
) -> LoadedRunConfig[ConversionRunConfig]:
    """Load and validate one conversion config using documented precedence."""
    return _load_run_config(
        ConversionRunConfig,
        config_path=config_path,
        cli_overrides=cli_overrides,
        cli_args=cli_args,
        cli_settings_source=cli_settings_source,
    )


def dump_resolved_config(config: RunConfigBase) -> str:
    """Serialize a fully resolved config as redacted YAML."""
    return yaml.safe_dump(config.to_redacted_dict(), sort_keys=False)
