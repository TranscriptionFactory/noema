"""Source-grounded scientific-idea corpus and JEPA experiment."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from .embedding import embed_text

OBSERVATION_TYPES = (
    "Definition",
    "Mechanism",
    "Evidence",
    "Limitation",
    "Extension",
    "OpenQuestion",
)


@dataclass(frozen=True)
class IdeaSource:
    id: str
    kind: str
    url: str
    revision: str


@dataclass(frozen=True)
class Observation:
    idea_id: str
    source_id: str
    type: str
    text: str
    section: str
    locator: str


@dataclass(frozen=True)
class IdeaBundle:
    id: str
    title: str
    sources: tuple[IdeaSource, ...]
    observations: tuple[Observation, ...]


@dataclass(frozen=True)
class SourceMask:
    idea_id: str
    context_source_ids: tuple[str, ...]
    target_source_id: str
    split: str


def load_corpus(
    root: str | Path,
    *,
    min_ideas: int = 8,
    min_sources: int = 4,
    min_observations: int = 12,
    **kwargs: object,
) -> tuple[IdeaBundle, ...]:
    """Load and validate committed idea manifests and claim-card JSONL."""
    _reject_options(kwargs)
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"corpus directory does not exist: {root}")

    bundles = tuple(_load_bundle(path, min_sources, min_observations) for path in sorted(root.iterdir()) if path.is_dir())
    if len(bundles) < min_ideas:
        raise ValueError(f"corpus requires at least {min_ideas} ideas; found {len(bundles)}")
    idea_ids = [bundle.id for bundle in bundles]
    if len(idea_ids) != len(set(idea_ids)):
        raise ValueError("idea IDs must be unique")
    return bundles


def source_masks(bundles: tuple[IdeaBundle, ...], *, seed: int = 7, **kwargs: object) -> tuple[SourceMask, ...]:
    """Reserve one source per idea for validation and mask whole sources."""
    _reject_options(kwargs)
    masks: list[SourceMask] = []
    for bundle in bundles:
        source_ids = tuple(sorted(source.id for source in bundle.sources))
        validation_index = int.from_bytes(
            hashlib.sha256(f"{seed}:{bundle.id}".encode()).digest()[:8], "big"
        ) % len(source_ids)
        validation_source = source_ids[validation_index]
        training_sources = tuple(source_id for source_id in source_ids if source_id != validation_source)
        for target_source in training_sources:
            masks.append(
                SourceMask(
                    bundle.id,
                    tuple(source_id for source_id in training_sources if source_id != target_source),
                    target_source,
                    "train",
                )
            )
        masks.append(SourceMask(bundle.id, training_sources, validation_source, "validation"))
    _check_source_leakage(bundles, tuple(masks))
    return tuple(masks)


def corpus_digest(bundles: tuple[IdeaBundle, ...], **kwargs: object) -> str:
    """Return a stable digest of validated model inputs and provenance."""
    _reject_options(kwargs)
    payload = [
        {
            "id": bundle.id,
            "title": bundle.title,
            "sources": [source.__dict__ for source in bundle.sources],
            "observations": [observation.__dict__ for observation in bundle.observations],
        }
        for bundle in bundles
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def observation_features(
    observations: tuple[Observation, ...], *, dim: int = 1024, **kwargs: object
) -> tuple[tuple[float, ...], ...]:
    """Hash only claim text; sampler and provenance metadata stay out of tensors."""
    _reject_options(kwargs)
    return tuple(tuple(embed_text(observation.text, dim=dim)) for observation in observations)


def _load_bundle(path: Path, min_sources: int, min_observations: int) -> IdeaBundle:
    manifest_path = path / "manifest.json"
    observations_path = path / "observations.jsonl"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid manifest {manifest_path}: {exc}") from exc
    _require_keys(manifest, {"id", "title", "sources"}, manifest_path)
    idea_id = _text(manifest["id"], "id", manifest_path)
    title = _text(manifest["title"], "title", manifest_path)
    if path.name != idea_id:
        raise ValueError(f"idea directory {path.name!r} must match manifest ID {idea_id!r}")
    if not isinstance(manifest["sources"], list):
        raise ValueError(f"sources must be a list in {manifest_path}")

    sources = tuple(_load_source(value, manifest_path) for value in manifest["sources"])
    source_ids = [source.id for source in sources]
    if len(sources) < min_sources:
        raise ValueError(f"{idea_id} requires at least {min_sources} sources; found {len(sources)}")
    if len(source_ids) != len(set(source_ids)):
        raise ValueError(f"{idea_id} source IDs must be unique")

    observations: list[Observation] = []
    try:
        lines = observations_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"invalid observations {observations_path}: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {observations_path}:{line_number}: {exc}") from exc
        observations.append(_load_observation(value, idea_id, set(source_ids), observations_path, line_number))
    if len(observations) < min_observations:
        raise ValueError(f"{idea_id} requires at least {min_observations} observations; found {len(observations)}")
    observed_sources = {observation.source_id for observation in observations}
    missing = set(source_ids) - observed_sources
    if missing:
        raise ValueError(f"{idea_id} sources without observations: {', '.join(sorted(missing))}")
    normalized = [" ".join(observation.text.lower().split()) for observation in observations]
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{idea_id} observation texts must be unique")
    return IdeaBundle(idea_id, title, sources, tuple(observations))


def _load_source(value: object, path: Path) -> IdeaSource:
    if not isinstance(value, dict):
        raise ValueError(f"source must be an object in {path}")
    _require_keys(value, {"id", "kind", "url", "revision"}, path)
    source = IdeaSource(*(_text(value[key], key, path) for key in ("id", "kind", "url", "revision")))
    parsed = urlparse(source.url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"source URL must be HTTP(S) in {path}: {source.url!r}")
    return source


def _load_observation(
    value: object,
    idea_id: str,
    source_ids: set[str],
    path: Path,
    line_number: int,
) -> Observation:
    if not isinstance(value, dict):
        raise ValueError(f"observation must be an object at {path}:{line_number}")
    _require_keys(value, {"idea_id", "source_id", "type", "text", "provenance"}, path, line_number)
    provenance = value["provenance"]
    if not isinstance(provenance, dict):
        raise ValueError(f"provenance must be an object at {path}:{line_number}")
    _require_keys(provenance, {"section", "locator"}, path, line_number)
    observation = Observation(
        _text(value["idea_id"], "idea_id", path, line_number),
        _text(value["source_id"], "source_id", path, line_number),
        _text(value["type"], "type", path, line_number),
        _text(value["text"], "text", path, line_number),
        _text(provenance["section"], "provenance.section", path, line_number),
        _text(provenance["locator"], "provenance.locator", path, line_number),
    )
    if observation.idea_id != idea_id:
        raise ValueError(f"idea_id mismatch at {path}:{line_number}")
    if observation.source_id not in source_ids:
        raise ValueError(f"unknown source_id at {path}:{line_number}: {observation.source_id!r}")
    if observation.type not in OBSERVATION_TYPES:
        raise ValueError(f"invalid observation type at {path}:{line_number}: {observation.type!r}")
    return observation


def _check_source_leakage(bundles: tuple[IdeaBundle, ...], masks: tuple[SourceMask, ...]) -> None:
    by_idea = {bundle.id: {source.id for source in bundle.sources} for bundle in bundles}
    for idea_id, source_ids in by_idea.items():
        idea_masks = tuple(mask for mask in masks if mask.idea_id == idea_id)
        validation = tuple(mask for mask in idea_masks if mask.split == "validation")
        if len(validation) != 1:
            raise ValueError(f"{idea_id} must have exactly one validation source mask")
        validation_source = validation[0].target_source_id
        for mask in idea_masks:
            context_sources = set(mask.context_source_ids)
            if mask.target_source_id in context_sources:
                raise ValueError(f"source leakage in {idea_id}: target also appears in context")
            if not context_sources or not context_sources | {mask.target_source_id} <= source_ids:
                raise ValueError(f"invalid source mask for {idea_id}")
            if mask.split == "train" and validation_source in context_sources | {mask.target_source_id}:
                raise ValueError(f"validation source leaks into training for {idea_id}")


def _require_keys(value: dict[str, object], expected: set[str], path: Path, line: int | None = None) -> None:
    if set(value) != expected:
        location = f"{path}:{line}" if line is not None else str(path)
        raise ValueError(f"{location} requires exactly {', '.join(sorted(expected))}")


def _text(value: object, field: str, path: Path, line: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        location = f"{path}:{line}" if line is not None else str(path)
        raise ValueError(f"{field} must be nonempty text at {location}")
    return value.strip()


def _reject_options(options: dict[str, object]) -> None:
    if options:
        raise TypeError(f"unexpected options: {', '.join(options)}")
