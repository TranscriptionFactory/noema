"""Source-grounded scientific-idea corpus and JEPA experiment."""

from __future__ import annotations

import hashlib
import html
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


@dataclass(frozen=True)
class IdeaJEPAResult:
    output: Path
    metrics: dict[str, float | bool]
    acceptance_passed: bool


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


def run_idea_jepa(
    corpus: str | Path,
    output: str | Path,
    *,
    idea: str = "jepa",
    steps: int = 300,
    seed: int = 7,
    **kwargs: object,
) -> IdeaJEPAResult:
    """Train the minimal hashing-feature idea JEPA and write diagnostics."""
    _reject_options(kwargs)
    if steps < 1:
        raise ValueError("steps must be positive")
    try:
        import torch
        from torch import nn
        from torch.nn import functional as functional
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise ModuleNotFoundError("jepa-idea requires the 'jepa' extra", name="torch") from exc
        raise

    bundles = load_corpus(corpus)
    selected = next((bundle for bundle in bundles if bundle.id == idea), None)
    if selected is None:
        raise ValueError(f"unknown idea: {idea}")
    masks = source_masks(bundles, seed=seed)
    digest = corpus_digest(bundles)
    type_index = {name: index for index, name in enumerate(OBSERVATION_TYPES)}
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.network = nn.Linear(1024, 128, bias=False)

        def forward(self, features):
            return self.network(features)

    class Predictor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.type_embedding = nn.Embedding(len(OBSERVATION_TYPES), 16)
            self.network = nn.Sequential(nn.Linear(144, 128), nn.GELU(), nn.Linear(128, 128))

        def forward(self, idea_latent, types):
            return self.network(torch.cat((idea_latent, self.type_embedding(types)), dim=-1))

    context_encoder = Encoder()
    target_encoder = Encoder()
    target_encoder.load_state_dict(context_encoder.state_dict())
    target_encoder.requires_grad_(False)
    predictor = Predictor()
    untrained_encoder = Encoder()
    untrained_encoder.load_state_dict(context_encoder.state_dict())
    untrained_predictor = Predictor()
    untrained_predictor.load_state_dict(predictor.state_dict())
    untrained_encoder.requires_grad_(False)
    untrained_predictor.requires_grad_(False)
    type_only = nn.Embedding(len(OBSERVATION_TYPES), 128)
    target_start = _flat_parameters(target_encoder, torch).clone()

    feature_map: dict[tuple[str, str], object] = {}
    card_map: dict[tuple[str, str], tuple[Observation, ...]] = {}
    for bundle in bundles:
        for source in bundle.sources:
            cards = tuple(card for card in bundle.observations if card.source_id == source.id)
            card_map[bundle.id, source.id] = cards
            feature_map[bundle.id, source.id] = torch.tensor(observation_features(cards), dtype=torch.float32)

    train_masks = tuple(mask for mask in masks if mask.split == "train")
    idea_index = {bundle.id: index for index, bundle in enumerate(bundles)}
    retrieval_labels = torch.tensor([idea_index[mask.idea_id] for mask in train_masks], dtype=torch.long)
    train_sources = tuple(
        (bundle.id, source.id)
        for bundle in bundles
        for source in bundle.sources
        if any(mask.idea_id == bundle.id and source.id in (*mask.context_source_ids, mask.target_source_id) for mask in train_masks)
    )
    source_slices: dict[tuple[str, str], slice] = {}
    train_rows = []
    offset = 0
    for key in train_sources:
        rows = feature_map[key]
        train_rows.append(rows)
        source_slices[key] = slice(offset, offset + len(rows))
        offset += len(rows)
    train_features = torch.cat(train_rows)

    def pooled_sources(latents, keys):
        return torch.stack(tuple(latents[source_slices[key]].mean(dim=0) for key in keys))

    def training_batch(encoder, target, model):
        encoded = encoder(train_features)
        with torch.no_grad():
            target_encoded = target(train_features)
        predictions = []
        targets = []
        types = []
        idea_latents = []
        source_latents = []
        for mask in train_masks:
            keys = tuple((mask.idea_id, source_id) for source_id in mask.context_source_ids)
            z_idea = pooled_sources(encoded, keys).mean(dim=0)
            target_key = (mask.idea_id, mask.target_source_id)
            target_slice = source_slices[target_key]
            target_types = torch.tensor(
                [type_index[card.type] for card in card_map[target_key]], dtype=torch.long
            )
            repeated = z_idea.expand(len(target_types), -1)
            predictions.append(model(repeated, target_types))
            targets.append(target_encoded[target_slice])
            types.append(target_types)
            idea_latents.append(z_idea)
            source_latents.append(encoded[target_slice].mean(dim=0))
        idea_latents = torch.stack(idea_latents)
        source_latents = torch.stack(source_latents)
        prototypes = torch.stack(
            tuple(
                pooled_sources(encoded, tuple(key for key in train_sources if key[0] == bundle.id)).mean(dim=0)
                for bundle in bundles
            )
        )
        logits = functional.normalize(source_latents) @ functional.normalize(prototypes).T
        positives = functional.cosine_similarity(source_latents, idea_latents)
        positive_mask = functional.one_hot(retrieval_labels, len(bundles))
        logits = logits * (1 - positive_mask) + positives[:, None] * positive_mask
        return torch.cat(predictions), torch.cat(targets), torch.cat(types), idea_latents, logits

    optimizer = torch.optim.AdamW(
        (*context_encoder.parameters(), *predictor.parameters(), *type_only.parameters()), lr=3e-3
    )
    losses: list[float] = []
    retrieval_losses: list[float] = []
    for _ in range(steps):
        predicted, target, types, idea_latents, retrieval_logits = training_batch(
            context_encoder, target_encoder, predictor
        )
        prediction_loss = functional.smooth_l1_loss(
            functional.normalize(predicted), functional.normalize(target)
        )
        type_loss = functional.smooth_l1_loss(
            functional.normalize(type_only(types)), functional.normalize(target)
        )
        variance_loss = functional.relu(0.1 - idea_latents.std(dim=0, unbiased=False)).mean()
        positive_scores = retrieval_logits.gather(1, retrieval_labels[:, None]).squeeze(1)
        negative_scores = retrieval_logits.masked_fill(
            functional.one_hot(retrieval_labels, len(bundles)).bool(), float("-inf")
        ).max(dim=1).values
        retrieval_loss = functional.relu(0.1 + negative_scores - positive_scores).mean()
        loss = prediction_loss + type_loss + 0.1 * variance_loss + 0.1 * retrieval_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for target_parameter, context_parameter in zip(target_encoder.parameters(), context_encoder.parameters()):
                target_parameter.lerp_(context_parameter, 0.04)
        losses.append(prediction_loss.item())
        retrieval_losses.append(retrieval_loss.item())

    metrics, idea_vectors, points, idea_edges, nearest = _evaluate_idea_jepa(
        bundles,
        masks,
        feature_map,
        card_map,
        context_encoder,
        target_encoder,
        predictor,
        untrained_encoder,
        untrained_predictor,
        type_only,
        type_index,
        target_start,
        selected.id,
        torch,
        functional,
    )
    metrics["train_initial_loss"] = losses[0]
    metrics["train_final_loss"] = losses[-1]
    metrics["train_initial_retrieval_loss"] = retrieval_losses[0]
    metrics["train_final_retrieval_loss"] = retrieval_losses[-1]
    metrics["finite_losses"] = all(torch.isfinite(torch.tensor(losses)).tolist()) and all(
        not isinstance(value, float) or value == value and abs(value) != float("inf") for value in metrics.values()
    )
    metrics["prediction_beats_mean_hashing"] = (
        metrics["trained_prediction_cosine_error"] < metrics["mean_hashing_prediction_cosine_error"]
    )
    metrics["retrieval_beats_mean_hashing"] = metrics["trained_retrieval_mrr"] > metrics["mean_hashing_retrieval_mrr"]
    metrics["stability_matches_mean_hashing"] = (
        metrics["trained_source_stability"] + 1e-6 >= metrics["mean_hashing_source_stability"]
    )
    metrics["stop_rule_passed"] = bool(
        metrics["prediction_beats_mean_hashing"]
        and (metrics["retrieval_beats_mean_hashing"] or metrics["stability_matches_mean_hashing"])
    )
    acceptance = bool(
        metrics["finite_losses"]
        and metrics["validation_loss"] < metrics["untrained_validation_loss"]
        and metrics["validation_loss"] < metrics["type_only_validation_loss"]
        and metrics["same_idea_similarity"] > metrics["cross_idea_similarity"]
        and metrics["retrieval_beats_mean_hashing"]
        and metrics["stability_matches_mean_hashing"]
        and metrics["target_variance"] > 1e-6
        and metrics["effective_rank"] > 1.0
        and not metrics["target_has_grad"]
        and metrics["ema_delta"] > 0
        and metrics["stop_rule_passed"]
    )
    metrics["acceptance_passed"] = acceptance
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "context_encoder": context_encoder.state_dict(),
        "predictor": predictor.state_dict(),
        "target_encoder": target_encoder.state_dict(),
        "type_only_predictor": type_only.state_dict(),
        "seed": seed,
        "steps": steps,
        "corpus_digest": digest,
        "metrics": metrics,
    }
    torch.save(checkpoint, output / "model.pt")
    ideas_payload = {
        "model": {"architecture": "hashing-1024-linear-128", "seed": seed, "steps": steps, "corpus_digest": digest},
        "ideas": {
            bundle.id: {
                "title": bundle.title,
                "vector": [round(value, 9) for value in idea_vectors[bundle.id].tolist()],
                "sources": [source.url for source in bundle.sources],
            }
            for bundle in bundles
        },
    }
    (output / "ideas.json").write_text(
        json.dumps(ideas_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "jepa.html").write_text(
        _render_idea_html(selected, masks, metrics, points, idea_edges, nearest, acceptance, digest), encoding="utf-8"
    )
    return IdeaJEPAResult(output, metrics, acceptance)


def _evaluate_idea_jepa(
    bundles,
    masks,
    feature_map,
    card_map,
    context_encoder,
    target_encoder,
    predictor,
    untrained_encoder,
    untrained_predictor,
    type_only,
    type_index,
    target_start,
    selected_id,
    torch,
    functional,
):
    validation_masks = tuple(mask for mask in masks if mask.split == "validation")
    trained_predictions = []
    untrained_predictions = []
    type_predictions = []
    targets = []
    target_hashes = []
    context_hashes = []
    idea_vectors = {}
    source_vectors = {}
    hash_source_vectors = {}
    with torch.no_grad():
        for bundle in bundles:
            all_features = torch.cat(tuple(feature_map[bundle.id, source.id] for source in bundle.sources))
            idea_vectors[bundle.id] = context_encoder(all_features).mean(dim=0)
            for source in bundle.sources:
                features = feature_map[bundle.id, source.id]
                source_vectors[bundle.id, source.id] = context_encoder(features).mean(dim=0)
                hash_source_vectors[bundle.id, source.id] = features.mean(dim=0)
        for mask in validation_masks:
            context_features = torch.cat(tuple(feature_map[mask.idea_id, source] for source in mask.context_source_ids))
            target_features = feature_map[mask.idea_id, mask.target_source_id]
            types = torch.tensor([type_index[card.type] for card in card_map[mask.idea_id, mask.target_source_id]])
            z_idea = context_encoder(context_features).mean(dim=0).expand(len(types), -1)
            untrained_z = untrained_encoder(context_features).mean(dim=0).expand(len(types), -1)
            trained_predictions.append(predictor(z_idea, types))
            untrained_predictions.append(untrained_predictor(untrained_z, types))
            type_predictions.append(type_only(types))
            targets.append(target_encoder(target_features))
            target_hashes.append(target_features)
            context_hashes.append(context_features.mean(dim=0).expand(len(types), -1))
        trained_predictions = torch.cat(trained_predictions)
        untrained_predictions = torch.cat(untrained_predictions)
        type_predictions = torch.cat(type_predictions)
        targets = torch.cat(targets)
        target_hashes = torch.cat(target_hashes)
        context_hashes = torch.cat(context_hashes)

        trained_error = (1 - functional.cosine_similarity(trained_predictions, targets)).mean().item()
        untrained_error = (1 - functional.cosine_similarity(untrained_predictions, targets)).mean().item()
        type_error = (1 - functional.cosine_similarity(type_predictions, targets)).mean().item()
        hash_error = (1 - functional.cosine_similarity(context_hashes, target_hashes)).mean().item()

        trained_ranks = []
        hash_ranks = []
        for mask in validation_masks:
            trained_query = source_vectors[mask.idea_id, mask.target_source_id]
            hash_query = hash_source_vectors[mask.idea_id, mask.target_source_id]
            trained_scores = []
            hash_scores = []
            for candidate in validation_masks:
                trained_prototype = torch.stack(
                    tuple(source_vectors[candidate.idea_id, source] for source in candidate.context_source_ids)
                ).mean(dim=0)
                hash_prototype = torch.stack(
                    tuple(hash_source_vectors[candidate.idea_id, source] for source in candidate.context_source_ids)
                ).mean(dim=0)
                trained_scores.append(functional.cosine_similarity(trained_query[None], trained_prototype[None]).item())
                hash_scores.append(functional.cosine_similarity(hash_query[None], hash_prototype[None]).item())
            candidate_ids = [candidate.idea_id for candidate in validation_masks]
            trained_ranks.append(_rank(candidate_ids, trained_scores, mask.idea_id))
            hash_ranks.append(_rank(candidate_ids, hash_scores, mask.idea_id))

        same = []
        cross = []
        for left_index, (left_key, left_vector) in enumerate(source_vectors.items()):
            for right_key, right_vector in tuple(source_vectors.items())[left_index + 1 :]:
                similarity = functional.cosine_similarity(left_vector[None], right_vector[None]).item()
                (same if left_key[0] == right_key[0] else cross).append(similarity)

        trained_stability = []
        hash_stability = []
        for bundle in bundles:
            all_trained = torch.stack(tuple(source_vectors[bundle.id, source.id] for source in bundle.sources)).mean(dim=0)
            all_hash = torch.stack(tuple(hash_source_vectors[bundle.id, source.id] for source in bundle.sources)).mean(dim=0)
            for omitted in bundle.sources:
                remaining_trained = torch.stack(
                    tuple(source_vectors[bundle.id, source.id] for source in bundle.sources if source.id != omitted.id)
                ).mean(dim=0)
                remaining_hash = torch.stack(
                    tuple(hash_source_vectors[bundle.id, source.id] for source in bundle.sources if source.id != omitted.id)
                ).mean(dim=0)
                trained_stability.append(functional.cosine_similarity(all_trained[None], remaining_trained[None]).item())
                hash_stability.append(functional.cosine_similarity(all_hash[None], remaining_hash[None]).item())

        all_target = torch.cat(
            tuple(target_encoder(feature_map[bundle.id, source.id]) for bundle in bundles for source in bundle.sources)
        )
        centered_target = all_target - all_target.mean(dim=0)
        target_variance = centered_target.var(dim=0, unbiased=False).mean().item()
        singular = torch.linalg.svdvals(centered_target)
        probabilities = singular.square() / singular.square().sum().clamp_min(1e-12)
        effective_rank = torch.exp(-(probabilities * probabilities.clamp_min(1e-12).log()).sum()).item()
        idea_matrix = torch.stack(tuple(idea_vectors[bundle.id] for bundle in bundles))
        similarities = functional.normalize(idea_matrix) @ functional.normalize(idea_matrix).T
        similarities.fill_diagonal_(-1)
        nearest_idea_indices = similarities.topk(min(2, len(bundles) - 1), dim=1).indices.tolist()
        idea_edges = tuple(
            (bundles[left].id, bundles[right].id, similarities[left, right].item())
            for left, right in sorted(
                {
                    tuple(sorted((source, target)))
                    for source, targets in enumerate(nearest_idea_indices)
                    for target in targets
                }
            )
        )
        centered_ideas = idea_matrix - idea_matrix.mean(dim=0)
        _, _, axes = torch.linalg.svd(centered_ideas, full_matrices=False)
        points = centered_ideas @ axes[:2].T
        selected = next(bundle for bundle in bundles if bundle.id == selected_id)
        selected_vector = idea_vectors[selected.id]
        nearest = sorted(
            (
                functional.cosine_similarity(
                    context_encoder(feature_map[selected.id, card.source_id])[index][None], selected_vector[None]
                ).item(),
                card,
            )
            for source in selected.sources
            for index, card in enumerate(card_map[selected.id, source.id])
        )[-5:][::-1]

    metrics = {
        "validation_loss": functional.smooth_l1_loss(
            functional.normalize(trained_predictions), functional.normalize(targets)
        ).item(),
        "untrained_validation_loss": functional.smooth_l1_loss(
            functional.normalize(untrained_predictions), functional.normalize(targets)
        ).item(),
        "type_only_validation_loss": functional.smooth_l1_loss(
            functional.normalize(type_predictions), functional.normalize(targets)
        ).item(),
        "trained_prediction_cosine_error": trained_error,
        "untrained_prediction_cosine_error": untrained_error,
        "type_only_prediction_cosine_error": type_error,
        "mean_hashing_prediction_cosine_error": hash_error,
        "trained_retrieval_mrr": sum(1 / rank for rank in trained_ranks) / len(trained_ranks),
        "mean_hashing_retrieval_mrr": sum(1 / rank for rank in hash_ranks) / len(hash_ranks),
        "trained_retrieval_top1": sum(rank == 1 for rank in trained_ranks) / len(trained_ranks),
        "mean_hashing_retrieval_top1": sum(rank == 1 for rank in hash_ranks) / len(hash_ranks),
        "same_idea_similarity": sum(same) / len(same),
        "cross_idea_similarity": sum(cross) / len(cross),
        "trained_source_stability": sum(trained_stability) / len(trained_stability),
        "mean_hashing_source_stability": sum(hash_stability) / len(hash_stability),
        "target_variance": target_variance,
        "effective_rank": effective_rank,
        "ema_delta": (_flat_parameters(target_encoder, torch) - target_start).norm().item(),
        "target_has_grad": any(parameter.grad is not None for parameter in target_encoder.parameters()),
    }
    return metrics, idea_vectors, points, idea_edges, nearest


def _rank(candidate_ids: list[str], scores: list[float], expected: str) -> int:
    ordered = sorted(zip(scores, candidate_ids), key=lambda item: (-item[0], item[1]))
    return next(index for index, (_, idea_id) in enumerate(ordered, 1) if idea_id == expected)


def _flat_parameters(module, torch):
    return torch.cat(tuple(parameter.detach().flatten() for parameter in module.parameters()))


def _render_idea_html(
    selected: IdeaBundle,
    masks: tuple[SourceMask, ...],
    metrics: dict[str, float | bool],
    points,
    idea_edges,
    nearest,
    acceptance: bool,
    digest: str,
) -> str:
    validation = next(mask for mask in masks if mask.idea_id == selected.id and mask.split == "validation")
    sources = {source.id: source for source in selected.sources}
    source_sections = "".join(
        f'<section class="source"><h3><a href="{html.escape(source.url)}">{html.escape(source.id)}</a></h3>'
        + "".join(
            f'<p><b>{html.escape(card.type)}</b> — {html.escape(card.text)} '
            f'<small>{html.escape(card.section)} · <a href="{html.escape(source.url)}">{html.escape(card.locator)}</a></small></p>'
            for card in selected.observations
            if card.source_id == source.id
        )
        + "</section>"
        for source in selected.sources
    )
    rows = "".join(
        f"<tr><th>{html.escape(name.replace('_', ' '))}</th><td>{value:.6f}</td></tr>"
        if isinstance(value, float)
        else f"<tr><th>{html.escape(name.replace('_', ' '))}</th><td>{value}</td></tr>"
        for name, value in metrics.items()
    )
    limitations = "".join(
        f'<li>{html.escape(card.text)} — <a href="{html.escape(sources[card.source_id].url)}">{html.escape(card.locator)}</a></li>'
        for card in selected.observations
        if card.type == "Limitation"
    )
    nearest_cards = "".join(
        f'<li>{score:.3f} · {html.escape(card.text)} — '
        f'<a href="{html.escape(sources[card.source_id].url)}">{html.escape(card.locator)}</a></li>'
        for score, card in nearest
    )
    point_values = points.tolist()
    minimum = [min(point[index] for point in point_values) for index in range(2)]
    maximum = [max(point[index] for point in point_values) for index in range(2)]
    idea_ids = sorted(mask.idea_id for mask in masks if mask.split == "validation")
    coordinates = {
        bundle_id: (
            30 + (point[0] - minimum[0]) / max(maximum[0] - minimum[0], 1e-9) * 540,
            190 - (point[1] - minimum[1]) / max(maximum[1] - minimum[1], 1e-9) * 150,
        )
        for point, bundle_id in zip(point_values, idea_ids)
    }
    edges = "".join(
        f'<line x1="{coordinates[left][0]:.1f}" y1="{coordinates[left][1]:.1f}" '
        f'x2="{coordinates[right][0]:.1f}" y2="{coordinates[right][1]:.1f}" '
        f'stroke="#64748b" stroke-width="{1 + max(0, similarity) * 3:.1f}" stroke-opacity=".7">'
        f'<title>{html.escape(left)} ↔ {html.escape(right)} · cosine {similarity:.3f}</title></line>'
        f'<text x="{(coordinates[left][0] + coordinates[right][0]) / 2:.1f}" '
        f'y="{(coordinates[left][1] + coordinates[right][1]) / 2:.1f}" class="similarity-label">{similarity:.2f}</text>'
        for left, right, similarity in idea_edges
    )
    nodes = "".join(
        f'<circle cx="{coordinates[bundle_id][0]:.1f}" cy="{coordinates[bundle_id][1]:.1f}" '
        f'r="{12 if bundle_id == selected.id else 9}" fill="{ "#fb7185" if bundle_id == selected.id else "#38bdf8" }">'
        f'<title>{html.escape(bundle_id)}</title></circle>'
        f'<text x="{coordinates[bundle_id][0]:.1f}" y="{coordinates[bundle_id][1] + 20:.1f}" '
        f'class="idea-label">{html.escape(bundle_id)}</text>'
        for bundle_id in idea_ids
    )
    target_card = next(card for card in selected.observations if card.source_id == validation.target_source_id)
    status = "PASS" if acceptance else "STOP — acceptance gates failed"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>JEPA scientific-idea diagnostic</title><style>
:root{{color-scheme:dark;font-family:system-ui,sans-serif;background:#07111f;color:#dbeafe}}body{{max-width:1100px;margin:auto;padding:2rem}}
a{{color:#7dd3fc}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem}}section,.card{{background:#0f1d30;border:1px solid #253955;border-radius:12px;padding:1rem;margin:.7rem 0}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:.35rem;border-bottom:1px solid #253955}}small{{color:#94a3b8}}svg{{width:100%;height:auto}}.idea-label{{fill:#dbeafe;font-size:8px;text-anchor:middle}}.similarity-label{{fill:#94a3b8;font-size:7px;text-anchor:middle}}
</style></head><body><h1>Joint-Embedding Predictive Architectures — scientific idea</h1>
<p><b>{status}</b>. Frozen hashing observations → context encoder → pooled <code>z_idea</code> → type-conditioned predictor → no-gradient EMA targets.</p>
<p><small>Corpus SHA-256: {digest}</small></p>
<div class="grid"><section><h2>Real source-held-out example</h2><p>Context sources: {html.escape(', '.join(validation.context_source_ids))}</p>
<p>Held-out source: <a href="{html.escape(sources[validation.target_source_id].url)}">{html.escape(validation.target_source_id)}</a></p>
<p>Target card: {html.escape(target_card.text)}</p></section>
<section><h2>Train, validation, and baselines</h2><table>{rows}</table><p>Leave-one-source-out drift is reported as trained and mean-hashing source stability.</p></section></div>
<section><h2>Idea-latent similarity graph · PCA layout</h2><p><small>Each idea links to its two nearest learned neighbors; edge labels are cosine similarity. Exploratory sidecar only; graph integration remains deferred.</small></p><svg viewBox="0 0 600 225" role="img" aria-label="Similarity graph of idea latents with JEPA highlighted"><path d="M20 190H580M20 30V190" stroke="#475569" fill="none"/>{edges}{nodes}</svg></section>
<div class="grid"><section><h2>Nearest source cards</h2><ol>{nearest_cards}</ol></section>
<section><h2>Limitations and contradictory evidence</h2><ul>{limitations}</ul></section></div>
<h2>JEPA source and claim map</h2>{source_sections}
<p><small>Target variance {metrics['target_variance']:.6f}; effective rank {metrics['effective_rank']:.3f}; target gradients {metrics['target_has_grad']}; EMA change {metrics['ema_delta']:.6f}. No prose reconstruction.</small></p>
</body></html>"""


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
