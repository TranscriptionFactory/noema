"""Architecture-only masked-latent demo using generated shapes."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

IMAGE_SIZE = 32
PATCH_SIZE = 4
PATCHES_PER_SIDE = IMAGE_SIZE // PATCH_SIZE
PATCH_COUNT = PATCHES_PER_SIDE**2
LATENT_DIM = 32
SHAPE_NAMES = ("circle", "square", "triangle")
SHAPE_COLORS = ("#22d3ee", "#a78bfa", "#f59e0b")


@dataclass(frozen=True)
class DemoResult:
    initial_loss: float
    final_loss: float
    best_loss: float
    cosine: float
    error: float
    target_variance: float
    ema_delta: float
    target_has_grad: bool
    losses: tuple[float, ...]


class TinyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_projection = nn.Sequential(
            nn.Linear(PATCH_SIZE**2, LATENT_DIM),
            nn.GELU(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
        )
        self.position = nn.Parameter(torch.randn(PATCH_COUNT, LATENT_DIM) * 0.02)
        layer = nn.TransformerEncoderLayer(
            LATENT_DIM,
            nhead=4,
            dim_feedforward=LATENT_DIM * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)

    def forward(self, patches: Tensor, indices: Tensor | None = None) -> Tensor:
        tokens = self.patch_projection(patches) + self.position
        if indices is not None:
            tokens = _select(tokens, indices)
        return self.transformer(tokens)


class Predictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.target_position = nn.Parameter(torch.randn(PATCH_COUNT, LATENT_DIM) * 0.02)
        self.network = nn.Sequential(
            nn.Linear(LATENT_DIM * 2, LATENT_DIM * 2),
            nn.GELU(),
            nn.Linear(LATENT_DIM * 2, LATENT_DIM),
        )

    def forward(self, context: Tensor, target_indices: Tensor) -> Tensor:
        summary = context.mean(dim=1, keepdim=True).expand(-1, target_indices.shape[1], -1)
        target_position = self.target_position[target_indices]
        return self.network(torch.cat((summary, target_position), dim=-1))


def run_demo(
    output: str | Path,
    *,
    steps: int = 60,
    seed: int = 7,
    **kwargs: object,
) -> DemoResult:
    """Train a bounded educational JEPA and write its standalone diagnostic."""
    if kwargs:
        raise TypeError(f"unexpected options: {', '.join(kwargs)}")
    if steps < 1:
        raise ValueError("steps must be positive")

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    images, labels = _shape_batch(48, generator)
    patches = _patchify(images)
    context_indices, target_indices, context_mask, target_mask = _sample_masks(len(images), generator)

    context_encoder = TinyEncoder()
    target_encoder = copy.deepcopy(context_encoder).requires_grad_(False)
    predictor = Predictor()
    target_start = _parameters(target_encoder).clone()
    optimizer = torch.optim.AdamW((*context_encoder.parameters(), *predictor.parameters()), lr=3e-3)

    def predict() -> tuple[Tensor, Tensor]:
        context = context_encoder(patches, context_indices)
        predicted = predictor(context, target_indices)
        with torch.no_grad():
            target = _select(target_encoder(patches), target_indices)
        return predicted, target

    losses: list[float] = []
    for _ in range(steps):
        predicted, target = predict()
        loss = F.smooth_l1_loss(predicted, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for target_parameter, context_parameter in zip(target_encoder.parameters(), context_encoder.parameters()):
                target_parameter.lerp_(context_parameter, 0.04)
        losses.append(loss.item())

    predicted, target = predict()
    final_loss = F.smooth_l1_loss(predicted, target).item()
    losses.append(final_loss)
    with torch.no_grad():
        target_latents = target_encoder(patches).mean(dim=1)
        centered = target_latents - target_latents.mean(dim=0)
        _, _, axes = torch.linalg.svd(centered, full_matrices=False)
        points = centered @ axes[:2].T
        target_variance = centered.var(dim=0).mean().item()
        cosine = F.cosine_similarity(predicted.flatten(1), target.flatten(1)).mean().item()
        error = F.mse_loss(predicted, target).sqrt().item()
        ema_delta = (_parameters(target_encoder) - target_start).norm().item()

    result = DemoResult(
        initial_loss=losses[0],
        final_loss=final_loss,
        best_loss=min(losses),
        cosine=cosine,
        error=error,
        target_variance=target_variance,
        ema_delta=ema_delta,
        target_has_grad=any(parameter.grad is not None for parameter in target_encoder.parameters()),
        losses=tuple(losses),
    )
    Path(output).write_text(
        _render_html(result, images[0, 0], context_mask[0], target_mask[0], points, labels),
        encoding="utf-8",
    )
    return result


def _shape_batch(batch_size: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    labels = torch.arange(batch_size) % len(SHAPE_NAMES)
    labels = labels[torch.randperm(batch_size, generator=generator)]
    coordinate = torch.arange(IMAGE_SIZE, dtype=torch.float32)
    y, x = torch.meshgrid(coordinate, coordinate, indexing="ij")
    x, y = x[None], y[None]
    center_x = torch.randint(10, 23, (batch_size, 1, 1), generator=generator)
    center_y = torch.randint(10, 23, (batch_size, 1, 1), generator=generator)
    radius = torch.randint(6, 10, (batch_size, 1, 1), generator=generator)
    circle = (x - center_x).square() + (y - center_y).square() <= radius.square()
    square = torch.maximum((x - center_x).abs(), (y - center_y).abs()) <= radius
    triangle_height = y - (center_y - radius)
    triangle = (triangle_height >= 0) & (triangle_height <= radius * 2) & ((x - center_x).abs() <= triangle_height / 2)
    shape = torch.where(labels[:, None, None] == 0, circle, torch.where(labels[:, None, None] == 1, square, triangle))
    noise = torch.rand((batch_size, 1, IMAGE_SIZE, IMAGE_SIZE), generator=generator) * 0.04
    intensity = 0.7 + torch.rand((batch_size, 1, 1, 1), generator=generator) * 0.25
    return (noise + shape[:, None] * intensity).clamp_max(1), labels


def _patchify(images: Tensor) -> Tensor:
    return (
        images.unfold(2, PATCH_SIZE, PATCH_SIZE)
        .unfold(3, PATCH_SIZE, PATCH_SIZE)
        .permute(0, 2, 3, 1, 4, 5)
        .reshape(len(images), PATCH_COUNT, PATCH_SIZE**2)
    )


def _sample_masks(batch_size: int, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    patch = torch.arange(PATCH_COUNT)
    row, column = patch // PATCHES_PER_SIDE, patch % PATCHES_PER_SIDE
    top = torch.randint(0, PATCHES_PER_SIDE - 1, (batch_size, 1), generator=generator)
    left = torch.randint(0, PATCHES_PER_SIDE - 1, (batch_size, 1), generator=generator)
    target_mask = (row >= top) & (row < top + 2) & (column >= left) & (column < left + 2)
    target_indices = target_mask.nonzero(as_tuple=False)[:, 1].reshape(batch_size, 4)
    scores = torch.rand((batch_size, PATCH_COUNT), generator=generator).masked_fill(target_mask, -1)
    context_indices = scores.topk(32, dim=1).indices
    context_mask = torch.zeros_like(target_mask).scatter(1, context_indices, True)
    return context_indices, target_indices, context_mask, target_mask


def _select(tokens: Tensor, indices: Tensor) -> Tensor:
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))


def _parameters(module: nn.Module) -> Tensor:
    return torch.cat(tuple(parameter.detach().flatten() for parameter in module.parameters()))


def _render_html(
    result: DemoResult,
    image: Tensor,
    context_mask: Tensor,
    target_mask: Tensor,
    points: Tensor,
    labels: Tensor,
) -> str:
    health = "non-collapsed" if result.target_variance > 1e-6 else "collapsed"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Noema architecture-only image JEPA diagnostic</title>
<style>
:root {{ color-scheme: dark; font-family: system-ui, sans-serif; background:#07111f; color:#dbeafe }}
body {{ max-width:1100px; margin:auto; padding:2rem }} h1,h2 {{ color:#f8fafc }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:1rem }}
.card {{ background:#0f1d30; border:1px solid #253955; border-radius:12px; padding:1rem }}
.metrics {{ display:flex; flex-wrap:wrap; gap:.7rem }} .metric {{ background:#132640; padding:.6rem .8rem; border-radius:8px }}
svg {{ width:100%; height:auto }} .legend {{ display:flex; gap:1rem }} code {{ color:#7dd3fc }}
</style></head><body>
<h1>Architecture-only image JEPA</h1>
<p>Generated 32×32 shapes → patch masks → context encoder → predictor → EMA target representations. No pixel reconstruction.</p>
<div class="metrics">
<span class="metric">loss <b>{result.initial_loss:.4f} → {result.final_loss:.4f}</b></span>
<span class="metric">latent cosine <b>{result.cosine:.3f}</b></span>
<span class="metric">latent RMSE <b>{result.error:.3f}</b></span>
<span class="metric">target variance <b>{result.target_variance:.6f} ({health})</b></span>
</div>
<h2>Observation masks</h2><div class="card">{_sample_svg(image, context_mask, target_mask)}</div>
<div class="grid">
<section class="card"><h2>Latent prediction loss</h2>{_loss_svg(result.losses)}</section>
<section class="card"><h2>Target-latent PCA</h2>{_scatter_svg(points, labels)}
<div class="legend">{''.join(f'<span style="color:{color}">● {name}</span>' for name, color in zip(SHAPE_NAMES, SHAPE_COLORS))}</div></section>
</div>
<p><small>Fixed seed; {len(result.losses) - 1} bounded CPU updates. Target encoder: no gradients, EMA parameter change {result.ema_delta:.4f}.</small></p>
</body></html>"""


def _sample_svg(image: Tensor, context_mask: Tensor, target_mask: Tensor) -> str:
    pixels = "".join(
        f'<rect x="{column}" y="{row}" width="1" height="1" fill="rgb({gray},{gray},{gray})"/>'
        for row, line in enumerate(image.tolist())
        for column, value in enumerate(line)
        for gray in (round(value * 255),)
    )
    panels = []
    for offset, title, mask, color in (
        (0, "Original", None, ""),
        (210, "Context patches", context_mask, "#22d3ee"),
        (420, "Target block", target_mask, "#fb7185"),
    ):
        overlays = "" if mask is None else "".join(
            f'<rect x="{index % PATCHES_PER_SIDE * PATCH_SIZE}" y="{index // PATCHES_PER_SIDE * PATCH_SIZE}" width="4" height="4" fill="{color}" fill-opacity=".45" stroke="{color}" stroke-width=".3"/>'
            for index in mask.nonzero().flatten().tolist()
        )
        panels.append(f'<text x="{offset + 96}" y="16" text-anchor="middle" fill="#dbeafe">{title}</text><g transform="translate({offset} 25) scale(6)"><use href="#sample"/>{overlays}</g>')
    return f'<svg viewBox="0 0 612 220" role="img" aria-label="Original shape with context and target patch masks"><defs><g id="sample">{pixels}</g></defs>{"".join(panels)}</svg>'


def _loss_svg(losses: tuple[float, ...]) -> str:
    low, high = min(losses), max(losses)
    span = high - low or 1.0
    points = " ".join(
        f"{20 + index * 600 / max(1, len(losses) - 1):.1f},{190 - (loss - low) * 160 / span:.1f}"
        for index, loss in enumerate(losses)
    )
    return f'<svg viewBox="0 0 640 210" role="img" aria-label="Training loss curve"><path d="M20 190H620M20 30V190" stroke="#475569" fill="none"/><polyline points="{points}" fill="none" stroke="#38bdf8" stroke-width="3"/><text x="24" y="25" fill="#94a3b8">{high:.4f}</text><text x="24" y="205" fill="#94a3b8">{low:.4f}</text></svg>'


def _scatter_svg(points: Tensor, labels: Tensor) -> str:
    minimum, maximum = points.amin(dim=0), points.amax(dim=0)
    scaled = (points - minimum) / (maximum - minimum).clamp_min(1e-8)
    circles = "".join(
        f'<circle cx="{25 + x * 590:.1f}" cy="{190 - y * 160:.1f}" r="5" fill="{SHAPE_COLORS[label]}" fill-opacity=".8"/>'
        for (x, y), label in zip(scaled.tolist(), labels.tolist())
    )
    return f'<svg viewBox="0 0 640 210" role="img" aria-label="Two-dimensional PCA of target latents"><path d="M20 190H620M20 30V190" stroke="#475569" fill="none"/>{circles}</svg>'
