"""Layer-selection ablations, per the 11/10/2026 planning doc ("J-space Final Project").

With N transformer layers and relative depth p, the layer index is
`l(p) = round(p * (N - 1))` (zero-based). Three strategies, matching the three people
assigned to them on 11/19:

    random (Monish)              -- 3 layers sampled uniformly at random, fixed seed
    intermediate (unassigned)    -- {l(0.40), l(0.55), l(0.70)}            (Experiment B)
    intermediate_late (Rayna)    -- {l(0.40), l(0.55), l(0.70), l(0.85), l(0.92)}  (Experiment C /
                                     "Ablation 3": isolates the effect of adding the 2 later layers
                                     on top of Experiment B's 3 intermediate ones)

For Gemma 4 12B's N=48 text decoder blocks (layer 47 is the lens target, never a source
layer), these resolve to intermediate=(19, 26, 33) and intermediate_late=(19, 26, 33, 40, 43).
"""

from __future__ import annotations

import random

INTERMEDIATE_DEPTHS = (0.40, 0.55, 0.70)
INTERMEDIATE_LATE_DEPTHS = (0.40, 0.55, 0.70, 0.85, 0.92)
# Not in the original planning doc -- added to test two further questions: does an
# early-only probe (mirroring Experiment B's structure, just shifted earlier) carry any
# signal at all, and is a single late layer bolted onto early ones already "enough"?
EARLY_DEPTHS = (0.05, 0.20, 0.35)
EARLY_PLUS_ONE_LATE_DEPTHS = (0.05, 0.20, 0.35, 0.92)
SINGLE_LATE_DEPTH = 0.92  # same depth as Ablation 3's last layer (43 for N=48)
SINGLE_EARLY_DEPTH = 0.05  # same depth as early_layers()'s shallowest layer (2 for N=48)
DEFAULT_N_LAYERS = 48  # Gemma 4 12B text decoder blocks; layer N-1 is the lens target.


def layer_at_depth(p: float, n_layers: int) -> int:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"relative depth must be in [0, 1], got {p}")
    return round(p * (n_layers - 1))


def intermediate_layers(n_layers: int = DEFAULT_N_LAYERS) -> tuple[int, ...]:
    """Experiment B: 3 fixed layers covering the intermediate region."""
    return tuple(layer_at_depth(p, n_layers) for p in INTERMEDIATE_DEPTHS)


def intermediate_late_layers(n_layers: int = DEFAULT_N_LAYERS) -> tuple[int, ...]:
    """Ablation 3 (Rayna, 11/19) / Experiment C: Experiment B's 3 intermediate layers
    plus 2 later ones, to isolate the effect of adding later-layer information."""
    return tuple(layer_at_depth(p, n_layers) for p in INTERMEDIATE_LATE_DEPTHS)


def early_layers(n_layers: int = DEFAULT_N_LAYERS) -> tuple[int, ...]:
    """3 fixed layers covering the early region -- does an early-only probe carry any
    signal, as a floor to compare intermediate/late selections against?"""
    return tuple(layer_at_depth(p, n_layers) for p in EARLY_DEPTHS)


def early_plus_one_late_layers(n_layers: int = DEFAULT_N_LAYERS) -> tuple[int, ...]:
    """early_layers()'s 3 layers plus a single late layer -- is one later layer already
    "enough" to recover most of what intermediate_late_layers() gets from 2?"""
    return tuple(layer_at_depth(p, n_layers) for p in EARLY_PLUS_ONE_LATE_DEPTHS)


def single_late_layer(n_layers: int = DEFAULT_N_LAYERS) -> tuple[int, ...]:
    """Just one layer: the same late layer used throughout (depth 0.92, layer 43 for
    Gemma 4 12B) -- isolates how much signal that one layer carries completely alone,
    with no early/intermediate layers at all."""
    return (layer_at_depth(SINGLE_LATE_DEPTH, n_layers),)


def single_early_layer(n_layers: int = DEFAULT_N_LAYERS) -> tuple[int, ...]:
    """Just one layer: the shallowest of early_layers()'s 3 (depth 0.05, layer 2 for
    Gemma 4 12B) -- is single_late_layer()'s weak result ("one layer alone is weak")
    about lateness specifically, or just about having only one layer at all?"""
    return (layer_at_depth(SINGLE_EARLY_DEPTH, n_layers),)


def random_layers(n_layers: int = DEFAULT_N_LAYERS, k: int = 3, seed: int = 0) -> tuple[int, ...]:
    """Experiment A (Monish): a fixed random subset, unchanged across training/evaluation.

    Samples from source layers 0..n_layers-2 only: layer n_layers-1 is the lens target (the
    final decoder block, used as the transport destination), never a valid source layer --
    real collection exports have no `jspace` features for it. The planning doc's own
    `UniformSubsets({0,...,N-1}, 3)` is technically off by one against the data for this
    reason; this implementation follows what the real data actually has, not the doc literally.
    """
    n_source_layers = n_layers - 1
    if k > n_source_layers:
        raise ValueError(f"cannot sample {k} distinct source layers from {n_source_layers} (layer {n_layers - 1} is the lens target)")
    rng = random.Random(seed)
    return tuple(sorted(rng.sample(range(n_source_layers), k)))


def all_layers(n_layers: int = DEFAULT_N_LAYERS) -> tuple[int, ...]:
    """Every fitted source layer (0..n_layers-2); layer n_layers-1 is the lens target, never
    a selected source layer. Matches case_02_all_fitted_blocks / the dual-encoder case's
    "all fitted blocks" J-Space branch."""
    return tuple(range(n_layers - 1))


LAYER_STRATEGIES = {
    "random": random_layers,
    "intermediate": intermediate_layers,
    "intermediate_late": intermediate_late_layers,
    "early": early_layers,
    "early_plus_one_late": early_plus_one_late_layers,
    "single_late": single_late_layer,
    "single_early": single_early_layer,
    "all_layers": all_layers,
}


def select_layers(strategy: str, *, n_layers: int = DEFAULT_N_LAYERS, seed: int = 0, k: int | None = None) -> tuple[int, ...]:
    """`k` only applies to `"random"` (default 3, matching Experiment A). Pass it to match a
    fixed-strategy layer count for a controlled comparison -- e.g. k=5 against Ablation 3's
    5 layers, so a gap isn't confounded by one config simply having more inputs."""
    if strategy not in LAYER_STRATEGIES:
        raise ValueError(f"unknown layer strategy {strategy!r}; expected one of {sorted(LAYER_STRATEGIES)}")
    if strategy == "random":
        return random_layers(n_layers=n_layers, k=k if k is not None else 3, seed=seed)
    if k is not None:
        raise ValueError(f"k is only meaningful for strategy='random', not {strategy!r}")
    return LAYER_STRATEGIES[strategy](n_layers=n_layers)
