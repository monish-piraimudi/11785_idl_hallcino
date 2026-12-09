from probe.layers import (
    early_layers,
    early_plus_one_late_layers,
    intermediate_late_layers,
    intermediate_layers,
    layer_at_depth,
    random_layers,
    select_layers,
    single_early_layer,
    single_late_layer,
)


def test_gemma_4_12b_intermediate_layers_match_the_planning_doc():
    # Doc: L_B = {l(0.40), l(0.55), l(0.70)} for N=48.
    assert intermediate_layers(n_layers=48) == (19, 26, 33)


def test_gemma_4_12b_ablation_3_layers_match_the_planning_doc():
    # Doc: L_C (Experiment C / "Ablation 3") = {l(0.40), l(0.55), l(0.70), l(0.85), l(0.92)}.
    assert intermediate_late_layers(n_layers=48) == (19, 26, 33, 40, 43)


def test_ablation_3_extends_intermediate_only_with_two_later_layers():
    intermediate = set(intermediate_layers(n_layers=48))
    ablation_3 = set(intermediate_late_layers(n_layers=48))
    assert intermediate < ablation_3
    assert len(ablation_3 - intermediate) == 2


def test_early_layers_for_gemma_4_12b():
    assert early_layers(n_layers=48) == (2, 9, 16)


def test_early_plus_one_late_adds_exactly_one_layer_to_early_layers():
    early = set(early_layers(n_layers=48))
    combined = set(early_plus_one_late_layers(n_layers=48))
    assert early < combined
    assert len(combined - early) == 1
    assert early_plus_one_late_layers(n_layers=48) == (2, 9, 16, 43)


def test_single_late_layer_matches_ablation_3s_last_layer():
    assert single_late_layer(n_layers=48) == (43,)
    assert single_late_layer(n_layers=48)[0] == intermediate_late_layers(n_layers=48)[-1]


def test_single_early_layer_matches_early_layers_shallowest():
    assert single_early_layer(n_layers=48) == (2,)
    assert single_early_layer(n_layers=48)[0] == early_layers(n_layers=48)[0]


def test_layer_at_depth_rejects_out_of_range_depth():
    try:
        layer_at_depth(1.5, 48)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for depth outside [0, 1]")


def test_random_layers_deterministic_for_a_fixed_seed():
    first = random_layers(n_layers=48, k=3, seed=7)
    second = random_layers(n_layers=48, k=3, seed=7)
    assert first == second
    assert len(set(first)) == 3
    assert all(0 <= layer < 48 for layer in first)


def test_random_layers_never_samples_the_lens_target_layer():
    # Layer n_layers-1 (47 for Gemma 4 12B) is the lens target, not a valid source layer --
    # real collection exports have no jspace features for it.
    for seed in range(50):
        assert 47 not in random_layers(n_layers=48, k=5, seed=seed)


def test_random_layers_differ_across_seeds_in_practice():
    assert random_layers(n_layers=48, k=3, seed=0) != random_layers(n_layers=48, k=3, seed=1)


def test_select_layers_dispatches_to_the_right_strategy():
    assert select_layers("intermediate_late", n_layers=48) == intermediate_late_layers(n_layers=48)
    assert select_layers("random", n_layers=48, seed=3) == random_layers(n_layers=48, seed=3)


def test_select_layers_k_override_only_applies_to_random():
    assert len(select_layers("random", n_layers=48, seed=0, k=5)) == 5
    try:
        select_layers("intermediate_late", n_layers=48, k=5)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError: k is not meaningful for a fixed-depth strategy")


def test_select_layers_rejects_unknown_strategy():
    try:
        select_layers("full")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for an unregistered strategy name")
