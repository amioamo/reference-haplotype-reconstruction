"""Reference haplotype reconstruction from aggregate Beacon carrier counts."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike

from .core import BeaconAttackProblem, ReconstructionResult
from .count_feasibility import assert_count_feasible

REFERENCE_HAPLOTYPE_RECONSTRUCTION = "reference_haplotype_reconstruction"
TEMPLATE_SELECTION_RULE = "proportional_greedy_with_replacement"


def _ensure_attack_problem(problem: Any, function_name: str) -> BeaconAttackProblem:
    if not isinstance(problem, BeaconAttackProblem):
        raise TypeError(f"{function_name} requires a BeaconAttackProblem.")
    return problem


def _as_binary_matrix(matrix: ArrayLike, name: str = "matrix") -> np.ndarray:
    array = np.asarray(matrix)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional.")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must contain only binary 0/1 values.")
    return array.astype(np.int8, copy=True)


def _resolve_seed(explicit_seed: int | None, configured_seed: int | None) -> int:
    if explicit_seed is not None:
        return int(explicit_seed)
    if configured_seed is not None:
        return int(configured_seed)
    return 0


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _select_reference_templates(
    reference: np.ndarray,
    target_counts: np.ndarray,
    *,
    beacon_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Greedily track target frequencies with reusable reference rows."""

    if reference.shape[0] == 0:
        raise ValueError("reference_matrix must contain at least one row.")
    selected: list[int] = []
    current = np.zeros(reference.shape[1], dtype=np.int64)
    target = target_counts.astype(np.int64, copy=False)
    candidate_rows = reference.astype(np.int64, copy=False)
    for selected_count in range(1, beacon_size + 1):
        # Compare the partial template with the corresponding fraction of the
        # final target. Every row stays eligible, so row multiplicity acts as
        # a template weight even when the Beacon and reference sizes coincide.
        proposed_scaled_counts = beacon_size * (current[None, :] + candidate_rows)
        target_scaled_counts = selected_count * target[None, :]
        proposed_error = np.abs(target_scaled_counts - proposed_scaled_counts).sum(axis=1)
        best_error = int(np.min(proposed_error))
        best_positions = np.flatnonzero(proposed_error == best_error)
        chosen_index = int(rng.choice(best_positions))
        selected.append(chosen_index)
        current += candidate_rows[chosen_index]
    return reference[np.asarray(selected, dtype=int), :]


def _project_templates_to_counts(
    templates: np.ndarray,
    target_counts: np.ndarray,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    beacon_size, variant_count = templates.shape
    matrix = np.zeros((beacon_size, variant_count), dtype=np.int8)
    random_tiebreaks = rng.random((beacon_size, variant_count))
    for column, count in enumerate(target_counts.astype(int)):
        if count <= 0:
            continue
        priority = templates[:, column].astype(float) + 1e-6 * random_tiebreaks[:, column]
        carrier_rows = np.argsort(priority)[-int(count) :]
        matrix[carrier_rows, column] = 1
    return matrix


def reference_haplotype_reconstruction(
    problem: BeaconAttackProblem,
    reference_matrix: ArrayLike,
    *,
    initialization_seed: int | None = None,
    optimizer_seed: int | None = None,
    config: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> ReconstructionResult:
    """Reconstruct a count-feasible carrier matrix from reference haplotype rows."""

    attack_problem = _ensure_attack_problem(problem, "reference_haplotype_reconstruction")
    reference = _as_binary_matrix(reference_matrix, "reference_matrix")
    variant_count = len(attack_problem.variant_ids)
    if reference.shape[1] != variant_count:
        raise ValueError("reference_matrix column count must match problem variants.")

    target_counts = np.asarray(attack_problem.target_counts, dtype=np.int64)
    init_seed = _resolve_seed(initialization_seed, attack_problem.config.initialization_seed)
    opt_seed = _resolve_seed(optimizer_seed, attack_problem.config.optimizer_seed)
    rng = np.random.default_rng(init_seed)
    templates = _select_reference_templates(
        reference,
        target_counts,
        beacon_size=attack_problem.beacon_size,
        rng=rng,
    )
    reconstructed = _project_templates_to_counts(templates, target_counts, rng=rng)
    assert_count_feasible(target_counts, attack_problem.beacon_size, reconstructed)
    max_count_error = int(np.max(np.abs(reconstructed.sum(axis=0, dtype=np.int64) - target_counts), initial=0))
    seeds = {"initialization_seed": int(init_seed), "optimizer_seed": int(opt_seed)}
    if attack_problem.config.group_selection_seed is not None:
        seeds["group_selection_seed"] = int(attack_problem.config.group_selection_seed)
    default_config: dict[str, Any] = {
        "initialization_seed": int(init_seed),
        "optimizer_seed": int(opt_seed),
        "problem_config_metadata": _json_safe(dict(attack_problem.config.metadata)),
    }
    if config is not None:
        metadata_config = _json_safe(dict(config))
    elif metadata is not None:
        metadata_config = _json_safe(dict(metadata))
    else:
        metadata_config = default_config
    metadata_out: dict[str, Any] = {
        "method_name": REFERENCE_HAPLOTYPE_RECONSTRUCTION,
        "manifest_id": attack_problem.manifest_id,
        "split_id": attack_problem.split_id,
        "prior_id": "reference_haplotype_panel",
        "source_type": "reference_panel",
        "seeds": dict(seeds),
        "max_count_error": int(max_count_error),
        "initialization_source": "reference_row_selection_and_count_projection",
        "template_selection_rule": TEMPLATE_SELECTION_RULE,
        "config": metadata_config,
    }
    if metadata is not None and config is not None:
        metadata_out["run_metadata"] = _json_safe(dict(metadata))
    return ReconstructionResult(
        manifest_id=attack_problem.manifest_id,
        split_id=attack_problem.split_id,
        prior_id="reference_haplotype_panel",
        method_name=REFERENCE_HAPLOTYPE_RECONSTRUCTION,
        seeds=seeds,
        reconstructed_binary=reconstructed,
        metrics={"max_count_error": int(max_count_error)},
        metadata=metadata_out,
    )
