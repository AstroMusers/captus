#!/usr/bin/env python3
"""Compare single- and binary-lens catalogs with PCAT on synthetic Roman data."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from tdpy.time_units import minutes_per_day
from tdpy.verbosity import print

from pcat.diagnostics import posterior_convergence
from pcat.fixed import sample_fixed_chains
from pcat.likelihood import gaussian_log_likelihood


EXAMPLE_DIRECTORY = Path(__file__).resolve().parent
OUTPUT_DIRECTORY = EXAMPLE_DIRECTORY / "visuals" / "paper_microlensing_pcat"
SURVEY_DURATION = 72.0  # [day]
ROMAN_CADENCE = 15.0 / minutes_per_day()  # [day]
PHOTOMETRIC_UNCERTAINTY = 0.01  # [relative flux]
SYSTEMATIC_UNCERTAINTY_FLOOR = 0.003  # [relative flux]
INJECTED_BASE = np.array([36.0, 0.13, 24.0, 1.0, 0.0])  # [day, dimensionless, day, relative flux, relative flux]
INJECTED_COMPANION = np.array([-3.0, np.log10(1.15), 68.0])  # [log10(q), log10(s), deg]
BASE_BOUNDS = np.array([[30.0, 42.0], [0.04, 0.5], [12.0, 45.0], [0.7, 1.3], [-0.2, 0.2]])
INJECTED_BINARY_PARAMETERS = np.array([
    INJECTED_COMPANION[0],
    1.15**2,
    INJECTED_COMPANION[2],
])  # [log10(q), dimensionless, deg]
COMPANION_BOUNDS = np.array([[-4.0, -2.0], [0.5**2, 1.5**2], [0.0, 360.0]])
MODEL_PRIOR_ODDS = 0.5


def _mulens_model_module():
    try:
        import MulensModel
    except ImportError as error:
        raise SystemExit("Install the optional inference dependencies with `pip install -e '.[inference]'`.") from error
    return MulensModel


def _predict_flux(mulens_model, time: np.ndarray, parameters: np.ndarray, binary: bool) -> np.ndarray:
    lens_parameters = {
        "t_0": float(parameters[0]),
        "u_0": float(parameters[1]),
        "t_E": float(parameters[2]),
    }
    if binary:
        separation = float(np.sqrt(parameters[6]))
        if not 0.5 <= separation <= 1.5:
            return np.full(time.shape, np.nan)
        lens_parameters.update(
            q=10.0 ** float(parameters[5]),
            s=separation,
            alpha=float(parameters[7]),
        )
    magnification = mulens_model.Model(lens_parameters).get_magnification(time)
    return float(parameters[3]) * magnification + float(parameters[4])


def _log_likelihood(parameters: np.ndarray, state: dict[str, object]) -> float:
    mulens_model = _mulens_model_module()
    values = np.asarray(parameters, dtype=float)
    binary = bool(state["binary"])
    try:
        model = _predict_flux(mulens_model, state["time"], values, binary)
    except (ArithmeticError, ValueError, RuntimeError):
        return -np.inf
    if not np.isfinite(model).all():
        return -np.inf
    return float(gaussian_log_likelihood(state["flux"], model, state["uncertainty"]))


def _scaled_log_likelihood(values: np.ndarray, state: dict[str, object]) -> float:
    parameters = state["parameter_minima"] + values * state["parameter_spans"]
    return _log_likelihood(parameters, state)


def _simulate_data(
    mulens_model, time: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    random = np.random.default_rng(814)
    binary_parameters = np.concatenate((INJECTED_BASE, INJECTED_BINARY_PARAMETERS))
    single_parameters = INJECTED_BASE.copy()
    binary_flux = _predict_flux(mulens_model, time, binary_parameters, True)
    noiseless = {
        "binary injection": binary_flux,
        "single-lens null": _predict_flux(mulens_model, time, single_parameters, False),
    }
    standard_noise = random.normal(size=time.size)
    uncertainties = {
        case: np.sqrt(
            SYSTEMATIC_UNCERTAINTY_FLOOR**2
            + PHOTOMETRIC_UNCERTAINTY**2 * np.maximum(flux, 0.0)
        )
        for case, flux in noiseless.items()
    }
    data = {
        case: flux + standard_noise * uncertainties[case]
        for case, flux in noiseless.items()
    }
    return data, uncertainties


def _display_output_path(path: Path) -> str:
    try:
        return str(path.relative_to(EXAMPLE_DIRECTORY.parent))
    except ValueError:
        return path.name


def _fit_model(
    time: np.ndarray,
    flux: np.ndarray,
    uncertainty: np.ndarray,
    *,
    binary: bool,
    chains: int,
    samples: int,
    burn: int,
    evidence_samples: int,
    seed: int,
) -> dict[str, object]:
    names = ("t_0_day", "u_0", "t_E_day", "source_flux", "blend_flux")
    minima = BASE_BOUNDS[:, 0].copy()
    maxima = BASE_BOUNDS[:, 1].copy()
    if binary:
        names += ("log10_q", "separation_squared", "position_angle_deg")
        minima = np.concatenate((minima, COMPANION_BOUNDS[:, 0]))
        maxima = np.concatenate((maxima, COMPANION_BOUNDS[:, 1]))
    parameter_spans = maxima - minima
    initial_parameters = INJECTED_BASE.copy()
    if binary:
        initial_parameters = np.concatenate((initial_parameters, INJECTED_BINARY_PARAMETERS))
    scaled_state = {
        "time": time,
        "flux": flux,
        "uncertainty": uncertainty,
        "binary": binary,
        "parameter_minima": minima,
        "parameter_spans": parameter_spans,
    }
    proposal_scales = np.array([0.08] * (len(names)))
    proposal_correlation = np.eye(len(names))
    proposal_correlation[3, 4] = proposal_correlation[4, 3] = -0.7
    scaled_chain, log_probability, evidence, sampler_state = sample_fixed_chains(
        scaled_state,
        _scaled_log_likelihood,
        None,
        names,
        ["self"] * len(names),
        np.zeros(len(names)),
        np.ones(len(names)),
        np.zeros(len(names)),
        np.ones(len(names)),
        np.repeat(
            ((initial_parameters - minima) / parameter_spans)[None, :],
            chains,
            axis=0,
        ),
        chains,
        samples,
        burn,
        typeverb=0,
        estimate_log_evidence=True,
        evidence_samples=evidence_samples,
        seed=seed,
        return_state=True,
        typeseed=seed,
        proposal_scales=proposal_scales,
        proposal_correlation=proposal_correlation,
        proposal_blocks=((3, 4),),
        probpropblock=0.2,
        probdemc=0.25,
        booladaptstdp=True,
        boolcheckconv=False,
        boolmakeplot=False,
        boolmakeplotinit=False,
        booldiag=False,
    )
    convergence = posterior_convergence(sampler_state)
    chain = minima + scaled_chain * parameter_spans
    return {
        "chain": chain,
        "log_probability": log_probability,
        "evidence": evidence,
        "convergence": {
            "converged": bool(convergence["converged"]),
            "max_rhat": float(convergence["max_rhat"]),
            "min_effective_sample_size": float(convergence["min_effective_sample_size"]),
            "rhat_by_parameter": {
                name: float(value)
                for name, value in zip(names, np.ravel(convergence["rhat"]))
            },
            "effective_sample_size_by_parameter": {
                name: float(value)
                for name, value in zip(names, np.ravel(convergence["effective_sample_size"]))
            },
        },
    }

def _compare_models(fits: dict[str, dict[str, object]]) -> dict[str, float]:
    single_log_evidence = float(fits["single"]["evidence"]["log_evidence"])
    binary_log_evidence = float(fits["binary"]["evidence"]["log_evidence"])
    log_odds = binary_log_evidence - single_log_evidence + np.log(MODEL_PRIOR_ODDS)
    probability_binary = float(expit(log_odds))
    return {
        "posterior_probability_binary": probability_binary,
        "posterior_probability_single": 1.0 - probability_binary,
        "log_bayes_factor_binary_to_single": binary_log_evidence - single_log_evidence,
    }


def _plot_results(
    mulens_model,
    time: np.ndarray,
    data: dict[str, np.ndarray],
    uncertainty: np.ndarray,
    fits: dict[str, dict[str, dict[str, object]]],
    comparisons: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), layout="constrained")
    cases = ("binary injection", "single-lens null")
    for axis, case, color in zip(axes[0], cases, ("#167D8D", "#C14A36")):
        axis.errorbar(
            time,
            data[case],
            yerr=uncertainty[case],
            fmt=".",
            ms=2,
            lw=0.4,
            color="black",
            alpha=0.5,
            label="Synthetic photometry",
            rasterized=True,
        )
        for model_name, linestyle, model_color in (
            ("single", "--", "#75858B"),
            ("binary", "-", color),
        ):
            chain = fits[case][model_name]["chain"]
            parameters = np.median(chain.reshape(-1, chain.shape[-1]), axis=0)
            model = _predict_flux(mulens_model, time, parameters, model_name == "binary")
            axis.plot(time, model, color=model_color, ls=linestyle, lw=1.2, label=f"PCAT {model_name} lens")
        axis.set(xlim=(0.0, SURVEY_DURATION), xlabel="Time [day]", ylabel="Relative flux", title=case)
        axis.title.set_fontsize(10)
        axis.grid(False)
        axis.legend(frameon=True, fancybox=True, facecolor="white", framealpha=1.0, fontsize=10, loc="upper left")

    width = 0.34
    positions = np.arange(2)
    for index, (key, color, label) in enumerate((
        ("posterior_probability_single", "#75858B", "Single lens"),
        ("posterior_probability_binary", "#167D8D", "Binary lens"),
    )):
        values = [comparisons[case][key] for case in cases]
        axes[1, 0].bar(positions + (index - 0.5) * width, values, width=width, color=color, label=label)
    axes[1, 0].set_xticks(positions, ("Injected binary", "Single-lens null"))
    axes[1, 0].set(ylim=(0.0, 1.0), ylabel="Posterior model probability", title="PCAT evidence comparison")
    axes[1, 0].title.set_fontsize(10)
    axes[1, 0].grid(False)

    for case, color in zip(cases, ("#167D8D", "#C14A36")):
        log_mass_ratio = fits[case]["binary"]["chain"].reshape(-1, 8)[:, 5]
        axes[1, 1].hist(log_mass_ratio, bins=28, histtype="step", lw=1.3, color=color, label=case)
    axes[1, 1].axvline(INJECTED_COMPANION[0], color="#D29B3D", ls="--", lw=1.2, label="Injected q")
    axes[1, 1].set_xlabel(r"$\log_{10} q$")
    axes[1, 1].set_ylabel("PCAT posterior samples")
    axes[1, 1].set_title("Binary-lens fit mass ratio", fontsize=10)
    axes[1, 1].legend(
        frameon=True,
        fancybox=True,
        facecolor="white",
        framealpha=1.0,
        fontsize=10,
        loc="upper right",
    )
    axes[1, 1].grid(False)

    legend_handles, legend_labels = [], []
    for axis in (axes[1, 0], axes[1, 1]):
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        legend_handles.extend(axis_handles)
        legend_labels.extend(axis_labels)
    figure.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=3,
        frameon=True,
        fancybox=True,
        facecolor="white",
        framealpha=1.0,
        fontsize=10,
    )

    figure.suptitle("Synthetic binary microlensing model comparison with PCAT", fontsize=10)
    print(f"Writing to {_display_output_path(output_path)}...")
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use a short cadence grid and short chains.")
    parser.add_argument("--chains", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--burn", type=int)
    parser.add_argument("--evidence-samples", type=int)
    parser.add_argument("--output-directory", type=Path, default=OUTPUT_DIRECTORY)
    arguments = parser.parse_args()

    chains = arguments.chains if arguments.chains is not None else (2 if arguments.smoke else 4)
    samples = arguments.samples if arguments.samples is not None else (400 if arguments.smoke else 4000)
    burn = arguments.burn if arguments.burn is not None else (200 if arguments.smoke else 2000)
    evidence_samples = (
        arguments.evidence_samples
        if arguments.evidence_samples is not None
        else (500 if arguments.smoke else 10000)
    )
    if chains < 2 or samples < 2 or not 0 <= burn < samples or evidence_samples < 2:
        parser.error("Require chains >= 2 and samples > burn >= 0.")

    mulens_model = _mulens_model_module()
    time = (
        np.linspace(0.0, SURVEY_DURATION, 121)
        if arguments.smoke
        else np.arange(0.0, SURVEY_DURATION, ROMAN_CADENCE)
    )  # [day]
    data, uncertainties = _simulate_data(mulens_model, time)
    fits: dict[str, dict[str, dict[str, object]]] = {}
    comparisons: dict[str, dict[str, float]] = {}
    for case_index, (case, flux) in enumerate(data.items()):
        fits[case] = {
            model_name: _fit_model(
                time,
                flux,
                uncertainties[case],
                binary=model_name == "binary",
                chains=chains,
                samples=samples,
                burn=burn,
                evidence_samples=evidence_samples,
                seed=814 + case_index * 10 + model_index,
            )
            for model_index, model_name in enumerate(("single", "binary"))
        }
        comparisons[case] = _compare_models(fits[case])

    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    figure_path = arguments.output_directory / "paper_microlensing_pcat.png"
    data_path = arguments.output_directory / "paper_microlensing_pcat.npz"
    summary_path = arguments.output_directory / "paper_microlensing_pcat.json"
    _plot_results(mulens_model, time, data, uncertainties, fits, comparisons, figure_path)

    arrays: dict[str, np.ndarray] = {"time_day": time}
    for case, uncertainty in uncertainties.items():
        arrays[f"{case.replace(' ', '_')}_uncertainty"] = uncertainty
    for case in data:
        key = case.replace(" ", "_")
        arrays[f"{key}_flux"] = data[case]
        for model_name in ("single", "binary"):
            fit = fits[case][model_name]
            arrays[f"{key}_{model_name}_chain"] = fit["chain"]
            arrays[f"{key}_{model_name}_log_probability"] = fit["log_probability"]
    print(f"Writing to {_display_output_path(data_path)}...")
    np.savez_compressed(data_path, **arrays)

    summary = {
        "analysis": "synthetic binary-microlensing model comparison",
        "photometry": "relative flux with epoch-independent heteroscedastic Gaussian errors; per-case photon-noise scaling plus a systematic floor, not a Roman instrument noise model",
        "paired_noise": "the two scenarios share standard-normal draws; each scales them by its own flux-dependent uncertainty",
        "survey_duration_day": SURVEY_DURATION,
        "cadence_minutes": 15.0 if time.size > 1000 else None,
        "number_epochs": int(time.size),
        "sampling_description": (
            "72-day, 15-minute cadence"
            if time.size > 1000
            else "121 evenly spaced smoke-test epochs over 72 days; not the Roman cadence"
        ),
        "photometric_uncertainty": PHOTOMETRIC_UNCERTAINTY,
        "systematic_uncertainty_floor": SYSTEMATIC_UNCERTAINTY_FLOOR,
        "fixed_event_trajectory": {
            "t_0_day": float(INJECTED_BASE[0]),
            "u_0": float(INJECTED_BASE[1]),
            "t_E_day": float(INJECTED_BASE[2]),
        },
        "sampled_event_parameters": ["t_0_day", "u_0", "t_E_day"],
        "model_comparison_conditioned_on_trajectory": False,
        "injected_mass_ratio": float(10.0 ** INJECTED_COMPANION[0]),
        "sampler_initialization": "chains start at the known synthetic injection; all event and companion parameters remain free within the prior bounds",
        "binary_prior": "log10(q) uniform [-4,-2], squared projected separation uniform [0.25,2.25], and position angle uniform [0,360) degrees; uniform in projected area for 0.5 <= s <= 1.5",
        "model_prior_odds_binary_to_single": MODEL_PRIOR_ODDS,
        "MulensModel_version": version("MulensModel"),
        "PCAT_sampler": "pcat.fixed.sample_fixed_chains",
        "PCAT_evidence": "pcat.diagnostics.estimate_evidence",
        "results": {
            case: {
                "posterior_model_probability": comparisons[case],
                "single_lens_log_evidence": fits[case]["single"]["evidence"],
                "binary_lens_log_evidence": fits[case]["binary"]["evidence"],
                "single_lens_convergence": fits[case]["single"]["convergence"],
                "binary_lens_convergence": fits[case]["binary"]["convergence"],
            }
            for case in data
        },
    }
    print(f"Writing to {_display_output_path(summary_path)}...")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for case in data:
        probability = comparisons[case]["posterior_probability_binary"]
        converged = all(fit["convergence"]["converged"] for fit in fits[case].values())
        result_status = "" if converged else " (unconverged; exploratory only)"
        print(f"{case}: PCAT posterior P(binary lens)={probability:.3f}{result_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())