"""
    Analysis

Analysis module for the ProgramHMM framework.

Provides posterior inference, model comparison, and diagnostic tools for
results from particle filtering and PMCMC.

## Posterior Summaries

- `skeleton_distribution`: P(skeleton | data)
- `transition_posterior`: P(transition type | data)
- `parameter_posterior`: Weighted parameter statistics
- `map_trajectory`: Maximum a posteriori program sequence
- `marginal_likelihood`: Model evidence log P(data)
- `predictive_log_likelihood`: One-step-ahead prediction

## Model Comparison

- `log_bayes_factor`: Pairwise model comparison
- `compare_models`: Multi-model comparison with Bayes factors
- `interpret_bayes_factor`: Qualitative evidence interpretation
- `bayes_factor_summary`: Formatted comparison report

## Diagnostics

- `ess_diagnostics`: ESS time series and degeneracy analysis
- `coalescence_diagnostic`: Particle genealogy analysis
- `calibration_check`: Posterior calibration on synthetic data
- `rhat_diagnostic`: PMCMC convergence assessment
- `full_diagnostics`: Comprehensive diagnostic suite
- `diagnostic_report`: Formatted diagnostic report

## Design

The module operates on completed inference results (ParticleFilterState,
PMCMCState) rather than conducting inference itself. All functions are
deterministic (except diagnostics which accept optional chains).

Numerical stability is maintained through log-space computations using
logsumexp for weight normalization.

## Example Usage

```julia
using ProgramHMM.Analysis

# Posterior summaries
skeleton_dist = skeleton_distribution(final_pf_state)
map_prog = map_trajectory(pf_states)
map_params = parameter_posterior(final_pf_state)

# Model comparison
log_mls = [log_ml_m1, log_ml_m2, log_ml_m3, log_ml_m4]
comparison = compare_models(log_mls)
println(bayes_factor_summary(comparison))

# Diagnostics
diag = full_diagnostics(pf_states, pmcmc_chains=pmcmc_chains)
println(diagnostic_report(diag))
```
"""
module Analysis

using ..Core
using ..DSL
using ..Execution
using ..Inference
using Statistics: mean, std, var
using LogExpFunctions: logsumexp
using Printf: @sprintf, @printf

# ============================================================================
# Posterior inference
# ============================================================================

include("posteriors.jl")

# ============================================================================
# Model comparison
# ============================================================================

include("model_comparison.jl")

# ============================================================================
# Diagnostics
# ============================================================================

include("diagnostics.jl")

# ============================================================================
# Exports
# ============================================================================

# Posterior summaries
export skeleton_distribution
export map_trajectory
export transition_posterior
export parameter_posterior
export marginal_likelihood
export predictive_log_likelihood
export posterior_program_summary

# Model comparison
export log_bayes_factor
export ModelComparisonResult
export compare_models
export interpret_bayes_factor
export bayes_factor_summary

# Diagnostics
export ess_diagnostics
export coalescence_diagnostic
export calibration_check
export rhat_diagnostic
export full_diagnostics
export diagnostic_report

end # module Analysis
