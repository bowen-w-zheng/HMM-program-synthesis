"""
    Inference

Sequential Monte Carlo and Particle MCMC for ProgramHMM inference.

This module implements the complete inference pipeline for the ProgramHMM framework:

## Core Components

1. **Particle Filter** (`particles.jl`, `particle_filter.jl`)
   - Bootstrap particle filter with adaptive resampling
   - Effective sample size (ESS) monitoring
   - Three resampling methods: systematic, multinomial, stratified
   - MCMC rejuvenation to maintain particle diversity

2. **Resampling** (`resampling.jl`)
   - Systematic resampling (low variance, default)
   - Multinomial resampling (simple, higher variance)
   - Stratified resampling (intermediate variance)
   - All work in log-space for numerical stability

3. **Rejuvenation** (`rejuvenation.jl`)
   - Metropolis-Hastings moves within the particle filter
   - Alternates between drift (parameter perturbation) and jump (structural change)
   - Targets the posterior proportional to likelihood * prior

4. **Particle MCMC** (`pmcmc.jl`)
   - Particle Metropolis-Hastings for global parameter inference
   - Random walk proposals on transformed scales
   - Marginal likelihood estimation via particle filter
   - Acceptance based on likelihood + prior ratio

## Workflow

### Basic Particle Filtering

```julia
using ProgramHMM

# Setup
task = MyTask()
kernel = TransitionKernel(epsilon=0.1, gamma=0.5, ...)
config = ParticleFilterConfig(n_particles=500, ess_threshold=0.5)

# Run filter
observations = [obs1, obs2, ...]
stimuli = [stim1, stim2, ...]
feedbacks = [fb1, fb2, ...]

state = run_pf(observations, stimuli, feedbacks, task, kernel, config, rng)

# Results
log_marg_lik = state.log_marginal_likelihood
ess_trajectory = state.ess_history
```

### Particle MCMC for Parameter Inference

```julia
pmcmc_config = PMCMCConfig(
    n_iterations=1000,
    pf_config=ParticleFilterConfig(n_particles=200),
    param_proposal_scales=(epsilon=0.15, gamma=0.15, sigma_drift=0.15)
)

priors = (
    epsilon_prior=Beta(1.0, 10.0),
    gamma_prior=Beta(1.0, 1.0),
    sigma_prior=Exponential(0.5)
)

pmcmc_state = run_pmcmc(
    observations, stimuli, feedbacks,
    task, pmcmc_config, priors, rng
)

# Results
posterior_samples = pmcmc_state.chain[500:end]  # Discard burn-in
acceptance_rate = pmcmc_state.acceptance_rate
```

## Algorithmic Details

### Particle Filter Step

For each trial, the particle filter:
1. **Propagates** each particle's program through the transition kernel
2. **Executes** the program on the stimulus
3. **Weights** particles by log P(observation | program output)
4. **Resamples** if ESS < threshold * N
5. **Rejuvenates** via MCMC if resampling occurs
6. **Updates** data states using the program's update component

The log marginal likelihood is:
    log p(y_{1:T} | kernel) = Σ_t log Z_t

where Z_t = (1/N) * Σ_i w_i^(t)

### Particle MCMC

For each PMCMC iteration:
1. Proposes new global parameters (ε, γ, σ) using random walk MH
2. Transforms parameters (logit for [0,1], log for positive)
3. Constructs a new transition kernel
4. Runs the particle filter from scratch
5. Accepts/rejects based on marginal likelihood and prior ratio

The acceptance probability is:
    α = min(1, exp(Δ log lik + Δ log prior))

## Performance Characteristics

### Particle Filter
- Time: O(T * N * C) where T = trials, N = particles, C = complexity per execution
- Memory: O(N * S) where S = size of data state
- ESS monitoring allows adaptive resampling (often only 2-3 times per run)

### Particle MCMC
- Time: O(I * T * N * C) where I = MCMC iterations
- Typical acceptance rates: 20-50%
- Burn-in: ~25% of iterations sufficient for most problems

## Extension Points

Tasks extend this module by:
1. Implementing `log_likelihood(task, obs, trace, stim, prog)` from the Core interface
2. Defining transition kernels with appropriate epsilon, gamma, sigma
3. Setting up emission models that map program outputs to likelihoods

See the Tasks module for examples (e.g., ContextualBandit, VisualSearch).

## References

- Particle filters: Kitagawa (1996), Doucet et al. (2000)
- Particle MCMC: Andrieu et al. (2010)
- Sequential Monte Carlo: Chopin & Papaspiliopoulos (2020)
"""
module Inference

# ============================================================================
# Imports
# ============================================================================

using ..Core
using ..DSL
using ..Execution
using ..Dynamics
using ..Emission
using Random
using Distributions
using LogExpFunctions: logsumexp

# ============================================================================
# Include Implementation Files
# ============================================================================

include("particles.jl")
include("resampling.jl")
include("particle_filter.jl")
include("rejuvenation.jl")
include("pmcmc.jl")

# ============================================================================
# Exports
# ============================================================================

# Particle types
export Particle, ParticleFilterState, effective_sample_size

# Particle filter
export ParticleFilterConfig
export initialize_pf, pf_step!, run_pf

# Resampling
export systematic_resampling, multinomial_resampling, stratified_resampling

# Rejuvenation
export rejuvenate!

# Particle MCMC
export PMCMCConfig, PMCMCState
export propose_global_params, log_prior_global, make_kernel, run_pmcmc

end # module Inference
