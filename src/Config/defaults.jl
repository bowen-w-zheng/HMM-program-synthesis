"""
    default_pf_config(; kwargs...)

Default particle filter configuration.

# Arguments
- `n_particles::Int=500`: Number of particles
- `ess_threshold::Float64=0.5`: ESS threshold for resampling
- `n_rejuv_steps::Int=10`: Number of rejuvenation steps
- `resampling::Symbol=:systematic`: Resampling method

# Returns
- `ParticleFilterConfig`: Default configuration for particle filter
"""
function default_pf_config(;
    n_particles::Int=500,
    ess_threshold::Float64=0.5,
    n_rejuv_steps::Int=10,
    resampling::Symbol=:systematic
)
    return ParticleFilterConfig(n_particles, ess_threshold, n_rejuv_steps, resampling)
end

"""
    default_pmcmc_config(; kwargs...)

Default PMCMC configuration.

# Arguments
- `n_iterations::Int=100`: Number of PMCMC iterations
- `pf_config::ParticleFilterConfig=default_pf_config()`: Particle filter config
- `param_proposal_scales::NamedTuple`: Proposal scales for parameters

The default proposal scales are calibrated for reasonably quick mixing on
transformed parameter scales (logit for probabilities, log for positive reals).

# Returns
- `PMCMCConfig`: Default configuration for PMCMC
"""
function default_pmcmc_config(;
    n_iterations::Int=100,
    pf_config::ParticleFilterConfig=default_pf_config(),
    param_proposal_scales::NamedTuple=(
        epsilon=0.02,
        gamma=0.05,
        sigma_drift=0.01
    )
)
    # Merge with defaults for emission params
    emission_scales = (
        beta_lapse=0.01,
        beta_resp=0.5,
        mu0=0.1,
        mu1=0.01,
        mu2=0.05,
        sigma_rt=0.05
    )

    # Combine scales
    all_scales = merge(emission_scales, param_proposal_scales)

    return PMCMCConfig(n_iterations, pf_config, all_scales)
end

"""
    default_global_priors()

Default prior distributions for global parameters.

These match the specification for the Program-HMM framework:
- epsilon: P(program change) ~ Beta(1, 20) with mode at 0.048
- gamma: P(jump | change) ~ Beta(1, 5) with mode at 0.167
- sigma_drift: Drift scale ~ TruncatedNormal(0, 0.05), positive support
- Emission parameters with reasonable priors

# Returns
- `NamedTuple`: Named tuple of prior distributions
"""
function default_global_priors()
    return (
        epsilon=Beta(1, 20),
        gamma=Beta(1, 5),
        sigma_drift=truncated(Normal(0, 0.05), 0, Inf),
        beta_lapse=Beta(1, 50),
        beta_resp=Gamma(5, 1),
        mu0=Normal(6.0, 0.5),
        mu1=truncated(Normal(0, 0.05), 0, Inf),
        mu2=truncated(Normal(0, 0.2), 0, Inf),
        sigma_rt=truncated(Normal(0, 0.3), 0, Inf)
    )
end

"""
    default_global_params()

Sensible default starting values for global parameters.

These provide reasonable initial values for PMCMC, aligned with the prior expectations.

# Returns
- `GlobalParams`: Default parameter values
"""
function default_global_params()
    emission = (
        beta_lapse=0.02,
        beta_resp=5.0,
        mu0=6.0,
        mu1=0.05,
        mu2=0.2,
        sigma_rt=0.3
    )
    return GlobalParams(
        0.05,   # epsilon: 5% base program change rate
        0.2,    # gamma: 20% of changes are jumps
        0.03,   # sigma_drift: small drift scale
        emission
    )
end

"""
    InferenceConfig

Complete configuration for running inference, bundling all sub-configurations.

# Fields
- `pf_config::ParticleFilterConfig`: Particle filter configuration
- `pmcmc_config::Union{PMCMCConfig, Nothing}`: PMCMC config (nothing if no PMCMC)
- `global_priors::NamedTuple`: Prior distributions for global parameters
- `initial_params::GlobalParams`: Starting parameter values
- `seed::Int`: Random seed for reproducibility
"""
struct InferenceConfig
    pf_config::ParticleFilterConfig
    pmcmc_config::Union{PMCMCConfig, Nothing}
    global_priors::NamedTuple
    initial_params::GlobalParams
    seed::Int
end

"""
    default_inference_config(; seed::Int=42, run_pmcmc::Bool=true)

Construct a complete default inference configuration.

# Arguments
- `seed::Int=42`: Random seed for reproducibility
- `run_pmcmc::Bool=true`: Whether to run PMCMC (vs. filtering only)

# Returns
- `InferenceConfig`: Complete inference configuration
"""
function default_inference_config(; seed::Int=42, run_pmcmc::Bool=true)
    pf = default_pf_config()
    pmcmc = run_pmcmc ? default_pmcmc_config(; pf_config=pf) : nothing
    return InferenceConfig(
        pf,
        pmcmc,
        default_global_priors(),
        default_global_params(),
        seed
    )
end

"""
    validate_inference_config(config::InferenceConfig)::Bool

Validate that an InferenceConfig is well-formed.

Checks:
- Particle filter config is valid
- PMCMC config (if present) is valid
- Initial parameters satisfy constraints
- Random seed is positive

# Arguments
- `config::InferenceConfig`: Configuration to validate

# Returns
- `Bool`: true if valid, raises error otherwise
"""
function validate_inference_config(config::InferenceConfig)::Bool
    @assert config.seed > 0 "seed must be positive, got $(config.seed)"

    # Validate initial parameters
    validate_global_params(config.initial_params)

    # Validate PF config (constructor already does this)
    # Validate PMCMC config if present
    if !isnothing(config.pmcmc_config)
        @assert config.pmcmc_config.n_iterations > 0 "pmcmc n_iterations must be positive"
    end

    return true
end
