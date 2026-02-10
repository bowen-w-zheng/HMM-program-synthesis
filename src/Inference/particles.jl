"""
    Particle

A single particle in the SMC approximation.

# Fields
- `program::Program`: The program represented by this particle
- `data_state::AbstractDataState`: Current program-modifiable state
- `log_weight::Float64`: Log weight in the particle filter (log W_i)
- `ancestor::Int`: Index of parent particle after resampling
- `transition_type::TransitionType`: Type of transition applied to get here
"""
mutable struct Particle
    program::Program
    data_state::AbstractDataState
    log_weight::Float64
    ancestor::Int
    transition_type::TransitionType
end

"""
    ParticleFilterState

Complete state of the particle filter at a given time step.

# Fields
- `particles::Vector{Particle}`: Collection of particles
- `log_marginal_likelihood::Float64`: Running sum of log normalizing constants
- `step::Int`: Current trial index
- `ess_history::Vector{Float64}`: Effective sample size at each resampling
- `log_normalizers::Vector{Float64}`: Per-step log normalizing constants
"""
mutable struct ParticleFilterState
    particles::Vector{Particle}
    log_marginal_likelihood::Float64
    step::Int
    ess_history::Vector{Float64}
    log_normalizers::Vector{Float64}
end

"""
    effective_sample_size(state::ParticleFilterState)::Float64

Compute the effective sample size (ESS) of the particle filter.

The ESS is computed as:
    ESS = 1 / Σ(w_i^2)

where w_i are the normalized weights. In log space:
    ESS = exp(-logsumexp(2 * log(w_i)))

# Arguments
- `state::ParticleFilterState`: The particle filter state

# Returns
- `Float64`: Effective sample size, in the range (0, N]
"""
function effective_sample_size(state::ParticleFilterState)::Float64
    if isempty(state.particles)
        return 0.0
    end

    # Extract log weights
    log_weights = [p.log_weight for p in state.particles]

    # Normalize weights
    log_sum = logsumexp(log_weights)
    log_normalized = log_weights .- log_sum

    # ESS = 1 / Σ(w_i^2) where w_i are normalized
    # = exp(-logsumexp(2 * log(w_i)))
    return exp(-logsumexp(2.0 .* log_normalized))
end
