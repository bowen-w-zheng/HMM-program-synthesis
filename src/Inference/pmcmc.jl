"""
    PMCMCConfig

Configuration for Particle MCMC (Particle Metropolis-Hastings).

# Fields
- `n_iterations::Int`: Number of MCMC iterations (default: 100)
- `pf_config::ParticleFilterConfig`: Configuration for the particle filter
- `param_proposal_scales::NamedTuple`: Proposal scales for each global parameter
  - Keys: :epsilon, :gamma, :sigma_drift
  - Values: standard deviations for random walk proposals (on transformed scale)
"""
struct PMCMCConfig
    n_iterations::Int
    pf_config::ParticleFilterConfig
    param_proposal_scales::NamedTuple

    function PMCMCConfig(
        n_iterations::Int=100,
        pf_config::ParticleFilterConfig=ParticleFilterConfig(),
        param_proposal_scales::NamedTuple=(epsilon=0.1, gamma=0.1, sigma_drift=0.1)
    )
        @assert n_iterations > 0 "n_iterations must be positive"
        new(n_iterations, pf_config, param_proposal_scales)
    end
end

"""
    PMCMCState

State of the Particle MCMC chain.

# Fields
- `chain::Vector{GlobalParams}`: Accepted parameter values at each iteration
- `log_likelihoods::Vector{Float64}`: Marginal log-likelihoods from particle filter
- `acceptance_rate::Float64`: Proportion of proposed moves accepted
- `current_params::GlobalParams`: Current global parameters
- `current_log_lik::Float64`: Log-likelihood under current parameters
"""
mutable struct PMCMCState
    chain::Vector{GlobalParams}
    log_likelihoods::Vector{Float64}
    acceptance_rate::Float64
    current_params::GlobalParams
    current_log_lik::Float64
end

"""
    propose_global_params(current::GlobalParams, scales::NamedTuple, rng::AbstractRNG)::GlobalParams

Propose new global parameters using random walk Metropolis-Hastings.

The proposal uses a Gaussian random walk on a transformed scale:
- `epsilon` and `gamma`: Transformed to logit scale: η = log(p / (1-p))
  - Proposal: η' = η + N(0, σ²)
  - Transform back: p' = sigmoid(η')
- `sigma_drift`: Transformed to log scale: ξ = log(σ)
  - Proposal: ξ' = ξ + N(0, σ²)
  - Transform back: σ' = exp(ξ')

Parameters are constrained to valid ranges:
- epsilon, gamma ∈ (0, 1)
- sigma_drift > 0

If a proposal violates constraints, it is rejected (returns -Inf for log_prior).

# Arguments
- `current::GlobalParams`: Current global parameters
- `scales::NamedTuple`: Proposal standard deviations (on transformed scales)
- `rng::AbstractRNG`: Random number generator

# Returns
- `GlobalParams`: Proposed global parameters
"""
function propose_global_params(
    current::GlobalParams,
    scales::NamedTuple,
    rng::AbstractRNG
)::GlobalParams
    # Transform current parameters to unconstrained space
    eta_epsilon = logit(current.epsilon)
    eta_gamma = logit(current.gamma)
    xi_sigma = log(current.sigma_drift)

    # Generate proposals on transformed scale
    eta_epsilon_prop = eta_epsilon + randn(rng) * scales.epsilon
    eta_gamma_prop = eta_gamma + randn(rng) * scales.gamma
    xi_sigma_prop = xi_sigma + randn(rng) * scales.sigma_drift

    # Transform back to constrained space
    epsilon_prop = sigmoid(eta_epsilon_prop)
    gamma_prop = sigmoid(eta_gamma_prop)
    sigma_prop = exp(xi_sigma_prop)

    # Clamp to valid ranges (floating point safety)
    epsilon_prop = clamp(epsilon_prop, 1e-6, 1.0 - 1e-6)
    gamma_prop = clamp(gamma_prop, 1e-6, 1.0 - 1e-6)
    sigma_prop = max(sigma_prop, 1e-6)

    return GlobalParams(
        epsilon_prop,
        gamma_prop,
        sigma_prop,
        current.emission_params
    )
end

"""
    logit(p::Float64)::Float64

Inverse logistic function: logit(p) = log(p / (1-p)).

# Arguments
- `p::Float64`: Probability in (0, 1)

# Returns
- `Float64`: Logit transformed value
"""
function logit(p::Float64)::Float64
    return log(p / (1.0 - p))
end

"""
    sigmoid(x::Float64)::Float64

Logistic sigmoid function: sigmoid(x) = 1 / (1 + exp(-x)).

# Arguments
- `x::Float64`: Real-valued input

# Returns
- `Float64`: Sigmoid output in (0, 1)
"""
function sigmoid(x::Float64)::Float64
    return 1.0 / (1.0 + exp(-x))
end

"""
    log_prior_global(params::GlobalParams, priors::NamedTuple)::Float64

Compute log prior probability of global parameters.

The priors are specified as a NamedTuple with keys matching the GlobalParams fields:
- `epsilon_prior::Distribution`: Prior for epsilon (e.g., Beta(1.0, 10.0))
- `gamma_prior::Distribution`: Prior for gamma
- `sigma_prior::Distribution`: Prior for sigma_drift

Returns the sum of log-densities under each prior. If parameters are out of support,
returns -Inf.

# Arguments
- `params::GlobalParams`: Global parameters to evaluate
- `priors::NamedTuple`: Prior distributions with keys epsilon_prior, gamma_prior, sigma_prior

# Returns
- `Float64`: Log prior probability
"""
function log_prior_global(params::GlobalParams, priors::NamedTuple)::Float64
    lp = 0.0

    # Log density for epsilon
    if haskey(priors, :epsilon_prior)
        lp += logpdf(priors.epsilon_prior, params.epsilon)
    end

    # Log density for gamma
    if haskey(priors, :gamma_prior)
        lp += logpdf(priors.gamma_prior, params.gamma)
    end

    # Log density for sigma_drift
    if haskey(priors, :sigma_prior)
        lp += logpdf(priors.sigma_prior, params.sigma_drift)
    end

    return lp
end

"""
    make_kernel(params::GlobalParams, grammar::Grammar)::TransitionKernel

Construct a TransitionKernel from global parameters.

Creates a TransitionKernel with:
- `epsilon`: P(any change)
- `gamma`: P(jump | change)
- `drift_kernel`: DriftKernel with sigma = params.sigma_drift
- `jump_kernel`: JumpKernel with the grammar and default edit type probabilities

The jump kernel uses default edit type probabilities:
- subtree_replace: 0.7
- point_mutate: 0.3

# Arguments
- `params::GlobalParams`: Global parameters
- `grammar::Grammar`: Grammar for sampling new structures

# Returns
- `TransitionKernel`: Complete transition kernel
"""
function make_kernel(params::GlobalParams, grammar::Grammar)::TransitionKernel
    drift_kernel = DriftKernel(params.sigma_drift)
    jump_kernel = JumpKernel(grammar, [0.7, 0.3])  # [subtree_replace, point_mutate]

    return TransitionKernel(
        params.epsilon,
        params.gamma,
        drift_kernel,
        jump_kernel
    )
end

"""
    run_pmcmc(observations, stimuli, feedbacks, task,
              pmcmc_config, global_priors, rng::AbstractRNG)::PMCMCState

Run Particle MCMC to infer global parameters.

Particle MCMC (also known as Particle Metropolis-Hastings) integrates over latent programs
by running the particle filter, then uses the estimated marginal likelihood for MH acceptance.

Algorithm (for each iteration):
1. Propose new global parameters
2. Construct transition kernel from proposed parameters
3. Run particle filter with proposed parameters
4. Compute MH acceptance ratio based on marginal likelihood and priors:
   α = min(1, exp((log_lik_prop + log_prior_prop) - (log_lik_curr + log_prior_curr)))
5. Accept or reject the proposed parameters

This method provides consistent estimates of model evidence (marginal likelihood) and works
well for joint inference over both discrete programs and continuous parameters.

# Arguments
- `observations::Vector`: Vector of observations (one per trial)
- `stimuli::Vector`: Vector of stimuli (one per trial)
- `feedbacks::Vector`: Vector of feedbacks (one per trial)
- `task::AbstractTask`: The task
- `pmcmc_config::PMCMCConfig`: PMCMC configuration
- `global_priors::NamedTuple`: Prior distributions (keys: epsilon_prior, gamma_prior, sigma_prior)
- `rng::AbstractRNG`: Random number generator

# Returns
- `PMCMCState`: Final PMCMC state with chain, likelihoods, and acceptance rate
"""
function run_pmcmc(
    observations,
    stimuli,
    feedbacks,
    task::AbstractTask,
    pmcmc_config::PMCMCConfig,
    global_priors::NamedTuple,
    rng::AbstractRNG
)::PMCMCState
    dsl = get_dsl(task)
    grammar = dsl.grammar

    # Initialize with a reasonable starting point
    current_params = GlobalParams(0.1, 0.5, 0.2, get_emission_params(task))

    # Run particle filter with initial parameters to get baseline likelihood
    current_kernel = make_kernel(current_params, grammar)
    current_pf_state = run_pf(
        observations,
        stimuli,
        feedbacks,
        task,
        current_kernel,
        pmcmc_config.pf_config,
        rng
    )
    current_log_lik = current_pf_state.log_marginal_likelihood
    current_log_prior = log_prior_global(current_params, global_priors)

    # Initialize PMCMC state
    pmcmc_state = PMCMCState(
        [current_params],
        [current_log_lik],
        0.0,
        current_params,
        current_log_lik
    )

    n_accepted = 0

    # MCMC iterations
    for iteration in 1:pmcmc_config.n_iterations
        # Propose new parameters
        proposed_params = propose_global_params(
            current_params,
            pmcmc_config.param_proposal_scales,
            rng
        )

        # Validate proposed parameters
        if !(_is_valid_global_params(proposed_params))
            # Invalid proposal: reject
            push!(pmcmc_state.chain, current_params)
            push!(pmcmc_state.log_likelihoods, current_log_lik)
            continue
        end

        # Run particle filter with proposed parameters
        try
            proposed_kernel = make_kernel(proposed_params, grammar)
            proposed_pf_state = run_pf(
                observations,
                stimuli,
                feedbacks,
                task,
                proposed_kernel,
                pmcmc_config.pf_config,
                rng
            )
            proposed_log_lik = proposed_pf_state.log_marginal_likelihood
        catch
            # If PF fails, reject
            push!(pmcmc_state.chain, current_params)
            push!(pmcmc_state.log_likelihoods, current_log_lik)
            continue
        end

        proposed_log_prior = log_prior_global(proposed_params, global_priors)

        # MH acceptance ratio
        log_alpha = (proposed_log_lik + proposed_log_prior) - (current_log_lik + current_log_prior)

        # Accept/reject
        if log(rand(rng)) < log_alpha
            # Accept
            current_params = proposed_params
            current_log_lik = proposed_log_lik
            n_accepted += 1
        end

        # Store in chain
        push!(pmcmc_state.chain, current_params)
        push!(pmcmc_state.log_likelihoods, current_log_lik)
    end

    # Compute acceptance rate
    pmcmc_state.acceptance_rate = n_accepted / pmcmc_config.n_iterations
    pmcmc_state.current_params = current_params
    pmcmc_state.current_log_lik = current_log_lik

    return pmcmc_state
end

"""
    _is_valid_global_params(params::GlobalParams)::Bool

Check if global parameters are valid (in the required parameter space).

# Arguments
- `params::GlobalParams`: Parameters to validate

# Returns
- `Bool`: true if valid, false otherwise
"""
function _is_valid_global_params(params::GlobalParams)::Bool
    return (0 < params.epsilon < 1 &&
            0 < params.gamma < 1 &&
            params.sigma_drift > 0)
end
