"""
    skeleton_distribution(state::ParticleFilterState)::Dict{SkeletonID, Float64}

Compute P(skeleton_t = k | y_{1:t}): weighted histogram over particle skeletons.

Identifies which program structure is most likely at each trial by normalizing
particle weights and computing the probability mass function over distinct skeletons.

# Arguments
- `state::ParticleFilterState`: Particle filter state at time t

# Returns
- `Dict{SkeletonID, Float64}`: Probability of each skeleton, sums to 1.0

# Details
Returns an empty dict if no particles exist. Otherwise, computes normalized
weights in log-space using logsumexp for numerical stability, then accumulates
probability mass for each unique skeleton.
"""
function skeleton_distribution(state::ParticleFilterState)::Dict{SkeletonID, Float64}
    if isempty(state.particles)
        return Dict{SkeletonID, Float64}()
    end

    # Extract log weights
    log_weights = [p.log_weight for p in state.particles]

    # Normalize in log space
    log_sum = logsumexp(log_weights)
    log_normalized = log_weights .- log_sum
    normalized_weights = exp.(log_normalized)

    # Build weighted histogram over skeletons
    dist = Dict{SkeletonID, Float64}()
    for (particle, weight) in zip(state.particles, normalized_weights)
        sk_id = skeleton_id(particle.program)
        if haskey(dist, sk_id)
            dist[sk_id] += weight
        else
            dist[sk_id] = weight
        end
    end

    return dist
end


"""
    map_trajectory(states::Vector{ParticleFilterState})::Vector{Program}

Extract the MAP (maximum a posteriori) trajectory by following ancestor paths.

Traces backward through the particle genealogy to find the single best-estimate
program sequence. At the final time step, selects the particle with maximum weight,
then follows ancestor pointers backward through time.

# Arguments
- `states::Vector{ParticleFilterState}`: Particle filter states at all time steps

# Returns
- `Vector{Program}`: Programs at each time step forming the MAP trajectory

# Details
Returns empty vector if states is empty. If any intermediate state has no particles,
returns the trajectory computed up to that point.

The algorithm:
1. Find particle with max weight at final time step
2. Follow ancestor indices backward through time
3. Collect program at each step
4. Reverse to get chronological order
"""
function map_trajectory(states::Vector{ParticleFilterState})::Vector{Program}
    if isempty(states)
        return Program[]
    end

    # Find particle with max log weight at final step
    final_state = states[end]
    if isempty(final_state.particles)
        return Program[]
    end

    max_log_weight = maximum(p.log_weight for p in final_state.particles)
    particle_idx = findfirst(
        p -> p.log_weight == max_log_weight,
        final_state.particles
    )

    if particle_idx === nothing
        return Program[]
    end

    # Trace backward through ancestry
    trajectory = Program[]
    current_idx = particle_idx

    for t in length(states):-1:1
        state_t = states[t]
        if isempty(state_t.particles) || current_idx > length(state_t.particles)
            break
        end

        particle = state_t.particles[current_idx]
        push!(trajectory, copy(particle.program))

        # Move to ancestor for next iteration
        if t > 1
            current_idx = particle.ancestor
        end
    end

    # Reverse to chronological order
    return reverse(trajectory)
end


"""
    transition_posterior(state::ParticleFilterState)::Dict{TransitionType, Float64}

Compute P(transition_type_t | y_{1:t}): fraction of particles with each transition.

Identifies strategy change points by computing the normalized weighted fraction
of particles exhibiting each type of transition (PERSIST, DRIFT, or JUMP).

# Arguments
- `state::ParticleFilterState`: Particle filter state at time t

# Returns
- `Dict{TransitionType, Float64}`: Probability of each transition type

# Details
Returns dict with all three transition types mapped to 0.0 if no particles exist.
Otherwise, sums normalized weights over particles with each transition type.
"""
function transition_posterior(state::ParticleFilterState)::Dict{TransitionType, Float64}
    # Initialize output with all transition types
    dist = Dict(
        PERSIST => 0.0,
        DRIFT => 0.0,
        JUMP => 0.0
    )

    if isempty(state.particles)
        return dist
    end

    # Extract and normalize log weights
    log_weights = [p.log_weight for p in state.particles]
    log_sum = logsumexp(log_weights)
    log_normalized = log_weights .- log_sum
    normalized_weights = exp.(log_normalized)

    # Accumulate probability for each transition type
    for (particle, weight) in zip(state.particles, normalized_weights)
        dist[particle.transition_type] += weight
    end

    return dist
end


"""
    parameter_posterior(state::ParticleFilterState;
                        target_skeleton::Union{SkeletonID, Nothing}=nothing)

Compute weighted distribution of continuous parameters across particles.

Extracts parameters from particles and computes weighted means, standard deviations,
and returns all weighted samples. Optionally filters to particles with a specific
program skeleton.

# Arguments
- `state::ParticleFilterState`: Particle filter state
- `target_skeleton::Union{SkeletonID, Nothing}`: If provided, only include particles
  with this skeleton; otherwise use all particles

# Returns
- NamedTuple with fields:
  - `mean_params::Vector{Float64}`: Weighted mean parameter vector
  - `std_params::Vector{Float64}`: Weighted standard deviation of parameters
  - `all_params::Vector{Vector{Float64}}`: All parameter vectors
  - `weights::Vector{Float64}`: Normalized weights used

# Details
Collects all parameters from the decision and update subtrees of each program.
Performs weighted mean and variance calculation using normalized log weights.

Returns error if no particles match the target skeleton.
"""
function parameter_posterior(
    state::ParticleFilterState;
    target_skeleton::Union{SkeletonID, Nothing}=nothing
)
    if isempty(state.particles)
        return (
            mean_params=Float64[],
            std_params=Float64[],
            all_params=Vector{Float64}[],
            weights=Float64[]
        )
    end

    # Filter particles
    particles_to_use = state.particles
    if target_skeleton !== nothing
        particles_to_use = filter(
            p -> skeleton_id(p.program) == target_skeleton,
            state.particles
        )
        if isempty(particles_to_use)
            error("No particles found with target skeleton")
        end
    end

    # Extract log weights and normalize
    log_weights = [p.log_weight for p in particles_to_use]
    log_sum = logsumexp(log_weights)
    log_normalized = log_weights .- log_sum
    weights = exp.(log_normalized)

    # Collect all parameters (decision + update tree)
    all_params = Vector{Vector{Float64}}()
    for particle in particles_to_use
        params = vcat(
            _collect_params(particle.program.decision),
            _collect_params(particle.program.update)
        )
        push!(all_params, params)
    end

    if isempty(all_params) || all(isempty(p) for p in all_params)
        return (
            mean_params=Float64[],
            std_params=Float64[],
            all_params=all_params,
            weights=weights
        )
    end

    # Pad all parameter vectors to same length
    max_len = maximum(length(p) for p in all_params)
    all_params_padded = [
        vcat(p, fill(NaN, max_len - length(p))) for p in all_params
    ]

    # Compute weighted mean and std
    param_matrix = hcat(all_params_padded...)  # (max_len, n_particles)

    mean_params = vec(sum(param_matrix .* weights', dims=2))

    # Weighted variance
    centered = param_matrix .- mean_params
    var_params = vec(sum((centered .^ 2) .* weights', dims=2))
    std_params = sqrt.(var_params)

    return (
        mean_params=mean_params,
        std_params=std_params,
        all_params=all_params,
        weights=weights
    )
end

# Helper function to recursively collect all parameters from a program node
function _collect_params(node::ProgramNode)::Vector{Float64}
    params = copy(node.params)
    for child in node.children
        append!(params, _collect_params(child))
    end
    return params
end


"""
    marginal_likelihood(state::ParticleFilterState)::Float64

Compute log P(y_{1:T}) from accumulated normalizing constants.

Returns the log marginal likelihood (model evidence) estimated by the particle filter,
which is the sum of log normalizing constants accumulated across all time steps.

# Arguments
- `state::ParticleFilterState`: Final particle filter state

# Returns
- `Float64`: Log marginal likelihood log P(y_{1:T})

# Details
This is the key quantity for model comparison and parameter inference.
A higher value indicates better model fit (more probable observed data).
"""
function marginal_likelihood(state::ParticleFilterState)::Float64
    return state.log_marginal_likelihood
end


"""
    predictive_log_likelihood(state::ParticleFilterState,
                               observation, stimulus, task)::Float64

Compute one-step-ahead predictive probability P(y_{t+1} | y_{1:t}).

Averages the conditional likelihood of a new observation over the current
particle distribution, weighting by normalized particle weights.

# Arguments
- `state::ParticleFilterState`: Current particle filter state
- `observation`: The new observation y_{t+1}
- `stimulus`: The stimulus at time t+1
- `task::AbstractTask`: The task (provides log_likelihood function)

# Returns
- `Float64`: Log predictive likelihood log P(y_{t+1} | y_{1:t})

# Details
Uses importance sampling: E[p(y | data, program)] ≈ Σ_i w_i p(y | data_i, program_i)
Numerically stable computation via logsumexp.
"""
function predictive_log_likelihood(
    state::ParticleFilterState,
    observation,
    stimulus,
    task::AbstractTask
)::Float64
    if isempty(state.particles)
        return -Inf
    end

    # Compute log likelihood for each particle
    log_liks = Float64[]
    for particle in state.particles
        try
            log_lik = log_likelihood(
                task,
                observation,
                ExecutionTrace(nothing, 0, Dict()),
                stimulus,
                particle.program
            )
            push!(log_liks, log_lik)
        catch
            # If evaluation fails, assign very low likelihood
            push!(log_liks, -1e10)
        end
    end

    # Normalize particle weights
    log_weights = [p.log_weight for p in state.particles]
    log_sum = logsumexp(log_weights)
    log_normalized = log_weights .- log_sum

    # Compute E[p(y | ...)] in log space
    # log E[p(y)] = log(Σ w_i p_i) = logsumexp([log(w_i) + log(p_i)])
    combined_log = log_normalized .+ log_liks
    return logsumexp(combined_log)
end


"""
    posterior_program_summary(states::Vector{ParticleFilterState})

Compute full posterior summary across all time steps.

Aggregates skeleton distributions, transition posteriors, and change point
probabilities across the entire observed sequence.

# Arguments
- `states::Vector{ParticleFilterState}`: Particle filter states at all time steps

# Returns
- NamedTuple with fields:
  - `skeleton_distributions::Vector{Dict{SkeletonID, Float64}}`: P(skeleton_t | y_{1:t}) per trial
  - `transition_posteriors::Vector{Dict{TransitionType, Float64}}`: P(trans_t | y_{1:t}) per trial
  - `dominant_skeleton::Vector{SkeletonID}`: Most likely skeleton per trial
  - `change_point_probability::Vector{Float64}`: P(jump) at each trial
  - `drift_probability::Vector{Float64}`: P(drift) at each trial
  - `map_trajectory::Vector{Program}`: MAP program sequence

# Details
All outputs have length equal to `length(states)`. For empty states, returns
all empty collections.
"""
function posterior_program_summary(states::Vector{ParticleFilterState})
    if isempty(states)
        return (
            skeleton_distributions=Dict{SkeletonID, Float64}[],
            transition_posteriors=Dict{TransitionType, Float64}[],
            dominant_skeleton=SkeletonID[],
            change_point_probability=Float64[],
            drift_probability=Float64[],
            map_trajectory=Program[]
        )
    end

    skeleton_dists = Dict{SkeletonID, Float64}[]
    transition_posts = Dict{TransitionType, Float64}[]
    dominant_skeletons = SkeletonID[]
    change_point_probs = Float64[]
    drift_probs = Float64[]

    for state in states
        # Skeleton distribution
        skel_dist = skeleton_distribution(state)
        push!(skeleton_dists, skel_dist)

        # Dominant skeleton (highest probability)
        if isempty(skel_dist)
            # No skeleton info available
            push!(dominant_skeletons, SkeletonID(0))
        else
            max_skel = argmax(skel_dist)
            push!(dominant_skeletons, max_skel)
        end

        # Transition posterior
        trans_post = transition_posterior(state)
        push!(transition_posts, trans_post)

        # Probabilities of specific transitions
        push!(change_point_probs, trans_post[JUMP])
        push!(drift_probs, trans_post[DRIFT])
    end

    # Compute MAP trajectory
    map_traj = map_trajectory(states)

    return (
        skeleton_distributions=skeleton_dists,
        transition_posteriors=transition_posts,
        dominant_skeleton=dominant_skeletons,
        change_point_probability=change_point_probs,
        drift_probability=drift_probs,
        map_trajectory=map_traj
    )
end
