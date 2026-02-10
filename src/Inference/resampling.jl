"""
    systematic_resampling(log_weights::Vector{Float64}, rng::AbstractRNG)::Vector{Int}

Resample particles using systematic resampling.

Systematic resampling generates N uniformly-spaced cumulative sums with one random offset,
reducing Monte Carlo variance compared to multinomial resampling. This is the default resampling
method due to its efficiency and low variance.

Algorithm:
1. Normalize weights in log space: w_i = exp(log_weights_i - logsumexp(log_weights))
2. Compute cumulative sum: C_i = Σ_{j=1}^i w_j
3. Generate offset: u ~ Uniform(0, 1/N)
4. For each index k in 1..N, find index j where C_{j-1} < u + (k-1)/N <= C_j

# Arguments
- `log_weights::Vector{Float64}`: Log weights for each particle (not normalized)
- `rng::AbstractRNG`: Random number generator

# Returns
- `Vector{Int}`: Indices of selected particles (with replacement, may have duplicates)
"""
function systematic_resampling(log_weights::Vector{Float64}, rng::AbstractRNG)::Vector{Int}
    N = length(log_weights)
    if N == 0
        return Int[]
    end

    # Normalize weights in log space
    log_sum = logsumexp(log_weights)
    log_normalized = log_weights .- log_sum
    weights = exp.(log_normalized)

    # Compute cumulative sum
    cumsum_weights = cumsum(weights)

    # Generate random offset
    u = rand(rng) / N

    # Systematic resampling: for each position, find corresponding ancestor
    ancestors = Vector{Int}(undef, N)
    j = 1
    @inbounds for i in 1:N
        threshold = u + (i - 1) / N
        # Find first j where cumsum_weights[j] >= threshold
        while j < N && cumsum_weights[j] < threshold
            j += 1
        end
        ancestors[i] = j
    end

    return ancestors
end

"""
    multinomial_resampling(log_weights::Vector{Float64}, rng::AbstractRNG)::Vector{Int}

Resample particles using multinomial resampling.

Generates N independent samples from a categorical distribution with weights proportional
to the particle weights. Higher variance than systematic resampling but simpler to understand
and implement.

Algorithm:
1. Normalize weights: w_i = exp(log_weights_i - logsumexp(log_weights))
2. For i in 1..N: sample index ~ Categorical(w)

# Arguments
- `log_weights::Vector{Float64}`: Log weights for each particle (not normalized)
- `rng::AbstractRNG`: Random number generator

# Returns
- `Vector{Int}`: Indices of selected particles
"""
function multinomial_resampling(log_weights::Vector{Float64}, rng::AbstractRNG)::Vector{Int}
    N = length(log_weights)
    if N == 0
        return Int[]
    end

    # Normalize weights in log space
    log_sum = logsumexp(log_weights)
    log_normalized = log_weights .- log_sum
    weights = exp.(log_normalized)

    # Sample N times from categorical distribution
    ancestors = Vector{Int}(undef, N)
    cumsum_weights = cumsum(weights)

    @inbounds for i in 1:N
        u = rand(rng)
        # Binary search or linear search for the sampled index
        j = searchsortedfirst(cumsum_weights, u)
        ancestors[i] = min(j, N)  # Ensure index is in bounds (handle floating point edge cases)
    end

    return ancestors
end

"""
    stratified_resampling(log_weights::Vector{Float64}, rng::AbstractRNG)::Vector{Int}

Resample particles using stratified resampling.

Similar to systematic resampling but with independent random offsets in each stratum.
Has lower variance than multinomial but higher than systematic.

Algorithm:
1. Normalize weights: w_i = exp(log_weights_i - logsumexp(log_weights))
2. Compute cumulative sum: C_i = Σ_{j=1}^i w_j
3. For each index k in 1..N:
   - Sample u_k ~ Uniform((k-1)/N, k/N)
   - Find index j where C_{j-1} < u_k <= C_j

# Arguments
- `log_weights::Vector{Float64}`: Log weights for each particle (not normalized)
- `rng::AbstractRNG`: Random number generator

# Returns
- `Vector{Int}`: Indices of selected particles
"""
function stratified_resampling(log_weights::Vector{Float64}, rng::AbstractRNG)::Vector{Int}
    N = length(log_weights)
    if N == 0
        return Int[]
    end

    # Normalize weights in log space
    log_sum = logsumexp(log_weights)
    log_normalized = log_weights .- log_sum
    weights = exp.(log_normalized)

    # Compute cumulative sum
    cumsum_weights = cumsum(weights)

    # Stratified resampling: uniform random offset in each stratum
    ancestors = Vector{Int}(undef, N)
    j = 1
    @inbounds for i in 1:N
        # Sample uniformly in stratum [(i-1)/N, i/N]
        u = (rand(rng) + i - 1) / N
        # Find first j where cumsum_weights[j] >= u
        while j < N && cumsum_weights[j] < u
            j += 1
        end
        ancestors[i] = j
    end

    return ancestors
end
