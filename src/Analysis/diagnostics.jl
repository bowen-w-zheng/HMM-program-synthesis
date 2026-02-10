"""
    ess_diagnostics(states::Vector{ParticleFilterState})

Analyze effective sample size (ESS) across time.

Computes ESS at each time step and generates diagnostic warnings if particle
degeneracy is severe.

# Arguments
- `states::Vector{ParticleFilterState}`: Particle filter states at all steps

# Returns
- NamedTuple with fields:
  - `ess_series::Vector{Float64}`: ESS at each time step
  - `min_ess::Float64`: Minimum ESS across all steps
  - `mean_ess::Float64`: Mean ESS
  - `low_ess_fraction::Float64`: Fraction of steps with ESS < 10% of N
  - `n_particles::Int`: Number of particles
  - `warnings::Vector{String}`: Diagnostic warnings

# Interpretation
- ESS close to N: Good mixing, little resampling needed
- ESS << N: Severe degeneracy, may need more particles or rejuvenation
- low_ess_fraction > 0.1: Sustained degeneracy (warning issued)

# Details
ESS = 1 / Σ(w_i^2) where w_i are normalized weights.
Returns empty arrays and warnings if states is empty.
"""
function ess_diagnostics(states::Vector{ParticleFilterState})
    warnings = String[]

    if isempty(states)
        return (
            ess_series=Float64[],
            min_ess=NaN,
            mean_ess=NaN,
            low_ess_fraction=NaN,
            n_particles=0,
            warnings=warnings
        )
    end

    ess_series = [effective_sample_size(state) for state in states]

    # Get number of particles from first non-empty state
    n_particles = 0
    for state in states
        if !isempty(state.particles)
            n_particles = length(state.particles)
            break
        end
    end

    # Compute statistics
    if !isempty(ess_series)
        min_ess = minimum(filter(!isnan, ess_series))
        mean_ess = mean(filter(!isnan, ess_series))
    else
        min_ess = NaN
        mean_ess = NaN
    end

    # Compute fraction of low-ESS steps
    if n_particles > 0
        ess_threshold = 0.1 * n_particles
        low_ess_steps = sum(ess < ess_threshold for ess in ess_series if !isnan(ess))
        low_ess_fraction = low_ess_steps / length(ess_series)
    else
        low_ess_fraction = NaN
    end

    # Generate warnings
    if !isnan(min_ess) && !isnan(ess_threshold) && min_ess < 0.5 * n_particles
        push!(warnings,
            "Minimum ESS $(round(min_ess, digits=1)) is very low (N=$n_particles). " *
            "Consider more particles or stronger rejuvenation."
        )
    end

    if !isnan(low_ess_fraction) && low_ess_fraction > 0.1
        push!(warnings,
            "$(round(Int, low_ess_fraction * 100))% of steps have ESS < 10% of N. " *
            "Particle filter may be degenerating."
        )
    end

    return (
        ess_series=ess_series,
        min_ess=min_ess,
        mean_ess=mean_ess,
        low_ess_fraction=low_ess_fraction,
        n_particles=n_particles,
        warnings=warnings
    )
end


"""
    coalescence_diagnostic(states::Vector{ParticleFilterState})

Analyze particle genealogy for premature coalescence.

Traces ancestor lineages backward to detect if all particles coalesce
(share a common ancestor) too quickly, indicating insufficient rejuvenation.

# Arguments
- `states::Vector{ParticleFilterState}`: Particle filter states at all steps

# Returns
- NamedTuple with fields:
  - `coalescence_depth::Int`: Number of steps back until all particles share ancestor
  - `n_lineages_history::Vector{Int}`: Number of distinct lineages at each depth
  - `warnings::Vector{String}`: Diagnostic warnings

# Interpretation
- coalescence_depth < 20: Early coalescence (warning issued)
- coalescence_depth < 5: Severe coalescence, likely inadequate rejuvenation
- coalescence_depth >= 50: Good lineage diversity

# Details
Works backward from the final time step. At each step backward, counts how many
distinct ancestor lineages remain. When this reaches 1, all particles share
a common ancestor.

Returns coalescence_depth = 0 if states is empty, and warnings list explaining any issues.
"""
function coalescence_diagnostic(states::Vector{ParticleFilterState})
    warnings = String[]

    if isempty(states)
        return (
            coalescence_depth=0,
            n_lineages_history=Int[],
            warnings=["No states provided for coalescence analysis"]
        )
    end

    # Get number of particles from first non-empty state
    n_particles = 0
    for state in states
        if !isempty(state.particles)
            n_particles = length(state.particles)
            break
        end
    end

    if n_particles == 0
        return (
            coalescence_depth=0,
            n_lineages_history=Int[],
            warnings=["All states are empty"]
        )
    end

    # Initialize: at final time, each particle is its own lineage
    lineage_ids = Set(1:n_particles)
    n_lineages_history = [n_particles]
    coalescence_depth = 0

    # Trace backward through ancestry
    for t in length(states):-1:2
        state_t = states[t]

        if isempty(state_t.particles)
            break
        end

        # Map current lineages to ancestor lineages
        next_lineages = Set{Int}()
        for particle_idx in 1:min(n_particles, length(state_t.particles))
            particle = state_t.particles[particle_idx]
            if particle_idx in lineage_ids
                # This particle is part of an active lineage; add its ancestor
                push!(next_lineages, particle.ancestor)
            end
        end

        lineage_ids = next_lineages
        push!(n_lineages_history, length(next_lineages))
        coalescence_depth += 1

        # Stop when we reach coalescence (1 lineage)
        if length(next_lineages) <= 1
            break
        end
    end

    # Reverse to chronological order
    n_lineages_history = reverse(n_lineages_history)

    # Generate warnings
    if coalescence_depth < 20
        push!(warnings,
            "All particles coalesce within $coalescence_depth steps. " *
            "Rejuvenation may be insufficient."
        )
    end

    if coalescence_depth < 5
        push!(warnings,
            "Severe coalescence at depth $coalescence_depth. " *
            "Strong evidence of particle filter deficiency."
        )
    end

    return (
        coalescence_depth=coalescence_depth,
        n_lineages_history=n_lineages_history,
        warnings=warnings
    )
end


"""
    calibration_check(true_programs::Vector{Program},
                      states::Vector{ParticleFilterState};
                      credible_level::Float64=0.95)::Float64

Check posterior calibration using synthetic data with known ground truth.

For data simulated from known program trajectories, verifies that the true
programs fall within the credible set at the specified level. Well-calibrated
posteriors should achieve coverage ≈ credible_level.

# Arguments
- `true_programs::Vector{Program}`: Ground truth program trajectory
- `states::Vector{ParticleFilterState}`: Posterior samples from particle filter
- `credible_level::Float64`: Nominal credible level (default 0.95)

# Returns
- `Float64`: Empirical coverage fraction (0 to 1)

# Details
At each time step, constructs credible set by sorting particles by weight and
accumulating mass until reaching credible_level. Then checks if true program
is in the credible set (matches a particle's program or skeleton).

Returns 0 if inputs are empty or mismatched lengths. Matching uses skeleton_id
for structural comparison (ignores parameter values).

# Example
```julia
true_progs = [prog1, prog2, prog3]
states = [state1, state2, state3]
coverage = calibration_check(true_progs, states, credible_level=0.95)
# If coverage ≈ 0.95, posterior is well-calibrated
# If coverage < 0.95, posterior is overconfident
```
"""
function calibration_check(
    true_programs::Vector{Program},
    states::Vector{ParticleFilterState};
    credible_level::Float64=0.95
)::Float64
    if isempty(true_programs) || isempty(states)
        return 0.0
    end

    if length(true_programs) != length(states)
        return 0.0
    end

    n_correct = 0

    for (true_prog, state) in zip(true_programs, states)
        if isempty(state.particles)
            continue
        end

        # Sort particles by weight (descending)
        log_weights = [p.log_weight for p in state.particles]
        sorted_indices = sortperm(log_weights, rev=true)

        # Normalize weights
        log_sum = logsumexp(log_weights)
        log_normalized = log_weights .- log_sum
        normalized_weights = exp.(log_normalized)

        # Accumulate mass until reaching credible level
        cumsum_weight = 0.0
        true_skel = skeleton_id(true_prog)
        found = false

        for idx in sorted_indices
            particle = state.particles[idx]
            cumsum_weight += normalized_weights[idx]

            # Check if this particle matches true program
            if skeleton_id(particle.program) == true_skel
                found = true
                break
            end

            if cumsum_weight >= credible_level
                # Exceeded credible level without finding true program
                break
            end
        end

        if found
            n_correct += 1
        end
    end

    return n_correct / length(states)
end


"""
    rhat_diagnostic(chains::Vector{PMCMCState})::NamedTuple

Compute Gelman-Rubin R-hat for convergence diagnostics.

Calculates the potential scale reduction factor (PSRF) across multiple
independent PMCMC chains using the split-chain method.

# Arguments
- `chains::Vector{PMCMCState}`: Multiple PMCMC chains

# Returns
- NamedTuple with fields:
  - `rhat_epsilon::Float64`: PSRF for epsilon parameter
  - `rhat_gamma::Float64`: PSRF for gamma parameter
  - `rhat_sigma::Float64`: PSRF for sigma_drift parameter
  - `max_rhat::Float64`: Maximum PSRF across all parameters
  - `converged::Bool`: true if all R-hat < 1.1

# Details
Implements split-chain method:
1. Split each chain in half
2. Compute within-chain and between-chain variance
3. R-hat = sqrt((n-1)/n + m*B/(n*W)) where m=# chains, n=chain length, B=between variance, W=within variance

R-hat < 1.05: Excellent convergence
R-hat < 1.1: Good convergence
R-hat > 1.1: Poor convergence, more iterations needed

Returns error if fewer than 2 chains provided or chains are too short.
"""
function rhat_diagnostic(chains::Vector{PMCMCState})::NamedTuple
    if length(chains) < 2
        error("At least 2 chains required for R-hat diagnostic")
    end

    # Extract parameters from each chain
    n_chains = length(chains)

    # Get chain lengths (use burn-in of 50% of first chain as reference)
    first_chain_length = length(chains[1].chain)
    if first_chain_length < 4
        error("Chains too short for reliable diagnostics (need ≥ 4 samples)")
    end

    burn_in = div(first_chain_length, 2)

    # Function to compute R-hat for a parameter
    function compute_rhat(get_param::Function)::Float64
        # Collect post-burn-in samples
        samples = Vector{Float64}[]
        for chain in chains
            chain_samples = [get_param(gp) for gp in chain.chain[burn_in+1:end]]
            if !isempty(chain_samples)
                push!(samples, chain_samples)
            end
        end

        if length(samples) < 2
            return NaN
        end

        m = length(samples)  # number of chains
        n = minimum(length(s) for s in samples)  # effective chain length

        if n < 2
            return NaN
        end

        # Compute within-chain variance (mean of variances)
        W = mean(var(s) for s in samples if length(s) > 1)

        # Compute between-chain variance
        chain_means = [mean(s) for s in samples]
        overall_mean = mean(chain_means)
        B = n / (m - 1) * sum((μ - overall_mean)^2 for μ in chain_means)

        # Compute PSRF
        if W ≈ 0 && B ≈ 0
            return 1.0
        end

        rhat = sqrt((n - 1) / n + B / (n * W))
        return rhat
    end

    # Compute R-hat for each parameter
    rhat_epsilon = compute_rhat(gp -> gp.epsilon)
    rhat_gamma = compute_rhat(gp -> gp.gamma)
    rhat_sigma = compute_rhat(gp -> gp.sigma_drift)

    # Determine convergence
    max_rhat = max(rhat_epsilon, rhat_gamma, rhat_sigma)
    converged = max_rhat < 1.1

    return (
        rhat_epsilon=rhat_epsilon,
        rhat_gamma=rhat_gamma,
        rhat_sigma=rhat_sigma,
        max_rhat=max_rhat,
        converged=converged
    )
end


"""
    full_diagnostics(states::Vector{ParticleFilterState};
                     pmcmc_chains::Union{Vector{PMCMCState}, Nothing}=nothing)::NamedTuple

Run comprehensive diagnostic suite and return results.

Performs ESS analysis, coalescence checks, and optionally PMCMC diagnostics.
Generates a complete report suitable for assessing inference quality.

# Arguments
- `states::Vector{ParticleFilterState}`: Particle filter states
- `pmcmc_chains::Union{Vector{PMCMCState}, Nothing}`: PMCMC chains (optional, for convergence diagnostics)

# Returns
- NamedTuple with fields:
  - `ess_results::NamedTuple`: ESS diagnostics
  - `coalescence_results::NamedTuple`: Coalescence diagnostics
  - `rhat_results::Union{NamedTuple, Nothing}`: R-hat diagnostics (if chains provided)
  - `all_warnings::Vector{String}`: Consolidated list of all warnings
  - `healthy::Bool`: true if no severe warnings issued

# Details
Consolidates all warnings from individual diagnostics into a single list.
Marks inference as "healthy" if no critical warnings were found.

# Example
```julia
diag = full_diagnostics(pf_states, pmcmc_chains=chains)
if !diag.healthy
    for warning in diag.all_warnings
        println("WARNING: ", warning)
    end
end
```
"""
function full_diagnostics(
    states::Vector{ParticleFilterState};
    pmcmc_chains::Union{Vector{PMCMCState}, Nothing}=nothing
)::NamedTuple
    # Run particle filter diagnostics
    ess_results = ess_diagnostics(states)
    coalescence_results = coalescence_diagnostic(states)

    # Run PMCMC diagnostics if chains provided
    rhat_results = nothing
    if pmcmc_chains !== nothing && !isempty(pmcmc_chains)
        try
            rhat_results = rhat_diagnostic(pmcmc_chains)
        catch e
            push!(ess_results.warnings, "R-hat computation failed: $(e)")
        end
    end

    # Consolidate all warnings
    all_warnings = String[]
    append!(all_warnings, ess_results.warnings)
    append!(all_warnings, coalescence_results.warnings)

    if rhat_results !== nothing && !rhat_results.converged
        push!(all_warnings,
            "PMCMC chains have not converged (max R-hat = $(round(rhat_results.max_rhat, digits=3))). " *
            "Consider running more iterations."
        )
    end

    # Determine overall health
    healthy = isempty(filter(w -> contains(w, r"^(All|Severe|Strong evidence)"), all_warnings))

    return (
        ess_results=ess_results,
        coalescence_results=coalescence_results,
        rhat_results=rhat_results,
        all_warnings=all_warnings,
        healthy=healthy
    )
end


"""
    diagnostic_report(diagnostics::NamedTuple)::String

Generate a human-readable diagnostic report.

Formats all diagnostic results into a comprehensive text report suitable
for printing or logging.

# Arguments
- `diagnostics::NamedTuple`: Output from full_diagnostics

# Returns
- `String`: Formatted diagnostic report
"""
function diagnostic_report(diagnostics::NamedTuple)::String
    io = IOBuffer()

    println(io, "=" ^ 70)
    println(io, "DIAGNOSTIC REPORT")
    println(io, "=" ^ 70)

    # ESS diagnostics
    ess_res = diagnostics.ess_results
    println(io, "\nEFFECTIVE SAMPLE SIZE (ESS):")
    println(io, "-" ^ 50)
    if !isempty(ess_res.ess_series)
        @printf(io, "  Min ESS:          %.1f\n", ess_res.min_ess)
        @printf(io, "  Mean ESS:         %.1f\n", ess_res.mean_ess)
        @printf(io, "  N particles:      %d\n", ess_res.n_particles)
        @printf(io, "  Low ESS fraction: %.1f%%\n", ess_res.low_ess_fraction * 100)
    else
        println(io, "  No ESS data available")
    end

    # Coalescence diagnostics
    coal_res = diagnostics.coalescence_results
    println(io, "\nPARTICLE COALESCENCE:")
    println(io, "-" ^ 50)
    @printf(io, "  Coalescence depth: %d steps\n", coal_res.coalescence_depth)

    # R-hat diagnostics
    if diagnostics.rhat_results !== nothing
        rhat_res = diagnostics.rhat_results
        println(io, "\nMCMC CONVERGENCE (R-hat):")
        println(io, "-" ^ 50)
        @printf(io, "  epsilon:  %.4f\n", rhat_res.rhat_epsilon)
        @printf(io, "  gamma:    %.4f\n", rhat_res.rhat_gamma)
        @printf(io, "  sigma:    %.4f\n", rhat_res.rhat_sigma)
        @printf(io, "  Max R-hat: %.4f ", rhat_res.max_rhat)
        if rhat_res.converged
            println(io, "✓ CONVERGED")
        else
            println(io, "✗ NOT CONVERGED")
        end
    end

    # Warnings
    println(io, "\nDIAGNOSTIC WARNINGS:")
    println(io, "-" ^ 50)
    if isempty(diagnostics.all_warnings)
        println(io, "  None - inference appears healthy")
    else
        for (i, warning) in enumerate(diagnostics.all_warnings)
            println(io, "  $(i). $warning")
        end
    end

    println(io, "=" ^ 70)

    return String(take!(io))
end
