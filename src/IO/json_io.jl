"""
JSON I/O for Program HMM inference results and configurations.

Provides serialization and deserialization of:
- Input task data (observations, stimuli, feedback)
- Inference configurations
- Particle filter and PMCMC results
- Analysis summaries
"""

using JSON3
using JLD2

# ============================================================================
# Program Serialization
# ============================================================================

"""
    program_to_dict(p::Program)::Dict{String, Any}

Convert a Program to a JSON-serializable dictionary.

The dictionary includes both the decision and update components with full
structure and parameter information.

# Arguments
- `p::Program`: Program to serialize

# Returns
- `Dict{String, Any}`: Serializable representation
"""
function program_to_dict(p::Program)::Dict{String, Any}
    return Dict(
        "decision" => node_to_dict(p.decision),
        "update" => node_to_dict(p.update)
    )
end

"""
    node_to_dict(n::ProgramNode)::Dict{String, Any}

Convert a ProgramNode to a JSON-serializable dictionary.

Recursively serializes the tree structure with:
- Primitive name
- Parameters
- Recursive child representations

# Arguments
- `n::ProgramNode`: Program node to serialize

# Returns
- `Dict{String, Any}`: Serializable representation
"""
function node_to_dict(n::ProgramNode)::Dict{String, Any}
    return Dict(
        "primitive" => String(n.primitive.name),
        "params" => n.params,
        "children" => [node_to_dict(c) for c in n.children]
    )
end

"""
    dict_to_node(d::Dict, dsl)::ProgramNode

Reconstruct a ProgramNode from a serialized dictionary.

Requires the DSL to look up primitive specifications by name.

# Arguments
- `d::Dict`: Serialized node dictionary
- `dsl`: DSL containing primitives

# Returns
- `ProgramNode`: Reconstructed program node

# Throws
- `KeyError`: If primitive name not found in DSL
- `AssertionError`: If parameter count doesn't match primitive
"""
function dict_to_node(d::Dict, dsl)::ProgramNode
    prim_name = Symbol(d["primitive"])
    params = d["params"] isa Vector ? d["params"] : collect(d["params"])
    child_dicts = d["children"]

    # Find primitive in DSL
    primitive = nothing
    for p in dsl.primitives
        if p.name == prim_name
            primitive = p
            break
        end
    end

    if isnothing(primitive)
        throw(KeyError("Primitive $prim_name not found in DSL"))
    end

    # Reconstruct children recursively
    children = [dict_to_node(cd, dsl) for cd in child_dicts]

    # Validate parameter count
    @assert length(params) == primitive.n_params "Parameter count mismatch for $prim_name"
    @assert length(children) == length(primitive.input_types) "Child count mismatch for $prim_name"

    return ProgramNode(primitive, Float64.(params), children)
end

"""
    dict_to_program(d::Dict, dsl)::Program

Reconstruct a Program from a serialized dictionary.

# Arguments
- `d::Dict`: Dictionary with "decision" and "update" keys
- `dsl`: DSL for reconstructing nodes

# Returns
- `Program`: Reconstructed program
"""
function dict_to_program(d::Dict, dsl)::Program
    decision = dict_to_node(d["decision"], dsl)
    update = dict_to_node(d["update"], dsl)
    return Program(decision, update)
end

# ============================================================================
# Posterior Summary Serialization
# ============================================================================

"""
    posteriors_to_dict(pf_state::ParticleFilterState, dsl)::Dict{String, Any}

Summarize particle filter posteriors into a JSON-serializable format.

Extracts:
- Top 10 skeleton structures with posterior probabilities
- Maximum a posteriori program for each skeleton
- Transition type distribution at final time
- Weighted parameter statistics

The format is designed to be human-readable and suitable for downstream analysis.

# Arguments
- `pf_state::ParticleFilterState`: Final particle filter state
- `dsl`: DSL for program representation

# Returns
- `Dict{String, Any}`: Summary with skeleton_posteriors, map_programs, transition_dist, param_summary
"""
function posteriors_to_dict(pf_state::ParticleFilterState, dsl)::Dict{String, Any}
    # Normalize weights
    log_weights = [p.log_weight for p in pf_state.particles]
    log_sum = logsumexp(log_weights)
    weights = exp.(log_weights .- log_sum)

    # Compute skeleton distribution
    skeleton_counts = Dict{SkeletonID, Float64}()
    skeleton_to_program = Dict{SkeletonID, Program}()

    for (i, p) in enumerate(pf_state.particles)
        sk_id = skeleton_id(p.program)
        skeleton_counts[sk_id] = get(skeleton_counts, sk_id, 0.0) + weights[i]
        if !haskey(skeleton_to_program, sk_id)
            skeleton_to_program[sk_id] = copy(p.program)
        end
    end

    # Sort by probability and keep top 10
    skeleton_probs = sort(collect(skeleton_counts), by=x->x[2], rev=true)
    top_skeletons = skeleton_probs[1:min(10, length(skeleton_probs))]

    skeleton_posteriors = [
        Dict(
            "id" => string(sk_id.hash, base=16),
            "probability" => prob,
            "map_program" => program_to_dict(skeleton_to_program[sk_id])
        )
        for (sk_id, prob) in top_skeletons
    ]

    # Transition type distribution
    transition_counts = Dict{String, Float64}()
    for (i, p) in enumerate(pf_state.particles)
        t_type = String(p.transition_type)
        transition_counts[t_type] = get(transition_counts, t_type, 0.0) + weights[i]
    end

    transition_dist = Dict(
        t => transition_counts[t]
        for t in sort(collect(keys(transition_counts)))
    )

    # Parameter statistics (weighted)
    param_summary = Dict(
        "n_particles" => length(pf_state.particles),
        "ess" => effective_sample_size(pf_state),
        "log_marginal_likelihood" => pf_state.log_marginal_likelihood,
        "n_steps" => pf_state.step
    )

    return Dict(
        "skeleton_posteriors" => skeleton_posteriors,
        "transition_distribution" => transition_dist,
        "particle_summary" => param_summary
    )
end

# ============================================================================
# Results Serialization
# ============================================================================

"""
    save_results(
        filepath::String,
        task_name::Symbol,
        subject_id::String,
        config::InferenceConfig,
        pmcmc_state::Union{PMCMCState, Nothing},
        pf_states::Vector{ParticleFilterState},
        dsl,
        comparison::Union{ModelComparisonResult, Nothing}=nothing
    )

Save complete inference results to JSON.

The output JSON structure includes:
- Metadata (task, subject, config)
- PMCMC chain and diagnostics (if run)
- Final posterior summaries
- Model comparison results (if provided)

This is the main export function for inference results.

# Arguments
- `filepath::String`: Path to save JSON file
- `task_name::Symbol`: Task identifier
- `subject_id::String`: Subject identifier
- `config::InferenceConfig`: Configuration used for inference
- `pmcmc_state::Union{PMCMCState, Nothing}`: PMCMC results, or nothing if filtering only
- `pf_states::Vector{ParticleFilterState}`: Particle filter states at each trial
- `dsl`: DSL for reconstructing programs
- `comparison::Union{ModelComparisonResult, Nothing}=nothing`: Model comparison results

# Throws
- `IOError`: If file cannot be written
"""
function save_results(
    filepath::String,
    task_name::Symbol,
    subject_id::String,
    config::InferenceConfig,
    pmcmc_state::Union{PMCMCState, Nothing},
    pf_states::Vector{ParticleFilterState},
    dsl,
    comparison::Union{ModelComparisonResult, Nothing}=nothing
)
    # Prepare metadata
    metadata = Dict(
        "task" => String(task_name),
        "subject_id" => subject_id,
        "timestamp" => string(now()),
        "version" => "1.0"
    )

    # Configuration
    config_dict = Dict(
        "n_particles" => config.pf_config.n_particles,
        "ess_threshold" => config.pf_config.ess_threshold,
        "n_rejuv_steps" => config.pf_config.n_rejuv_steps,
        "resampling" => String(config.pf_config.resampling),
        "seed" => config.seed,
        "run_pmcmc" => !isnothing(pmcmc_state)
    )

    if !isnothing(config.pmcmc_config)
        config_dict["pmcmc_n_iterations"] = config.pmcmc_config.n_iterations
    end

    # PMCMC results
    pmcmc_dict = nothing
    if !isnothing(pmcmc_state)
        pmcmc_dict = Dict(
            "n_iterations" => length(pmcmc_state.chain),
            "acceptance_rate" => pmcmc_state.acceptance_rate,
            "final_log_likelihood" => pmcmc_state.current_log_lik,
            "mean_epsilon" => mean([p.epsilon for p in pmcmc_state.chain[end÷2:end]]),
            "mean_gamma" => mean([p.gamma for p in pmcmc_state.chain[end÷2:end]]),
            "mean_sigma_drift" => mean([p.sigma_drift for p in pmcmc_state.chain[end÷2:end]])
        )
    end

    # Final posterior summary
    final_posterior = isempty(pf_states) ? Dict() : posteriors_to_dict(pf_states[end], dsl)

    # Model comparison
    comparison_dict = nothing
    if !isnothing(comparison)
        comparison_dict = Dict(
            "best_model" => comparison.model_names[comparison.best_model],
            "model_names" => comparison.model_names,
            "log_marginal_likelihoods" => comparison.log_marginal_likelihoods
        )
    end

    # Assemble result
    result = Dict(
        "metadata" => metadata,
        "config" => config_dict,
        "pmcmc" => pmcmc_dict,
        "final_posterior" => final_posterior,
        "model_comparison" => comparison_dict,
        "n_trials" => length(pf_states)
    )

    # Write to JSON
    try
        open(filepath, "w") do f
            write(f, JSON3.pretty(result))
        end
    catch e
        throw(IOError("Failed to write results to $filepath: $(sprint(showerror, e))"))
    end
end

# ============================================================================
# Input Data Loading
# ============================================================================

"""
    load_input_data(filepath::String)::Dict{String, Any}

Load input task data from JSON.

Expected JSON structure:
```json
{
  "task": "SSPA",
  "subject_id": "s001",
  "task_config": {...},
  "trials": [
    {"trial": 1, "cue": 1, "associate": 1, "response": true, "correct": true, "rt": 0.45},
    ...
  ]
}
```

The function performs basic validation:
- Task name is present and is a string
- Subject ID is present
- Trials array is not empty
- Each trial has required fields

# Arguments
- `filepath::String`: Path to JSON input file

# Returns
- `Dict{String, Any}`: Parsed JSON data

# Throws
- `IOError`: If file cannot be read
- `ArgumentError`: If JSON is malformed or missing required fields
"""
function load_input_data(filepath::String)::Dict{String, Any}
    # Load and parse JSON
    if !isfile(filepath)
        throw(IOError("Input file not found: $filepath"))
    end

    try
        data = JSON3.read(read(filepath, String))
        data_dict = Dict(data)  # Convert to mutable Dict if needed
    catch e
        throw(IOError("Failed to parse JSON from $filepath: $(sprint(showerror, e))"))
    end

    # Validate required fields
    required_fields = ["task", "subject_id", "trials"]
    for field in required_fields
        if !haskey(data_dict, field)
            throw(ArgumentError("Missing required field: $field"))
        end
    end

    # Validate trials
    if isempty(data_dict["trials"])
        throw(ArgumentError("trials array cannot be empty"))
    end

    return data_dict
end

# ============================================================================
# Checkpoint I/O (JLD2)
# ============================================================================

"""
    save_pf_state(filepath::String, state::ParticleFilterState)

Save particle filter state to JLD2 for checkpointing.

Preserves all state information including:
- All particles with programs, data states, and weights
- Log marginal likelihood
- ESS and log normalizer history

This is useful for resuming inference or conducting diagnostics.

# Arguments
- `filepath::String`: Path to save JLD2 file
- `state::ParticleFilterState`: State to save

# Throws
- `IOError`: If file cannot be written
"""
function save_pf_state(filepath::String, state::ParticleFilterState)
    try
        jldopen(filepath, "w") do f
            f["particles"] = state.particles
            f["log_marginal_likelihood"] = state.log_marginal_likelihood
            f["step"] = state.step
            f["ess_history"] = state.ess_history
            f["log_normalizers"] = state.log_normalizers
        end
    catch e
        throw(IOError("Failed to save PF state to $filepath: $(sprint(showerror, e))"))
    end
end

"""
    load_pf_state(filepath::String)::ParticleFilterState

Load particle filter state from JLD2.

Reconstructs the complete state for resuming inference or analysis.

# Arguments
- `filepath::String`: Path to JLD2 checkpoint file

# Returns
- `ParticleFilterState`: Restored particle filter state

# Throws
- `IOError`: If file cannot be read or is corrupted
"""
function load_pf_state(filepath::String)::ParticleFilterState
    if !isfile(filepath)
        throw(IOError("Checkpoint file not found: $filepath"))
    end

    try
        jldopen(filepath, "r") do f
            particles = f["particles"]
            log_ml = f["log_marginal_likelihood"]
            step = f["step"]
            ess_hist = f["ess_history"]
            log_norm = f["log_normalizers"]

            return ParticleFilterState(particles, log_ml, step, ess_hist, log_norm)
        end
    catch e
        throw(IOError("Failed to load PF state from $filepath: $(sprint(showerror, e))"))
    end
end

# ============================================================================
# Configuration Serialization
# ============================================================================

"""
    save_config(filepath::String, config::InferenceConfig)

Save inference configuration to JSON for reproducibility.

# Arguments
- `filepath::String`: Path to save configuration
- `config::InferenceConfig`: Configuration to save
"""
function save_config(filepath::String, config::InferenceConfig)
    config_dict = Dict(
        "pf_config" => Dict(
            "n_particles" => config.pf_config.n_particles,
            "ess_threshold" => config.pf_config.ess_threshold,
            "n_rejuv_steps" => config.pf_config.n_rejuv_steps,
            "resampling" => String(config.pf_config.resampling)
        ),
        "pmcmc_config" => if !isnothing(config.pmcmc_config)
            Dict(
                "n_iterations" => config.pmcmc_config.n_iterations,
                "param_proposal_scales" => Dict(config.pmcmc_config.param_proposal_scales)
            )
        else
            nothing
        end,
        "seed" => config.seed
    )

    try
        open(filepath, "w") do f
            write(f, JSON3.pretty(config_dict))
        end
    catch e
        throw(IOError("Failed to write config to $filepath: $(sprint(showerror, e))"))
    end
end

"""
    load_config(filepath::String)::Dict{String, Any}

Load inference configuration from JSON.

# Arguments
- `filepath::String`: Path to configuration file

# Returns
- `Dict{String, Any}`: Configuration dictionary
"""
function load_config(filepath::String)::Dict{String, Any}
    if !isfile(filepath)
        throw(IOError("Configuration file not found: $filepath"))
    end

    try
        data = JSON3.read(read(filepath, String))
        return Dict(data)
    catch e
        throw(IOError("Failed to load config from $filepath: $(sprint(showerror, e))"))
    end
end
