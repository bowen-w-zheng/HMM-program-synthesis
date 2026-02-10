"""
    log_bayes_factor(log_ml_i::Float64, log_ml_j::Float64)::Float64

Compute log Bayes factor: BF_{ij} = log P(y|M_i) - log P(y|M_j).

Compares evidence for model i versus model j. Higher values favor model i.

# Arguments
- `log_ml_i::Float64`: Log marginal likelihood under model i
- `log_ml_j::Float64`: Log marginal likelihood under model j

# Returns
- `Float64`: Log Bayes factor (positive favors i, negative favors j)

# Interpretation
- < 1: Anecdotal evidence for i
- 1-3: Moderate evidence for i
- 3-5: Strong evidence for i
- > 5: Very strong evidence for i

Use `interpret_bayes_factor` for qualitative assessment.
"""
function log_bayes_factor(log_ml_i::Float64, log_ml_j::Float64)::Float64
    return log_ml_i - log_ml_j
end


"""
    ModelComparisonResult

Storage for model comparison results.

# Fields
- `model_names::Vector{String}`: Names of compared models (e.g., ["M1", "M2"])
- `log_marginal_likelihoods::Vector{Float64}`: Log marginal likelihoods for each model
- `bayes_factor_matrix::Matrix{Float64}`: BF[i,j] = log Bayes factor of model i vs j
- `best_model::Int`: Index of best-fit model (highest log ML)
"""
struct ModelComparisonResult
    model_names::Vector{String}
    log_marginal_likelihoods::Vector{Float64}
    bayes_factor_matrix::Matrix{Float64}
    best_model::Int
end

function Base.show(io::IO, result::ModelComparisonResult)
    println(io, "ModelComparisonResult")
    println(io, "  Best model: $(result.model_names[result.best_model])")
    println(io, "  Log marginal likelihoods:")
    for (i, name) in enumerate(result.model_names)
        @printf(io, "    %s: %.4f\n", name, result.log_marginal_likelihoods[i])
    end
end


"""
    compare_models(log_mls::Vector{Float64};
                   names=["M1:Static", "M2:Drift", "M3:Jump", "M4:Full"])::ModelComparisonResult

Compare multiple models via pairwise Bayes factors.

Computes all pairwise log Bayes factors and identifies the best-fitting model
based on marginal likelihood.

# Arguments
- `log_mls::Vector{Float64}`: Log marginal likelihoods for each model
- `names::Vector{String}`: Model names for output (default: nested program HMM models)

# Returns
- `ModelComparisonResult`: Complete comparison results including Bayes factor matrix

# Details
Creates a k×k Bayes factor matrix where BF[i,j] = log P(y|M_i) - log P(y|M_j).
Diagonal entries are 0 (model vs itself).

Typical usage for nested program HMM models:
- M1: Static (epsilon=0)
- M2: Drift only (epsilon>0, gamma=0)
- M3: Jump only (epsilon>0, gamma=1)
- M4: Full (epsilon>0, gamma∈(0,1))

# Example
```julia
log_mls = [-100.5, -95.2, -102.0, -92.5]
result = compare_models(log_mls)
println(result)  # Shows best model and all pairwise comparisons
```
"""
function compare_models(
    log_mls::Vector{Float64};
    names::Vector{String}=["M1:Static", "M2:Drift", "M3:Jump", "M4:Full"]
)::ModelComparisonResult
    n_models = length(log_mls)

    # Ensure names length matches
    if length(names) != n_models
        names = ["M$i" for i in 1:n_models]
    end

    # Compute pairwise Bayes factors
    bf_matrix = zeros(n_models, n_models)
    for i in 1:n_models
        for j in 1:n_models
            bf_matrix[i, j] = log_bayes_factor(log_mls[i], log_mls[j])
        end
    end

    # Identify best model
    max_log_ml, best_idx = findmax(log_mls)

    return ModelComparisonResult(
        names,
        log_mls,
        bf_matrix,
        best_idx
    )
end


"""
    interpret_bayes_factor(log_bf::Float64)::String

Provide qualitative interpretation of log Bayes factor strength.

Maps log Bayes factor values to evidence strength categories based on
Jeffreys' scale.

# Arguments
- `log_bf::Float64`: Log Bayes factor (positive favors model i, negative favors j)

# Returns
- `String`: Qualitative description of evidence strength

# Interpretation
Following Jeffreys (1961):
- |log BF| < 1: Anecdotal evidence
- 1 ≤ |log BF| < 3: Moderate evidence
- 3 ≤ |log BF| < 5: Strong evidence
- |log BF| ≥ 5: Very strong evidence

# Example
```julia
log_bf = 4.2
println(interpret_bayes_factor(log_bf))
# Output: "Strong evidence for model i (log BF = 4.20)"

log_bf = -1.5
println(interpret_bayes_factor(log_bf))
# Output: "Moderate evidence for model j (log BF = -1.50)"
```
"""
function interpret_bayes_factor(log_bf::Float64)::String
    abs_bf = abs(log_bf)
    model_favor = log_bf > 0 ? "i" : "j"

    strength = if abs_bf < 1.0
        "Anecdotal evidence"
    elseif abs_bf < 3.0
        "Moderate evidence"
    elseif abs_bf < 5.0
        "Strong evidence"
    else
        "Very strong evidence"
    end

    return @sprintf "%s for model %s (log BF = %.2f)" strength model_favor log_bf
end


"""
    bayes_factor_summary(result::ModelComparisonResult)::String

Generate a human-readable summary of model comparison results.

Produces a formatted report of all pairwise Bayes factors and interpretation
of the best model.

# Arguments
- `result::ModelComparisonResult`: Model comparison results

# Returns
- `String`: Formatted summary report

# Example
```julia
log_mls = [-100.5, -95.2, -102.0, -92.5]
result = compare_models(log_mls)
println(bayes_factor_summary(result))
```
"""
function bayes_factor_summary(result::ModelComparisonResult)::String
    io = IOBuffer()

    # Header
    println(io, "=" ^ 70)
    println(io, "MODEL COMPARISON SUMMARY")
    println(io, "=" ^ 70)

    # Log marginal likelihoods
    println(io, "\nLog Marginal Likelihoods:")
    println(io, "-" ^ 50)
    for (i, name) in enumerate(result.model_names)
        mark = (i == result.best_model) ? " ← BEST" : ""
        @printf(io, "  %s: %10.4f%s\n", name, result.log_marginal_likelihoods[i], mark)
    end

    # Bayes factor matrix (relative to best model)
    println(io, "\nLog Bayes Factors (vs best model: $(result.model_names[result.best_model])):")
    println(io, "-" ^ 50)
    best_log_ml = result.log_marginal_likelihoods[result.best_model]
    for (i, name) in enumerate(result.model_names)
        log_bf = result.log_marginal_likelihoods[i] - best_log_ml
        interpretation = interpret_bayes_factor(log_bf)
        if i == result.best_model
            println(io, "  $name: baseline")
        else
            @printf(io, "  %s: %7.2f  (%s)\n", name, log_bf, interpretation)
        end
    end

    println(io, "=" ^ 70)

    return String(take!(io))
end
