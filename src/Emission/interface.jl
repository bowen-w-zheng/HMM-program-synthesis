# ============================================================================
# Generic Emission Model Interface and Utilities
# Defines the abstract base for task-specific likelihood models
# ============================================================================

"""
    EmissionModel

Abstract base type for emission models.

An emission model specifies how program execution outputs map to observation
likelihoods. Task-specific implementations should subtype `EmissionModel`
and implement `log_emission`.

## Interface

All emission models must implement:
- `log_emission(model::EmissionModel, observation, exec_trace, stimulus, program)::Float64`

## Examples

```julia
struct RegressionEmission <: EmissionModel
    sigma::Float64  # Noise scale
    lapse_rate::Float64
end

function log_emission(model::RegressionEmission, observation::Float64,
                     exec_trace::ExecutionTrace, stimulus, program::Program)::Float64
    predicted = exec_trace.output
    model_lik = log_normal_density(observation, predicted, model.sigma)
    return lapse_mixture(model_lik, model.lapse_rate, log(1/100))
end
```
"""
abstract type EmissionModel end

"""
    log_emission(model::EmissionModel, observation::Any, exec_trace::ExecutionTrace,
                 stimulus::Any, program::Program)::Float64

Compute the log-likelihood of an observation given program execution.

This is the core interface function that all emission models implement.

## Arguments
- `model::EmissionModel`: The emission model (task-specific)
- `observation::Any`: The observed data (e.g., choice, reaction time, rating)
- `exec_trace::ExecutionTrace`: Execution metadata from running the program
- `stimulus::Any`: The trial stimulus (context)
- `program::Program`: The program that was executed

## Returns
- `Float64`: Log P(observation | program output, model parameters)

## Contract
- Must return a real number (finite, not NaN)
- Should handle edge cases gracefully (return -Inf for impossible observations)
- Should use numerically stable computations
- Should incorporate lapse/error rates when appropriate

## Implementation Notes

The log-likelihood represents how well the program's execution explains
the observed data, given the emission model parameters. The model has access to:

- `exec_trace.output`: The value returned by the decision program
- `exec_trace.n_steps`: Number of computation steps taken
- `exec_trace.intermediate_values`: Named intermediate values (e.g., :score_1, :score_2)
- `stimulus`: The trial context
- `program`: The program structure (for meta-features like depth)

Typical implementations:

1. **Choice/Classification**: Compare program output to category via softmax
2. **Regression**: Likelihood of observation around program output with noise
3. **Reaction Time**: Joint model of choice and RT (e.g., DDM, LBA)
4. **Ranking**: Likelihood of ranking order given program scores
5. **Count Data**: Poisson or negative binomial around program prediction
"""
function log_emission end

# ============================================================================
# Utility Functions for Likelihood Computation
# ============================================================================

"""
    lapse_mixture(log_lik::Float64, lapse_rate::Float64,
                  log_lapse_lik::Float64)::Float64

Mix model likelihood with a lapse (random/error) response component.

Computes: log((1 - β)·exp(log_lik) + β·exp(log_lapse_lik))

This is useful for capturing occasional errors, random responses, or
inattentiveness in behavioral data.

## Arguments
- `log_lik::Float64`: Log-likelihood from the main model
- `lapse_rate::Float64`: Probability of lapse β ∈ [0, 1]
- `log_lapse_lik::Float64`: Log-likelihood of response under lapse model

## Returns
- `Float64`: Mixed log-likelihood

## Examples

```julia
# Model predicts choice A with high confidence
model_log_lik = log_softmax_probs([10.0, -10.0], 1.0)[1]

# Under lapse, all choices equally likely
lapse_log_lik = log(1/3)

# 5% lapse rate
mixed = lapse_mixture(model_log_lik, 0.05, lapse_log_lik)
```

## Implementation

Uses logsumexp for numerical stability. Handles boundary cases efficiently:
- β = 0: returns log_lik (no lapse)
- β = 1: returns log_lapse_lik (pure lapse)
- 0 < β < 1: stable mixture
"""
@inline function lapse_mixture(log_lik::Float64, lapse_rate::Float64,
                              log_lapse_lik::Float64)::Float64
    if lapse_rate <= 0.0
        return log_lik
    elseif lapse_rate >= 1.0
        return log_lapse_lik
    end
    # Numerically stable: log((1-β)L + βL_lapse)
    return logsumexp(log(1.0 - lapse_rate) + log_lik,
                     log(lapse_rate) + log_lapse_lik)
end

"""
    log_normal_density(x::Float64, mu::Float64, sigma::Float64)::Float64

Log probability density of Normal(μ, σ) at x.

Standard Gaussian log-pdf: -0.5·log(2π) - log(σ) - (x - μ)²/(2σ²)

## Arguments
- `x::Float64`: Evaluation point
- `mu::Float64`: Mean μ
- `sigma::Float64`: Standard deviation σ > 0

## Returns
- `Float64`: log N(x; μ, σ)

## Errors
- Returns -Inf if σ ≤ 0

## Examples

```julia
# Log-likelihood of observation 5.0 from Normal(5.0, 1.0)
log_normal_density(5.0, 5.0, 1.0)  # ≈ -0.919

# Very likely observation
log_normal_density(5.0, 5.0, 0.1)  # ≈ -0.919 + 2*log(10)

# Unlikely observation
log_normal_density(5.0, 0.0, 1.0)  # ≈ -12.919
```

## Performance

Inlined and uses numerically stable computation. Allocation-free.
"""
@inline function log_normal_density(x::Float64, mu::Float64, sigma::Float64)::Float64
    if sigma <= 0.0
        return -Inf
    end
    return -0.5 * log(2π) - log(sigma) - 0.5 * ((x - mu) / sigma)^2
end

"""
    log_logistic(x::Float64, beta::Float64)::Float64

Log of logistic function: log(1 / (1 + exp(-β·x))).

Numerically stable computation that handles extreme values.

## Arguments
- `x::Float64`: Input value
- `beta::Float64`: Temperature/inverse-temperature parameter

## Returns
- `Float64`: log(σ(β·x)) where σ is the logistic sigmoid

## Examples

```julia
# At zero
log_logistic(0.0, 1.0)  # = log(0.5) ≈ -0.693

# Large positive (approaches 0)
log_logistic(100.0, 1.0)  # ≈ -1e-43

# Large negative (approaches -∞)
log_logistic(-100.0, 1.0)  # ≈ -100
```

## Implementation

Avoids exp() overflow by using:
- z ≥ 0: log(1/(1 + e^(-z))) = -log1p(e^(-z))
- z < 0: log(e^z/(1 + e^z)) = z - log1p(e^z)

This is standard in numerical libraries (scipy, PyTorch, etc.).
"""
@inline function log_logistic(x::Float64, beta::Float64)::Float64
    z = beta * x
    if z >= 0.0
        return -log1p(exp(-z))
    else
        return z - log1p(exp(z))
    end
end

"""
    log_one_minus_logistic(x::Float64, beta::Float64)::Float64

Log of (1 - σ(β·x)) where σ is the logistic sigmoid.

Computes log(1 - 1/(1 + exp(-β·x))) = log(exp(-β·x)/(1 + exp(-β·x)))

Numerically stable for all values of β·x.

## Arguments
- `x::Float64`: Input value
- `beta::Float64`: Temperature/inverse-temperature parameter

## Returns
- `Float64`: log(1 - σ(β·x))

## Examples

```julia
# At zero
log_one_minus_logistic(0.0, 1.0)  # = log(0.5) ≈ -0.693

# Large positive (1 - σ approaches 0)
log_one_minus_logistic(100.0, 1.0)  # ≈ -100

# Large negative (1 - σ approaches 1)
log_one_minus_logistic(-100.0, 1.0)  # ≈ -1e-43
```

## Implementation

Numerically stable with same strategy as `log_logistic`:
- z ≥ 0: -z - log1p(e^(-z))
- z < 0: -log1p(e^z)
"""
@inline function log_one_minus_logistic(x::Float64, beta::Float64)::Float64
    z = beta * x
    if z >= 0.0
        return -z - log1p(exp(-z))
    else
        return -log1p(exp(z))
    end
end

"""
    softmax_log_probs(values::Vector{Float64}, beta::Float64)::Vector{Float64}

Compute log softmax probabilities: log(exp(β·v_i) / Σ_j exp(β·v_j))

Numerically stable using logsumexp.

## Arguments
- `values::Vector{Float64}`: Vector of values/scores
- `beta::Float64`: Temperature/inverse-temperature (β > 0 makes sharper)

## Returns
- `Vector{Float64}`: Log probabilities (sum to log(1) = 0 in exp space)

## Examples

```julia
scores = [10.0, 5.0, 2.0]

# Hot (β = 2.0): sharpens differences
hot = softmax_log_probs(scores, 2.0)
# exp(hot) ≈ [≈0.999, ≈0.001, ≈0.0]

# Cool (β = 0.1): flattens differences
cool = softmax_log_probs(scores, 0.1)
# exp(cool) ≈ [0.38, 0.34, 0.28]

# Equal (β = 0): uniform
uniform = softmax_log_probs(scores, 0.0)
# exp(uniform) = [1/3, 1/3, 1/3]
```

## Implementation

1. Multiply values by β: scaled = β .* values
2. Compute log-sum-exp: lse = logsumexp(scaled)
3. Subtract for log-normalize: scaled .- lse

This avoids exp(large_values) overflow.
"""
function softmax_log_probs(values::Vector{Float64}, beta::Float64)::Vector{Float64}
    if isempty(values)
        return Float64[]
    end
    scaled = beta .* values
    lse = logsumexp(scaled)
    return scaled .- lse
end

"""
    log_poisson(k::Int, lambda::Float64)::Float64

Log probability mass function of Poisson(λ) at k.

Computes: k·log(λ) - λ - lgamma(k + 1)

## Arguments
- `k::Int`: Count (k ≥ 0)
- `lambda::Float64`: Rate parameter (λ > 0)

## Returns
- `Float64`: log P(k | λ)

## Examples

```julia
# P(X = 3) where X ~ Poisson(5)
log_poisson(3, 5.0)  # ≈ -1.736

# Expected value
log_poisson(5, 5.0)  # ≈ -1.557
```

## Notes

Uses lgamma for numerical stability. Returns -Inf for invalid inputs.
"""
@inline function log_poisson(k::Int, lambda::Float64)::Float64
    if k < 0 || lambda <= 0.0
        return -Inf
    end
    return k * log(lambda) - lambda - lgamma(k + 1)
end

"""
    log_binomial(k::Int, n::Int, p::Float64)::Float64

Log probability mass function of Binomial(n, p) at k.

Computes: log(C(n,k)) + k·log(p) + (n-k)·log(1-p)

## Arguments
- `k::Int`: Number of successes (0 ≤ k ≤ n)
- `n::Int`: Number of trials (n ≥ 0)
- `p::Float64`: Success probability (0 ≤ p ≤ 1)

## Returns
- `Float64`: log P(k | n, p)

## Examples

```julia
# Fair coin, 5 heads in 10 flips
log_binomial(5, 10, 0.5)  # ≈ -2.397

# Biased coin, more likely
log_binomial(8, 10, 0.7)  # ≈ -1.210
```

## Implementation

Uses loggamma instead of computing binomial coefficient explicitly
to avoid overflow for large n.
"""
@inline function log_binomial(k::Int, n::Int, p::Float64)::Float64
    if k < 0 || k > n || n < 0 || p < 0.0 || p > 1.0
        return -Inf
    end
    if p == 0.0
        return k == 0 ? 0.0 : -Inf
    end
    if p == 1.0
        return k == n ? 0.0 : -Inf
    end
    return loggamma(n + 1) - loggamma(k + 1) - loggamma(n - k + 1) +
           k * log(p) + (n - k) * log(1 - p)
end

"""
    log_exponential(x::Float64, lambda::Float64)::Float64

Log probability density of Exponential(λ) at x.

Computes: log(λ) - λ·x

## Arguments
- `x::Float64`: Value (x ≥ 0)
- `lambda::Float64`: Rate parameter (λ > 0)

## Returns
- `Float64`: log f(x | λ)

## Examples

```julia
# At mean (1/λ)
log_exponential(1.0, 1.0)  # = 0.0

# Far from mean
log_exponential(5.0, 1.0)  # ≈ -5.0
```
"""
@inline function log_exponential(x::Float64, lambda::Float64)::Float64
    if x < 0.0 || lambda <= 0.0
        return -Inf
    end
    return log(lambda) - lambda * x
end

"""
    log_beta(x::Float64, alpha::Float64, beta::Float64)::Float64

Log probability density of Beta(α, β) at x.

Computes: (α-1)·log(x) + (β-1)·log(1-x) - log_beta(α, β)

## Arguments
- `x::Float64`: Value (0 < x < 1)
- `alpha::Float64`: Shape parameter (α > 0)
- `beta::Float64`: Shape parameter (β > 0)

## Returns
- `Float64`: log f(x | α, β)

## Examples

```julia
# Uniform (α = β = 1)
log_beta(0.5, 1.0, 1.0)  # = 0.0

# Bimodal (α = β = 0.5)
log_beta(0.5, 0.5, 0.5)  # ≈ -0.366
```

## Implementation

Uses loggamma to compute log beta function.
"""
@inline function log_beta(x::Float64, alpha::Float64, beta::Float64)::Float64
    if x <= 0.0 || x >= 1.0 || alpha <= 0.0 || beta <= 0.0
        return -Inf
    end
    return (alpha - 1.0) * log(x) + (beta - 1.0) * log(1.0 - x) -
           (loggamma(alpha) + loggamma(beta) - loggamma(alpha + beta))
end

# ============================================================================
# Reaction Time Utilities
# ============================================================================

"""
    rt_log_likelihood(observed_rt::Float64, n_steps::Int, evidence_strength::Float64,
                      mu0::Float64, mu1::Float64, mu2::Float64,
                      sigma_rt::Float64)::Float64

Log-likelihood of reaction time under a linear model.

Models log(RT) as:

    log(RT) ~ Normal(μ₀ + μ₁·n_steps - μ₂·|evidence|, σ)

This captures:
- **μ₀**: Baseline intercept (log-RT when n_steps = 0 and evidence = 0)
- **μ₁**: Cost per computation step (positive: more steps = slower)
- **μ₂**: Speedup from strong evidence (positive: stronger evidence = faster)
- **σ**: Noise/variability in log-RT

## Arguments
- `observed_rt::Float64`: Observed reaction time (seconds, RT > 0)
- `n_steps::Int`: Number of primitive evaluations performed
- `evidence_strength::Float64`: Strength of evidence (0 to 1, or any scale)
- `mu0::Float64`: Baseline intercept
- `mu1::Float64`: Step cost coefficient
- `mu2::Float64`: Evidence speedup coefficient
- `sigma_rt::Float64`: Noise scale (σ > 0)

## Returns
- `Float64`: log P(RT | n_steps, evidence, parameters)

## Examples

```julia
# Program took 5 steps with moderate evidence (0.5)
observed_rt = 1.2  # seconds
n_steps = 5
evidence = 0.5

# Model parameters
mu0 = 0.0    # baseline
mu1 = 0.3    # 30% increase per step
mu2 = 0.2    # 20% speedup per unit evidence
sigma = 0.2  # 20% log-space noise

lik = rt_log_likelihood(observed_rt, n_steps, evidence, mu0, mu1, mu2, sigma)
```

## Notes

- Uses log scale to handle wide range of RTs and ensure normality
- Returns -Inf for RT ≤ 0 (impossible)
- Absolute value of evidence allows both positive and negative evidence scales
- Commonly paired with choice likelihood in joint models
"""
@inline function rt_log_likelihood(observed_rt::Float64, n_steps::Int,
                                  evidence_strength::Float64,
                                  mu0::Float64, mu1::Float64, mu2::Float64,
                                  sigma_rt::Float64)::Float64
    if observed_rt <= 0.0 || sigma_rt <= 0.0
        return -Inf
    end
    log_rt = log(observed_rt)
    mu = mu0 + mu1 * n_steps - mu2 * abs(evidence_strength)
    return log_normal_density(log_rt, mu, sigma_rt)
end

"""
    log_linear_model(observation::Float64, prediction::Float64,
                     sigma::Float64)::Float64

Linear regression log-likelihood.

Likelihood of observation under Gaussian noise around prediction:

    observation ~ Normal(prediction, σ)

## Arguments
- `observation::Float64`: Observed value
- `prediction::Float64`: Model prediction (mean)
- `sigma::Float64`: Noise scale (σ > 0)

## Returns
- `Float64`: log P(observation | prediction, σ)

## Example

```julia
predicted = exec_trace.output
observed_rating = 3.5

lik = log_linear_model(observed_rating, predicted, 0.5)
```
"""
@inline function log_linear_model(observation::Float64, prediction::Float64,
                                 sigma::Float64)::Float64
    return log_normal_density(observation, prediction, sigma)
end

# ============================================================================
# Categorical/Choice Utilities
# ============================================================================

"""
    log_categorical_choice(chosen_idx::Int, log_probs::Vector{Float64})::Float64

Log-likelihood of choosing option i given log-probability vector.

Simple selection: just returns log_probs[chosen_idx].

## Arguments
- `chosen_idx::Int`: Index of chosen option (1-indexed)
- `log_probs::Vector{Float64}`: Log probabilities of all options

## Returns
- `Float64`: log_probs[chosen_idx] if valid, -Inf otherwise

## Example

```julia
scores = [10.0, 5.0, 2.0]
log_probs = softmax_log_probs(scores, 1.0)

# Chose option 1
lik = log_categorical_choice(1, log_probs)  # = log_probs[1] ≈ 0.88
```
"""
@inline function log_categorical_choice(chosen_idx::Int,
                                       log_probs::Vector{Float64})::Float64
    if chosen_idx < 1 || chosen_idx > length(log_probs)
        return -Inf
    end
    return log_probs[chosen_idx]
end

"""
    log_ordered_choice(chosen_rank::Int, log_scores::Vector{Float64},
                       beta::Float64)::Float64

Log-likelihood of a rank-ordering given scores.

Uses Plackett-Luce model: probability of rank k being item i is:
    P(rank k = i) = score_i / (sum of scores of remaining items)

## Arguments
- `chosen_rank::Int`: Rank chosen (e.g., 1 = best)
- `log_scores::Vector{Float64}`: Log scores of items
- `beta::Float64`: Inverse temperature (sharpens or flattens rankings)

## Returns
- `Float64`: Log-likelihood of this ranking

## Notes

This is a complex function that would require iterative computation.
Provided as a template for more sophisticated emission models.
"""
function log_ordered_choice(chosen_rank::Int, log_scores::Vector{Float64},
                           beta::Float64)::Float64
    n = length(log_scores)
    if chosen_rank < 1 || chosen_rank > n
        return -Inf
    end
    # Placeholder: actual implementation would iterate through ranking
    # This requires computing Plackett-Luce normalization
    return -Inf
end

# ============================================================================
# Meta-Utilities
# ============================================================================

"""
    safe_log_likelihood(log_lik::Float64; min_value::Float64 = -100.0)::Float64

Ensure log-likelihood stays in reasonable numerical bounds.

Useful for preventing numerical underflow/overflow.

## Arguments
- `log_lik::Float64`: Log-likelihood to bound
- `min_value::Float64`: Minimum allowed value (default -100.0)

## Returns
- `Float64`: max(log_lik, min_value)

## Notes

Very small log-likelihoods (large negative values) indicate near-zero
probability. Capping at -100 = exp(-100) ≈ 4e-44 (essentially zero for
PMCMC purposes) prevents underflow issues.
"""
@inline function safe_log_likelihood(log_lik::Float64; min_value::Float64 = -100.0)::Float64
    return max(log_lik, min_value)
end
