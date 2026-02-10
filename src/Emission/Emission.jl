"""
    Emission

Generic emission model interface and utility functions for likelihood computation.

The emission model bridges program execution and behavioral observations,
defining how program outputs map to observation likelihoods.

## Module Purpose

This module provides:

1. **Abstract Emission Model Interface** (`EmissionModel`)
   - Base type for all task-specific likelihood models
   - Single required method: `log_emission`

2. **Numerically Stable Utility Functions**
   - Likelihood computations: normal, logistic, softmax, etc.
   - Mixture models: lapse/error incorporation
   - Reaction time models: log-linear frameworks
   - Categorical/count models: Poisson, binomial, beta

## Core Concept

The emission model defines:

    log P(observation | program_output, task_parameters)

This likelihood depends on:
- **Program output**: What the decision program computed
- **Execution trace**: Metadata (steps, intermediates) from running the program
- **Stimulus**: The trial context
- **Model parameters**: Task-specific parameters (temperature, noise, etc.)

## Quick Start

### 1. Define a Task-Specific Emission Model

```julia
using ProgramHMM.Emission

struct MyTaskEmission <: EmissionModel
    temperature::Float64  # Inverse temperature for softmax
    lapse_rate::Float64   # P(random response)
    sigma_rt::Float64     # Reaction time noise
end

function log_emission(model::MyTaskEmission, observation::NamedTuple,
                     exec_trace::ExecutionTrace, stimulus, program::Program)::Float64
    choice, rt = observation.choice, observation.rt

    # Extract program's predicted scores from intermediate values
    scores = get(exec_trace.intermediate_values, :scores, [0.0])

    # Choice likelihood: softmax over scores
    log_probs = softmax_log_probs(scores, model.temperature)
    choice_lik = log_categorical_choice(choice, log_probs)

    # RT likelihood: depends on computation steps and confidence
    evidence = maximum(scores) - median(scores)  # Confidence proxy
    rt_lik = rt_log_likelihood(rt, exec_trace.n_steps, evidence,
                               0.0, 0.1, 0.2, model.sigma_rt)

    # Joint likelihood with lapse
    joint = choice_lik + rt_lik
    lapse_lik = log(1/length(scores)) + log(1/median(scores))  # Uniform lapse
    return lapse_mixture(joint, model.lapse_rate, lapse_lik)
end
```

### 2. Use in Likelihood Computation

```julia
# Create task
task = MyTask()

# Sample a program
rng = MersenneTwister(42)
program = sample_program(get_dsl(task), rng)

# Run program on a trial
stimulus = Dict(:context => [1, 2, 3])
state = get_initial_data_state(task)
decision, trace = execute_program(program, stimulus, state)

# Compute likelihood of observed behavior
model = MyTaskEmission(temperature=1.0, lapse_rate=0.05, sigma_rt=0.2)
observation = (choice=2, rt=1.5)
lik = log_emission(model, observation, trace, stimulus, program)

# Use in PMCMC
log_posterior = prior_log_prob(program) + lik
```

## Exported Utility Functions

### Mixtures & Lapses
- `lapse_mixture`: Mix model likelihood with random response

### Probability Densities
- `log_normal_density`: Gaussian likelihood
- `log_exponential`: Exponential distribution
- `log_beta`: Beta distribution

### Logistic Functions
- `log_logistic`: Log σ(βx)
- `log_one_minus_logistic`: Log(1 - σ(βx))

### Categorical/Discrete
- `softmax_log_probs`: Log softmax (temperature-scaled)
- `log_categorical_choice`: Choice likelihood
- `log_poisson`: Poisson distribution
- `log_binomial`: Binomial distribution

### Reaction Time
- `rt_log_likelihood`: Linear RT model

### Linear Models
- `log_linear_model`: Gaussian regression

## Design Principles

1. **Numerical Stability**: All functions use logsumexp, log1p, and other stable tricks
2. **No Allocations**: Hot-path functions are @inline, use scalar arithmetic
3. **Composability**: Functions designed to chain together naturally
4. **Flexibility**: Support common patterns without forcing structure
5. **Documentation**: Every function has examples and usage notes

## Performance Notes

- All utility functions are allocation-free and @inline
- Custom `log_emission` implementations should process intermediates efficiently
- Profile with execution traces > 1000 trials to identify bottlenecks
- Consider caching repeated computation (e.g., softmax over fixed options)

## Integration with Other Modules

### Core Module
- Uses `AbstractTask`, `ExecutionTrace`, `Program` types
- Implements interface: `get_emission_params(task)`, `log_likelihood(...)`

### Execution Module
- Receives `ExecutionTrace` from `execute_program`
- Reads `trace.output`, `trace.n_steps`, `trace.intermediate_values`

### Inference Module
- Log-likelihood feeds into PMCMC acceptance ratio
- Called once per trial in likelihood computation

### Tasks Module
- Each task module (e.g., ContextualBandit) defines its own emission model
- Implements custom `log_emission` using these utilities

## Common Patterns

### Choice + RT Model

```julia
function log_emission(model::Model, obs::NamedTuple, trace::ExecutionTrace, stim, prog)
    choice_lik = log_softmax_lik(obs.choice, trace.output, model.beta)
    rt_lik = rt_log_likelihood(obs.rt, trace.n_steps, obs.evidence,
                               model.mu0, model.mu1, model.mu2, model.sigma)
    return choice_lik + rt_lik
end
```

### Regression with Lapse

```julia
function log_emission(model::Model, obs::Float64, trace::ExecutionTrace, stim, prog)
    main = log_normal_density(obs, trace.output, model.sigma)
    lapse = log_normal_density(obs, mean(stim.options), 10.0)  # Very uncertain
    return lapse_mixture(main, model.lapse_rate, lapse)
end
```

### Count Data

```julia
function log_emission(model::Model, obs::Int, trace::ExecutionTrace, stim, prog)
    lambda = exp(trace.output)  # Program outputs log-rate
    return log_poisson(obs, lambda)
end
```

## See Also

- `Core.jl`: Abstract types and interfaces
- `Execution.jl`: Program execution and trace generation
- Task modules (e.g., `ContextualBandit.jl`): Example implementations
- `Inference.jl`: PMCMC likelihood computation
"""
module Emission

using ..Core
using LogExpFunctions: logsumexp, log1pexp

# ============================================================================
# Include Implementation Files
# ============================================================================

include("interface.jl")

# ============================================================================
# Exports
# ============================================================================

# Core abstract type and interface
export EmissionModel, log_emission

# Mixture models
export lapse_mixture

# Probability densities
export log_normal_density, log_exponential, log_beta, log_poisson, log_binomial

# Logistic functions
export log_logistic, log_one_minus_logistic

# Categorical/choice models
export softmax_log_probs, log_categorical_choice, log_ordered_choice

# Reaction time models
export rt_log_likelihood

# Linear models
export log_linear_model

# Utilities
export safe_log_likelihood

end # module Emission
