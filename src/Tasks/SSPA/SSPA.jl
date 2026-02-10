# ============================================================================
# SSPA Task Module
# Complete reference implementation of Successive Same-Different
# Paired Associate learning task
# ============================================================================

"""
    SSPA

The Successive Same-Different Paired Associate (SSPA) task module.

This is the reference implementation of an associative learning task within
the ProgramHMM framework. It demonstrates all key extension points:
- Task-specific types (SSPAMemory, SSPAObservation, etc.)
- Domain-specific language with 9 primitives and 3 rule categories
- Emission model combining choice and reaction time likelihoods
- Data loading and synthetic data generation for validation

## Quick Start

```julia
using ProgramHMM.Tasks.SSPA

# Create a task
task = SSPATask()

# Sample a program from the prior
program = sample_program(get_dsl(task), rng)

# Generate synthetic data
obs, stim, fb, states = generate_static_synthetic(task, program, 100, rng)

# Evaluate likelihood
emission_model = SSPAEmission(task.emission_params...)
log_lik = 0.0
for (o, s, p) in zip(obs, stim, [program for _ in 1:length(obs)])
    decision, trace = execute_program(p, s, get_initial_data_state(task))
    log_lik += log_emission(emission_model, o, trace, s, p)
end
```

## Task Description

SSPA is a paired associate learning task where:
1. Participants learn associations between cues and correct associates
2. Each trial presents a cue and an associate (target or distractor)
3. Participants decide to "go" (respond) or "no-go" (don't respond)
4. Feedback indicates correctness

## Primitives

**Memory Access:**
- LOOKUP: M[cue, assoc] - raw association strength
- COMPARE: Normalized association strength
- ENV_MEMORY: Read current memory from environment

**Value Construction:**
- UNIFORM: Return 0.5 (baseline)
- INTEGRATE: Weighted combination of values

**Decision Making:**
- THRESHOLD: Compare value to threshold
- WTA: Winner-take-all comparison
- GUESS: Random guess (with randomness from emission)

**Learning:**
- DELTA_RULE: Error-driven learning
- HEBBIAN: Correlation-based learning
- NO_UPDATE: Identity (no learning)

## Module Interface

This module implements the `AbstractTask` interface:
- `get_dsl(task)`: Return domain-specific language
- `get_initial_data_state(task)`: Initialize memory as zeros
- `log_likelihood(task, obs, trace, stim, prog)`: Emission model
- `task_name(task)`: Return :SSPA
- `update_data_state(prog, state, stim, fb)`: Execute update tree

## Data Formats

### SSPAObservation
- `cue::Int`: Presented cue
- `associate::Int`: Presented associate
- `response::Bool`: Go (true) or no-go (false)
- `correct::Bool`: Whether response was correct
- `rt::Float64`: Reaction time in seconds

### SSPAStimulus
- `cue::Int`: Cue identity
- `associate::Int`: Associate identity
- `is_target::Bool`: Whether this is a target (correct) pair

### SSPAFeedback
- `correct::Bool`: Trial outcome
- `cue::Int`: Cue used
- `associate::Int`: Associate used
- `is_target::Bool`: Whether it was a target

## Configuration

SSPAConfig specifies:
- `n_cues::Int`: Number of distinct cues
- `n_associates::Int`: Number of distinct associates
- `true_mapping::Vector{Tuple{Int,Int}}`: Correct cue-associate pairs

## Emission Model

SSPAEmission combines:
1. **Choice Likelihood**: Logistic model with lapse
   - P(response=go | decision) uses sensitivity parameter beta_resp
   - Lapse rate beta_lapse adds random responding at 0.5

2. **RT Likelihood**: Log-normal model
   - log(RT) ~ Normal(mu0 + mu1*n_steps - mu2*evidence, sigma_rt)
   - mu0: Baseline intercept
   - mu1: Cost per computation step
   - mu2: Speedup from decision certainty
   - sigma_rt: Log-space noise

## Validation

The module includes synthetic data generation for validation:
- `generate_static_synthetic`: Single program, known parameters
- `generate_switching_synthetic`: Programs that change across trials
- These enable synthetic recovery tests and model validation

## References

The implementation follows the ProgramHMM framework design for:
- Type-safe DSLs with PCFG sampling
- Composable program execution with tracing
- Flexible emission models for behavioral data
"""
module SSPA

# Standard library imports
using Random
using Distributions
using JSON3
using LogExpFunctions: logsumexp

# ProgramHMM module imports
using ...Core
using ...DSL
using ...Execution
using ...Emission

# ========================================================================
# Load component files in order
# ========================================================================

include("types.jl")
include("primitives.jl")
include("grammar.jl")
include("emission.jl")
include("data_loader.jl")
include("synthetic.jl")

# ========================================================================
# Implement Core.jl interface functions
# ========================================================================

"""
    Core.get_dsl(task::SSPATask)::DSLSpec

Return the domain-specific language for the SSPA task.
"""
function Core.get_dsl(task::SSPATask)::DSLSpec
    return task.dsl
end

"""
    Core.get_initial_data_state(task::SSPATask)::SSPAMemory

Initialize memory state as zero matrix.
"""
function Core.get_initial_data_state(task::SSPATask)::SSPAMemory
    return SSPAMemory(zeros(task.config.n_cues, task.config.n_associates))
end

"""
    Core.task_name(::SSPATask)::Symbol

Return the symbolic name of the task.
"""
function Core.task_name(::SSPATask)::Symbol
    return :SSPA
end

"""
    Core.get_emission_params(task::SSPATask)::NamedTuple

Return emission model parameters.
"""
function Core.get_emission_params(task::SSPATask)::NamedTuple
    return task.emission_params
end

"""
    Core.log_likelihood(task::SSPATask, obs::SSPAObservation,
                        trace::ExecutionTrace, stimulus::SSPAStimulus,
                        program::Program)::Float64

Compute log-likelihood of observation given program execution.
"""
function Core.log_likelihood(task::SSPATask, obs::SSPAObservation,
                             trace::ExecutionTrace, stimulus::SSPAStimulus,
                             program::Program)::Float64
    model = SSPAEmission(task.emission_params...)
    return log_emission(model, obs, trace, stimulus, program)
end

"""
    Core.update_data_state(program::Program, data_state::SSPAMemory,
                           stimulus::SSPAStimulus, feedback::SSPAFeedback)::SSPAMemory

Apply the program's update component to the data state.

Executes the update tree with the given stimulus and feedback.
"""
function Core.update_data_state(program::Program, data_state::SSPAMemory,
                                stimulus::SSPAStimulus, feedback::SSPAFeedback)::SSPAMemory
    # Build environment with feedback information
    env = (
        cue = feedback.cue,
        associate = feedback.associate,
        data_state = data_state,
        stimulus = stimulus,
        feedback = feedback.correct,
        is_target = feedback.is_target
    )

    # Execute update tree
    new_state = execute_node(program.update, env)

    # Ensure result is SSPAMemory
    if isa(new_state, SSPAMemory)
        return new_state
    else
        return data_state  # Return unchanged state if execution failed
    end
end

# ========================================================================
# Convenience Constructors
# ========================================================================

"""
    SSPATask(; n_cues=4, n_associates=2,
             true_mapping=[(i, mod1(i, 2)) for i in 1:4],
             beta_lapse=0.02, beta_resp=5.0,
             mu0=6.0, mu1=0.05, mu2=0.2, sigma_rt=0.3)

Construct an SSPA task with default or custom parameters.

## Arguments
- `n_cues::Int`: Number of cues (default: 4)
- `n_associates::Int`: Number of associates (default: 2)
- `true_mapping::Vector{Tuple{Int,Int}}`: Cue-associate pairs (default: alternating)
- `beta_lapse::Float64`: Lapse rate (default: 0.02)
- `beta_resp::Float64`: Response sensitivity (default: 5.0)
- `mu0::Float64`: RT baseline (default: 6.0)
- `mu1::Float64`: RT step cost (default: 0.05)
- `mu2::Float64`: RT evidence speedup (default: 0.2)
- `sigma_rt::Float64`: RT noise (default: 0.3)

## Example

```julia
# Default task
task = SSPATask()

# Custom task
task = SSPATask(n_cues=6, n_associates=3, beta_lapse=0.05)
```
"""
function SSPATask(; n_cues=4, n_associates=2,
                    true_mapping=[(i, mod1(i, 2)) for i in 1:4],
                    beta_lapse=0.02, beta_resp=5.0,
                    mu0=6.0, mu1=0.05, mu2=0.2, sigma_rt=0.3)
    config = SSPAConfig(n_cues, n_associates, true_mapping)
    dsl = make_sspa_dsl(config)
    emission_params = (beta_lapse=beta_lapse, beta_resp=beta_resp,
                       mu0=mu0, mu1=mu1, mu2=mu2, sigma_rt=sigma_rt)
    return SSPATask(config, dsl, emission_params)
end

# ========================================================================
# Module Exports
# ========================================================================

# Types
export SSPATask, SSPAConfig, SSPAMemory
export SSPAObservation, SSPAStimulus, SSPAFeedback
export SSPAEmission

# DSL construction
export make_sspa_primitives, make_sspa_grammar, make_sspa_dsl

# Data utilities
export load_sspa_data, observations_from_trials, save_sspa_data

# Synthetic data generation
export generate_synthetic_sspa, generate_static_synthetic, generate_switching_synthetic

end # module SSPA
