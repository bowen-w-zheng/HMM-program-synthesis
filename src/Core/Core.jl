"""
    Core

Core abstract types and interfaces for the ProgramHMM framework.

This module defines:
- Abstract base types for the three main extension points
- Concrete types for DSL, programs, and parameters
- Interface functions that task modules must implement

All task-specific implementations (e.g., ContextualBandit, VisualSearch)
provide concrete types implementing `AbstractTask`, `AbstractPrimitive`,
and `AbstractDataState`.

## Abstract Types

- `AbstractPrimitive`: Base type for DSL primitives
- `AbstractDataState`: Program-modifiable state structure
- `AbstractTask`: Task specification (main extension point)

## Core Concrete Types

- `DSLType`: Type in the DSL's type system
- `PrimitiveSpec`: Specification of a primitive operation
- `ProductionRule`: Typed grammar rule
- `ProgramNode`: Node in a program tree
- `Program`: Complete program (decision + update)
- `ExecutionTrace`: Execution metadata
- `SkeletonID`: Program structure fingerprint
- `GlobalParams`: Globally-inferred HMM parameters

## Interface Functions

Task modules must extend these functions:
- `get_dsl(task)`: Return the DSL
- `get_initial_data_state(task)`: Return initial state
- `get_emission_params(task)`: Return emission parameters
- `log_likelihood(task, obs, trace, stim, prog)`: Likelihood computation
- `task_name(task)`: Return task name
- `update_data_state(prog, state, stim, feedback)`: State update
"""
module Core

using Distributions
using Printf: @sprintf

# Load type definitions
include("types.jl")

# ============================================================================
# Exports
# ============================================================================

export AbstractPrimitive, AbstractDataState, AbstractTask
export DSLType, PrimitiveSpec, ProductionRule
export ProgramNode, Program
export ExecutionTrace, SkeletonID
export TransitionType, PERSIST, DRIFT, JUMP
export GlobalParams
export validate_global_params

# ============================================================================
# Interface Functions for Task Implementation
# ============================================================================

"""
    primitive_name(p::AbstractPrimitive)::Symbol

Return the symbolic name of the primitive.

# Arguments
- `p::AbstractPrimitive`: The primitive

# Returns
- `Symbol`: Name of the primitive

# Implementation Notes
This must uniquely identify the primitive within its DSL.
"""
function primitive_name end

"""
    input_types(p::AbstractPrimitive)::Tuple

Return the input type signature of the primitive.

# Arguments
- `p::AbstractPrimitive`: The primitive

# Returns
- `Tuple`: Tuple of input types

# Implementation Notes
The length of this tuple determines the arity of the primitive.
Empty tuple for 0-arity primitives (constants).
"""
function input_types end

"""
    output_type(p::AbstractPrimitive)::Type

Return the output type of the primitive.

# Arguments
- `p::AbstractPrimitive`: The primitive

# Returns
- `Type`: The output type
"""
function output_type end

"""
    n_params(p::AbstractPrimitive)::Int

Return the number of continuous parameters for the primitive.

# Arguments
- `p::AbstractPrimitive`: The primitive

# Returns
- `Int`: Number of parameters (≥ 0)

# Implementation Notes
If n_params(p) == 0, the primitive has no learnable parameters.
"""
function n_params end

"""
    param_priors(p::AbstractPrimitive)::Vector{<:Distributions.Distribution}

Return prior distributions for the primitive's continuous parameters.

# Arguments
- `p::AbstractPrimitive`: The primitive

# Returns
- `Vector{Distribution}`: Length must equal n_params(p)

# Implementation Notes
Each prior is used during parameter initialization and in PMCMC.
"""
function param_priors end

"""
    execute_primitive(p::AbstractPrimitive, inputs...; params::Vector{Float64}, env::Dict)::Any

Execute the primitive on given inputs.

# Arguments
- `p::AbstractPrimitive`: The primitive to execute
- `inputs...`: Input values (types checked by framework)
- `params::Vector{Float64}`: Continuous parameters (length = n_params(p))
- `env::Dict`: Environment (e.g., data state, random state)

# Returns
- `Any`: Output value (type checked by framework)

# Implementation Notes
Must be deterministic. Random behavior should use a seeded RNG from env.
Should validate or document input constraints.
"""
function execute_primitive end

"""
    get_dsl(task::AbstractTask)

Return the DSL specification for this task.

# Arguments
- `task::AbstractTask`: The task

# Returns
- DSL specification object with primitives and grammar

# Implementation Notes
The DSL must be consistent across all methods for the same task.
Should include all primitives used by that task.
"""
function get_dsl end

"""
    get_initial_data_state(task::AbstractTask)::AbstractDataState

Return the initial data state for the task.

# Arguments
- `task::AbstractTask`: The task

# Returns
- `AbstractDataState`: The initial state for a new trial sequence

# Implementation Notes
This is called at the start of each participant/run.
Must return a fresh state, not a singleton.
"""
function get_initial_data_state end

"""
    get_emission_params(task::AbstractTask)::NamedTuple

Return the emission model parameters for this task.

# Arguments
- `task::AbstractTask`: The task

# Returns
- `NamedTuple`: Task-specific parameters (e.g., (temperature=1.0,))

# Implementation Notes
These parameters are estimated alongside the global parameters.
Each task can define its own emission parameters.
"""
function get_emission_params end

"""
    log_likelihood(
        task::AbstractTask,
        observation::Any,
        exec_trace::ExecutionTrace,
        stimulus::Any,
        program::Program
    )::Float64

Compute the log-likelihood of an observation given program execution.

# Arguments
- `task::AbstractTask`: The task
- `observation::Any`: Observed output (e.g., action, response time)
- `exec_trace::ExecutionTrace`: Execution metadata from program
- `stimulus::Any`: Trial stimulus
- `program::Program`: Program that was executed

# Returns
- `Float64`: Log-likelihood P(observation | program output, task params)

# Implementation Notes
Should use global parameters stored in task context or passed separately.
Must return a real number (not NaN, not Inf).
Should validate that observation matches expected type.
"""
function log_likelihood end

"""
    task_name(task::AbstractTask)::Symbol

Return a symbolic name for the task.

# Arguments
- `task::AbstractTask`: The task

# Returns
- `Symbol`: Name like :contextual_bandit, :visual_search

# Implementation Notes
Used for logging, results files, and user-facing output.
Should be unique across all tasks in the experiment.
"""
function task_name end

"""
    update_data_state(
        program::Program,
        data_state::AbstractDataState,
        stimulus::Any,
        feedback::Any
    )::AbstractDataState

Apply the program's update component to the data state.

# Arguments
- `program::Program`: The program
- `data_state::AbstractDataState`: Current state
- `stimulus::Any`: Trial stimulus (context)
- `feedback::Any`: Trial feedback (reward, correction, etc.)

# Returns
- `AbstractDataState`: Updated state

# Implementation Notes
The update is deterministic: same inputs always produce same output.
This is called after each trial to modify the state for next trial.
The input `stimulus` and `feedback` provide context for the update.
The data_state parameter is not modified (updates are functional).
"""
function update_data_state end

# ============================================================================
# Exports for interface functions
# ============================================================================

export primitive_name, input_types, output_type, n_params, param_priors, execute_primitive
export get_dsl, get_initial_data_state, get_emission_params, log_likelihood, task_name
export update_data_state

end # module Core
