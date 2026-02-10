"""
    interpreter.jl

Program interpreter and execution trace tracking for ProgramHMM.

This module implements pure, deterministic program execution with full tracing support.
All execution is bottom-up (recursive) over the program tree structure.

Key principles:
- PURE: No side effects, deterministic given inputs
- DETERMINISTIC: Same inputs always produce same outputs
- TRACEABLE: Full execution traces with intermediate values and step counts
- ERROR HANDLING: Graceful error messages with context

The execution model is designed to support:
- Forward decision making (program outputs decision)
- State update (program modifies data state for next trial)
- Likelihood computation via execution traces
"""

# ============================================================================
# Core Interpreter Functions
# ============================================================================

"""
    execute_node(node::ProgramNode, env::NamedTuple)::Any

Execute a program node bottom-up, recursively executing children first.

This is the core interpreter function: recursively evaluate all children,
then apply the primitive at this node to the child results.

# Arguments
- `node::ProgramNode`: The node to execute
- `env::NamedTuple`: Environment bindings (e.g., data state, random state)

# Returns
- `Any`: Output value from executing the primitive

# Throws
- `ExecutionError`: If primitive execution fails, wraps context

# Notes
- Execution is purely functional (no side effects)
- Deterministic given constant inputs
- Child order follows node.children indexing
"""
@inline function execute_node(node::ProgramNode, env::NamedTuple)::Any
    # Recursively execute all children first (bottom-up)
    child_outputs = Vector{Any}(undef, length(node.children))
    @inbounds for i in eachindex(node.children)
        child_outputs[i] = execute_node(node.children[i], env)
    end

    # Execute the primitive with child outputs as inputs
    try
        result = node.primitive.execute(child_outputs...; params=node.params, env=env)
        return result
    catch err
        # Wrap error with context
        error_msg = """
        Execution error in primitive '$(node.primitive.name)':
            Input types: $(node.primitive.input_types)
            Input values: $child_outputs
            Parameters: $(node.params)
            Error: $err
        """
        throw(ExecutionError(error_msg))
    end
end

"""
    execute_node_traced(node::ProgramNode, env::NamedTuple,
                        step_counter::Ref{Int},
                        intermediates::Dict{Symbol, Any})::Any

Execute a node with full tracing: step counting and intermediate value recording.

Identical to `execute_node` but also:
- Increments step counter after each primitive execution
- Records intermediate values with unique symbol keys
- Returns the output value

# Arguments
- `node::ProgramNode`: The node to execute
- `env::NamedTuple`: Environment bindings
- `step_counter::Ref{Int}`: Reference to mutable step counter (incremented)
- `intermediates::Dict{Symbol, Any}`: Mutable dict to store intermediate results

# Returns
- `Any`: Output value from the primitive

# Notes
- Step counter starts at 0 and increments after each primitive execution
- Intermediate keys follow pattern: `Symbol("step_N_primitivename")`
- This enables full visibility into execution flow and intermediate computation
"""
function execute_node_traced(node::ProgramNode,
                              env::NamedTuple,
                              step_counter::Ref{Int},
                              intermediates::Dict{Symbol, Any})::Any
    # Recursively execute all children with tracing
    child_outputs = Vector{Any}(undef, length(node.children))
    @inbounds for i in eachindex(node.children)
        child_outputs[i] = execute_node_traced(node.children[i], env, step_counter, intermediates)
    end

    # Execute the primitive
    try
        result = node.primitive.execute(child_outputs...; params=node.params, env=env)
    catch err
        error_msg = """
        Execution error in primitive '$(node.primitive.name)' at step $(step_counter[]):
            Input types: $(node.primitive.input_types)
            Input values: $child_outputs
            Parameters: $(node.params)
            Error: $err
        """
        throw(ExecutionError(error_msg))
    end

    # Record step and intermediate value
    step_counter[] += 1
    key = Symbol("step_$(step_counter[])_$(node.primitive.name)")
    intermediates[key] = result

    return result
end

# ============================================================================
# Program Execution API
# ============================================================================

"""
    execute_program(program::Program, stimulus::Any,
                    data_state::AbstractDataState;
                    trace::Bool=true)::Tuple{Any, ExecutionTrace}

Execute the decision component of a program.

Builds the execution environment from stimulus and data_state, then
executes the decision tree. Returns both the output and full execution trace.

# Arguments
- `program::Program`: The program to execute
- `stimulus::Any`: Trial stimulus (task-specific input)
- `data_state::AbstractDataState`: Current data state (read-only)
- `trace::Bool=true`: Whether to record full intermediate traces

# Returns
- `Tuple{Any, ExecutionTrace}`: Decision output and execution metadata

# Notes
- Decision tree execution is deterministic
- Data state is not modified (that's the update component's job)
- The environment is built from stimulus + data_state bindings
- Full traces enable likelihood computation in the emission model

# Example
```julia
output, trace = execute_program(program, stimulus, data_state)
likelihood = log_likelihood(task, observed_action, trace, stimulus, program)
```
"""
function execute_program(program::Program,
                         stimulus::Any,
                         data_state::AbstractDataState;
                         trace::Bool=true)::Tuple{Any, ExecutionTrace}
    # Build execution environment from stimulus and data state
    env = build_env(stimulus, data_state)

    if trace
        # Execute with full tracing
        step_counter = Ref(0)
        intermediates = Dict{Symbol, Any}()

        output = execute_node_traced(program.decision, env, step_counter, intermediates)

        return output, ExecutionTrace(output, step_counter[], intermediates)
    else
        # Execute without tracing (lighter weight)
        output = execute_node(program.decision, env)

        # Still return a trace with minimal info
        return output, ExecutionTrace(output, 1, Dict{Symbol, Any}())
    end
end

"""
    execute_decision(program::Program, env::NamedTuple;
                     trace::Bool=true)::Tuple{Any, ExecutionTrace}

Execute only the decision tree component with a provided environment.

Lower-level API that takes a pre-built environment. Useful when:
- You've already constructed the environment
- You want fine control over environment construction
- You're testing primitives in isolation

# Arguments
- `program::Program`: The program to execute
- `env::NamedTuple`: Pre-built execution environment
- `trace::Bool=true`: Whether to record intermediate traces

# Returns
- `Tuple{Any, ExecutionTrace}`: Decision output and execution trace

# Notes
- This is the core execution function that other functions build on
- Environment keys should match what primitives expect
- See `build_env` for standard environment structure
"""
function execute_decision(program::Program,
                          env::NamedTuple;
                          trace::Bool=true)::Tuple{Any, ExecutionTrace}
    if trace
        step_counter = Ref(0)
        intermediates = Dict{Symbol, Any}()

        output = execute_node_traced(program.decision, env, step_counter, intermediates)

        return output, ExecutionTrace(output, step_counter[], intermediates)
    else
        output = execute_node(program.decision, env)

        return output, ExecutionTrace(output, 1, Dict{Symbol, Any}())
    end
end

"""
    execute_update(program::Program,
                   data_state::AbstractDataState,
                   stimulus::Any,
                   feedback::Any)::AbstractDataState

Execute the update component to produce a new data state.

The update program takes stimulus and feedback, reads the current data_state
via the environment, and produces a modified version for the next trial.

Must be deterministic: same (data_state, stimulus, feedback) always produce
the same output.

# Arguments
- `program::Program`: The program containing the update tree
- `data_state::AbstractDataState`: Current data state (not modified)
- `stimulus::Any`: Trial stimulus (for context in update)
- `feedback::Any`: Trial feedback (reward, correction, etc.)

# Returns
- `AbstractDataState`: New data state for the next trial

# Notes
- This is deterministic: seed any RNG from parameters if needed
- The input data_state is never modified (functional update)
- Primitives in update may expect to read from current state via env
- If update returns a different type, type error will be caught

# Example
```julia
new_state = execute_update(program, current_state, stimulus, feedback)
```
"""
function execute_update(program::Program,
                        data_state::AbstractDataState,
                        stimulus::Any,
                        feedback::Any)::AbstractDataState
    # Build environment with stimulus, feedback, and data state
    env = build_env(stimulus, data_state, feedback=feedback)

    try
        # Execute update tree
        output = execute_node(program.update, env)

        # Type check: output should be a data state
        if !(output isa AbstractDataState)
            error("Update tree produced $(typeof(output)), expected AbstractDataState")
        end

        return output
    catch err
        if err isa ExecutionError
            rethrow()
        else
            error("""
            Error in update execution:
                Current state: $(typeof(data_state))
                Stimulus: $stimulus
                Feedback: $feedback
                Error: $err
            """)
        end
    end
end

# ============================================================================
# Environment Construction
# ============================================================================

"""
    build_env(stimulus::Any, data_state::AbstractDataState;
              feedback::Any=nothing, kwargs...)::NamedTuple

Construct the execution environment (NamedTuple) for program execution.

The environment provides task-specific bindings that primitives can access.
Standard keys include:
- `stimulus`: The trial stimulus
- `data_state`: Current data state (may be read or written via primitives)
- `feedback`: Trial feedback (only during update execution)

Task implementations may add custom keys via kwargs.

# Arguments
- `stimulus::Any`: Trial stimulus
- `data_state::AbstractDataState`: Current data state
- `feedback::Any=nothing`: Trial feedback (optional, used during update)
- `kwargs...`: Additional task-specific bindings

# Returns
- `NamedTuple`: Environment with all bindings

# Notes
- Environment is a flat NamedTuple for efficiency
- Primitives access values via `env.key` syntax
- This is the standard way tasks build execution environments
- Custom bindings are task-specific (e.g., RNG seed, task parameters)

# Example
```julia
# Standard environment
env = build_env(stimulus, data_state)

# With feedback (for update)
env = build_env(stimulus, data_state, feedback=reward)

# With custom bindings
env = build_env(stimulus, data_state, rng_seed=12345, temperature=0.5)
```
"""
@inline function build_env(stimulus::Any,
                           data_state::AbstractDataState;
                           feedback::Any=nothing,
                           kwargs...)
    # Build a NamedTuple from standard bindings + kwargs
    if feedback === nothing
        if isempty(kwargs)
            return (stimulus=stimulus, data_state=data_state)
        else
            base = (stimulus=stimulus, data_state=data_state)
            extra = NamedTuple{Tuple(keys(kwargs))}(values(kwargs))
            return merge(base, extra)
        end
    else
        if isempty(kwargs)
            return (stimulus=stimulus, data_state=data_state, feedback=feedback)
        else
            base = (stimulus=stimulus, data_state=data_state, feedback=feedback)
            extra = NamedTuple{Tuple(keys(kwargs))}(values(kwargs))
            return merge(base, extra)
        end
    end
end

# ============================================================================
# Error Types
# ============================================================================

"""
    ExecutionError <: Exception

Exception thrown during program execution with detailed context.

Wraps execution errors with information about:
- Which primitive failed
- What inputs it received
- What parameters were used
- The original error message
"""
struct ExecutionError <: Exception
    message::String
end

Base.show(io::IO, err::ExecutionError) = print(io, err.message)
