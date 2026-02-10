"""
    Execution

Program interpreter and execution trace tracking module.

This module implements the execution engine for ProgramHMM programs. Key features:

## Core Execution

The module provides pure, deterministic execution of program trees:
- `execute_node`: Bottom-up recursive evaluation of a single node
- `execute_node_traced`: Same, but with step counting and intermediate recording
- `execute_program`: Execute decision component with full API
- `execute_decision`: Execute decision tree with pre-built environment
- `execute_update`: Execute update component to produce new data state

## Execution Model

Programs are trees of primitives. Execution is:
1. **Bottom-up**: Recursively evaluate children first
2. **Pure**: No side effects, deterministic given inputs
3. **Traceable**: Full execution traces with step counts and intermediate values
4. **Composable**: Programs can be nested arbitrarily

## Environment Construction

The `build_env` function constructs the NamedTuple environment that primitives access:
- Standard keys: `stimulus`, `data_state`, `feedback`
- Custom keys: Task-specific bindings (RNG, parameters, etc.)

Tasks extend execution by:
1. Defining custom primitives with `execute` methods
2. Creating specialized data states
3. Adding custom environment bindings in `build_env` calls

## Error Handling

Execution errors are caught and wrapped with context:
- Which primitive failed
- What inputs it received
- What parameters were used
- The original error message

## Type Safety

The module respects Julia's type system:
- Primitive outputs are type-checked by framework
- Update component must return AbstractDataState
- Environment values are passed via NamedTuple (efficient, typed)

## Examples

Basic decision execution:
```julia
program = Program(decision_tree, update_tree)
stimulus = Dict(:context => [1.0, 2.0, 3.0])
state = get_initial_data_state(task)

decision, trace = execute_program(program, stimulus, state)
```

Custom environment with task-specific bindings:
```julia
env = build_env(stimulus, state, temperature=0.1, rng_seed=42)
decision, trace = execute_decision(program, env)
```

State update:
```julia
new_state = execute_update(program, state, stimulus, feedback=reward)
```

Accessing intermediate values:
```julia
_, trace = execute_program(program, stimulus, state)
intermediates = trace.intermediate_values
# Keys like `:step_1_primitive_name`, `:step_2_primitive_name`, ...
```

## Performance Notes

- `execute_node` is inlined for hot paths
- NamedTuple environment is heap-allocated once, then stack-passed
- Traced execution has ~1.5x overhead vs non-traced (only when trace=true)
- No allocations in inner loop if primitives are allocation-free

## Integration with Other Modules

### Core Module
- Uses `ProgramNode`, `Program`, `ExecutionTrace` types
- Calls `execute_primitive` on primitives

### Emission Module
- `ExecutionTrace` provides intermediate values for likelihood computation
- Task-specific likelihood functions access trace metadata

### DSL Module
- Primitives are defined in DSL specifications
- Grammar and type-checking happen before execution

### Inference Module
- Program sampling calls `execute_program` for each sampled program
- Execution traces feed into PMCMC likelihood

See `Core.jl` for abstract interfaces and types.
"""
module Execution

using ..Core

# ============================================================================
# Imports
# ============================================================================

# No external imports needed - we use Core types and Julia base

# ============================================================================
# Include Implementation Files
# ============================================================================

include("interpreter.jl")

# ============================================================================
# Exports
# ============================================================================

# Core execution functions
export execute_node, execute_node_traced
export execute_program, execute_decision, execute_update

# Environment construction
export build_env

# Error type
export ExecutionError

# ============================================================================
# Module Documentation / Examples
# ============================================================================

"""
    example_execution()

Example of basic program execution (for testing and documentation).

This would typically be in a separate examples directory, shown here for clarity.

```julia
# Create a simple program tree
leaf_node = ProgramNode(
    leaf_primitive,        # A 0-arity constant primitive
    Float64[],             # No parameters
    ProgramNode[]          # No children
)

inner_node = ProgramNode(
    inner_primitive,       # A binary primitive
    [0.5],                 # One parameter
    [leaf_node, leaf_node] # Two children
)

program = Program(inner_node, leaf_node)

# Create stimulus and state
stimulus = Dict(:context => 1.0)
state = get_initial_data_state(task)

# Execute
decision_output, trace = execute_program(program, stimulus, state)

# Examine trace
@show trace.output
@show trace.n_steps
@show trace.intermediate_values

# Update state for next trial
new_state = execute_update(program, state, stimulus, feedback=reward)
```
"""
function example_execution end

end # module Execution
