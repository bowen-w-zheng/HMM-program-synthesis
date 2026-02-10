# ============================================================================
# Tasks Module
# Wrapper for all task implementations
# ============================================================================

"""
    Tasks

Namespace for all task implementations in ProgramHMM.

This module provides access to domain-specific task implementations:
- `SSPA`: Successive Same-Different Paired Associate learning task

Each task module implements the `AbstractTask` interface and provides:
- Type-specific DSL with primitives and grammar
- Emission models for behavioral data
- Data loading and synthetic generation utilities

## Usage

```julia
using ProgramHMM.Tasks

# Access SSPA task implementation
task = SSPA.SSPATask()
dsl = get_dsl(task)
program = sample_program(dsl, rng)
```

## Extending with New Tasks

To add a new task:

1. Create directory: `src/Tasks/<TaskName>/<TaskName>.jl`
2. Implement `AbstractTask` interface
3. Export from this module

See `SSPA/` for a complete reference implementation.
"""
module Tasks

# Task implementations
include("SSPA/SSPA.jl")

# Export submodules
export SSPA

end # module Tasks
