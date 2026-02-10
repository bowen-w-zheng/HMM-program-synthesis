"""
    IO

Input/Output module for the ProgramHMM framework.

Provides complete I/O functionality for:

## Data I/O
- `load_input_data()`: Load task data from JSON
- `save_results()`: Save inference results to JSON
- `save_config()`: Save configuration to JSON
- `load_config()`: Load configuration from JSON

## Program Serialization
- `program_to_dict()`: Convert program to JSON-compatible dict
- `node_to_dict()`: Convert program node to dict
- `dict_to_program()`: Reconstruct program from dict
- `dict_to_node()`: Reconstruct node from dict

## Posterior Summarization
- `posteriors_to_dict()`: Summarize particle filter posteriors

## Checkpointing
- `save_pf_state()`: Save PF state to JLD2
- `load_pf_state()`: Load PF state from JLD2

## Format Specifications

### Input Data Format

Expected JSON structure for task data:
```json
{
  "task": "SSPA",
  "subject_id": "s001",
  "task_config": {
    "n_cues": 4,
    "n_associates": 2
  },
  "trials": [
    {
      "trial": 1,
      "cue": 1,
      "associate": 1,
      "response": true,
      "correct": true,
      "rt": 0.45
    }
  ]
}
```

### Output Results Format

Results JSON includes:
- Metadata (task, subject, timestamp)
- Configuration used for inference
- PMCMC chain statistics (if run)
- Final posterior summaries
- Model comparison results (if provided)

### Program Serialization Format

Programs are serialized recursively:
```json
{
  "decision": {
    "primitive": "if_then_else",
    "params": [0.5],
    "children": [
      {...},
      {...}
    ]
  },
  "update": {...}
}
```

## Example Usage

```julia
using ProgramHMM

# Load input data
data = load_input_data("data.json")

# Run inference
config = default_inference_config()
# ... (run inference, get results) ...

# Save results
save_results(
    "results.json",
    :SSPA,
    "subject_001",
    config,
    pmcmc_state,
    pf_states,
    dsl
)

# Save and load checkpoints
save_pf_state("checkpoint.jld2", pf_state)
restored = load_pf_state("checkpoint.jld2")

# Save config for reproducibility
save_config("config.json", config)
restored_config = load_config("config.json")
```

## Design Philosophy

The I/O module follows these principles:

1. **Structured Formats**: JSON for human-readable results, JLD2 for binary checkpoints
2. **Lossless Serialization**: All information is preserved during I/O
3. **Schema Validation**: Checks for required fields and correct types
4. **Error Handling**: Comprehensive error messages for debugging
5. **Composability**: Serialization functions work independently

## Notes on Implementation

- Program reconstruction from JSON requires the DSL to look up primitives
- Large results can be memory-intensive; consider checkpointing for long runs
- JSON results are designed for downstream analysis in other tools
- JLD2 checkpoints preserve all state for inference resumption
"""
module IO

# ============================================================================
# Imports
# ============================================================================

using ..Core
using ..DSL
using ..Inference
using ..Analysis
using ..Config
using JSON3
using JLD2
using Dates: now
using LogExpFunctions: logsumexp

# Import required functions from other modules
using ..DSL: skeleton_id, program_to_string
using ..Inference: effective_sample_size

# ============================================================================
# Include Implementation Files
# ============================================================================

include("json_io.jl")

# ============================================================================
# Exports
# ============================================================================

# Program serialization
export program_to_dict, node_to_dict
export dict_to_program, dict_to_node
export posteriors_to_dict

# Results I/O
export save_results, load_input_data
export save_config, load_config

# Checkpointing
export save_pf_state, load_pf_state

end # module IO
