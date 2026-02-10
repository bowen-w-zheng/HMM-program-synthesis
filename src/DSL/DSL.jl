"""
    DSL

Domain-Specific Language (DSL) module for the ProgramHMM framework.

This module provides the complete system for defining and reasoning about
domain-specific languages (DSLs) composed of primitives and typed grammars.

## Types

- `DSLSpec`: Complete DSL specification (primitives + grammar)
- `Grammar`: Probabilistic context-free grammar (PCFG)

## Grammar Operations

- `Grammar(rules; max_depth)`: Construct and validate a PCFG
- `sample_program_node(grammar, root_type, rng)`: Sample from the prior
- `sample_program(grammar, decision_root, update_root, rng)`: Sample complete program
- `log_prior(node, grammar)`: Evaluate PCFG likelihood of a tree
- `log_prior(program, grammar)`: Evaluate PCFG likelihood of complete program

## Program Space Operations

- `skeleton_id(node)`: Hash of tree structure (ignoring parameters)
- `skeleton_id(program)`: Hash of complete program structure
- `tree_edit_distance(a, b)`: Structural distance between trees
- `enumerate_nodes(node)`: DFS enumeration of tree nodes
- `count_nodes(node)`: Total number of nodes in tree
- `subtree_replace(node, idx, new_subtree)`: Structural mutation
- `point_mutate(node, idx, new_primitive, rng)`: Primitive substitution
- `perturb_params(node, sigma, rng)`: Parameter perturbation
- `compatible_primitives(node, primitives)`: Type-compatible replacements

## Exhaustive Enumeration

- `enumerate_programs(grammar, root_type; max_depth)`: All programs up to depth
- `enumerate_programs(dsl; max_depth)`: All complete programs

## Utilities

- `node_output_type(node)`: Get the output type of a node
- `program_to_string(node)`: Human-readable tree representation
- `program_to_string(program)`: Human-readable complete program
- `log_param_prior(node)`: Parameter prior density
- `log_param_prior(program)`: Parameter prior density for complete program

## Key Design Principles

1. **Type Safety**: All programs are typed and must satisfy the PCFG grammar
2. **Determinism**: All operations are deterministic given inputs (except sampling)
3. **Immutability**: All tree operations create new trees, don't modify originals
4. **PCFG Validation**: Grammar construction validates that rule probabilities sum to 1
5. **Practical Termination**: max_depth ensures finite trees; terminal rules required
"""
module DSL

using ..Core
using Random
using Distributions
using LogExpFunctions: logsumexp
using StatsBase: sample, Weights

# Type definitions
include("types.jl")

# Grammar: PCFG and sampling
include("grammar.jl")

# Program space operations
include("programs.jl")

# ============================================================================
# Exports
# ============================================================================

export DSLSpec
export Grammar
export sample_program_node, sample_program
export log_prior
export skeleton_id, tree_edit_distance
export enumerate_nodes, count_nodes
export subtree_replace, point_mutate, perturb_params
export compatible_primitives
export enumerate_programs
export node_output_type, program_to_string
export log_param_prior

# ============================================================================
# Convenience wrapper for sampling programs from a DSLSpec
# ============================================================================

"""
    sample_program(dsl::DSLSpec, rng::Random.AbstractRNG)::Program

Convenience wrapper that samples a complete program from a DSLSpec.

Extracts the grammar and root types from the DSL and samples both decision
and update components.

# Arguments
- `dsl::DSLSpec`: The domain-specific language
- `rng::Random.AbstractRNG`: Random number generator

# Returns
- `Program`: A complete program with both decision and update components
"""
function sample_program(dsl::DSLSpec, rng::Random.AbstractRNG)::Program
    return sample_program(dsl.grammar, dsl.decision_root, dsl.update_root, rng)
end

end # module DSL
