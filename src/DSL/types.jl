"""
    DSLSpec

A complete domain-specific language specification: primitives + typed grammar.

A DSL is the entire specification needed to generate and reason about programs
for a particular task domain.

# Fields
- `name::Symbol`: Identifier for this DSL (e.g., :contextual_bandit)
- `types::Vector{DSLType}`: All types available in this DSL
- `primitives::Vector{PrimitiveSpec}`: All primitives available in this DSL
- `grammar::Grammar`: Probabilistic context-free grammar over typed programs
- `decision_root::DSLType`: Root type for decision tree programs
- `update_root::DSLType`: Root type for update tree programs

# Invariants
- All primitives use types from `types`
- All grammar rules reference primitives from `primitives`
- `decision_root` and `update_root` must be in `types`
- Grammar must be valid (probabilities sum to 1 per nonterminal)
"""
struct DSLSpec
    name::Symbol
    types::Vector{DSLType}
    primitives::Vector{PrimitiveSpec}
    grammar::Grammar
    decision_root::DSLType
    update_root::DSLType
end

function Base.show(io::IO, dsl::DSLSpec)
    print(io, "DSLSpec(name=$(dsl.name), $(length(dsl.types)) types, $(length(dsl.primitives)) primitives)")
end
