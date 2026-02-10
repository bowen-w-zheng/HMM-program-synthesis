# ============================================================================
# ProgramHMM Core Types
# Abstract types and interfaces for the Program-HMM framework.
# All task-specific components implement these interfaces.
# ============================================================================

"""
    AbstractPrimitive

Base type for all DSL primitives. A primitive is an atomic operation in the
domain-specific language.

Required interface:
- `primitive_name(p)::Symbol`
- `input_types(p)::Tuple`
- `output_type(p)::Type`
- `n_params(p)::Int`
- `param_priors(p)::Vector{Distribution}`
- `execute_primitive(p, inputs...; params, env)::Any`
"""
abstract type AbstractPrimitive end

"""
    AbstractDataState

The data structure that programs read from and write to across trials.
Examples: associative memory matrix, Q-table, belief state.

Required interface:
- `Base.copy(ds::AbstractDataState)::AbstractDataState`
"""
abstract type AbstractDataState end

"""
    AbstractTask

Defines everything task-specific. This is the main extension point.

Required interface:
- `get_dsl(task)::DSL`
- `get_initial_data_state(task)::AbstractDataState`
- `get_emission_params(task)::NamedTuple`
- `log_likelihood(task, observation, exec_trace, stimulus, program)::Float64`
- `task_name(task)::Symbol`
"""
abstract type AbstractTask end

"""
    DSLType

A semantic type in the DSL's type system. No polymorphism, no dependent types.

# Fields
- `name::Symbol`: Symbolic name of the type (e.g., `:real`, `:int`, `:vector`)
- `julia_type::Type`: The Julia type this maps to
"""
struct DSLType
    name::Symbol
    julia_type::Type
end

Base.:(==)(a::DSLType, b::DSLType) = a.name == b.name
Base.hash(a::DSLType, h::UInt) = hash(a.name, hash(:DSLType, h))

function Base.show(io::IO, t::DSLType)
    print(io, t.name)
end

"""
    PrimitiveSpec

Static specification of a primitive: its name, type signature, and parameter info.

# Fields
- `name::Symbol`: Unique name of the primitive
- `input_types::Vector{DSLType}`: Types of input arguments
- `output_type::DSLType`: Type of the output value
- `n_params::Int`: Number of continuous parameters this primitive has
- `param_priors::Vector`: Vector of Distribution objects for parameter priors
- `execute::Function`: Callable with signature `(inputs...; params, env) -> output`
"""
struct PrimitiveSpec
    name::Symbol
    input_types::Vector{DSLType}
    output_type::DSLType
    n_params::Int
    param_priors::Vector
    execute::Function
end

Base.:(==)(a::PrimitiveSpec, b::PrimitiveSpec) = a.name == b.name
Base.hash(a::PrimitiveSpec, h::UInt) = hash(a.name, hash(:PrimitiveSpec, h))

function Base.show(io::IO, p::PrimitiveSpec)
    print(io, p.name)
end

"""
    ProductionRule

A typed production rule in the PCFG grammar.

# Fields
- `lhs::DSLType`: Left-hand side nonterminal (return type)
- `primitive::PrimitiveSpec`: Which primitive to apply
- `rhs::Vector{DSLType}`: Types of children (arguments)
- `log_prob::Float64`: Log probability of this rule
"""
struct ProductionRule
    lhs::DSLType
    primitive::PrimitiveSpec
    rhs::Vector{DSLType}
    log_prob::Float64
end

"""
    ProgramNode

A node in the program tree. Programs are trees of primitives with
continuous parameters and child subtrees.

# Fields
- `primitive::PrimitiveSpec`: The primitive at this node
- `params::Vector{Float64}`: Continuous parameters for this primitive
- `children::Vector{ProgramNode}`: Child subtrees (arguments)
"""
mutable struct ProgramNode
    primitive::PrimitiveSpec
    params::Vector{Float64}
    children::Vector{ProgramNode}
end

# Deep copy support
function Base.copy(node::ProgramNode)::ProgramNode
    ProgramNode(
        node.primitive,
        copy(node.params),
        [copy(c) for c in node.children]
    )
end

function Base.deepcopy_internal(node::ProgramNode, dict::IdDict)::ProgramNode
    if haskey(dict, node)
        return dict[node]::ProgramNode
    end
    new_node = ProgramNode(
        node.primitive,
        copy(node.params),
        ProgramNode[deepcopy_internal(c, dict) for c in node.children]
    )
    dict[node] = new_node
    return new_node
end

# Equality and hashing for use in collections
function Base.:(==)(a::ProgramNode, b::ProgramNode)::Bool
    (a.primitive == b.primitive &&
     a.params == b.params &&
     length(a.children) == length(b.children) &&
     all(a.children[i] == b.children[i] for i in eachindex(a.children)))
end

function Base.hash(node::ProgramNode, h::UInt)::UInt
    h = hash(node.primitive, h)
    h = hash(node.params, h)
    for c in node.children
        h = hash(c, h)
    end
    return h
end

function Base.show(io::IO, node::ProgramNode)
    print(io, "ProgramNode($(node.primitive), $(length(node.children)) children)")
end

"""
    Program

A complete program consisting of a decision component and an update component.
Both are trees over the same DSL.

# Fields
- `decision::ProgramNode`: What to do on this trial (environment action)
- `update::ProgramNode`: How to modify data state after feedback

## Invariants
- Both trees must be well-typed with respect to the DSL
- `decision` output type should match task's decision type
- `update` input/output types should match data state operations
"""
struct Program
    decision::ProgramNode
    update::ProgramNode
end

function Base.copy(p::Program)::Program
    Program(copy(p.decision), copy(p.update))
end

function Base.:(==)(a::Program, b::Program)::Bool
    a.decision == b.decision && a.update == b.update
end

function Base.hash(a::Program, h::UInt)::UInt
    hash(a.update, hash(a.decision, h))
end

function Base.show(io::IO, p::Program)
    print(io, "Program(decision=$(p.decision.primitive), update=$(p.update.primitive))")
end

"""
    ExecutionTrace

Metadata from program execution, needed by the emission model.

# Fields
- `output::Any`: Final output value from program execution
- `n_steps::Int`: Number of primitive evaluations performed
- `intermediate_values::Dict{Symbol, Any}`: Named intermediate results from execution
"""
struct ExecutionTrace
    output::Any
    n_steps::Int
    intermediate_values::Dict{Symbol, Any}
end

function Base.show(io::IO, et::ExecutionTrace)
    print(io, "ExecutionTrace(output=$(typeof(et.output)), n_steps=$(et.n_steps))")
end

"""
    SkeletonID

Unique structural identity of a program (ignoring continuous parameters).
Two programs with the same skeleton have the same tree structure and
the same primitives at each node, but may differ in parameter values.

# Fields
- `hash::UInt64`: Hash of the program skeleton structure
"""
struct SkeletonID
    hash::UInt64
end

Base.:(==)(a::SkeletonID, b::SkeletonID)::Bool = a.hash == b.hash
Base.hash(a::SkeletonID, h::UInt)::UInt = hash(a.hash, h)

function Base.show(io::IO, sk::SkeletonID)
    print(io, "SkeletonID(0x$(string(sk.hash, base=16)))")
end

"""
    TransitionType

Enumeration of the three transition modes in the program HMM.

- `PERSIST`: Program remains unchanged
- `DRIFT`: Program parameters undergo small perturbations
- `JUMP`: Program is completely replaced with a new sample
"""
@enum TransitionType begin
    PERSIST = 0
    DRIFT = 1
    JUMP = 2
end

function Base.show(io::IO, tt::TransitionType)
    print(io, String(tt))
end

"""
    GlobalParams

Global parameters inferred by PMCMC.

# Fields
- `epsilon::Float64`: P(program change) ∈ (0, 1)
- `gamma::Float64`: P(jump | change) ∈ (0, 1)
- `sigma_drift::Float64`: Drift perturbation scale (std dev)
- `emission_params::NamedTuple`: Task-specific emission model parameters

## Constraints
- 0 < epsilon < 1
- 0 < gamma < 1
- sigma_drift > 0
"""
struct GlobalParams
    epsilon::Float64
    gamma::Float64
    sigma_drift::Float64
    emission_params::NamedTuple
end

function Base.show(io::IO, gp::GlobalParams)
    eps_str = @sprintf "%.4f" gp.epsilon
    gam_str = @sprintf "%.4f" gp.gamma
    sig_str = @sprintf "%.4f" gp.sigma_drift
    print(io, "GlobalParams(ε=$eps_str, γ=$gam_str, σ=$sig_str)")
end

"""
    validate_global_params(gp::GlobalParams)::Bool

Validate that global parameters satisfy required constraints.

Returns `true` if valid, raises an error otherwise.
"""
function validate_global_params(gp::GlobalParams)::Bool
    @assert 0 < gp.epsilon < 1 "epsilon must be in (0, 1), got $(gp.epsilon)"
    @assert 0 < gp.gamma < 1 "gamma must be in (0, 1), got $(gp.gamma)"
    @assert gp.sigma_drift > 0 "sigma_drift must be positive, got $(gp.sigma_drift)"
    return true
end
