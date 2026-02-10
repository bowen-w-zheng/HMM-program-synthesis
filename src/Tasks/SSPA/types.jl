# ============================================================================
# SSPA Task-Specific Types
# Semantic types for the Successive Same-Different Paired Associate task
# ============================================================================

"""
    SSPA_CueID

DSL type for cue identities. Values are 1..n_cues.
"""
const SSPA_CueID = DSLType(:CueID, Int)

"""
    SSPA_AssocID

DSL type for associate identities. Values are 1..n_associates.
"""
const SSPA_AssocID = DSLType(:AssocID, Int)

"""
    SSPA_Val

DSL type for continuous values in [0, 1].
"""
const SSPA_Val = DSLType(:Val, Float64)

"""
    SSPA_Decision

DSL type for binary decisions (go/no-go).
"""
const SSPA_Decision = DSLType(:Decision, Bool)

"""
    SSPA_Memory

DSL type for associative memory matrix.
"""
const SSPA_Memory = DSLType(:Memory, Matrix{Float64})

"""
    SSPAMemory <: AbstractDataState

Associative memory matrix M ∈ ℝ^{n_cues × n_associates}.

Each entry M[c,a] represents the strength of association between cue c
and associate a. Updated via delta-rule or Hebbian learning.
"""
mutable struct SSPAMemory <: AbstractDataState
    M::Matrix{Float64}
end

"""
    Base.copy(m::SSPAMemory)::SSPAMemory

Create a deep copy of the memory state.
"""
function Base.copy(m::SSPAMemory)
    SSPAMemory(copy(m.M))
end

"""
    SSPAObservation

Trial observation data.

# Fields
- `cue::Int`: Cue identity (1..n_cues)
- `associate::Int`: Associate identity (1..n_associates)
- `response::Bool`: Go (true) or no-go (false)
- `correct::Bool`: Whether response was correct for the stimulus
- `rt::Float64`: Reaction time in seconds
"""
struct SSPAObservation
    cue::Int
    associate::Int
    response::Bool
    correct::Bool
    rt::Float64
end

"""
    SSPAStimulus

Trial stimulus presented to the model.

# Fields
- `cue::Int`: Presented cue identity
- `associate::Int`: Presented associate identity
- `is_target::Bool`: Whether this cue-associate pair is a target (correct)
"""
struct SSPAStimulus
    cue::Int
    associate::Int
    is_target::Bool
end

"""
    SSPAFeedback

Feedback provided after each trial.

# Fields
- `correct::Bool`: Whether the trial was correct
- `cue::Int`: The cue from the trial
- `associate::Int`: The associate from the trial
- `is_target::Bool`: Whether the pair was a target
"""
struct SSPAFeedback
    correct::Bool
    cue::Int
    associate::Int
    is_target::Bool
end

"""
    SSPAConfig

Configuration for the SSPA task.

# Fields
- `n_cues::Int`: Number of distinct cues
- `n_associates::Int`: Number of distinct associates
- `true_mapping::Vector{Tuple{Int,Int}}`: List of (cue, correct_associate) pairs
"""
struct SSPAConfig
    n_cues::Int
    n_associates::Int
    true_mapping::Vector{Tuple{Int,Int}}
end

"""
    SSPATask <: AbstractTask

The SSPA paired associate learning task.

# Fields
- `config::SSPAConfig`: Task configuration
- `dsl::DSLSpec`: Domain-specific language specification
- `emission_params::NamedTuple`: Emission model parameters
"""
struct SSPATask <: AbstractTask
    config::SSPAConfig
    dsl::DSLSpec
    emission_params::NamedTuple{(:beta_lapse, :beta_resp, :mu0, :mu1, :mu2, :sigma_rt),
                                 NTuple{6, Float64}}
end
