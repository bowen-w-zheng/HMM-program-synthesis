# ============================================================================
# SSPA Primitives
# Core operations for associative learning and decision making
# ============================================================================

# Helper to safely get a field from a NamedTuple env with a default
function _env_get(env::NamedTuple, key::Symbol, default)
    return hasproperty(env, key) ? getproperty(env, key) : default
end

"""
    make_sspa_primitives(config::SSPAConfig)::Vector{PrimitiveSpec}

Construct all SSPA primitives for the given configuration.

Returns primitives for:
- Memory operations (LOOKUP, COMPARE)
- Value construction (UNIFORM, INTEGRATE)
- Decision making (THRESHOLD, WTA, GUESS)
- Learning (DELTA_RULE, HEBBIAN, NO_UPDATE)
- Environment access (ENV_CUE, ENV_ASSOC, ENV_MEMORY, ENV_FEEDBACK)
"""
function make_sspa_primitives(config::SSPAConfig)::Vector{PrimitiveSpec}
    primitives = PrimitiveSpec[]

    # ========================================================================
    # Memory Access Primitives
    # ========================================================================

    # LOOKUP: M[cue, assoc]
    push!(primitives, PrimitiveSpec(
        :LOOKUP,
        [SSPA_CueID, SSPA_AssocID, SSPA_Memory],
        SSPA_Val,
        0,
        [],
        function(cue::Any, assoc::Any, memory::Any; params=Float64[], env=NamedTuple())
            M = memory isa SSPAMemory ? memory.M : memory
            c = Int(round(cue))
            a = Int(round(assoc))
            c = clamp(c, 1, size(M, 1))
            a = clamp(a, 1, size(M, 2))
            return Float64(M[c, a])
        end
    ))

    # COMPARE: M[cue, assoc] / sum(M[cue, :])
    # Returns normalized association strength
    push!(primitives, PrimitiveSpec(
        :COMPARE,
        [SSPA_CueID, SSPA_AssocID, SSPA_Memory],
        SSPA_Val,
        0,
        [],
        function(cue::Any, assoc::Any, memory::Any; params=Float64[], env=NamedTuple())
            M = memory isa SSPAMemory ? memory.M : memory
            c = Int(round(cue))
            a = Int(round(assoc))
            c = clamp(c, 1, size(M, 1))
            a = clamp(a, 1, size(M, 2))
            row_sum = sum(M[c, :])
            if row_sum <= 0.0
                return 0.5  # Default when no strength
            end
            return Float64(M[c, a] / row_sum)
        end
    ))

    # ========================================================================
    # Value Construction Primitives
    # ========================================================================

    # UNIFORM: Returns 0.5
    push!(primitives, PrimitiveSpec(
        :UNIFORM,
        [],
        SSPA_Val,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            return 0.5
        end
    ))

    # INTEGRATE: alpha*v1 + (1-alpha)*v2
    # Parameter: alpha (learning rate) in [0, 1]
    push!(primitives, PrimitiveSpec(
        :INTEGRATE,
        [SSPA_Val, SSPA_Val],
        SSPA_Val,
        1,
        [Distributions.Uniform(0.0, 1.0)],
        function(v1::Any, v2::Any; params=Float64[], env=NamedTuple())
            alpha = length(params) > 0 ? clamp(params[1], 0.0, 1.0) : 0.5
            return Float64(alpha * v1 + (1.0 - alpha) * v2)
        end
    ))

    # ========================================================================
    # Decision Primitives
    # ========================================================================

    # THRESHOLD: v > theta
    # Parameter: theta (threshold) in [0, 1]
    push!(primitives, PrimitiveSpec(
        :THRESHOLD,
        [SSPA_Val],
        SSPA_Decision,
        1,
        [Distributions.Uniform(0.0, 1.0)],
        function(v::Any; params=Float64[], env=NamedTuple())
            theta = length(params) > 0 ? clamp(params[1], 0.0, 1.0) : 0.5
            return v > theta
        end
    ))

    # WTA: Winner-take-all via softmax
    # Parameter: beta (temperature/inverse-temperature) > 0
    # Returns true if v1 > v2 (softmax comparison)
    push!(primitives, PrimitiveSpec(
        :WTA,
        [SSPA_Val, SSPA_Val],
        SSPA_Decision,
        1,
        [Distributions.Exponential(1.0)],  # beta > 0
        function(v1::Any, v2::Any; params=Float64[], env=NamedTuple())
            beta = length(params) > 0 ? max(0.1, params[1]) : 1.0
            # Softmax: P(choose v1) = exp(beta*v1) / (exp(beta*v1) + exp(beta*v2))
            # True if v1 is greater with softmax weighting
            diff = beta * (v1 - v2)
            if diff > 100.0  # Numerical stability
                return true
            elseif diff < -100.0
                return false
            else
                return rand() < 1.0 / (1.0 + exp(-diff))
            end
        end
    ))

    # GUESS: Always returns true (randomness comes from emission)
    push!(primitives, PrimitiveSpec(
        :GUESS,
        [],
        SSPA_Decision,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            return true
        end
    ))

    # ========================================================================
    # Learning Primitives
    # ========================================================================

    # DELTA_RULE: M[c,a] += eta*(target - M[c,a])
    # Parameter: eta (learning rate) in [0, 1]
    push!(primitives, PrimitiveSpec(
        :DELTA_RULE,
        [SSPA_Memory, SSPA_CueID, SSPA_AssocID, SSPA_Decision],
        SSPA_Memory,
        1,
        [Distributions.Uniform(0.0, 1.0)],
        function(memory::Any, cue::Any, assoc::Any, correct::Any; params=Float64[], env=NamedTuple())
            M = memory isa SSPAMemory ? copy(memory.M) : copy(memory)
            eta = length(params) > 0 ? clamp(params[1], 0.0, 1.0) : 0.1
            c = Int(round(cue))
            a = Int(round(assoc))
            c = clamp(c, 1, size(M, 1))
            a = clamp(a, 1, size(M, 2))
            target = Float64(correct ? 1.0 : 0.0)
            M[c, a] += eta * (target - M[c, a])
            return SSPAMemory(M)
        end
    ))

    # HEBBIAN: M[c,a] += eta*(correct ? 1 : 0)
    # Parameter: eta (learning rate) in [0, 1]
    push!(primitives, PrimitiveSpec(
        :HEBBIAN,
        [SSPA_Memory, SSPA_CueID, SSPA_AssocID, SSPA_Decision],
        SSPA_Memory,
        1,
        [Distributions.Uniform(0.0, 1.0)],
        function(memory::Any, cue::Any, assoc::Any, correct::Any; params=Float64[], env=NamedTuple())
            M = memory isa SSPAMemory ? copy(memory.M) : copy(memory)
            eta = length(params) > 0 ? clamp(params[1], 0.0, 1.0) : 0.1
            c = Int(round(cue))
            a = Int(round(assoc))
            c = clamp(c, 1, size(M, 1))
            a = clamp(a, 1, size(M, 2))
            increment = Float64(correct ? 1.0 : 0.0)
            M[c, a] += eta * increment
            return SSPAMemory(M)
        end
    ))

    # NO_UPDATE: Identity function
    push!(primitives, PrimitiveSpec(
        :NO_UPDATE,
        [SSPA_Memory],
        SSPA_Memory,
        0,
        [],
        function(memory::Any; params=Float64[], env=NamedTuple())
            return memory isa SSPAMemory ? copy(memory) : SSPAMemory(copy(memory))
        end
    ))

    # ========================================================================
    # Environment Access Primitives
    # ========================================================================

    # ENV_CUE: () -> CueID
    # Reads the current cue from the environment
    push!(primitives, PrimitiveSpec(
        :ENV_CUE,
        [],
        SSPA_CueID,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            # Try direct :cue key (from update env), then stimulus.cue (from decision env)
            if hasproperty(env, :cue)
                return Int(env.cue)
            elseif hasproperty(env, :stimulus) && hasproperty(env.stimulus, :cue)
                return Int(env.stimulus.cue)
            else
                return 1
            end
        end
    ))

    # ENV_ASSOC: () -> AssocID
    # Reads the current associate from the environment
    push!(primitives, PrimitiveSpec(
        :ENV_ASSOC,
        [],
        SSPA_AssocID,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            if hasproperty(env, :associate)
                return Int(env.associate)
            elseif hasproperty(env, :stimulus) && hasproperty(env.stimulus, :associate)
                return Int(env.stimulus.associate)
            else
                return 1
            end
        end
    ))

    # ENV_MEMORY: () -> Memory
    # Reads the current memory state from the environment
    push!(primitives, PrimitiveSpec(
        :ENV_MEMORY,
        [],
        SSPA_Memory,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            state = _env_get(env, :data_state, SSPAMemory(zeros(1, 1)))
            return state isa SSPAMemory ? state : SSPAMemory(state)
        end
    ))

    # ENV_FEEDBACK: () -> Decision (Bool)
    # Reads the feedback signal (whether correct)
    push!(primitives, PrimitiveSpec(
        :ENV_FEEDBACK,
        [],
        SSPA_Decision,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            return Bool(_env_get(env, :feedback, false))
        end
    ))

    return primitives
end
