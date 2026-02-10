# ============================================================================
# SSPA Grammar
# Typed probabilistic context-free grammar (PCFG) for SSPA programs
# ============================================================================

"""
    make_sspa_grammar(primitives::Vector{PrimitiveSpec}, config::SSPAConfig)::Grammar

Construct the PCFG for SSPA programs.

The grammar defines:
- **Decision rules**: How to construct a binary go/no-go response
- **Value rules**: How to compute confidence values
- **Update rules**: How to learn from feedback

All log probabilities are normalized to sum to log(1) = 0.
"""
function make_sspa_grammar(primitives::Vector{PrimitiveSpec}, config::SSPAConfig)::Grammar
    rules = ProductionRule[]

    # ========================================================================
    # Decision Rules (Decision -> ...)
    # ========================================================================

    # Raw log probabilities (will be normalized)
    decision_probs = Dict(
        :GUESS => -2.0,      # 0.135 prob
        :THRESHOLD => -0.5,  # 0.606 prob
        :WTA => -1.0         # 0.259 prob
    )

    # Normalize to sum to log(1)
    log_probs_vals = collect(values(decision_probs))
    log_sum = logsumexp(log_probs_vals)
    decision_probs = Dict(k => v - log_sum for (k, v) in decision_probs)

    # GUESS() -> Decision
    guess_prim = first(filter(p -> p.name == :GUESS, primitives))
    push!(rules, ProductionRule(
        SSPA_Decision,
        guess_prim,
        DSLType[],
        decision_probs[:GUESS]
    ))

    # THRESHOLD(Val) -> Decision
    threshold_prim = first(filter(p -> p.name == :THRESHOLD, primitives))
    push!(rules, ProductionRule(
        SSPA_Decision,
        threshold_prim,
        [SSPA_Val],
        decision_probs[:THRESHOLD]
    ))

    # WTA(Val, Val) -> Decision
    wta_prim = first(filter(p -> p.name == :WTA, primitives))
    push!(rules, ProductionRule(
        SSPA_Decision,
        wta_prim,
        [SSPA_Val, SSPA_Val],
        decision_probs[:WTA]
    ))

    # ========================================================================
    # Value Rules (Val -> ...)
    # ========================================================================

    val_probs = Dict(
        :LOOKUP => -0.5,      # 0.379 prob
        :COMPARE => -0.5,     # 0.379 prob
        :UNIFORM => -2.0,     # 0.135 prob
        :INTEGRATE => -1.5    # 0.107 prob
    )

    log_probs_vals = collect(values(val_probs))
    log_sum = logsumexp(log_probs_vals)
    val_probs = Dict(k => v - log_sum for (k, v) in val_probs)

    # LOOKUP(CueID, AssocID, Memory) -> Val
    lookup_prim = first(filter(p -> p.name == :LOOKUP, primitives))
    push!(rules, ProductionRule(
        SSPA_Val,
        lookup_prim,
        [SSPA_CueID, SSPA_AssocID, SSPA_Memory],
        val_probs[:LOOKUP]
    ))

    # COMPARE(CueID, AssocID, Memory) -> Val
    compare_prim = first(filter(p -> p.name == :COMPARE, primitives))
    push!(rules, ProductionRule(
        SSPA_Val,
        compare_prim,
        [SSPA_CueID, SSPA_AssocID, SSPA_Memory],
        val_probs[:COMPARE]
    ))

    # UNIFORM() -> Val
    uniform_prim = first(filter(p -> p.name == :UNIFORM, primitives))
    push!(rules, ProductionRule(
        SSPA_Val,
        uniform_prim,
        DSLType[],
        val_probs[:UNIFORM]
    ))

    # INTEGRATE(Val, Val) -> Val
    integrate_prim = first(filter(p -> p.name == :INTEGRATE, primitives))
    push!(rules, ProductionRule(
        SSPA_Val,
        integrate_prim,
        [SSPA_Val, SSPA_Val],
        val_probs[:INTEGRATE]
    ))

    # ========================================================================
    # CueID Rules (CueID -> ...)
    # ========================================================================

    # ENV_CUE() -> CueID
    env_cue_prim = first(filter(p -> p.name == :ENV_CUE, primitives))
    push!(rules, ProductionRule(
        SSPA_CueID,
        env_cue_prim,
        DSLType[],
        0.0  # Only one rule, prob = 1
    ))

    # ========================================================================
    # AssocID Rules (AssocID -> ...)
    # ========================================================================

    # ENV_ASSOC() -> AssocID
    env_assoc_prim = first(filter(p -> p.name == :ENV_ASSOC, primitives))
    push!(rules, ProductionRule(
        SSPA_AssocID,
        env_assoc_prim,
        DSLType[],
        0.0  # Only one rule, prob = 1
    ))

    # ========================================================================
    # Memory Rules (Memory -> ...)
    # ========================================================================

    memory_probs = Dict(
        :DELTA_RULE => -0.5,   # 0.381 prob
        :HEBBIAN => -0.7,      # 0.268 prob
        :NO_UPDATE => -1.5     # 0.351 prob
    )

    log_probs_vals = collect(values(memory_probs))
    log_sum = logsumexp(log_probs_vals)
    memory_probs = Dict(k => v - log_sum for (k, v) in memory_probs)

    # DELTA_RULE(Memory, CueID, AssocID, Decision) -> Memory
    delta_prim = first(filter(p -> p.name == :DELTA_RULE, primitives))
    push!(rules, ProductionRule(
        SSPA_Memory,
        delta_prim,
        [SSPA_Memory, SSPA_CueID, SSPA_AssocID, SSPA_Decision],
        memory_probs[:DELTA_RULE]
    ))

    # HEBBIAN(Memory, CueID, AssocID, Decision) -> Memory
    hebbian_prim = first(filter(p -> p.name == :HEBBIAN, primitives))
    push!(rules, ProductionRule(
        SSPA_Memory,
        hebbian_prim,
        [SSPA_Memory, SSPA_CueID, SSPA_AssocID, SSPA_Decision],
        memory_probs[:HEBBIAN]
    ))

    # NO_UPDATE(Memory) -> Memory
    no_update_prim = first(filter(p -> p.name == :NO_UPDATE, primitives))
    push!(rules, ProductionRule(
        SSPA_Memory,
        no_update_prim,
        [SSPA_Memory],
        memory_probs[:NO_UPDATE]
    ))

    # ========================================================================
    # Decision (Bool) Rules for ENV_FEEDBACK
    # ========================================================================

    # ENV_FEEDBACK() -> Decision  (terminal, for use in update tree)
    # Note: This adds to the Decision rules. Since we already normalized the
    # Decision probabilities above, we add ENV_FEEDBACK with a small probability
    # and re-normalize will happen in the Grammar constructor.
    env_feedback_prim = first(filter(p -> p.name == :ENV_FEEDBACK, primitives))
    push!(rules, ProductionRule(
        SSPA_Decision,
        env_feedback_prim,
        DSLType[],
        -3.0  # Low probability - mainly used in update trees
    ))

    # ENV_MEMORY() -> Memory (terminal, for use in update tree)
    env_memory_prim = first(filter(p -> p.name == :ENV_MEMORY, primitives))
    push!(rules, ProductionRule(
        SSPA_Memory,
        env_memory_prim,
        DSLType[],
        -2.0  # Terminal rule - needed at max depth
    ))

    return Grammar(rules; max_depth=6)
end

"""
    make_sspa_dsl(config::SSPAConfig)::DSLSpec

Construct the complete DSL specification for SSPA.

Combines primitives and grammar into a DSLSpec with:
- Decision root type for go/no-go responses
- Memory root type for learning updates
"""
function make_sspa_dsl(config::SSPAConfig)::DSLSpec
    primitives = make_sspa_primitives(config)
    grammar = make_sspa_grammar(primitives, config)

    types = [
        SSPA_CueID,
        SSPA_AssocID,
        SSPA_Val,
        SSPA_Decision,
        SSPA_Memory
    ]

    return DSLSpec(
        :SSPA,
        types,
        primitives,
        grammar,
        SSPA_Decision,  # decision_root
        SSPA_Memory     # update_root
    )
end
