"""
    Grammar

A probabilistic context-free grammar (PCFG) over typed programs.

Rules are organized by their left-hand side type for efficient lookup.
The grammar defines a prior distribution over program trees.

# Fields
- `rules::Vector{ProductionRule}`: All production rules in the grammar
- `rules_by_type::Dict{DSLType, Vector{ProductionRule}}`: Indexed rules by LHS type
- `max_depth::Int`: Maximum allowed depth for generated programs

# Invariants
- For each type, the log probabilities of its rules must sum to log(1) ≈ 0
  (within tolerance of 1e-6 in log space)
- Every nonterminal type must have at least one production rule
- Terminal rules (0 arity primitives) must exist for all types (for max_depth termination)
"""
struct Grammar
    rules::Vector{ProductionRule}
    rules_by_type::Dict{DSLType, Vector{ProductionRule}}
    max_depth::Int
end

"""
    Grammar(rules::Vector{ProductionRule}; max_depth::Int=6)

Construct a Grammar from production rules with validation.

# Arguments
- `rules::Vector{ProductionRule}`: All grammar rules
- `max_depth::Int=6`: Maximum program depth

# Returns
- `Grammar`: Validated grammar

# Validation
- For each nonterminal type, log probabilities must sum to ~0 (tolerance 1e-6)
- All referenced types must be consistent across rules
- Every type with rules must have at least one terminal rule (for base case)

# Throws
- `ArgumentError` if probabilities don't sum to 1 for some nonterminal
- `ArgumentError` if max_depth < 1
"""
function Grammar(rules::Vector{ProductionRule}; max_depth::Int=6)
    max_depth < 1 && throw(ArgumentError("max_depth must be ≥ 1, got $max_depth"))
    isempty(rules) && throw(ArgumentError("Grammar must have at least one rule"))

    # Build index by LHS type
    rules_by_type = Dict{DSLType, Vector{ProductionRule}}()
    for rule in rules
        if !haskey(rules_by_type, rule.lhs)
            rules_by_type[rule.lhs] = ProductionRule[]
        end
        push!(rules_by_type[rule.lhs], rule)
    end

    # Normalize probabilities to sum to 1 for each nonterminal (log space)
    # This ensures a valid PCFG regardless of how rules were specified
    normalized_rules = ProductionRule[]
    for (lhs_type, type_rules) in rules_by_type
        log_probs = [r.log_prob for r in type_rules]
        total_log_prob = logsumexp(log_probs)
        for r in type_rules
            push!(normalized_rules, ProductionRule(
                r.lhs, r.primitive, r.rhs, r.log_prob - total_log_prob
            ))
        end
    end
    rules = normalized_rules

    # Rebuild index after normalization
    rules_by_type = Dict{DSLType, Vector{ProductionRule}}()
    for rule in rules
        if !haskey(rules_by_type, rule.lhs)
            rules_by_type[rule.lhs] = ProductionRule[]
        end
        push!(rules_by_type[rule.lhs], rule)
    end

    # Check that every type has at least one terminal rule (0-arity primitives)
    for (lhs_type, type_rules) in rules_by_type
        has_terminal = any(isempty(r.rhs) for r in type_rules)
        if !has_terminal
            throw(ArgumentError(
                "Type $lhs_type has no terminal rules (0-arity primitives). " *
                "Cannot guarantee termination for max_depth constraint."
            ))
        end
    end

    return Grammar(rules, rules_by_type, max_depth)
end

"""
    sample_program_node(grammar::Grammar, root_type::DSLType, rng::Random.AbstractRNG; depth::Int=0)::ProgramNode

Sample a program tree from the PCFG prior.

At max_depth, only terminal rules (primitives with empty rhs) are used, ensuring
termination. At shallower depths, all valid rules are used.

# Arguments
- `grammar::Grammar`: The PCFG to sample from
- `root_type::DSLType`: Type of the root of the subtree to generate
- `rng::Random.AbstractRNG`: Random number generator
- `depth::Int=0`: Current depth (internal parameter)

# Returns
- `ProgramNode`: Sampled program tree

# Throws
- `ArgumentError` if root_type has no rules in the grammar
- `ArgumentError` if at max_depth but no terminal rules exist for type
  (indicates grammar construction error)

# Algorithm
1. Get all valid rules for root_type
2. At max_depth: filter to terminal rules only
3. Sample rule proportional to exp(log_prob)
4. Recursively sample children, incrementing depth
5. Randomly initialize parameters from priors
"""
function sample_program_node(
    grammar::Grammar,
    root_type::DSLType,
    rng::Random.AbstractRNG;
    depth::Int=0
)::ProgramNode
    # Check type has rules
    if !haskey(grammar.rules_by_type, root_type)
        throw(ArgumentError(
            "No production rules found for type $root_type. " *
            "Check grammar is complete for all types used."
        ))
    end

    rules_for_type = grammar.rules_by_type[root_type]

    # At max depth, only use terminal rules
    if depth >= grammar.max_depth
        terminal_rules = [r for r in rules_for_type if isempty(r.rhs)]
        if isempty(terminal_rules)
            throw(ArgumentError(
                "At max_depth=$( grammar.max_depth), no terminal rules for type $root_type. " *
                "Grammar cannot generate complete programs. Add terminal rules."
            ))
        end
        rules_for_type = terminal_rules
    end

    # Sample rule proportional to probabilities
    log_probs = [r.log_prob for r in rules_for_type]
    rule_idx = sample(rng, 1:length(rules_for_type), Weights(exp.(log_probs .- maximum(log_probs))))
    chosen_rule = rules_for_type[rule_idx]

    # Recursively sample children
    children = ProgramNode[
        sample_program_node(grammar, child_type, rng; depth=depth+1)
        for child_type in chosen_rule.rhs
    ]

    # Initialize parameters from priors
    primitive = chosen_rule.primitive
    n_params = primitive.n_params
    params = Float64[]
    if n_params > 0
        priors = primitive.param_priors
        for prior in priors
            push!(params, rand(rng, prior))
        end
    end

    return ProgramNode(primitive, params, children)
end

"""
    log_prior(node::ProgramNode, grammar::Grammar)::Float64

Compute the log probability of a program tree under the PCFG prior.

Recursively evaluates the PCFG and includes parameter priors.

# Arguments
- `node::ProgramNode`: The program tree to evaluate
- `grammar::Grammar`: The PCFG

# Returns
- `Float64`: Log probability of this tree under the grammar

# Algorithm
1. Find the production rule that matches this node
2. Add the rule's log_prob
3. Recursively add log_prior of children
4. Add parameter prior log densities
5. Return sum

# Throws
- `ArgumentError` if node doesn't match any grammar rule
  (tree is inconsistent with grammar)
"""
function log_prior(node::ProgramNode, grammar::Grammar)::Float64
    # Determine output type of this node
    node_type = node.primitive.output_type

    # Get rules for this type
    if !haskey(grammar.rules_by_type, node_type)
        throw(ArgumentError(
            "No rules in grammar for node output type $node_type"
        ))
    end

    rules_for_type = grammar.rules_by_type[node_type]

    # Find matching rule: primitive and RHS must match
    matching_rule = nothing
    for rule in rules_for_type
        if rule.primitive == node.primitive && length(rule.rhs) == length(node.children)
            # Check RHS types match
            rhs_match = all(
                node.children[i].primitive.output_type == rule.rhs[i]
                for i in eachindex(node.children)
            )
            if rhs_match
                matching_rule = rule
                break
            end
        end
    end

    if matching_rule === nothing
        throw(ArgumentError(
            "Node with primitive $(node.primitive) and $(length(node.children)) " *
            "children doesn't match any grammar rule for type $node_type"
        ))
    end

    # Accumulate log probability
    lp = matching_rule.log_prob

    # Add log prior of parameters
    lp += log_param_prior(node)

    # Recursively add log prior of children
    for child in node.children
        lp += log_prior(child, grammar)
    end

    return lp
end

"""
    sample_program(grammar::Grammar, decision_root::DSLType, update_root::DSLType, rng::Random.AbstractRNG)::Program

Sample a complete Program (both decision and update trees) from the grammar.

# Arguments
- `grammar::Grammar`: The PCFG
- `decision_root::DSLType`: Root type for decision tree
- `update_root::DSLType`: Root type for update tree
- `rng::Random.AbstractRNG`: Random number generator

# Returns
- `Program`: A complete program with both components
"""
function sample_program(
    grammar::Grammar,
    decision_root::DSLType,
    update_root::DSLType,
    rng::Random.AbstractRNG
)::Program
    decision = sample_program_node(grammar, decision_root, rng)
    update = sample_program_node(grammar, update_root, rng)
    return Program(decision, update)
end

"""
    log_prior(program::Program, grammar::Grammar)::Float64

Compute the log prior of a complete program under the PCFG.

# Arguments
- `program::Program`: The program
- `grammar::Grammar`: The PCFG

# Returns
- `Float64`: Log probability of program = log_prior(decision) + log_prior(update)
"""
function log_prior(program::Program, grammar::Grammar)::Float64
    return log_prior(program.decision, grammar) + log_prior(program.update, grammar)
end

"""
    log_param_prior(node::ProgramNode)::Float64

Compute the log density of a node's parameters under its primitive's priors.

# Arguments
- `node::ProgramNode`: The node

# Returns
- `Float64`: Sum of log pdf over all parameters
"""
function log_param_prior(node::ProgramNode)::Float64
    if isempty(node.params)
        return 0.0
    end

    priors = node.primitive.param_priors
    if length(priors) != length(node.params)
        throw(ArgumentError(
            "Primitive $(node.primitive.name) has $(length(node.params)) " *
            "params but $(length(priors)) priors"
        ))
    end

    lp = 0.0
    for (i, param) in enumerate(node.params)
        prior = priors[i]
        lp += logpdf(prior, param)
    end

    return lp
end
