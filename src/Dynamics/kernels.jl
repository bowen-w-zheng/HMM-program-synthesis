"""
    DriftKernel

Gaussian perturbation of continuous parameters. Structure preserved.

# Fields
- `sigma::Float64`: Standard deviation of Gaussian noise for parameter perturbation
"""
struct DriftKernel
    sigma::Float64
end

"""
    JumpKernel

Structural change via subtree replacement or point mutation.

# Fields
- `grammar::Grammar`: Grammar for sampling new subtrees
- `edit_type_probs::Vector{Float64}`: [subtree_replace_prob, point_mutate_prob], sums to 1
"""
struct JumpKernel
    grammar::Grammar
    edit_type_probs::Vector{Float64}
end

"""
    TransitionKernel

Complete transition kernel combining persist, drift, and jump.

# Fields
- `epsilon::Float64`: P(any change) ∈ (0, 1)
- `gamma::Float64`: P(jump | change) ∈ (0, 1)
- `drift_kernel::DriftKernel`: Kernel for drift transitions
- `jump_kernel::JumpKernel`: Kernel for jump transitions
"""
struct TransitionKernel
    epsilon::Float64
    gamma::Float64
    drift_kernel::DriftKernel
    jump_kernel::JumpKernel
end

# ============================================================================
# Drift Transitions
# ============================================================================

"""
    drift(p::Program, kernel::DriftKernel, rng::AbstractRNG)::Program

Apply drift to a program (perturb params, keep structure).

Uses Gaussian perturbations with the kernel's sigma, applied to all parameters
in both the decision and update components.

# Arguments
- `p::Program`: The program to drift
- `kernel::DriftKernel`: Drift kernel with perturbation scale
- `rng::AbstractRNG`: Random number generator

# Returns
- `Program`: New program with perturbed parameters
"""
@inline function drift(p::Program, kernel::DriftKernel, rng::AbstractRNG)::Program
    return perturb_params(p, kernel.sigma, rng)
end

"""
    log_drift_prob(p_old::Program, p_new::Program, kernel::DriftKernel)::Float64

Compute log probability of drift transition.

For each parameter in both decision and update trees, evaluates a Gaussian density
centered at p_old's parameter value with std deviation = kernel.sigma.
Sums log densities over all parameters.

# Arguments
- `p_old::Program`: Original program
- `p_new::Program`: New program (must have same structure as p_old)
- `kernel::DriftKernel`: Drift kernel

# Returns
- `Float64`: Log probability of transition p_old -> p_new under drift kernel
"""
@inline function log_drift_prob(p_old::Program, p_new::Program, kernel::DriftKernel)::Float64
    # Accumulate log density from decision and update components
    lp = _log_drift_prob_node(p_old.decision, p_new.decision, kernel.sigma)
    lp += _log_drift_prob_node(p_old.update, p_new.update, kernel.sigma)
    return lp
end

"""
    _log_drift_prob_node(old_node::ProgramNode, new_node::ProgramNode, sigma::Float64)::Float64

Helper to compute log drift probability for a single node and its descendants.

Recursively computes Gaussian log density for parameter changes at each node.

# Arguments
- `old_node::ProgramNode`: Original node
- `new_node::ProgramNode`: New node (must have same structure)
- `sigma::Float64`: Standard deviation of drift kernel

# Returns
- `Float64`: Log density of parameter changes
"""
function _log_drift_prob_node(old_node::ProgramNode, new_node::ProgramNode, sigma::Float64)::Float64
    sigma_sq = sigma * sigma
    lp = 0.0

    # Add log density for this node's parameter changes
    # For Gaussian N(mu, sigma), log pdf = -0.5 * (x - mu)^2 / sigma^2 - 0.5 * log(2*pi*sigma^2)
    # Constant term can be omitted for transitions where we only care about ratios
    # But we include it for the forward transition probability
    const_term = -0.5 * log(2 * pi * sigma_sq)

    if length(old_node.params) == length(new_node.params)
        for i in eachindex(old_node.params)
            delta = new_node.params[i] - old_node.params[i]
            lp += const_term - 0.5 * delta * delta / sigma_sq
        end
    end

    # Recursively process children (must have same structure for drift)
    if length(old_node.children) == length(new_node.children)
        for i in eachindex(old_node.children)
            lp += _log_drift_prob_node(old_node.children[i], new_node.children[i], sigma)
        end
    end

    return lp
end

# ============================================================================
# Jump Transitions
# ============================================================================

"""
    jump(p::Program, kernel::JumpKernel, rng::AbstractRNG)::Program

Apply jump to a program (structural change).

Chooses a random edit type (subtree_replace or point_mutate), selects a random component
(decision or update), and applies the structural modification to a randomly chosen node.

# Arguments
- `p::Program`: The program to modify
- `kernel::JumpKernel`: Jump kernel with grammar and edit probabilities
- `rng::AbstractRNG`: Random number generator

# Returns
- `Program`: New program with structural modification applied
"""
@inline function jump(p::Program, kernel::JumpKernel, rng::AbstractRNG)::Program
    # Choose which component (decision or update) to modify
    modify_decision = rand(rng) < 0.5

    # Choose edit type: subtree_replace or point_mutate
    u = rand(rng)
    use_subtree_replace = u < kernel.edit_type_probs[1]

    if modify_decision
        new_decision = _apply_edit_to_node(
            p.decision,
            kernel,
            use_subtree_replace,
            rng
        )
        return Program(new_decision, p.update)
    else
        new_update = _apply_edit_to_node(
            p.update,
            kernel,
            use_subtree_replace,
            rng
        )
        return Program(p.decision, new_update)
    end
end

"""
    _apply_edit_to_node(node::ProgramNode, kernel::JumpKernel, use_subtree_replace::Bool, rng::AbstractRNG)::ProgramNode

Apply either subtree replacement or point mutation to a random internal node.

# Arguments
- `node::ProgramNode`: The tree to edit
- `kernel::JumpKernel`: Jump kernel with grammar
- `use_subtree_replace::Bool`: If true, do subtree replacement; else point mutation
- `rng::AbstractRNG`: Random number generator

# Returns
- `ProgramNode`: New tree with edit applied
"""
function _apply_edit_to_node(
    node::ProgramNode,
    kernel::JumpKernel,
    use_subtree_replace::Bool,
    rng::AbstractRNG
)::ProgramNode
    nodes = enumerate_nodes(node)

    # Filter to internal nodes (nodes with children) for structural edits
    # But allow any node if only one node exists
    if length(nodes) == 1
        # Single node: can only do point mutation if compatible primitives exist
        if !use_subtree_replace
            node_idx = 1
        else
            # Fallback to point mutation for single-node case
            node_idx = 1
            use_subtree_replace = false
        end
    else
        # Pick a random node (bias slightly toward internal nodes)
        # For now, uniform over all nodes
        node_idx = rand(rng, 1:length(nodes))
    end

    if use_subtree_replace
        # Subtree replacement: sample new subtree from grammar
        target_node = nodes[node_idx][2]
        target_type = target_node.primitive.output_type

        new_subtree = sample_program_node(kernel.grammar, target_type, rng)
        return subtree_replace(node, node_idx, new_subtree)
    else
        # Point mutation: find compatible primitive and replace
        target_node = nodes[node_idx][2]

        # Get all primitives from grammar rules for the target type
        target_type = target_node.primitive.output_type
        all_primitives = _get_all_primitives_for_type(kernel.grammar, target_type)

        if isempty(all_primitives)
            # Fallback: if no compatible primitives, do subtree replace
            new_subtree = sample_program_node(kernel.grammar, target_type, rng)
            return subtree_replace(node, node_idx, new_subtree)
        end

        # Sample new primitive from compatible ones
        new_primitive = rand(rng, all_primitives)

        return point_mutate(node, node_idx, new_primitive, rng)
    end
end

"""
    _get_all_primitives_for_type(grammar::Grammar, dsl_type::DSLType)::Vector{PrimitiveSpec}

Get all primitives that produce the given type.

# Arguments
- `grammar::Grammar`: The grammar
- `dsl_type::DSLType`: The target output type

# Returns
- `Vector{PrimitiveSpec}`: All primitives with output_type == dsl_type
"""
function _get_all_primitives_for_type(grammar::Grammar, dsl_type::DSLType)::Vector{PrimitiveSpec}
    primitives = PrimitiveSpec[]

    if haskey(grammar.rules_by_type, dsl_type)
        rules = grammar.rules_by_type[dsl_type]
        seen = Set{Symbol}()
        for rule in rules
            if !(rule.primitive.name in seen)
                push!(primitives, rule.primitive)
                push!(seen, rule.primitive.name)
            end
        end
    end

    return primitives
end

"""
    log_jump_prob(p_old::Program, p_new::Program, kernel::JumpKernel)::Float64

Compute log probability of a jump transition.

This is the forward proposal probability, accounting for:
- Choice of component (decision vs update): 0.5 each
- Choice of edit type (subtree_replace vs point_mutate)
- Choice of target node (uniform over all nodes)
- For subtree_replace: log probability under grammar prior
- For point_mutate: log probability 1/n_compatible_primitives * param_prior

This function attempts to reverse-engineer which edit was likely made based on
comparing p_old and p_new structures.

# Arguments
- `p_old::Program`: Original program
- `p_new::Program`: New program
- `kernel::JumpKernel`: Jump kernel

# Returns
- `Float64`: Log probability of transition p_old -> p_new under jump kernel
             Returns -Inf if transition is impossible (different tree structures)
"""
function log_jump_prob(p_old::Program, p_new::Program, kernel::JumpKernel)::Float64
    # Determine which component was modified
    decision_changed = p_old.decision != p_new.decision
    update_changed = p_old.update != p_new.update

    if decision_changed && update_changed
        # Both changed: impossible (we only modify one component per jump)
        return -Inf
    elseif !decision_changed && !update_changed
        # Neither changed: impossible for jump
        return -Inf
    end

    # Determine which component was modified
    if decision_changed
        old_node = p_old.decision
        new_node = p_new.decision
    else
        old_node = p_old.update
        new_node = p_new.update
    end

    # Component choice probability (50/50)
    lp = log(0.5)

    # Compute forward proposal probability
    forward_lp = _log_jump_prob_nodes(old_node, new_node, kernel)

    return lp + forward_lp
end

"""
    _log_jump_prob_nodes(old_node::ProgramNode, new_node::ProgramNode, kernel::JumpKernel)::Float64

Compute forward proposal probability for jump between two nodes.

Attempts to find the most likely edit operation by:
1. Checking if it could be a subtree replacement (find changed node)
2. Computing log probability of sampling the new subtree

If structure is incompatible, returns -Inf.

# Arguments
- `old_node::ProgramNode`: Original tree
- `new_node::ProgramNode`: New tree
- `kernel::JumpKernel`: Jump kernel with grammar

# Returns
- `Float64`: Log forward proposal probability
"""
function _log_jump_prob_nodes(old_node::ProgramNode, new_node::ProgramNode, kernel::JumpKernel)::Float64
    old_nodes = enumerate_nodes(old_node)
    new_nodes = enumerate_nodes(new_node)

    # Find all positions where structure changes
    changed_indices = Int[]
    for (idx, old_n, _) in old_nodes
        # Find where this node appears in new tree
        node_found = false
        for (new_idx, new_n, _) in new_nodes
            if new_idx == idx
                # Check if same or different
                if old_n.primitive != new_n.primitive ||
                   length(old_n.children) != length(new_n.children) ||
                   any(old_n.children[i].primitive != new_n.children[i].primitive
                       for i in eachindex(old_n.children))
                    push!(changed_indices, idx)
                end
                node_found = true
                break
            end
        end
        if !node_found
            push!(changed_indices, idx)
        end
    end

    # If no changes or too many changes, structural incompatibility
    if isempty(changed_indices)
        return -Inf
    end

    # Most likely: first changed index is where the edit happened
    edit_idx = changed_indices[1]

    # Get target type for log probability computation
    old_node_list = enumerate_nodes(old_node)
    target_node_idx = findfirst(p -> p[1] == edit_idx, old_node_list)

    if target_node_idx === nothing
        return -Inf
    end

    old_target = old_node_list[target_node_idx][2]
    new_target_list = enumerate_nodes(new_node)
    new_target_idx = findfirst(p -> p[1] == edit_idx, new_target_list)

    if new_target_idx === nothing
        # Subtree was replaced entirely
        target_type = old_target.primitive.output_type
        new_subtree_idx = findfirst(p -> p[1] == 1, new_target_list)
        if new_subtree_idx === nothing
            return -Inf
        end
        new_subtree = new_target_list[new_subtree_idx][2]

        # Probability: (1/n_nodes) * edit_type_prob[subtree_replace] * log_prior(new_subtree)
        n_nodes = length(old_nodes)
        lp = log(1.0 / n_nodes) + log(kernel.edit_type_probs[1])
        lp += log_prior(new_subtree, kernel.grammar)

        return lp
    else
        # Point mutation case
        new_target = new_target_list[new_target_idx][2]

        # Check structure compatibility
        if length(old_target.children) != length(new_target.children)
            return -Inf
        end

        target_type = old_target.primitive.output_type
        compatible = compatible_primitives(old_target, _get_all_primitives_for_type(kernel.grammar, target_type))

        if isempty(compatible) || !(new_target.primitive in compatible)
            return -Inf
        end

        # Probability: (1/n_nodes) * edit_type_prob[point_mutate] * (1/n_compatible) * param_prior
        n_nodes = length(old_nodes)
        n_compatible = length(compatible)

        lp = log(1.0 / n_nodes) + log(kernel.edit_type_probs[2])
        lp += log(1.0 / n_compatible)
        lp += _log_param_prior_node(new_target)

        return lp
    end
end

"""
    _log_param_prior_node(node::ProgramNode)::Float64

Compute log parameter prior density for a node and its descendants.

# Arguments
- `node::ProgramNode`: The node

# Returns
- `Float64`: Sum of log parameter prior densities
"""
function _log_param_prior_node(node::ProgramNode)::Float64
    lp = log_param_prior(node)
    for child in node.children
        lp += _log_param_prior_node(child)
    end
    return lp
end

# ============================================================================
# Complete Transition Kernel
# ============================================================================

"""
    transition(p::Program, kernel::TransitionKernel, rng::AbstractRNG)::Tuple{Program, TransitionType}

Apply the full transition kernel: returns (new_program, transition_type).

Generates a proposal from the mixture:
- With probability (1 - epsilon): persist (no change)
- With probability epsilon * (1 - gamma): drift (parameter perturbation)
- With probability epsilon * gamma: jump (structural change)

# Arguments
- `p::Program`: Current program
- `kernel::TransitionKernel`: Transition kernel with all parameters
- `rng::AbstractRNG`: Random number generator

# Returns
- `Tuple{Program, TransitionType}`: (new_program, transition_type)
"""
@inline function transition(p::Program, kernel::TransitionKernel, rng::AbstractRNG)::Tuple{Program, TransitionType}
    u = rand(rng)

    if u > kernel.epsilon
        # Persist
        return (copy(p), PERSIST)
    elseif rand(rng) < kernel.gamma
        # Jump
        return (jump(p, kernel.jump_kernel, rng), JUMP)
    else
        # Drift
        return (drift(p, kernel.drift_kernel, rng), DRIFT)
    end
end

"""
    log_transition_prob(p_old::Program, p_new::Program, kernel::TransitionKernel)::Float64

Compute log transition probability under the mixture kernel.

The transition probability is:
  P(p_old -> p_new) = (1-ε)*I(p_old=p_new) + ε*[(1-γ)*drift_prob + γ*jump_prob]

Uses logsumexp for numerical stability.

# Arguments
- `p_old::Program`: Original program
- `p_new::Program`: New program
- `kernel::TransitionKernel`: Transition kernel

# Returns
- `Float64`: Log transition probability
"""
@inline function log_transition_prob(p_old::Program, p_new::Program, kernel::TransitionKernel)::Float64
    # If programs are identical, persist component contributes
    if p_old == p_new
        persist_lp = log(1.0 - kernel.epsilon)

        # Drift can also produce the same program with nonzero probability
        drift_lp = log(kernel.epsilon) + log(1.0 - kernel.gamma) + log_drift_prob(p_old, p_new, kernel.drift_kernel)

        # Jump cannot produce the same program (structural change)
        jump_lp = -Inf

        return logsumexp([persist_lp, drift_lp, jump_lp])
    else
        # Programs differ: only drift or jump can produce this
        persist_lp = -Inf

        # Try drift
        drift_lp = try
            log(kernel.epsilon) + log(1.0 - kernel.gamma) + log_drift_prob(p_old, p_new, kernel.drift_kernel)
        catch
            -Inf
        end

        # Try jump
        jump_lp = try
            log(kernel.epsilon) + log(kernel.gamma) + log_jump_prob(p_old, p_new, kernel.jump_kernel)
        catch
            -Inf
        end

        return logsumexp([persist_lp, drift_lp, jump_lp])
    end
end
