"""
    skeleton_id(node::ProgramNode)::SkeletonID

Compute the skeleton ID of a program node (hash of tree structure, ignoring parameters).

Two nodes with the same skeleton have the same primitive at each node and same
tree structure, but may have different parameter values.

# Arguments
- `node::ProgramNode`: The program node

# Returns
- `SkeletonID`: Hash of the skeleton structure
"""
function skeleton_id(node::ProgramNode)::SkeletonID
    h = hash(node.primitive)
    for child in node.children
        h = hash(skeleton_id(child).hash, h)
    end
    return SkeletonID(UInt64(h))
end

"""
    skeleton_id(program::Program)::SkeletonID

Compute skeleton ID of a complete program.

Combines decision and update skeleton IDs.

# Arguments
- `program::Program`: The program

# Returns
- `SkeletonID`: Hash combining both components
"""
function skeleton_id(program::Program)::SkeletonID
    h = skeleton_id(program.decision).hash
    h = hash(skeleton_id(program.update).hash, h)
    return SkeletonID(UInt64(h))
end

"""
    tree_edit_distance(a::ProgramNode, b::ProgramNode)::Int

Compute the tree edit distance (minimum cost to transform a to b).

Uses recursive dynamic programming to compute minimum number of:
- Primitive substitutions
- Child insertions/deletions

# Arguments
- `a::ProgramNode`: First program
- `b::ProgramNode`: Second program

# Returns
- `Int`: Edit distance (0 if trees are structurally identical)
"""
function tree_edit_distance(a::ProgramNode, b::ProgramNode)::Int
    # Memoization cache: (a_node_idx, b_node_idx) -> distance
    cache = Dict{Tuple{Int, Int}, Int}()

    function get_nodes(node::ProgramNode)::Vector{ProgramNode}
        nodes = ProgramNode[node]
        for child in node.children
            append!(nodes, get_nodes(child))
        end
        return nodes
    end

    a_nodes = get_nodes(a)
    b_nodes = get_nodes(b)

    function compute_distance(ai::Int, bi::Int)::Int
        if haskey(cache, (ai, bi))
            return cache[(ai, bi)]
        end

        a_node = a_nodes[ai]
        b_node = b_nodes[bi]

        # Cost of substituting primitive
        cost = (a_node.primitive == b_node.primitive) ? 0 : 1

        # Cost of matching children
        # Use minimum cost matching of children
        n_a_children = length(a_node.children)
        n_b_children = length(b_node.children)

        if n_a_children == 0 && n_b_children == 0
            result = cost
        elseif n_a_children == 0
            # Insert all b's children
            result = cost + n_b_children
        elseif n_b_children == 0
            # Delete all a's children
            result = cost + n_a_children
        else
            # Match children greedily by position
            # Simple heuristic: match in order, cost mismatches
            match_cost = 0
            if n_a_children != n_b_children
                match_cost += abs(n_a_children - n_b_children)
            end
            for i in 1:min(n_a_children, n_b_children)
                a_child_nodes = get_nodes(a_node.children[i])
                b_child_nodes = get_nodes(b_node.children[i])
                if !isempty(a_child_nodes) && !isempty(b_child_nodes)
                    match_cost += compute_distance(
                        findfirst(==(a_child_nodes[1]), a_nodes),
                        findfirst(==(b_child_nodes[1]), b_nodes)
                    )
                end
            end
            result = cost + match_cost
        end

        cache[(ai, bi)] = result
        return result
    end

    return compute_distance(1, 1)
end

"""
    enumerate_nodes(node::ProgramNode)::Vector{Tuple{Int, ProgramNode, Int}}

Enumerate all nodes in a program tree in depth-first order.

# Arguments
- `node::ProgramNode`: The tree root

# Returns
- `Vector{Tuple{Int, ProgramNode, Int}}`: Vector of (index, node, depth) tuples
  where index is DFS order and depth is distance from root
"""
function enumerate_nodes(node::ProgramNode)::Vector{Tuple{Int, ProgramNode, Int}}
    result = Tuple{Int, ProgramNode, Int}[]
    counter = Ref(0)

    function dfs(n::ProgramNode, depth::Int)
        counter[] += 1
        idx = counter[]
        push!(result, (idx, n, depth))
        for child in n.children
            dfs(child, depth + 1)
        end
    end

    dfs(node, 0)
    return result
end

"""
    count_nodes(node::ProgramNode)::Int

Count the total number of nodes in a program tree.

# Arguments
- `node::ProgramNode`: The tree

# Returns
- `Int`: Number of nodes in the tree
"""
function count_nodes(node::ProgramNode)::Int
    count = 1
    for child in node.children
        count += count_nodes(child)
    end
    return count
end

"""
    subtree_replace(node::ProgramNode, target_idx::Int, new_subtree::ProgramNode)::ProgramNode

Replace the subtree at target_idx with a new subtree.

Creates a new tree with the subtree rooted at target_idx replaced by new_subtree.
The original tree is not modified.

# Arguments
- `node::ProgramNode`: The tree to modify
- `target_idx::Int`: DFS index of the subtree to replace (1 = root)
- `new_subtree::ProgramNode`: The replacement subtree

# Returns
- `ProgramNode`: New tree with replacement made

# Throws
- `ArgumentError` if target_idx is out of bounds
"""
function subtree_replace(
    node::ProgramNode,
    target_idx::Int,
    new_subtree::ProgramNode
)::ProgramNode
    nodes = enumerate_nodes(node)

    if target_idx < 1 || target_idx > length(nodes)
        throw(ArgumentError(
            "target_idx=$target_idx out of bounds for tree with $(length(nodes)) nodes"
        ))
    end

    if target_idx == 1
        # Replacing root
        return copy(new_subtree)
    end

    # Find the node and its parent
    target_node = nodes[target_idx][2]

    # Rebuild tree, replacing at target
    function rebuild(n::ProgramNode, depth::Int)::ProgramNode
        node_list = enumerate_nodes(n)
        for (idx, current, _) in node_list
            if idx == target_idx
                return copy(new_subtree)
            end
        end

        # Check children
        new_children = ProgramNode[]
        for (child_idx, child) in enumerate(n.children)
            child_nodes = enumerate_nodes(child)
            found = false
            for (idx, _, _) in child_nodes
                if idx == target_idx
                    push!(new_children, copy(new_subtree))
                    found = true
                    break
                end
            end
            if !found
                push!(new_children, rebuild(child, depth + 1))
            end
        end

        return ProgramNode(n.primitive, copy(n.params), new_children)
    end

    return rebuild(node, 0)
end

"""
    point_mutate(node::ProgramNode, target_idx::Int, new_primitive::PrimitiveSpec, rng)::ProgramNode

Replace the primitive at a node with a new primitive and resample parameters.

The target node must have the same type signature as the new primitive
(same input and output types).

# Arguments
- `node::ProgramNode`: The tree
- `target_idx::Int`: DFS index of the node to mutate
- `new_primitive::PrimitiveSpec`: The replacement primitive
- `rng`: Random number generator

# Returns
- `ProgramNode`: Tree with the mutation applied

# Throws
- `ArgumentError` if target_idx is out of bounds
- `ArgumentError` if new_primitive has incompatible type signature
"""
function point_mutate(
    node::ProgramNode,
    target_idx::Int,
    new_primitive::PrimitiveSpec,
    rng
)::ProgramNode
    nodes = enumerate_nodes(node)

    if target_idx < 1 || target_idx > length(nodes)
        throw(ArgumentError(
            "target_idx=$target_idx out of bounds for tree with $(length(nodes)) nodes"
        ))
    end

    old_node = nodes[target_idx][2]

    # Check compatibility
    if old_node.primitive.output_type != new_primitive.output_type
        throw(ArgumentError(
            "Cannot replace $(old_node.primitive.name) (output $(old_node.primitive.output_type)) " *
            "with $( new_primitive.name) (output $(new_primitive.output_type))"
        ))
    end

    if length(old_node.primitive.input_types) != length(new_primitive.input_types)
        throw(ArgumentError(
            "Cannot replace $(old_node.primitive.name) " *
            "($(length(old_node.primitive.input_types)) inputs) " *
            "with $(new_primitive.name) ($(length(new_primitive.input_types)) inputs)"
        ))
    end

    for i in eachindex(old_node.primitive.input_types)
        if old_node.primitive.input_types[i] != new_primitive.input_types[i]
            throw(ArgumentError(
                "Input type mismatch at position $i: " *
                "$(old_node.primitive.input_types[i]) vs $(new_primitive.input_types[i])"
            ))
        end
    end

    # Resample parameters
    new_params = Float64[]
    if new_primitive.n_params > 0
        for prior in new_primitive.param_priors
            push!(new_params, rand(rng, prior))
        end
    end

    new_node = ProgramNode(new_primitive, new_params, copy.(old_node.children))

    # Replace in tree
    if target_idx == 1
        return new_node
    end

    function rebuild(n::ProgramNode)::ProgramNode
        node_list = enumerate_nodes(n)
        new_children = ProgramNode[]

        for (child_idx, child) in enumerate(n.children)
            child_nodes = enumerate_nodes(child)
            found = false
            for (idx, _, _) in child_nodes
                if idx == target_idx
                    push!(new_children, new_node)
                    found = true
                    break
                end
            end
            if !found
                push!(new_children, rebuild(child))
            end
        end

        return ProgramNode(n.primitive, copy(n.params), new_children)
    end

    return rebuild(node)
end

"""
    perturb_params(node::ProgramNode, sigma::Float64, rng)::ProgramNode

Perturb all continuous parameters in a program tree with Gaussian noise.

Parameters are clamped to the support of their prior distributions after perturbation.

# Arguments
- `node::ProgramNode`: The tree
- `sigma::Float64`: Standard deviation of Gaussian noise
- `rng`: Random number generator

# Returns
- `ProgramNode`: New tree with perturbed parameters
"""
function perturb_params(node::ProgramNode, sigma::Float64, rng)::ProgramNode
    # Perturb this node's parameters
    new_params = Float64[]
    if !isempty(node.params)
        priors = node.primitive.param_priors
        for (i, param) in enumerate(node.params)
            prior = priors[i]
            perturbed = param + sigma * randn(rng)

            # Clamp to support
            # Handle common distributions
            if prior isa Distributions.Beta
                perturbed = clamp(perturbed, 0.0, 1.0)
            elseif prior isa Distributions.Exponential
                perturbed = max(perturbed, 1e-10)
            elseif prior isa Distributions.Gamma
                perturbed = max(perturbed, 1e-10)
            elseif prior isa Distributions.Uniform
                perturbed = clamp(perturbed, prior.a, prior.b)
            elseif prior isa Distributions.Normal
                # No clamping for normal
            elseif prior isa Distributions.LogNormal
                perturbed = max(perturbed, 1e-10)
            else
                # For unknown distributions, try to extract bounds if available
                # Most distributions don't have explicit bounds, so we don't clamp
            end

            push!(new_params, perturbed)
        end
    end

    # Recursively perturb children
    new_children = [perturb_params(child, sigma, rng) for child in node.children]

    return ProgramNode(node.primitive, new_params, new_children)
end

"""
    perturb_params(program::Program, sigma::Float64, rng)::Program

Perturb parameters in both decision and update trees.

# Arguments
- `program::Program`: The program
- `sigma::Float64`: Standard deviation of Gaussian noise
- `rng`: Random number generator

# Returns
- `Program`: New program with perturbed parameters
"""
function perturb_params(program::Program, sigma::Float64, rng)::Program
    return Program(
        perturb_params(program.decision, sigma, rng),
        perturb_params(program.update, sigma, rng)
    )
end

"""
    compatible_primitives(node::ProgramNode, primitives::Vector{PrimitiveSpec})::Vector{PrimitiveSpec}

Find all primitives compatible with replacing a given node.

A primitive is compatible if it has the same input and output type signatures.

# Arguments
- `node::ProgramNode`: The node to potentially replace
- `primitives::Vector{PrimitiveSpec}`: Pool of primitives to search

# Returns
- `Vector{PrimitiveSpec}`: Compatible primitives (may be empty)
"""
function compatible_primitives(
    node::ProgramNode,
    primitives::Vector{PrimitiveSpec}
)::Vector{PrimitiveSpec}
    compatible = PrimitiveSpec[]

    target_input_types = node.primitive.input_types
    target_output_type = node.primitive.output_type

    for prim in primitives
        if (prim.output_type == target_output_type &&
            length(prim.input_types) == length(target_input_types) &&
            all(prim.input_types[i] == target_input_types[i] for i in eachindex(target_input_types)))
            push!(compatible, prim)
        end
    end

    return compatible
end

"""
    enumerate_programs(grammar::Grammar, root_type::DSLType; max_depth::Int=4)::Vector{ProgramNode}

Exhaustively enumerate all programs up to a given depth.

This is only practical for small DSLs due to combinatorial explosion.
Useful for testing, exhaustive search, and DSL debugging.

# Arguments
- `grammar::Grammar`: The grammar to enumerate from
- `root_type::DSLType`: Root type to enumerate
- `max_depth::Int=4`: Maximum depth for enumeration

# Returns
- `Vector{ProgramNode}`: All valid program nodes up to max_depth
"""
function enumerate_programs(
    grammar::Grammar,
    root_type::DSLType;
    max_depth::Int=4
)::Vector{ProgramNode}
    programs = ProgramNode[]

    function enumerate_recursive(current_type::DSLType, depth::Int)::Vector{ProgramNode}
        if !haskey(grammar.rules_by_type, current_type)
            return ProgramNode[]
        end

        result = ProgramNode[]
        rules = grammar.rules_by_type[current_type]

        for rule in rules
            # At max depth, only use terminal rules
            if depth >= max_depth && !isempty(rule.rhs)
                continue
            end

            if isempty(rule.rhs)
                # Terminal rule: create node with no children
                # Use a representative parameter (e.g., prior mean)
                params = Float64[]
                if rule.primitive.n_params > 0
                    for prior in rule.primitive.param_priors
                        # Use mean of prior as representative value
                        param_val = try
                            mean(prior)
                        catch
                            0.5  # fallback
                        end
                        push!(params, param_val)
                    end
                end
                push!(result, ProgramNode(rule.primitive, params, ProgramNode[]))
            else
                # Non-terminal rule: recursively enumerate children
                child_enumerations = [
                    enumerate_recursive(child_type, depth + 1)
                    for child_type in rule.rhs
                ]

                # Cartesian product over all children
                if all(!isempty(ce) for ce in child_enumerations)
                    function cartesian_product(vecs::Vector{Vector{ProgramNode}}, idx::Int=1)::Vector{Vector{ProgramNode}}
                        if idx > length(vecs)
                            return [[]]
                        end
                        rest = cartesian_product(vecs, idx + 1)
                        result = Vector{ProgramNode}[]
                        for v in vecs[idx]
                            for r in rest
                                push!(result, [v; r])
                            end
                        end
                        return result
                    end

                    child_combinations = cartesian_product(child_enumerations)

                    for child_combo in child_combinations
                        # Create node with these children
                        params = Float64[]
                        if rule.primitive.n_params > 0
                            for prior in rule.primitive.param_priors
                                param_val = try
                                    mean(prior)
                                catch
                                    0.5
                                end
                                push!(params, param_val)
                            end
                        end
                        push!(result, ProgramNode(rule.primitive, params, child_combo))
                    end
                end
            end
        end

        return result
    end

    return enumerate_recursive(root_type, 0)
end

"""
    enumerate_programs(dsl::DSLSpec; max_depth::Int=4)::Vector{Program}

Exhaustively enumerate all complete programs (decision + update).

# Arguments
- `dsl::DSLSpec`: The DSL specification
- `max_depth::Int=4`: Maximum depth for both trees

# Returns
- `Vector{Program}`: All valid complete programs
"""
function enumerate_programs(dsl::DSLSpec; max_depth::Int=4)::Vector{Program}
    decision_programs = enumerate_programs(dsl.grammar, dsl.decision_root; max_depth=max_depth)
    update_programs = enumerate_programs(dsl.grammar, dsl.update_root; max_depth=max_depth)

    programs = Program[]
    for decision in decision_programs
        for update in update_programs
            push!(programs, Program(decision, update))
        end
    end

    return programs
end

"""
    node_output_type(node::ProgramNode)::DSLType

Get the output type of a program node.

# Arguments
- `node::ProgramNode`: The node

# Returns
- `DSLType`: The node's output type
"""
function node_output_type(node::ProgramNode)::DSLType
    return node.primitive.output_type
end

"""
    program_to_string(node::ProgramNode; indent::Int=0)::String

Convert a program node to a human-readable string representation.

# Arguments
- `node::ProgramNode`: The program node
- `indent::Int=0`: Current indentation level

# Returns
- `String`: Pretty-printed representation
"""
function program_to_string(node::ProgramNode; indent::Int=0)::String
    prefix = "  " ^ indent
    lines = String[]

    # Print primitive name and parameters
    prim_str = String(node.primitive.name)
    if !isempty(node.params)
        param_strs = [string(round(p; digits=4)) for p in node.params]
        prim_str *= "[" * join(param_strs, ", ") * "]"
    end
    push!(lines, prefix * prim_str)

    # Print children
    for (i, child) in enumerate(node.children)
        child_str = program_to_string(child; indent=indent+1)
        arg_label = "(arg $i)"
        push!(lines, prefix * "  " * arg_label)
        push!(lines, child_str)
    end

    return join(lines, "\n")
end

"""
    program_to_string(program::Program)::String

Convert a complete program to a human-readable string.

Shows both decision and update components.

# Arguments
- `program::Program`: The program

# Returns
- `String`: Pretty-printed representation
"""
function program_to_string(program::Program)::String
    lines = String[]
    push!(lines, "Program {")
    push!(lines, "  Decision:")
    push!(lines, "    " * replace(program_to_string(program.decision), "\n" => "\n    "))
    push!(lines, "  Update:")
    push!(lines, "    " * replace(program_to_string(program.update), "\n" => "\n    "))
    push!(lines, "}")
    return join(lines, "\n")
end

"""
    log_param_prior(node::ProgramNode)::Float64

Compute log density of a node's parameters under its priors.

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

"""
    log_param_prior(program::Program)::Float64

Compute log density of all parameters in a program.

# Arguments
- `program::Program`: The program

# Returns
- `Float64`: Sum of log pdfs for both decision and update
"""
function log_param_prior(program::Program)::Float64
    function accumulate_log_param_prior(node::ProgramNode)::Float64
        lp = log_param_prior(node)
        for child in node.children
            lp += accumulate_log_param_prior(child)
        end
        return lp
    end

    return accumulate_log_param_prior(program.decision) + accumulate_log_param_prior(program.update)
end
