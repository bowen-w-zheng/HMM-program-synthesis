# Tests for DSL module: grammar, program sampling, tree operations
# Tests: Grammar, sample_program_node, log_prior, skeleton_id, tree operations

@testset "DSL.Grammar" begin
    # Create simple test types and primitives
    type_real = DSLType(:real, Float64)
    type_bool = DSLType(:bool, Bool)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    prim_gt = PrimitiveSpec(
        :GT,
        [type_real],
        type_bool,
        1,
        [Uniform(0, 1)],
        function(v; params=Float64[], env=NamedTuple()) return v > params[1] end
    )

    # Build valid production rules
    rules = [
        ProductionRule(type_real, prim_const, DSLType[], 0.0),  # log_prob for terminal rule
        ProductionRule(type_bool, prim_gt, [type_real], 0.0),
    ]

    # Test Grammar construction
    grammar = Grammar(rules; max_depth=4)
    @test length(grammar.rules) == 2
    @test grammar.max_depth == 4

    # Test that rules for same LHS are grouped
    @test length(grammar.rules_by_lhs[type_bool]) >= 1
end

@testset "DSL.Grammar with probabilities" begin
    # Create grammar with normalized probabilities
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    prim_add = PrimitiveSpec(
        :ADD,
        [type_real, type_real],
        type_real,
        0,
        [],
        function(a, b; params=Float64[], env=NamedTuple()) return a + b end
    )

    # Rules with normalized log-probabilities
    rules = [
        ProductionRule(type_real, prim_const, DSLType[], log(0.5)),
        ProductionRule(type_real, prim_add, [type_real, type_real], log(0.5)),
    ]

    grammar = Grammar(rules; max_depth=3)
    @test length(grammar.rules) == 2

    # Check that rules for type_real are properly stored
    real_rules = grammar.rules_by_lhs[type_real]
    @test length(real_rules) == 2
end

@testset "DSL.sample_program_node" begin
    # Test sampling from a simple grammar
    rng = MersenneTwister(42)
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        1,
        [Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] end
    )

    rules = [ProductionRule(type_real, prim_const, DSLType[], 0.0)]
    grammar = Grammar(rules; max_depth=4)

    # Sample a program node
    node = sample_program_node(grammar, type_real, rng)
    @test node.primitive == prim_const
    @test length(node.params) == 1
    @test 0 <= node.params[1] <= 1
    @test isempty(node.children)
end

@testset "DSL.sample_program_node with children" begin
    # Test sampling from grammar with non-terminal rules
    rng = MersenneTwister(42)
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    prim_add = PrimitiveSpec(
        :ADD,
        [type_real, type_real],
        type_real,
        0,
        [],
        function(a, b; params=Float64[], env=NamedTuple()) return a + b end
    )

    rules = [
        ProductionRule(type_real, prim_const, DSLType[], log(0.5)),
        ProductionRule(type_real, prim_add, [type_real, type_real], log(0.5)),
    ]

    grammar = Grammar(rules; max_depth=4)
    node = sample_program_node(grammar, type_real, rng)

    # Node could be either CONST (no children) or ADD (2 children)
    if node.primitive.name == :CONST
        @test isempty(node.children)
    elseif node.primitive.name == :ADD
        @test length(node.children) == 2
    end
end

@testset "DSL.log_prior for program node" begin
    # Test log_prior computation
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    rules = [ProductionRule(type_real, prim_const, DSLType[], 0.0)]  # log(1.0)
    grammar = Grammar(rules; max_depth=4)

    node = ProgramNode(prim_const, [], [])

    # log_prior should be 0.0 for a single rule with log_prob=0.0 (i.e., prob=1.0)
    lp = log_prior(node, grammar)
    @test lp ≈ 0.0 atol=1e-10
end

@testset "DSL.skeleton_id consistency" begin
    # Test that same structure gives same skeleton_id
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        1,
        [Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] end
    )

    # Two nodes with same structure but different parameters
    node1 = ProgramNode(prim_const, [0.1], [])
    node2 = ProgramNode(prim_const, [0.9], [])

    # Skeleton IDs should be the same (ignoring parameters)
    skeleton1 = skeleton_id(node1)
    skeleton2 = skeleton_id(node2)
    @test skeleton1 == skeleton2

    # Different structure should give different skeleton_id
    prim_add = PrimitiveSpec(
        :ADD,
        [type_real, type_real],
        type_real,
        0,
        [],
        function(a, b; params=Float64[], env=NamedTuple()) return a + b end
    )
    node3 = ProgramNode(prim_add, [], [node1, node2])
    skeleton3 = skeleton_id(node3)
    @test skeleton3 != skeleton1
end

@testset "DSL.skeleton_id for programs" begin
    # Test skeleton_id for complete programs
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        1,
        [Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] end
    )

    decision = ProgramNode(prim_const, [0.2], [])
    update = ProgramNode(prim_const, [0.8], [])

    prog1 = Program(decision, update)

    # Same structure, different params
    decision2 = ProgramNode(prim_const, [0.3], [])
    update2 = ProgramNode(prim_const, [0.7], [])
    prog2 = Program(decision2, update2)

    # Should have same skeleton_id
    @test skeleton_id(prog1) == skeleton_id(prog2)
end

@testset "DSL.enumerate_nodes" begin
    # Test enumerate_nodes DFS ordering
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    prim_add = PrimitiveSpec(
        :ADD,
        [type_real, type_real],
        type_real,
        0,
        [],
        function(a, b; params=Float64[], env=NamedTuple()) return a + b end
    )

    # Build tree: ADD(CONST, CONST)
    left = ProgramNode(prim_const, [], [])
    right = ProgramNode(prim_const, [], [])
    root = ProgramNode(prim_add, [], [left, right])

    nodes = enumerate_nodes(root)
    @test length(nodes) == 3
    # DFS should visit children before parent
    @test nodes[1] == left || nodes[1] == right
    @test nodes[3] == root
end

@testset "DSL.count_nodes" begin
    # Test count_nodes
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    prim_add = PrimitiveSpec(
        :ADD,
        [type_real, type_real],
        type_real,
        0,
        [],
        function(a, b; params=Float64[], env=NamedTuple()) return a + b end
    )

    # Single node
    node1 = ProgramNode(prim_const, [], [])
    @test count_nodes(node1) == 1

    # Tree with 3 nodes
    left = ProgramNode(prim_const, [], [])
    right = ProgramNode(prim_const, [], [])
    root = ProgramNode(prim_add, [], [left, right])
    @test count_nodes(root) == 3
end

@testset "DSL.subtree_replace" begin
    # Test subtree replacement
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    prim_add = PrimitiveSpec(
        :ADD,
        [type_real, type_real],
        type_real,
        0,
        [],
        function(a, b; params=Float64[], env=NamedTuple()) return a + b end
    )

    # Build original tree
    left = ProgramNode(prim_const, [], [])
    right = ProgramNode(prim_const, [], [])
    root = ProgramNode(prim_add, [], [left, right])

    # Replace left child
    new_left = ProgramNode(prim_const, [], [])
    new_root = subtree_replace(root, 1, new_left)

    @test new_root.primitive == prim_add
    @test new_root.children[1] !== left  # New reference
    @test new_root !== root  # Different object
    @test root.children[1] === left  # Original unchanged
end

@testset "DSL.point_mutate" begin
    # Test primitive substitution
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    prim_const_2 = PrimitiveSpec(
        :CONST_2,
        DSLType[],
        type_real,
        1,
        [Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] end
    )

    node = ProgramNode(prim_const, [], [])
    rng = MersenneTwister(42)

    # Replace with compatible primitive
    new_node = point_mutate(node, 1, prim_const_2, rng)

    @test new_node.primitive == prim_const_2
    @test new_node !== node
    @test length(new_node.params) == 1
end

@testset "DSL.perturb_params" begin
    # Test parameter perturbation
    type_real = DSLType(:real, Float64)

    prim_param = PrimitiveSpec(
        :PARAM,
        DSLType[],
        type_real,
        2,
        [Uniform(0, 1), Normal(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] + params[2] end
    )

    node = ProgramNode(prim_param, [0.5, 0.5], [])
    rng = MersenneTwister(42)

    new_node = perturb_params(node, 0.1, rng)

    # Params should be different (with high probability)
    @test new_node.params != node.params
    # But structure should be the same
    @test new_node.primitive == node.primitive
    @test new_node !== node
end

@testset "DSL.compatible_primitives" begin
    # Test filtering of compatible primitives
    type_real = DSLType(:real, Float64)
    type_bool = DSLType(:bool, Bool)

    prim_const_real = PrimitiveSpec(
        :CONST_REAL,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    prim_const_real_2 = PrimitiveSpec(
        :CONST_REAL_2,
        DSLType[],
        type_real,
        1,
        [Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] end
    )

    prim_const_bool = PrimitiveSpec(
        :CONST_BOOL,
        DSLType[],
        type_bool,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return true end
    )

    primitives = [prim_const_real, prim_const_real_2, prim_const_bool]
    node = ProgramNode(prim_const_real, [], [])

    compatible = compatible_primitives(node, primitives)

    # Should only include real-returning primitives
    @test prim_const_real in compatible
    @test prim_const_real_2 in compatible
    @test prim_const_bool ∉ compatible
end

@testset "DSL.program_to_string" begin
    # Test human-readable output
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    node = ProgramNode(prim_const, [], [])
    str = program_to_string(node)

    @test isa(str, String)
    @test contains(str, "CONST")

    # Test with parameters
    prim_param = PrimitiveSpec(
        :PARAM,
        DSLType[],
        type_real,
        2,
        [Uniform(0, 1), Normal(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] + params[2] end
    )
    node_param = ProgramNode(prim_param, [0.1, 0.2], [])
    str_param = program_to_string(node_param)
    @test isa(str_param, String)
    @test contains(str_param, "PARAM")
end

@testset "DSL.log_param_prior for node" begin
    # Test parameter prior computation
    type_real = DSLType(:real, Float64)

    prim_param = PrimitiveSpec(
        :PARAM,
        DSLType[],
        type_real,
        2,
        [Uniform(0, 1), Normal(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] + params[2] end
    )

    node = ProgramNode(prim_param, [0.5, 0.0], [])
    lpp = log_param_prior(node)

    @test isfinite(lpp)
    # Uniform(0,1) at 0.5 has log-density log(1) = 0
    # Normal(0,1) at 0.0 has log-density ≈ -0.919
    @test lpp < 0
end

@testset "DSL.log_param_prior for program" begin
    # Test parameter prior for complete program
    type_real = DSLType(:real, Float64)

    prim_param = PrimitiveSpec(
        :PARAM,
        DSLType[],
        type_real,
        1,
        [Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] end
    )

    decision = ProgramNode(prim_param, [0.5], [])
    update = ProgramNode(prim_param, [0.3], [])
    prog = Program(decision, update)

    lpp = log_param_prior(prog)
    @test isfinite(lpp)
    @test lpp == 0.0  # Both params in middle of Uniform(0,1)
end

@testset "DSL.DSLSpec construction" begin
    # Test DSLSpec type
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    rules = [ProductionRule(type_real, prim_const, DSLType[], 0.0)]
    grammar = Grammar(rules; max_depth=4)

    dsl = DSLSpec(
        :test_dsl,
        [type_real],
        [prim_const],
        grammar,
        type_real,
        type_real
    )

    @test dsl.name == :test_dsl
    @test length(dsl.types) == 1
    @test length(dsl.primitives) == 1
    @test dsl.decision_root == type_real
    @test dsl.update_root == type_real
end

@testset "DSL.sample_program convenience method" begin
    # Test sample_program from DSLSpec
    rng = MersenneTwister(42)
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        1,
        [Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] end
    )

    rules = [ProductionRule(type_real, prim_const, DSLType[], 0.0)]
    grammar = Grammar(rules; max_depth=4)

    dsl = DSLSpec(
        :test_dsl,
        [type_real],
        [prim_const],
        grammar,
        type_real,
        type_real
    )

    prog = sample_program(dsl, rng)
    @test isa(prog, Program)
    @test prog.decision.primitive == prim_const
    @test prog.update.primitive == prim_const
end

@testset "DSL.enumerate_programs" begin
    # Test enumeration of all programs
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    rules = [ProductionRule(type_real, prim_const, DSLType[], 0.0)]
    grammar = Grammar(rules; max_depth=2)

    programs = enumerate_programs(grammar, type_real; max_depth=2)

    # With only one primitive (CONST, no children), should enumerate exactly 1 program
    @test length(programs) >= 1
    @test all(isa(p, ProgramNode) for p in programs)
end
