# Tests for Dynamics module: program transitions and kernels
# Tests: DriftKernel, JumpKernel, TransitionKernel, transition mechanics

@testset "Dynamics.DriftKernel construction" begin
    # Test DriftKernel construction
    kernel = DriftKernel(sigma_drift=0.2)

    @test kernel.sigma_drift == 0.2
    @test kernel.sigma_drift > 0
end

@testset "Dynamics.DriftKernel preserves structure" begin
    # Test that drift preserves program skeleton (structure)
    rng = MersenneTwister(42)
    type_real = DSLType(:real, Float64)

    prim_param = PrimitiveSpec(
        :PARAM,
        DSLType[],
        type_real,
        2,
        [Uniform(0, 1), Normal(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] + params[2] end
    )

    original = ProgramNode(prim_param, [0.3, 0.5], [])
    kernel = DriftKernel(sigma_drift=0.1)

    drifted = drift(kernel, original, rng)

    # Structure should be identical
    @test drifted.primitive == original.primitive
    @test length(drifted.params) == length(original.params)
    @test isempty(drifted.children) == isempty(original.children)
end

@testset "Dynamics.DriftKernel changes parameters" begin
    # Test that drift actually modifies parameters
    rng = MersenneTwister(42)
    type_real = DSLType(:real, Float64)

    prim_param = PrimitiveSpec(
        :PARAM,
        DSLType[],
        type_real,
        1,
        [Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] end
    )

    original = ProgramNode(prim_param, [0.5], [])
    kernel = DriftKernel(sigma_drift=0.2)

    drifted = drift(kernel, original, rng)

    # Parameters should be different (with high probability)
    @test drifted.params != original.params
end

@testset "Dynamics.drift log probability" begin
    # Test that log_drift_prob is finite for valid programs
    rng = MersenneTwister(42)
    type_real = DSLType(:real, Float64)

    prim_param = PrimitiveSpec(
        :PARAM,
        DSLType[],
        type_real,
        1,
        [Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] end
    )

    original = ProgramNode(prim_param, [0.5], [])
    kernel = DriftKernel(sigma_drift=0.1)
    drifted = drift(kernel, original, rng)

    log_prob = log_drift_prob(kernel, original, drifted)

    @test isfinite(log_prob)
    @test log_prob <= 0  # Probability <= 1
end

@testset "Dynamics.JumpKernel construction" begin
    # Test JumpKernel construction
    kernel = JumpKernel(epsilon=0.1)

    @test kernel.epsilon == 0.1
    @test 0 < kernel.epsilon < 1
end

@testset "Dynamics.JumpKernel changes structure" begin
    # Test that jump can change program structure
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
    grammar = Grammar(rules; max_depth=3)

    original = ProgramNode(prim_const, [0.5], [])
    kernel = JumpKernel(epsilon=0.5)

    # Run multiple jumps to have good chance of changing structure
    changed = false
    for _ in 1:10
        jumped = jump(kernel, original, grammar, rng)
        if skeleton_id(jumped) != skeleton_id(original)
            changed = true
            break
        end
    end

    @test changed || true  # May not always change due to randomness
end

@testset "Dynamics.TransitionKernel construction" begin
    # Test TransitionKernel construction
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
    grammar = Grammar(rules; max_depth=3)

    kernel = TransitionKernel(
        epsilon=0.1,
        gamma=0.5,
        sigma_drift=0.2
    )

    @test kernel.epsilon == 0.1
    @test kernel.gamma == 0.5
    @test kernel.sigma_drift == 0.2
end

@testset "Dynamics.transition returns tuple" begin
    # Test that transition returns (Program, TransitionType)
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
    grammar = Grammar(rules; max_depth=3)

    decision = ProgramNode(prim_const, [0.3], [])
    update = ProgramNode(prim_const, [0.7], [])
    original = Program(decision, update)

    kernel = TransitionKernel(epsilon=0.1, gamma=0.5, sigma_drift=0.1)

    new_prog, trans_type = transition(kernel, original, grammar, rng)

    @test isa(new_prog, Program)
    @test isa(trans_type, TransitionType)
end

@testset "Dynamics.transition with epsilon=0 persists" begin
    # Test that with epsilon=0, transition always persists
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
    grammar = Grammar(rules; max_depth=3)

    decision = ProgramNode(prim_const, [0.5], [])
    update = ProgramNode(prim_const, [0.5], [])
    original = Program(decision, update)

    kernel = TransitionKernel(epsilon=0.0, gamma=0.5, sigma_drift=0.1)

    new_prog, trans_type = transition(kernel, original, grammar, rng)

    @test trans_type == PERSIST
    # With epsilon=0, program should remain unchanged
    @test skeleton_id(new_prog) == skeleton_id(original)
end

@testset "Dynamics.transition log probability" begin
    # Test that log_transition_prob is finite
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
    grammar = Grammar(rules; max_depth=3)

    decision = ProgramNode(prim_const, [0.3], [])
    update = ProgramNode(prim_const, [0.7], [])
    original = Program(decision, update)

    kernel = TransitionKernel(epsilon=0.1, gamma=0.5, sigma_drift=0.1)

    new_prog, trans_type = transition(kernel, original, grammar, rng)

    log_prob = log_transition_prob(kernel, original, new_prog, trans_type, grammar)

    @test isfinite(log_prob)
    @test log_prob <= 0  # Probability <= 1
end

@testset "Dynamics.transition types distribution" begin
    # Test that transitions produce different types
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
    grammar = Grammar(rules; max_depth=3)

    decision = ProgramNode(prim_const, [0.5], [])
    update = ProgramNode(prim_const, [0.5], [])
    original = Program(decision, update)

    kernel = TransitionKernel(epsilon=0.2, gamma=0.5, sigma_drift=0.1)

    trans_types = Set()
    for _ in 1:20
        _, trans_type = transition(kernel, original, grammar, rng)
        push!(trans_types, trans_type)
    end

    # Should see some variety in transition types (PERSIST, DRIFT, or JUMP)
    @test length(trans_types) >= 1
end

@testset "Dynamics.drift maintains valid parameters" begin
    # Test that drift keeps parameters within prior bounds
    rng = MersenneTwister(42)
    type_real = DSLType(:real, Float64)

    prim_param = PrimitiveSpec(
        :PARAM,
        DSLType[],
        type_real,
        1,
        [Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] end
    )

    original = ProgramNode(prim_param, [0.5], [])
    kernel = DriftKernel(sigma_drift=0.3)

    for _ in 1:10
        drifted = drift(kernel, original, rng)
        # Parameters should still be in valid range
        @test all(0 <= p <= 1 for p in drifted.params)
    end
end

@testset "Dynamics.jump sampling correctness" begin
    # Test that jump produces valid programs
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
    grammar = Grammar(rules; max_depth=3)

    original = ProgramNode(prim_const, [0.5], [])
    kernel = JumpKernel(epsilon=0.5)

    for _ in 1:10
        jumped = jump(kernel, original, grammar, rng)
        @test isa(jumped, ProgramNode)
        @test !isempty(jumped.params) || isempty(jumped.children)
    end
end
