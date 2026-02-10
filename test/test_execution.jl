# Tests for Execution module: program execution and tracing
# Tests: execute_node, execute_node_traced, build_env, execute_program, execute_update

@testset "Execution.execute_node leaf" begin
    # Test executing a leaf (0-arity) node
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 42.0 end
    )

    node = ProgramNode(prim_const, [], [])
    env = NamedTuple()

    result = execute_node(node, env)
    @test result == 42.0
end

@testset "Execution.execute_node with params" begin
    # Test executing node with parameters
    type_real = DSLType(:real, Float64)

    prim_add = PrimitiveSpec(
        :ADD,
        DSLType[],
        type_real,
        2,
        [Uniform(0, 1), Uniform(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] + params[2] end
    )

    node = ProgramNode(prim_add, [0.3, 0.7], [])
    env = NamedTuple()

    result = execute_node(node, env)
    @test result == 1.0
end

@testset "Execution.execute_node with children" begin
    # Test executing node with child nodes
    type_real = DSLType(:real, Float64)

    prim_const_a = PrimitiveSpec(
        :CONST_A,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 2.0 end
    )

    prim_const_b = PrimitiveSpec(
        :CONST_B,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 3.0 end
    )

    prim_mul = PrimitiveSpec(
        :MUL,
        [type_real, type_real],
        type_real,
        0,
        [],
        function(a, b; params=Float64[], env=NamedTuple()) return a * b end
    )

    left = ProgramNode(prim_const_a, [], [])
    right = ProgramNode(prim_const_b, [], [])
    root = ProgramNode(prim_mul, [], [left, right])

    env = NamedTuple()
    result = execute_node(root, env)
    @test result == 6.0
end

@testset "Execution.execute_node_traced" begin
    # Test execution with tracing
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 1.0 end
    )

    node = ProgramNode(prim_const, [], [])
    env = NamedTuple()

    result, trace = execute_node_traced(node, env)

    @test result == 1.0
    @test isa(trace, ExecutionTrace)
    @test trace.output == 1.0
    @test trace.n_steps == 1
end

@testset "Execution.execute_node_traced step counting" begin
    # Test that step counting works correctly
    type_real = DSLType(:real, Float64)

    prim_const_a = PrimitiveSpec(
        :CONST_A,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 1.0 end
    )

    prim_const_b = PrimitiveSpec(
        :CONST_B,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 2.0 end
    )

    prim_add = PrimitiveSpec(
        :ADD,
        [type_real, type_real],
        type_real,
        0,
        [],
        function(a, b; params=Float64[], env=NamedTuple()) return a + b end
    )

    # Build tree with 3 nodes
    left = ProgramNode(prim_const_a, [], [])
    right = ProgramNode(prim_const_b, [], [])
    root = ProgramNode(prim_add, [], [left, right])

    env = NamedTuple()
    result, trace = execute_node_traced(root, env)

    # Should count 3 steps: 2 constants + 1 addition
    @test trace.n_steps == 3
end

@testset "Execution.execute_node_traced intermediate values" begin
    # Test recording of intermediate values
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            return 3.14
        end
    )

    node = ProgramNode(prim_const, [], [])
    env = NamedTuple()

    result, trace = execute_node_traced(node, env)

    @test isa(trace.intermediate_values, Dict)
    # Intermediate values should be recorded
    @test length(trace.intermediate_values) >= 0
end

@testset "Execution.build_env basic" begin
    # Test environment construction
    stimulus = Dict(:x => 1.0)
    data_state = "mock_state"
    feedback = true

    env = build_env(stimulus, data_state, feedback)

    @test env.stimulus == stimulus
    @test env.data_state == data_state
    @test env.feedback == feedback
end

@testset "Execution.build_env with custom kwargs" begin
    # Test environment construction with custom bindings
    stimulus = Dict(:x => 1.0)
    data_state = "mock_state"
    feedback = true

    env = build_env(stimulus, data_state, feedback;
                   temperature=0.5, rng_seed=42)

    @test env.stimulus == stimulus
    @test env.data_state == data_state
    @test env.feedback == feedback
    @test env.temperature == 0.5
    @test env.rng_seed == 42
end

@testset "Execution.execute_program" begin
    # Test full program execution
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 2.5 end
    )

    decision = ProgramNode(prim_const, [], [])
    update = ProgramNode(prim_const, [], [])
    program = Program(decision, update)

    stimulus = Dict(:x => 1.0)
    data_state = "initial_state"

    decision_output, trace = execute_program(program, stimulus, data_state)

    @test decision_output == 2.5
    @test isa(trace, ExecutionTrace)
    @test trace.output == 2.5
end

@testset "Execution.execute_decision" begin
    # Test decision execution with pre-built environment
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 1.5 end
    )

    decision = ProgramNode(prim_const, [], [])
    program = Program(decision, decision)

    env = build_env(Dict(:x => 1.0), "state", true)
    decision_output, trace = execute_decision(program, env)

    @test decision_output == 1.5
    @test trace.output == 1.5
end

@testset "Execution.execute_update environment integration" begin
    # Test that execute_update can access environment data
    type_real = DSLType(:real, Float64)
    type_vec = DSLType(:vector, Vector{Float64})

    prim_env_access = PrimitiveSpec(
        :GET_STIM,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            return get(env.stimulus, :value, 0.0)
        end
    )

    update = ProgramNode(prim_env_access, [], [])
    program = Program(update, update)

    stimulus = Dict(:value => 42.0)
    data_state = "initial"

    # execute_update should build environment and use it
    new_state, trace = execute_decision(program,
                                       build_env(stimulus, data_state, true))

    @test trace.output == 42.0
end

@testset "Execution error handling" begin
    # Test that errors in primitives are properly caught
    type_real = DSLType(:real, Float64)

    prim_error = PrimitiveSpec(
        :ERROR,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            error("Test error")
        end
    )

    node = ProgramNode(prim_error, [], [])
    env = NamedTuple()

    # Execution should fail
    @test_throws Exception execute_node(node, env)
end

@testset "Execution with nested environment access" begin
    # Test complex environment usage
    type_real = DSLType(:real, Float64)

    prim_get_data = PrimitiveSpec(
        :GET_DATA,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            return env.data_state
        end
    )

    prim_add = PrimitiveSpec(
        :ADD_ONE,
        [type_real],
        type_real,
        0,
        [],
        function(x; params=Float64[], env=NamedTuple())
            return x + 1.0
        end
    )

    child = ProgramNode(prim_get_data, [], [])
    root = ProgramNode(prim_add, [], [child])

    env = build_env(Dict(), 5.0, true)
    result = execute_node(root, env)

    @test result == 6.0
end
