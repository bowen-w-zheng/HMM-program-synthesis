# Tests for Core module types and basic functionality
# Tests: DSLType, PrimitiveSpec, ProgramNode, Program, SkeletonID, GlobalParams, TransitionType

@testset "Core.DSLType" begin
    # Test DSLType construction and equality
    type_a = DSLType(:real, Float64)
    type_b = DSLType(:real, Float64)
    type_c = DSLType(:int, Int64)

    @test type_a == type_b
    @test type_a != type_c
    @test hash(type_a) == hash(type_b)
    @test hash(type_a) != hash(type_c)
end

@testset "Core.PrimitiveSpec" begin
    # Test PrimitiveSpec construction and equality
    type_real = DSLType(:real, Float64)
    type_bool = DSLType(:bool, Bool)

    # Create a simple primitive spec
    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    prim_const_2 = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.6 end  # Different implementation
    )

    # Specs with same name should be equal
    @test prim_const == prim_const_2
    @test hash(prim_const) == hash(prim_const_2)

    # Different name
    prim_other = PrimitiveSpec(
        :OTHER,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )
    @test prim_const != prim_other
end

@testset "Core.ProgramNode" begin
    # Test ProgramNode construction, copy, and equality
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    # Create a simple leaf node
    node1 = ProgramNode(prim_const, [], [])
    @test node1.primitive == prim_const
    @test isempty(node1.params)
    @test isempty(node1.children)

    # Test copy
    node1_copy = copy(node1)
    @test node1_copy == node1
    @test node1_copy !== node1  # Different object

    # Create node with parameters
    prim_param = PrimitiveSpec(
        :PARAM,
        DSLType[],
        type_real,
        2,
        [Uniform(0, 1), Normal(0, 1)],
        function(; params=Float64[], env=NamedTuple()) return params[1] + params[2] end
    )
    node2 = ProgramNode(prim_param, [0.3, 0.7], [])
    node2_copy = copy(node2)
    @test node2_copy == node2
    @test node2_copy.params == node2.params
    @test node2_copy.params !== node2.params  # Separate vector

    # Create tree with children
    node3 = ProgramNode(prim_const, [], [node1, node2])
    node3_copy = copy(node3)
    @test node3_copy == node3
    @test node3_copy.children !== node3.children
    @test node3_copy.children[1] !== node3.children[1]  # Deep copy

    # Test equality
    @test node1 == ProgramNode(prim_const, [], [])
    @test node1 != node2

    # Test hashing
    node_set = Set([node1, ProgramNode(prim_const, [], [])])
    @test length(node_set) == 1  # Same node added twice
end

@testset "Core.Program" begin
    # Test Program construction and copy
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    decision_node = ProgramNode(prim_const, [], [])
    update_node = ProgramNode(prim_const, [], [])

    prog = Program(decision_node, update_node)
    @test prog.decision == decision_node
    @test prog.update == update_node

    # Test copy
    prog_copy = copy(prog)
    @test prog_copy == prog
    @test prog_copy.decision !== prog.decision
    @test prog_copy.update !== prog.update

    # Test equality
    prog2 = Program(decision_node, update_node)
    @test prog == prog2

    # Different programs should not be equal
    decision_node_2 = ProgramNode(prim_const, [0.5], [])
    prog3 = Program(decision_node_2, update_node)
    @test prog != prog3

    # Test hashing
    prog_set = Set([prog, Program(decision_node, update_node)])
    @test length(prog_set) == 1
end

@testset "Core.SkeletonID" begin
    # Test SkeletonID equality and hashing
    skeleton1 = SkeletonID(0x1234567890abcdef)
    skeleton2 = SkeletonID(0x1234567890abcdef)
    skeleton3 = SkeletonID(0xfedcba0987654321)

    @test skeleton1 == skeleton2
    @test skeleton1 != skeleton3
    @test hash(skeleton1) == hash(skeleton2)
    @test hash(skeleton1) != hash(skeleton3)
end

@testset "Core.TransitionType" begin
    # Test TransitionType enum values
    @test PERSIST == TransitionType(0)
    @test DRIFT == TransitionType(1)
    @test JUMP == TransitionType(2)

    # Test that they are distinct
    @test PERSIST != DRIFT
    @test DRIFT != JUMP
    @test PERSIST != JUMP

    # Test conversion to integer
    @test Integer(PERSIST) == 0
    @test Integer(DRIFT) == 1
    @test Integer(JUMP) == 2
end

@testset "Core.GlobalParams" begin
    # Test GlobalParams construction and validation
    emission_params = (temperature=1.0, lapse_rate=0.05)

    # Valid parameters
    gp = GlobalParams(0.1, 0.5, 0.3, emission_params)
    @test gp.epsilon == 0.1
    @test gp.gamma == 0.5
    @test gp.sigma_drift == 0.3
    @test gp.emission_params == emission_params

    # Test validation
    @test validate_global_params(gp) == true

    # Test invalid parameters
    @test_throws AssertionError validate_global_params(
        GlobalParams(0.0, 0.5, 0.3, emission_params)  # epsilon must be > 0
    )
    @test_throws AssertionError validate_global_params(
        GlobalParams(1.0, 0.5, 0.3, emission_params)  # epsilon must be < 1
    )
    @test_throws AssertionError validate_global_params(
        GlobalParams(0.5, -0.1, 0.3, emission_params)  # gamma must be > 0
    )
    @test_throws AssertionError validate_global_params(
        GlobalParams(0.5, 1.5, 0.3, emission_params)  # gamma must be < 1
    )
    @test_throws AssertionError validate_global_params(
        GlobalParams(0.5, 0.5, -0.1, emission_params)  # sigma_drift must be > 0
    )

    # Test show method produces output
    io = IOBuffer()
    show(io, gp)
    output = String(take!(io))
    @test contains(output, "GlobalParams")
end

@testset "Core.ExecutionTrace" begin
    # Test ExecutionTrace construction
    trace = ExecutionTrace(
        0.42,
        5,
        Dict(:intermediate_1 => 0.1, :intermediate_2 => 0.3)
    )

    @test trace.output == 0.42
    @test trace.n_steps == 5
    @test trace.intermediate_values[:intermediate_1] == 0.1

    # Test show method
    io = IOBuffer()
    show(io, trace)
    output = String(take!(io))
    @test contains(output, "ExecutionTrace")
    @test contains(output, "5")  # n_steps
end
