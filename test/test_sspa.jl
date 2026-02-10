# Tests for SSPA task module
# Tests: SSPATask, SSPAMemory, SSPA primitives, grammar, and emission

@testset "SSPA.SSPATask construction" begin
    # Test SSPATask construction with defaults
    task = SSPATask()

    @test isa(task, SSPATask)
    @test task_name(task) == :SSPA
end

@testset "SSPA.SSPATask get_dsl" begin
    # Test that get_dsl returns a valid DSLSpec
    task = SSPATask()
    dsl = get_dsl(task)

    @test isa(dsl, DSLSpec)
    @test dsl.name == :SSPA
    @test length(dsl.primitives) > 0
    @test length(dsl.types) > 0
end

@testset "SSPA.SSPATask get_initial_data_state" begin
    # Test initial data state
    task = SSPATask()
    state = get_initial_data_state(task)

    @test isa(state, SSPAMemory)
    # Memory should be initialized (typically zeros)
    @test size(state.memory, 1) == state.n_items
    @test size(state.memory, 2) == state.n_items
end

@testset "SSPA.SSPAMemory construction" begin
    # Test SSPAMemory construction
    n_items = 10
    memory = zeros(n_items, n_items)
    sspa_mem = SSPAMemory(memory, n_items)

    @test size(sspa_mem.memory) == (n_items, n_items)
    @test sspa_mem.n_items == n_items
end

@testset "SSPA.SSPAMemory copy" begin
    # Test SSPAMemory copy
    memory = zeros(5, 5)
    memory[1, 1] = 0.5
    sspa_mem = SSPAMemory(memory, 5)

    sspa_mem_copy = copy(sspa_mem)

    @test sspa_mem_copy.n_items == sspa_mem.n_items
    @test sspa_mem_copy.memory == sspa_mem.memory
    @test sspa_mem_copy.memory !== sspa_mem.memory  # Different object
end

@testset "SSPA.make_sspa_primitives" begin
    # Test that make_sspa_primitives returns expected primitives
    n_items = 10
    task = SSPATask(n_items=n_items)
    prims = make_sspa_primitives(n_items)

    # Should include key primitives
    prim_names = [p.name for p in prims]

    @test :LOOKUP in prim_names
    @test :COMPARE in prim_names
    @test :THRESHOLD in prim_names
end

@testset "SSPA.LOOKUP primitive" begin
    # Test LOOKUP primitive
    task = SSPATask(n_items=5)
    prims = make_sspa_primitives(5)
    lookup_prim = [p for p in prims if p.name == :LOOKUP][1]

    # Create memory
    memory = zeros(5, 5)
    memory[1, 2] = 0.7

    # Create environment with memory
    env = (data_state=SSPAMemory(memory, 5),)

    # LOOKUP should read from memory
    result = lookup_prim.execute(1, 2; params=[], env=env)

    @test result == 0.7
end

@testset "SSPA.COMPARE primitive" begin
    # Test COMPARE primitive
    task = SSPATask(n_items=5)
    prims = make_sspa_primitives(5)
    compare_prim = [p for p in prims if p.name == :COMPARE][1]

    # Create memory with different values
    memory = zeros(5, 5)
    memory[1, 2] = 0.8
    memory[1, 3] = 0.2

    # Compare can use memory normalization
    env = (data_state=SSPAMemory(memory, 5),)

    # COMPARE should normalize
    result = compare_prim.execute(0.8; params=[], env=env)

    @test 0 <= result <= 1
    @test isfinite(result)
end

@testset "SSPA.THRESHOLD primitive" begin
    # Test THRESHOLD primitive
    task = SSPATask(n_items=5)
    prims = make_sspa_primitives(5)
    threshold_prim = [p for p in prims if p.name == :THRESHOLD][1]

    # THRESHOLD compares value to parameter
    env = NamedTuple()

    # Test above threshold
    result_high = threshold_prim.execute(0.8; params=[0.5], env=env)
    @test result_high == true

    # Test below threshold
    result_low = threshold_prim.execute(0.2; params=[0.5], env=env)
    @test result_low == false
end

@testset "SSPA.DELTA_RULE primitive" begin
    # Test DELTA_RULE learning primitive
    task = SSPATask(n_items=5)
    prims = make_sspa_primitives(5)
    delta_prims = [p for p in prims if p.name == :DELTA_RULE]

    @test length(delta_prims) > 0  # Should exist

    delta_prim = delta_prims[1]

    # DELTA_RULE updates memory
    memory = zeros(5, 5)
    env = (data_state=SSPAMemory(memory, 5),)

    # Execute delta rule with learning rate parameter
    # Format: (cue, assoc, feedback, learning_rate)
    # delta_rule modifies memory in place or returns it

    @test delta_prim.n_params >= 1  # Should have learning rate parameter
end

@testset "SSPA.make_sspa_grammar" begin
    # Test grammar construction
    task = SSPATask(n_items=5)
    grammar = make_sspa_grammar(task)

    @test isa(grammar, Grammar)
    @test length(grammar.rules) > 0
end

@testset "SSPA.make_sspa_dsl" begin
    # Test DSL construction
    task = SSPATask(n_items=5)
    dsl = make_sspa_dsl(task)

    @test isa(dsl, DSLSpec)
    @test dsl.name == :SSPA
    @test length(dsl.primitives) > 0
    @test dsl.decision_root.name == :DECISION
    @test dsl.update_root.name == :UPDATE
end

@testset "SSPA.SSPAEmission construction" begin
    # Test SSPAEmission construction
    task = SSPATask()
    emission_params = get_emission_params(task)

    emission = SSPAEmission(
        temperature=emission_params.temperature,
        lapse_rate=emission_params.lapse_rate,
        sigma_rt=emission_params.sigma_rt
    )

    @test emission.temperature > 0
    @test 0 <= emission.lapse_rate <= 1
    @test emission.sigma_rt > 0
end

@testset "SSPA.SSPAEmission log_emission finite" begin
    # Test that log_emission returns finite values
    task = SSPATask(n_items=5)
    emission_params = get_emission_params(task)

    emission = SSPAEmission(
        temperature=emission_params.temperature,
        lapse_rate=emission_params.lapse_rate,
        sigma_rt=emission_params.sigma_rt
    )

    # Create a simple observation
    observation = SSPAObservation(
        cue=1,
        associate=2,
        response=true,
        correct=true,
        rt=0.5
    )

    # Create a simple program
    type_decision = DSLType(:DECISION, Bool)
    type_update = DSLType(:UPDATE, SSPAMemory)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_decision,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return true end
    )

    decision = ProgramNode(prim_const, [], [])

    prim_update = PrimitiveSpec(
        :NO_OP,
        DSLType[],
        type_update,
        0,
        [],
        function(; params=Float64[], env=NamedTuple())
            return env.data_state
        end
    )

    update = ProgramNode(prim_update, [], [])
    program = Program(decision, update)

    # Create execution trace
    trace = ExecutionTrace(true, 2, Dict())

    # Create stimulus
    stimulus = SSPAStimulus(cue=1, associate=2, is_target=true)

    # Evaluate likelihood
    log_lik = log_emission(emission, observation, trace, stimulus, program)

    @test isfinite(log_lik)
end

@testset "SSPA.SSPATask task_name" begin
    # Test task name
    task = SSPATask()

    @test task_name(task) == :SSPA
end

@testset "SSPA.SSPAObservation construction" begin
    # Test SSPAObservation
    obs = SSPAObservation(
        cue=1,
        associate=2,
        response=true,
        correct=false,
        rt=0.7
    )

    @test obs.cue == 1
    @test obs.associate == 2
    @test obs.response == true
    @test obs.correct == false
    @test obs.rt == 0.7
end

@testset "SSPA.SSPAStimulus construction" begin
    # Test SSPAStimulus
    stim = SSPAStimulus(cue=3, associate=4, is_target=true)

    @test stim.cue == 3
    @test stim.associate == 4
    @test stim.is_target == true
end

@testset "SSPA.SSPATask n_items parameter" begin
    # Test that n_items parameter is respected
    n = 7
    task = SSPATask(n_items=n)
    state = get_initial_data_state(task)

    @test state.n_items == n
    @test size(state.memory, 1) == n
    @test size(state.memory, 2) == n
end

@testset "SSPA.make_sspa_primitives correct count" begin
    # Test that we get the expected number of primitives
    n_items = 5
    prims = make_sspa_primitives(n_items)

    # Should have multiple primitive types
    @test length(prims) >= 5

    prim_names = [p.name for p in prims]
    # Key primitives should be present
    @test :LOOKUP in prim_names
    @test :COMPARE in prim_names || :CONST in prim_names
end

@testset "SSPA.SSPA primitives types compatibility" begin
    # Test that primitives have correct type signatures
    task = SSPATask(n_items=5)
    prims = make_sspa_primitives(5)

    for prim in prims
        # Each primitive should have proper type signature
        @test isa(prim.output_type, DSLType)
        @test isa(prim.input_types, Vector)
        @test prim.n_params >= 0
        @test length(prim.param_priors) == prim.n_params
    end
end

@testset "SSPA.SSPAEmission parameter ranges" begin
    # Test that emission parameters are in valid ranges
    task = SSPATask()
    emission_params = get_emission_params(task)

    @test emission_params.temperature > 0
    @test 0 <= emission_params.lapse_rate <= 1
    @test emission_params.sigma_rt > 0
end
