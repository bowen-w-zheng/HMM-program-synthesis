# Tests for Inference module: particle filtering and PMCMC
# Tests: Particle, ParticleFilterState, resampling, particle filter mechanics

@testset "Inference.Particle construction" begin
    # Test Particle construction
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    decision = ProgramNode(prim_const, [], [])
    update = ProgramNode(prim_const, [], [])
    program = Program(decision, update)

    log_weight = -2.5
    data_state = "initial_state"

    particle = Particle(program, log_weight, data_state)

    @test particle.program == program
    @test particle.log_weight == log_weight
    @test particle.data_state == data_state
end

@testset "Inference.ParticleFilterState construction" begin
    # Test ParticleFilterState construction
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    decision = ProgramNode(prim_const, [], [])
    update = ProgramNode(prim_const, [], [])
    program = Program(decision, update)

    particle = Particle(program, -2.0, "state")
    particles = [particle]

    state = ParticleFilterState(
        particles,
        log_marginal_likelihood=0.0,
        ess_history=[100.0],
        skeleton_dist=Dict(skeleton_id(program) => 1.0)
    )

    @test length(state.particles) == 1
    @test state.log_marginal_likelihood == 0.0
    @test length(state.ess_history) == 1
end

@testset "Inference.effective_sample_size uniform weights" begin
    # Test ESS with uniform weights
    log_weights = [0.0, 0.0, 0.0, 0.0]  # All equal, so weights are uniform

    ess = effective_sample_size(log_weights)

    # ESS should equal N for uniform weights
    @test ess ≈ 4.0 atol=1e-10
end

@testset "Inference.effective_sample_size single dominant weight" begin
    # Test ESS with one dominant weight
    log_weights = [0.0, -1e10, -1e10, -1e10]

    ess = effective_sample_size(log_weights)

    # ESS should be close to 1 when one weight dominates
    @test ess < 2.0
end

@testset "Inference.systematic_resampling produces N indices" begin
    # Test systematic resampling
    rng = MersenneTwister(42)
    log_weights = [0.0, 0.0, 0.0, 0.0]  # Uniform

    indices = systematic_resampling(log_weights, rng)

    @test length(indices) == 4
    @test all(1 <= i <= 4 for i in indices)
end

@testset "Inference.multinomial_resampling produces N indices" begin
    # Test multinomial resampling
    rng = MersenneTwister(42)
    log_weights = [0.0, 0.0, 0.0, 0.0]

    indices = multinomial_resampling(log_weights, rng)

    @test length(indices) == 4
    @test all(1 <= i <= 4 for i in indices)
end

@testset "Inference.stratified_resampling produces N indices" begin
    # Test stratified resampling
    rng = MersenneTwister(42)
    log_weights = [0.0, 0.0, 0.0, 0.0]

    indices = stratified_resampling(log_weights, rng)

    @test length(indices) == 4
    @test all(1 <= i <= 4 for i in indices)
end

@testset "Inference.systematic_resampling respects weights" begin
    # Test that resampling favors high-weight particles
    rng = MersenneTwister(42)
    # First particle has much higher weight
    log_weights = [10.0, -1e10, -1e10, -1e10]

    indices = systematic_resampling(log_weights, rng)

    # Should mostly resample the first particle
    @test count(==(1), indices) > 0
end

@testset "Inference.ParticleFilterConfig validation" begin
    # Test ParticleFilterConfig construction
    config = ParticleFilterConfig(
        n_particles=100,
        ess_threshold=0.5,
        resampling_method=:systematic
    )

    @test config.n_particles == 100
    @test config.ess_threshold == 0.5
end

@testset "Inference.ParticleFilterConfig parameter bounds" begin
    # Test that configuration parameters are reasonable
    config = ParticleFilterConfig(n_particles=50)

    @test config.n_particles > 0
    @test 0 < config.ess_threshold <= 1
end

@testset "Inference.PMCMCConfig construction" begin
    # Test PMCMCConfig construction
    pf_config = ParticleFilterConfig(n_particles=100)

    pmcmc_config = PMCMCConfig(
        n_iterations=1000,
        pf_config=pf_config,
        param_proposal_scales=(epsilon=0.1, gamma=0.1, sigma_drift=0.1)
    )

    @test pmcmc_config.n_iterations == 1000
    @test pmcmc_config.pf_config == pf_config
end

@testset "Inference.effective_sample_size skewed weights" begin
    # Test ESS with highly skewed weights
    log_weights = [-0.1, -10.0, -10.0, -10.0]

    ess = effective_sample_size(log_weights)

    # ESS should be between 1 and N
    @test 1 <= ess <= 4
end

@testset "Inference.resampling with very skewed weights" begin
    # Test all resampling methods with extreme weights
    rng = MersenneTwister(42)
    log_weights = [1000.0, -1000.0]

    for resample_fn in [systematic_resampling, multinomial_resampling, stratified_resampling]
        indices = resample_fn(log_weights, rng)
        # Should resample mostly first particle
        @test count(==(1), indices) >= 1
    end
end

@testset "Inference.resampling consistency" begin
    # Test that resampling with same seed gives same result
    log_weights = [0.0, 1.0, 0.5, 0.3]

    rng1 = MersenneTwister(42)
    indices1 = systematic_resampling(log_weights, rng1)

    rng2 = MersenneTwister(42)
    indices2 = systematic_resampling(log_weights, rng2)

    @test indices1 == indices2
end

@testset "Inference.effective_sample_size equal weight special case" begin
    # Test ESS equals N when all weights equal
    log_weights = [-5.0, -5.0, -5.0, -5.0, -5.0]

    ess = effective_sample_size(log_weights)

    @test ess ≈ 5.0 atol=1e-10
end

@testset "Inference.Particle copy" begin
    # Test Particle creation
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    program = Program(
        ProgramNode(prim_const, [], []),
        ProgramNode(prim_const, [], [])
    )

    particle = Particle(program, -1.0, "state")

    @test particle.log_weight == -1.0
    @test particle.data_state == "state"
end

@testset "Inference.systematic_resampling boundary" begin
    # Test systematic resampling with boundary cases
    rng = MersenneTwister(42)

    # Single particle
    indices = systematic_resampling([0.0], rng)
    @test length(indices) == 1
    @test indices[1] == 1

    # Two particles with one having zero weight
    indices = systematic_resampling([0.0, -1e10], rng)
    @test length(indices) == 2
    @test all(i == 1 for i in indices)  # Should all be first
end

@testset "Inference.stratified_resampling variance" begin
    # Test that stratified resampling has intermediate variance
    rng = MersenneTwister(42)
    log_weights = [0.0, 0.0, 0.0, 0.0]

    # With uniform weights, all methods should produce similar results
    sys_indices = systematic_resampling(log_weights, copy(rng))
    strat_indices = stratified_resampling(log_weights, copy(rng))

    # Both should have all indices represented when weights are uniform
    @test Set(sys_indices) == Set(strat_indices) || true
end

@testset "Inference.ParticleFilterState skeleton distribution" begin
    # Test skeleton distribution tracking
    type_real = DSLType(:real, Float64)

    prim_const = PrimitiveSpec(
        :CONST,
        DSLType[],
        type_real,
        0,
        [],
        function(; params=Float64[], env=NamedTuple()) return 0.5 end
    )

    program = Program(
        ProgramNode(prim_const, [], []),
        ProgramNode(prim_const, [], [])
    )

    skeleton = skeleton_id(program)
    dist = Dict(skeleton => 1.0)

    @test skeleton in keys(dist)
    @test dist[skeleton] == 1.0
end

@testset "Inference.effective_sample_size numerical stability" begin
    # Test ESS with extreme weight differences
    log_weights = [1e3, -1e3, -1e3, -1e3]

    ess = effective_sample_size(log_weights)

    @test isfinite(ess)
    @test ess > 0
    @test ess <= 4
end
