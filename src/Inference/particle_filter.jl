"""
    ParticleFilterConfig

Configuration for the particle filter.

# Fields
- `n_particles::Int`: Number of particles (default: 500)
- `ess_threshold::Float64`: ESS threshold for resampling, as fraction of N (default: 0.5)
  - Resample when ESS < ess_threshold * n_particles
- `n_rejuv_steps::Int`: Number of MCMC rejuvenation steps after resampling (default: 10)
- `resampling::Symbol`: Resampling method (:systematic, :multinomial, :stratified)
"""
struct ParticleFilterConfig
    n_particles::Int
    ess_threshold::Float64
    n_rejuv_steps::Int
    resampling::Symbol

    function ParticleFilterConfig(
        n_particles::Int=500,
        ess_threshold::Float64=0.5,
        n_rejuv_steps::Int=10,
        resampling::Symbol=:systematic
    )
        @assert n_particles > 0 "n_particles must be positive"
        @assert 0 < ess_threshold <= 1 "ess_threshold must be in (0, 1]"
        @assert n_rejuv_steps >= 0 "n_rejuv_steps must be non-negative"
        @assert resampling in (:systematic, :multinomial, :stratified) "resampling must be :systematic, :multinomial, or :stratified"
        new(n_particles, ess_threshold, n_rejuv_steps, resampling)
    end
end

"""
    initialize_pf(task::AbstractTask, kernel::TransitionKernel,
                   config::ParticleFilterConfig, rng::AbstractRNG)::ParticleFilterState

Initialize the particle filter by sampling programs from the PCFG prior.

Each particle is initialized with:
- A program sampled from the grammar prior
- The task's initial data state
- Log weight = 0 (uniform before first weighting)
- Ancestor index = itself
- Transition type = PERSIST (initialization, not a transition)

# Arguments
- `task::AbstractTask`: The task (provides DSL and initial data state)
- `kernel::TransitionKernel`: Transition kernel (contains grammar)
- `config::ParticleFilterConfig`: Filter configuration
- `rng::AbstractRNG`: Random number generator

# Returns
- `ParticleFilterState`: Initialized particle filter state
"""
function initialize_pf(
    task::AbstractTask,
    kernel::TransitionKernel,
    config::ParticleFilterConfig,
    rng::AbstractRNG
)::ParticleFilterState
    particles = Vector{Particle}(undef, config.n_particles)
    dsl = get_dsl(task)

    @inbounds for i in 1:config.n_particles
        # Sample a program from the prior
        program = sample_program(dsl, rng)

        # Copy the initial data state
        data_state = copy(get_initial_data_state(task))

        # Create particle with uniform weight
        particles[i] = Particle(
            program,
            data_state,
            0.0,  # log weight (will be updated after first observation)
            i,    # ancestor points to itself initially
            PERSIST
        )
    end

    return ParticleFilterState(
        particles,
        0.0,  # log_marginal_likelihood starts at 0
        0,    # step = 0 (before any observations)
        Float64[],  # ess_history
        Float64[]   # log_normalizers
    )
end

"""
    pf_step!(state::ParticleFilterState, observation, stimulus, feedback,
             task::AbstractTask, kernel::TransitionKernel,
             config::ParticleFilterConfig, rng::AbstractRNG)

Run one step of the particle filter for a single trial.

The PF step consists of:
1. **Propagation**: Apply transition kernel to each particle's program
2. **Execution**: Execute each particle's program on the stimulus
3. **Weighting**: Compute log-likelihood of observation under each particle
4. **Resampling**: If ESS drops below threshold, resample according to weights
5. **Rejuvenation**: Apply MCMC moves to rejuvenate particles (optional)
6. **State Update**: Apply update component to advance data states

The log_weight field is updated with log P(obs | particle) during weighting.

# Arguments
- `state::ParticleFilterState`: Current particle filter state (modified in place)
- `observation::Any`: Observed behavior (task-specific)
- `stimulus::Any`: Trial stimulus
- `feedback::Any`: Trial feedback
- `task::AbstractTask`: The task (provides log_likelihood)
- `kernel::TransitionKernel`: Transition kernel for propagation
- `config::ParticleFilterConfig`: Filter configuration
- `rng::AbstractRNG`: Random number generator
"""
function pf_step!(
    state::ParticleFilterState,
    observation,
    stimulus,
    feedback,
    task::AbstractTask,
    kernel::TransitionKernel,
    config::ParticleFilterConfig,
    rng::AbstractRNG
)
    particles = state.particles
    n = length(particles)

    # ========================================================================
    # 1. PROPAGATION: Apply transition kernel
    # ========================================================================
    @inbounds for i in 1:n
        new_program, transition_type = transition(particles[i].program, kernel, rng)
        particles[i].program = new_program
        particles[i].transition_type = transition_type
    end

    # ========================================================================
    # 2. EXECUTION: Execute each particle's program
    # ========================================================================
    # Pre-allocate execution traces to avoid allocations in the loop
    exec_traces = Vector{ExecutionTrace}(undef, n)

    @inbounds for i in 1:n
        # Build environment for execution
        env = build_env(stimulus, particles[i].data_state)

        # Execute the decision component
        decision_output, trace = execute_decision(particles[i].program, env)

        exec_traces[i] = trace
    end

    # ========================================================================
    # 3. WEIGHTING: Compute log-likelihood of observation
    # ========================================================================
    log_weights = Vector{Float64}(undef, n)

    @inbounds for i in 1:n
        log_lik = log_likelihood(
            task,
            observation,
            exec_traces[i],
            stimulus,
            particles[i].program
        )
        log_weights[i] = log_lik
    end

    # Compute log normalizing constant and update running marginal likelihood
    log_Z = logsumexp(log_weights) - log(n)
    state.log_marginal_likelihood += log_Z
    push!(state.log_normalizers, log_Z)

    # Update particle weights
    @inbounds for i in 1:n
        particles[i].log_weight = log_weights[i]
    end

    # ========================================================================
    # 4. RESAMPLING: If ESS drops below threshold
    # ========================================================================
    ess = effective_sample_size(state)
    push!(state.ess_history, ess)
    ess_threshold = config.ess_threshold * n

    if ess < ess_threshold
        # Choose resampling method
        ancestors = if config.resampling == :systematic
            systematic_resampling(log_weights, rng)
        elseif config.resampling == :multinomial
            multinomial_resampling(log_weights, rng)
        else  # :stratified
            stratified_resampling(log_weights, rng)
        end

        # Create resampled particles
        new_particles = Vector{Particle}(undef, n)
        @inbounds for i in 1:n
            ancestor_idx = ancestors[i]
            old_particle = particles[ancestor_idx]

            # Copy particle (deep copy for program and data state)
            new_particles[i] = Particle(
                copy(old_particle.program),
                copy(old_particle.data_state),
                0.0,  # Reset to uniform weight after resampling
                ancestor_idx,
                old_particle.transition_type
            )
        end

        state.particles = particles = new_particles

        # ====================================================================
        # 5. REJUVENATION: Apply MCMC moves after resampling
        # ====================================================================
        if config.n_rejuv_steps > 0
            @inbounds for i in 1:n
                rejuvenate!(
                    particles[i],
                    observation,
                    stimulus,
                    feedback,
                    task,
                    kernel,
                    config.n_rejuv_steps,
                    rng
                )
            end
        end
    end

    # ========================================================================
    # 6. STATE UPDATE: Apply update component to advance data states
    # ========================================================================
    @inbounds for i in 1:n
        new_state = execute_update(particles[i].program, particles[i].data_state, stimulus, feedback)
        particles[i].data_state = new_state
    end

    # Increment step counter
    state.step += 1
end

"""
    run_pf(observations::Vector, stimuli::Vector, feedbacks::Vector,
           task::AbstractTask, kernel::TransitionKernel,
           config::ParticleFilterConfig, rng::AbstractRNG)::ParticleFilterState

Run the complete particle filter over all trials.

For each trial (obs, stim, feedback), calls pf_step! to update the filter state.

# Arguments
- `observations::Vector`: Vector of observations (one per trial)
- `stimuli::Vector`: Vector of stimuli (one per trial)
- `feedbacks::Vector`: Vector of feedbacks (one per trial)
- `task::AbstractTask`: The task
- `kernel::TransitionKernel`: Transition kernel
- `config::ParticleFilterConfig`: Filter configuration
- `rng::AbstractRNG`: Random number generator

# Returns
- `ParticleFilterState`: Final particle filter state with full history
"""
function run_pf(
    observations::Vector,
    stimuli::Vector,
    feedbacks::Vector,
    task::AbstractTask,
    kernel::TransitionKernel,
    config::ParticleFilterConfig,
    rng::AbstractRNG
)::ParticleFilterState
    @assert length(observations) == length(stimuli) == length(feedbacks) "observations, stimuli, and feedbacks must have equal length"

    # Initialize the filter
    state = initialize_pf(task, kernel, config, rng)

    # Run the filter over all trials
    n_trials = length(observations)
    for trial in 1:n_trials
        pf_step!(
            state,
            observations[trial],
            stimuli[trial],
            feedbacks[trial],
            task,
            kernel,
            config,
            rng
        )
    end

    return state
end
