"""
    rejuvenate!(particle::Particle, observation, stimulus, feedback,
                task::AbstractTask, kernel::TransitionKernel,
                n_steps::Int, rng::AbstractRNG)

Apply n_steps of Metropolis-Hastings MCMC moves to a particle to increase diversity.

This function is used as part of the particle filter to address particle degeneracy.
After resampling, some particles are duplicated. This function applies MH moves to
diversify them, preventing collapse to a single particle.

Proposals alternate between two types:
1. **Drift move** (50% probability): Perturb continuous parameters (small changes)
2. **Jump move** (50% probability): Perform structural change (new primitives, new subtrees)

Acceptance is based on the Metropolis-Hastings ratio:
    α = min(1, exp(log_posterior(new) - log_posterior(old)))

where:
    log_posterior = log_likelihood(obs | program) + log_prior(program)

The log_prior is computed from the DSL grammar. The log_likelihood is computed
using the task's log_likelihood function.

# Arguments
- `particle::Particle`: The particle to rejuvenate (modified in place)
- `observation::Any`: Observed behavior (for likelihood computation)
- `stimulus::Any`: Trial stimulus
- `feedback::Any`: Trial feedback
- `task::AbstractTask`: The task (provides log_likelihood)
- `kernel::TransitionKernel`: Transition kernel (provides grammar and proposal probs)
- `n_steps::Int`: Number of MH iterations
- `rng::AbstractRNG`: Random number generator
"""
function rejuvenate!(
    particle::Particle,
    observation,
    stimulus,
    feedback,
    task::AbstractTask,
    kernel::TransitionKernel,
    n_steps::Int,
    rng::AbstractRNG
)
    if n_steps <= 0
        return
    end

    dsl = get_dsl(task)
    env = build_env(stimulus, particle.data_state)
    current_program = particle.program

    # Compute current posterior
    _, current_trace = execute_decision(current_program, env)
    current_log_lik = log_likelihood(task, observation, current_trace, stimulus, current_program)
    current_log_prior = log_prior(current_program, dsl.grammar)
    current_log_posterior = current_log_lik + current_log_prior

    # MH iterations
    for step in 1:n_steps
        # Choose proposal type: 50% drift, 50% jump
        if rand(rng) < 0.5
            # Drift proposal
            proposed_program, _ = transition(current_program, kernel, rng)
        else
            # Jump proposal
            proposed_program = jump(current_program, kernel.jump_kernel, rng)
        end

        # Compute proposed posterior
        _, proposed_trace = execute_decision(proposed_program, env)
        proposed_log_lik = log_likelihood(task, observation, proposed_trace, stimulus, proposed_program)
        proposed_log_prior = log_prior(proposed_program, dsl.grammar)
        proposed_log_posterior = proposed_log_lik + proposed_log_prior

        # MH acceptance ratio (log scale)
        log_alpha = proposed_log_posterior - current_log_posterior

        # Accept/reject
        if log(rand(rng)) < log_alpha
            # Accept
            current_program = proposed_program
            current_log_posterior = proposed_log_posterior
        end
        # If rejected, keep current_program unchanged
    end

    # Update the particle with the final program
    particle.program = current_program
end
