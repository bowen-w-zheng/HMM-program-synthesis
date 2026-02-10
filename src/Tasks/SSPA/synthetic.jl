# ============================================================================
# SSPA Synthetic Data Generation
# Essential for validation and testing
# ============================================================================

"""
    generate_synthetic_sspa(task::SSPATask, program_trajectory::Vector{Program},
                            n_trials::Int, rng::AbstractRNG)::Tuple{
                                Vector{SSPAObservation},
                                Vector{SSPAStimulus},
                                Vector{SSPAFeedback},
                                Vector{SSPAMemory}
                            }

Generate synthetic SSPA data from a known program trajectory.

This is the most general version: programs can change across trials
(e.g., for model switching inference).

## Arguments
- `task::SSPATask`: The SSPA task specification
- `program_trajectory::Vector{Program}`: Programs for each trial (can vary)
- `n_trials::Int`: Number of trials to generate
- `rng::AbstractRNG`: Random number generator for stochasticity

## Returns
Tuple of:
- `observations::Vector{SSPAObservation}`: Behavioral data
- `stimuli::Vector{SSPAStimulus}`: Trial stimuli
- `feedbacks::Vector{SSPAFeedback}`: Correctness signals
- `data_states::Vector{SSPAMemory}`: Memory states after each trial

## Simulation Algorithm

For each trial t = 1..n_trials:
1. Sample random stimulus (cue, associate pair)
2. Execute program[t] on current state + stimulus
3. Sample response from emission model (logistic with noise)
4. Determine feedback based on correctness
5. Update data state using program update component
"""
function generate_synthetic_sspa(task::SSPATask, program_trajectory::Vector{Program},
                                 n_trials::Int, rng::AbstractRNG)::Tuple{
                                     Vector{SSPAObservation},
                                     Vector{SSPAStimulus},
                                     Vector{SSPAFeedback},
                                     Vector{SSPAMemory}
                                 }

    if length(program_trajectory) != n_trials
        throw(ArgumentError("program_trajectory must have length n_trials"))
    end

    observations = SSPAObservation[]
    stimuli = SSPAStimulus[]
    feedbacks = SSPAFeedback[]
    data_states = SSPAMemory[]

    # Initialize memory state
    current_state = get_initial_data_state(task)

    # Emission model for sampling responses
    emission_model = SSPAEmission(task.emission_params...)

    for trial_idx in 1:n_trials
        program = program_trajectory[trial_idx]

        # ====================================================================
        # Sample stimulus (random cue-associate pair)
        # ====================================================================

        cue = rand(rng, 1:task.config.n_cues)
        associate = rand(rng, 1:task.config.n_associates)
        is_target = (associate, cue) ∈ task.config.true_mapping ||
                   (cue, associate) ∈ task.config.true_mapping

        stimulus = SSPAStimulus(cue, associate, is_target)

        # ====================================================================
        # Execute decision program
        # ====================================================================

        # Build environment
        env = (
            cue = cue,
            associate = associate,
            data_state = current_state,
            stimulus = stimulus,
            feedback = false  # Updated after trial
        )

        # Execute decision tree
        decision_output, trace = execute_node(program.decision, env)

        if !isa(decision_output, Bool)
            decision_output = rand(rng) > 0.5  # Fallback to random
        end

        # ====================================================================
        # Sample response and RT from emission model
        # ====================================================================

        # Sample response from logistic model
        beta_resp = task.emission_params.beta_resp
        beta_lapse = task.emission_params.beta_lapse

        # P(response=go | decision_output)
        if decision_output
            p_go = 1.0 / (1.0 + exp(-beta_resp))
        else
            p_go = 1.0 / (1.0 + exp(beta_resp))
        end

        # Apply lapse
        p_go = (1.0 - beta_lapse) * p_go + beta_lapse * 0.5

        response = rand(rng) < p_go

        # Sample RT from log-normal distribution
        evidence = abs(Float64(decision_output) - 0.5) * 2.0
        mu = task.emission_params.mu0 +
             task.emission_params.mu1 * trace.n_steps -
             task.emission_params.mu2 * evidence
        sigma = task.emission_params.sigma_rt

        log_rt = mu + sigma * randn(rng)
        rt = max(0.1, exp(log_rt))  # Ensure positive, minimum 0.1s

        # ====================================================================
        # Determine correctness and feedback
        # ====================================================================

        # Correct response: go for targets, no-go for non-targets
        correct_response = is_target
        is_correct = (response == correct_response)

        feedback = SSPAFeedback(is_correct, cue, associate, is_target)

        # ====================================================================
        # Update data state
        # ====================================================================

        # Build environment for update with feedback
        env_update = (
            cue = cue,
            associate = associate,
            data_state = current_state,
            stimulus = stimulus,
            feedback = is_correct,
            is_target = is_target
        )

        new_state = execute_node(program.update, env_update)
        if isa(new_state, SSPAMemory)
            current_state = new_state
        end
        # If update returns something else, keep current state

        # ====================================================================
        # Record trial data
        # ====================================================================

        push!(observations, SSPAObservation(cue, associate, response, is_correct, rt))
        push!(stimuli, stimulus)
        push!(feedbacks, feedback)
        push!(data_states, copy(current_state))
    end

    return observations, stimuli, feedbacks, data_states
end

"""
    generate_static_synthetic(task::SSPATask, program::Program,
                              n_trials::Int, rng::AbstractRNG)::Tuple{
                                  Vector{SSPAObservation},
                                  Vector{SSPAStimulus},
                                  Vector{SSPAFeedback},
                                  Vector{SSPAMemory}
                              }

Generate synthetic data from a single fixed program.

Convenience wrapper for the common case where the program doesn't change.

## Arguments
- `task::SSPATask`: The SSPA task
- `program::Program`: Program to use for all trials
- `n_trials::Int`: Number of trials
- `rng::AbstractRNG`: Random number generator

## Returns
Same tuple as `generate_synthetic_sspa`
"""
function generate_static_synthetic(task::SSPATask, program::Program,
                                   n_trials::Int, rng::AbstractRNG)::Tuple{
                                       Vector{SSPAObservation},
                                       Vector{SSPAStimulus},
                                       Vector{SSPAFeedback},
                                       Vector{SSPAMemory}
                                   }
    program_trajectory = [copy(program) for _ in 1:n_trials]
    return generate_synthetic_sspa(task, program_trajectory, n_trials, rng)
end

"""
    generate_switching_synthetic(task::SSPATask, programs::Vector{Program},
                                 switch_points::Vector{Int}, n_trials::Int,
                                 rng::AbstractRNG)::Tuple{
                                     Vector{SSPAObservation},
                                     Vector{SSPAStimulus},
                                     Vector{SSPAFeedback},
                                     Vector{SSPAMemory}
                                 }

Generate synthetic data with known program switches at specified trials.

Useful for testing HMM inference on switching models.

## Arguments
- `task::SSPATask`: The SSPA task
- `programs::Vector{Program}`: Programs for each segment (k programs)
- `switch_points::Vector{Int}`: Trial indices where switches occur (length = k-1)
  - Segment 1: trials 1 to switch_points[1]
  - Segment 2: trials switch_points[1]+1 to switch_points[2]
  - Segment k: trials switch_points[k-1]+1 to n_trials
- `n_trials::Int`: Total number of trials
- `rng::AbstractRNG`: Random number generator

## Example

```julia
program1 = sample_program(get_dsl(task), rng)
program2 = sample_program(get_dsl(task), rng)

obs, stim, fb, states = generate_switching_synthetic(
    task,
    [program1, program2],
    [50],  # Switch at trial 50
    100,   # Total 100 trials
    rng
)
# Trials 1-50 use program1, trials 51-100 use program2
```
"""
function generate_switching_synthetic(task::SSPATask, programs::Vector{Program},
                                      switch_points::Vector{Int}, n_trials::Int,
                                      rng::AbstractRNG)::Tuple{
                                          Vector{SSPAObservation},
                                          Vector{SSPAStimulus},
                                          Vector{SSPAFeedback},
                                          Vector{SSPAMemory}
                                      }

    if length(programs) != length(switch_points) + 1
        throw(ArgumentError(
            "programs must have length(switch_points) + 1"
        ))
    end

    if !issorted(switch_points) || any(sp <= 0 || sp >= n_trials for sp in switch_points)
        throw(ArgumentError(
            "switch_points must be strictly increasing and in range [1, n_trials-1]"
        ))
    end

    # Build program trajectory
    program_trajectory = Program[]

    # First segment: programs[1] from trials 1 to switch_points[1]
    for t in 1:switch_points[1]
        push!(program_trajectory, programs[1])
    end

    # Middle segments
    for seg_idx in 2:length(programs)
        start_trial = switch_points[seg_idx - 1] + 1
        end_trial = (seg_idx < length(programs)) ? switch_points[seg_idx] : n_trials
        for t in start_trial:end_trial
            push!(program_trajectory, programs[seg_idx])
        end
    end

    return generate_synthetic_sspa(task, program_trajectory, n_trials, rng)
end
