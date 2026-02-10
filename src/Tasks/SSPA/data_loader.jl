# ============================================================================
# SSPA Data Loading
# Parse experimental data from JSON format
# ============================================================================

"""
    load_sspa_data(filepath::String)::Tuple{Vector{SSPAObservation}, Vector{SSPAStimulus}, Vector{SSPAFeedback}, SSPAConfig}

Load SSPA experiment data from a JSON file.

## Input Format

JSON file with structure:
```json
{
    "config": {
        "n_cues": 4,
        "n_associates": 2,
        "true_mapping": [[1, 1], [2, 2], [3, 1], [4, 2]]
    },
    "trials": [
        {
            "cue": 1,
            "associate": 1,
            "is_target": true,
            "response": true,
            "rt": 1.234
        },
        ...
    ]
}
```

## Returns

Tuple of:
- `observations::Vector{SSPAObservation}`: Behavioral data (response + RT)
- `stimuli::Vector{SSPAStimulus}`: Trial stimuli
- `feedbacks::Vector{SSPAFeedback}`: Correctness feedback
- `config::SSPAConfig`: Task configuration
"""
function load_sspa_data(filepath::String)::Tuple{
    Vector{SSPAObservation},
    Vector{SSPAStimulus},
    Vector{SSPAFeedback},
    SSPAConfig
}
    # Load JSON
    data = JSON3.read(read(filepath, String))

    # Parse configuration
    config_data = data.config
    n_cues = Int(config_data.n_cues)
    n_associates = Int(config_data.n_associates)
    true_mapping = [
        (Int(pair[1]), Int(pair[2])) for pair in config_data.true_mapping
    ]
    config = SSPAConfig(n_cues, n_associates, true_mapping)

    # Parse trials
    observations, stimuli, feedbacks = observations_from_trials(data.trials, config)

    return observations, stimuli, feedbacks, config
end

"""
    observations_from_trials(trials::Vector, config::SSPAConfig)::Tuple{Vector{SSPAObservation}, Vector{SSPAStimulus}, Vector{SSPAFeedback}}

Convert raw trial data to typed observation structures.

## Arguments
- `trials::Vector`: Array of trial dictionaries from JSON
- `config::SSPAConfig`: Task configuration

## Returns
- Tuple of (observations, stimuli, feedbacks)

## Trial Dictionary Format

Each trial should have:
- `cue::Int`: Presented cue (1..n_cues)
- `associate::Int`: Presented associate (1..n_associates)
- `is_target::Bool`: Whether this is a target (correct) pair
- `response::Bool`: Participant's go (true) / no-go (false) response
- `rt::Float64`: Reaction time in seconds
"""
function observations_from_trials(trials::Vector, config::SSPAConfig)::Tuple{
    Vector{SSPAObservation},
    Vector{SSPAStimulus},
    Vector{SSPAFeedback}
}
    observations = SSPAObservation[]
    stimuli = SSPAStimulus[]
    feedbacks = SSPAFeedback[]

    for trial in trials
        cue = Int(trial.cue)
        associate = Int(trial.associate)
        is_target = Bool(trial.is_target)
        response = Bool(trial.response)
        rt = Float64(trial.rt)

        # Validate cue and associate
        if cue < 1 || cue > config.n_cues
            @warn "Invalid cue $cue, skipping trial"
            continue
        end
        if associate < 1 || associate > config.n_associates
            @warn "Invalid associate $associate, skipping trial"
            continue
        end

        # Determine correct response
        # For target pairs: should respond "go" (true)
        # For non-target pairs: should respond "no-go" (false)
        correct_response = is_target
        is_correct = (response == correct_response)

        # Create observation
        push!(observations, SSPAObservation(
            cue, associate, response, is_correct, rt
        ))

        # Create stimulus
        push!(stimuli, SSPAStimulus(cue, associate, is_target))

        # Create feedback
        push!(feedbacks, SSPAFeedback(is_correct, cue, associate, is_target))
    end

    return observations, stimuli, feedbacks
end

"""
    save_sspa_data(filepath::String, observations::Vector{SSPAObservation},
                   stimuli::Vector{SSPAStimulus}, config::SSPAConfig)

Save SSPA observations to a JSON file.

Useful for storing synthetic data or experimental results.
"""
function save_sspa_data(filepath::String, observations::Vector{SSPAObservation},
                        stimuli::Vector{SSPAStimulus}, config::SSPAConfig)
    if length(observations) != length(stimuli)
        throw(ArgumentError("observations and stimuli must have same length"))
    end

    # Build trial dictionaries
    trials = []
    for (obs, stim) in zip(observations, stimuli)
        push!(trials, Dict(
            "cue" => stim.cue,
            "associate" => stim.associate,
            "is_target" => stim.is_target,
            "response" => obs.response,
            "rt" => obs.rt
        ))
    end

    # Build data structure
    data = Dict(
        "config" => Dict(
            "n_cues" => config.n_cues,
            "n_associates" => config.n_associates,
            "true_mapping" => [[c, a] for (c, a) in config.true_mapping]
        ),
        "trials" => trials
    )

    # Write JSON
    open(filepath, "w") do f
        write(f, JSON3.write(data))
    end
end
