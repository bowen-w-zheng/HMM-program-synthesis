# ============================================================================
# SSPA Emission Model
# Links program execution to behavioral observations (choice + RT)
# ============================================================================

"""
    SSPAEmission <: EmissionModel

Emission model for the SSPA task.

Combines:
1. **Choice likelihood**: Logistic model linking program decision to response
2. **Reaction time likelihood**: Log-normal model with complexity and evidence effects

# Fields
- `beta_lapse::Float64`: Lapse/error rate in [0, 1]
- `beta_resp::Float64`: Response sensitivity (inverse temperature) > 0
- `mu0::Float64`: RT baseline intercept
- `mu1::Float64`: RT cost per computation step
- `mu2::Float64`: RT speedup from evidence
- `sigma_rt::Float64`: RT noise (log-space standard deviation) > 0
"""
struct SSPAEmission <: EmissionModel
    beta_lapse::Float64
    beta_resp::Float64
    mu0::Float64
    mu1::Float64
    mu2::Float64
    sigma_rt::Float64
end

"""
    log_emission(model::SSPAEmission, obs::SSPAObservation,
                 trace::ExecutionTrace, stimulus::SSPAStimulus,
                 program::Program)::Float64

Compute log P(observation | program execution).

Combines:
1. **Choice component**: P(response | program output) via logistic model
2. **RT component**: P(rt | n_steps, evidence) via log-normal model
3. **Lapse mixture**: Mix model predictions with uniform random responses

## Implementation

**Choice Likelihood:**
- Program outputs a Bool (decision)
- If obs.response == program output, use logistic(beta_resp)
- If obs.response != program output, use logistic(-beta_resp)
- Mix with lapse: (1-beta_lapse) * model_choice + beta_lapse * 0.5

**RT Likelihood:**
- Extract evidence from execution trace intermediate values
- Use log-normal model: log(RT) ~ Normal(mu0 + mu1*n_steps - mu2*|evidence|, sigma_rt)
- No lapse component for RT (deterministic relationship)

**Total:**
- log P(response, RT | program) = log P(response | program) + log P(RT | program)
"""
function log_emission(model::SSPAEmission, obs::SSPAObservation,
                      trace::ExecutionTrace, stimulus::SSPAStimulus,
                      program::Program)::Float64

    # ========================================================================
    # Choice likelihood component
    # ========================================================================

    program_output = trace.output
    if !isa(program_output, Bool)
        return -Inf
    end

    # Logistic model: higher sensitivity = sharper transition
    # If response matches program output, use positive evidence
    if obs.response == program_output
        # Correct match: use logistic(beta_resp)
        choice_log_lik = log_logistic(1.0, model.beta_resp)
    else
        # Mismatch: use logistic(-beta_resp) = 1 - logistic(beta_resp)
        choice_log_lik = log_one_minus_logistic(1.0, model.beta_resp)
    end

    # Mix with lapse: (1-β)L + β(0.5)
    # Under lapse, both responses equally likely: log(0.5)
    lapse_log_lik = log(0.5)
    choice_log_lik = lapse_mixture(choice_log_lik, model.beta_lapse, lapse_log_lik)

    # ========================================================================
    # Reaction time component
    # ========================================================================

    # Extract evidence from execution trace
    # Evidence is typically the final program output strength (0 to 1)
    evidence = abs(Float64(program_output) - 0.5) * 2.0  # Scale to [0, 1]

    # Use log-normal RT model
    # log(RT) ~ Normal(mu0 + mu1*n_steps - mu2*evidence, sigma_rt)
    rt_log_lik = rt_log_likelihood(
        obs.rt,
        trace.n_steps,
        evidence,
        model.mu0,
        model.mu1,
        model.mu2,
        model.sigma_rt
    )

    # ========================================================================
    # Joint likelihood (independent components)
    # ========================================================================

    return choice_log_lik + rt_log_lik
end
