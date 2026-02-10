"""
    ProgramHMM

A probabilistic state-space model where the hidden state is a program
drawn from a domain-specific language (DSL). Infers latent cognitive
strategy trajectories from behavioral data.

# Modules

- `Core`: Abstract types and interfaces
- `DSL`: Type system, grammar, program representation
- `Execution`: Program interpreter
- `Emission`: Emission model interface
- `Dynamics`: Transition kernels (persist, drift, jump)
- `Inference`: Particle filter, PMCMC
- `Analysis`: Posterior summaries, model comparison, diagnostics
- `Config`: Default configurations
- `IO`: JSON/JLD2 serialization
- `Tasks.SSPA`: Reference SSPA task implementation

# Quick Start

```julia
using ProgramHMM

# Create task
task = Tasks.SSPA.SSPATask()

# Configure inference
config = default_inference_config()

# Run particle filter
rng = MersenneTwister(42)
kernel = make_kernel(default_global_params(), get_dsl(task).grammar)
state = run_pf(observations, stimuli, feedbacks, task, kernel, config.pf_config, rng)

# Analyze results
summary = posterior_program_summary([state])
```
"""
module ProgramHMM

# ============================================================================
# Include submodules in dependency order
# ============================================================================

# Core types and interfaces (no dependencies)
include("Core/Core.jl")

# DSL (depends on Core)
include("DSL/DSL.jl")

# Execution (depends on Core)
include("Execution/Execution.jl")

# Emission (depends on Core)
include("Emission/Emission.jl")

# Dynamics (depends on Core, DSL)
include("Dynamics/Dynamics.jl")

# Inference (depends on Core, DSL, Execution, Dynamics, Emission)
include("Inference/Inference.jl")

# Analysis (depends on Core, DSL, Execution, Inference)
include("Analysis/Analysis.jl")

# Config (depends on Core, Inference)
include("Config/Config.jl")

# IO (depends on Core, DSL, Inference, Analysis, Config)
include("IO/IO.jl")

# Tasks (depends on Core, DSL, Execution, Emission)
include("Tasks/Tasks.jl")

# ============================================================================
# Re-export all public APIs
# ============================================================================

# Import submodules into this namespace
using .Core
using .DSL
using .Execution
using .Emission
using .Dynamics
using .Inference
using .Analysis
using .Config
using .IO

# Export submodules for qualified access (e.g., ProgramHMM.Core)
export Core, DSL, Execution, Emission, Dynamics, Inference, Analysis, Config, IO, Tasks

# ============================================================================
# Re-export core types (from Core module)
# ============================================================================

export AbstractPrimitive, AbstractDataState, AbstractTask
export DSLType, PrimitiveSpec, ProductionRule
export ProgramNode, Program
export ExecutionTrace, SkeletonID
export TransitionType, PERSIST, DRIFT, JUMP
export GlobalParams
export validate_global_params

# ============================================================================
# Re-export core interface functions (from Core module)
# ============================================================================

export primitive_name, input_types, output_type, n_params, param_priors, execute_primitive
export get_dsl, get_initial_data_state, get_emission_params, log_likelihood, task_name
export update_data_state

# ============================================================================
# Re-export DSL API (from DSL module)
# ============================================================================

export DSLSpec, Grammar
export sample_program_node, sample_program
export log_prior
export skeleton_id, tree_edit_distance
export enumerate_nodes, count_nodes
export subtree_replace, point_mutate, perturb_params
export compatible_primitives
export enumerate_programs
export node_output_type, program_to_string
export log_param_prior

# ============================================================================
# Re-export Execution API (from Execution module)
# ============================================================================

export execute_node, execute_node_traced
export execute_program, execute_decision, execute_update
export build_env
export ExecutionError

# ============================================================================
# Re-export Emission API (from Emission module)
# ============================================================================

export EmissionModel, log_emission
export lapse_mixture
export log_normal_density, log_exponential, log_beta, log_poisson, log_binomial
export log_logistic, log_one_minus_logistic
export softmax_log_probs, log_categorical_choice, log_ordered_choice
export rt_log_likelihood
export log_linear_model
export safe_log_likelihood

# ============================================================================
# Re-export Dynamics API (from Dynamics module)
# ============================================================================

export DriftKernel, JumpKernel, TransitionKernel
export drift, jump, transition
export log_drift_prob, log_jump_prob, log_transition_prob

# ============================================================================
# Re-export Inference API (from Inference module)
# ============================================================================

export Particle, ParticleFilterState, effective_sample_size
export ParticleFilterConfig
export initialize_pf, pf_step!, run_pf
export systematic_resampling, multinomial_resampling, stratified_resampling
export rejuvenate!
export PMCMCConfig, PMCMCState
export propose_global_params, log_prior_global, make_kernel, run_pmcmc

# ============================================================================
# Re-export Analysis API (from Analysis module)
# ============================================================================

export skeleton_distribution
export map_trajectory
export transition_posterior
export parameter_posterior
export marginal_likelihood
export predictive_log_likelihood
export posterior_program_summary
export log_bayes_factor
export ModelComparisonResult
export compare_models
export interpret_bayes_factor
export bayes_factor_summary
export ess_diagnostics
export coalescence_diagnostic
export calibration_check
export rhat_diagnostic
export full_diagnostics
export diagnostic_report

# ============================================================================
# Re-export Config API (from Config module)
# ============================================================================

export default_pf_config, default_pmcmc_config, default_global_priors, default_global_params
export InferenceConfig, default_inference_config
export validate_inference_config

# ============================================================================
# Re-export IO API (from IO module)
# ============================================================================

export program_to_dict, node_to_dict
export dict_to_program, dict_to_node
export posteriors_to_dict
export save_results, load_input_data
export save_config, load_config
export save_pf_state, load_pf_state

end # module ProgramHMM
