"""
    Config

Configuration module for the ProgramHMM framework.

This module provides default configurations for inference tasks, bundling
together particle filter settings, PMCMC settings, priors, and initial parameters.

## Key Functions

- `default_pf_config()`: Default particle filter configuration
- `default_pmcmc_config()`: Default PMCMC configuration
- `default_global_priors()`: Default prior distributions
- `default_global_params()`: Default starting parameter values
- `default_inference_config()`: Complete default configuration
- `validate_inference_config()`: Validate configurations

## Example Usage

```julia
using ProgramHMM

# Quick default config for filtering only
config = default_inference_config(run_pmcmc=false)

# Or with custom PMCMC iterations
config = default_inference_config()
config.pmcmc_config.n_iterations = 500

# Customize particle count
pf = default_pf_config(n_particles=1000)
config = InferenceConfig(
    pf,
    default_pmcmc_config(pf_config=pf),
    default_global_priors(),
    default_global_params(),
    seed=123
)
```

## Design Philosophy

Configurations follow these principles:
1. **Sensible defaults**: All parameters have reasonable defaults for typical problems
2. **Composability**: Sub-configs can be mixed and matched
3. **Validation**: All configs validate constraints on construction
4. **Documentation**: All fields and choices are well-documented
"""
module Config

using ..Core
using ..Inference
using Distributions

include("defaults.jl")

export default_pf_config, default_pmcmc_config, default_global_priors, default_global_params
export InferenceConfig, default_inference_config
export validate_inference_config

end # module Config
