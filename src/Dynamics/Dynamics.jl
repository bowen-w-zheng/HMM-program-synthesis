"""
    Dynamics

Transition kernels for the program HMM.

This module implements the three-component transition kernel for programs:
- Persist: Program remains unchanged
- Drift: Gaussian perturbation of continuous parameters (structure preserved)
- Jump: Structural change via subtree replacement or point mutation

The kernel is parameterized by:
- epsilon: P(any change)
- gamma: P(jump | change)
- sigma: Scale of Gaussian drift perturbations
- A PCFG grammar for sampling new structures

## Types

- `DriftKernel`: Gaussian perturbation kernel
- `JumpKernel`: Structural change kernel with grammar
- `TransitionKernel`: Complete mixture kernel

## Functions

- `drift(program, kernel, rng)`: Apply drift to a program
- `jump(program, kernel, rng)`: Apply jump to a program
- `transition(program, kernel, rng)`: Sample from full transition kernel
- `log_drift_prob(old, new, kernel)`: Log probability of drift transition
- `log_jump_prob(old, new, kernel)`: Log probability of jump transition
- `log_transition_prob(old, new, kernel)`: Log probability of any transition

## Design Notes

The kernel implements a reversible MCMC proposal. The log_*_prob functions compute
forward proposal probabilities needed for Metropolis-Hastings acceptance computation.

For drift: Forward and reverse proposals are identical (Gaussian random walk), so
the transition is automatically reversible.

For jump: The forward proposal probability is computed by finding the most likely
structural edit operation that transformed p_old to p_new.

Parameter bounds are handled by perturb_params from the DSL module, which clamps
parameters to their prior supports after perturbation.
"""
module Dynamics

using ..Core
using ..DSL
using Random
using Distributions
using LogExpFunctions: logsumexp

# Import required DSL functions
using ..DSL: enumerate_nodes, subtree_replace, point_mutate, compatible_primitives,
             sample_program_node, log_prior, log_param_prior

include("kernels.jl")

# ============================================================================
# Exports
# ============================================================================

export DriftKernel, JumpKernel, TransitionKernel
export drift, jump, transition
export log_drift_prob, log_jump_prob, log_transition_prob

end # module Dynamics
