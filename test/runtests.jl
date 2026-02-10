using Test
using ProgramHMM
using ProgramHMM.Core
using ProgramHMM.DSL
using ProgramHMM.Execution
using ProgramHMM.Emission
using ProgramHMM.Dynamics
using ProgramHMM.Inference
using ProgramHMM.Analysis
using ProgramHMM.Config
using ProgramHMM.Tasks.SSPA
using Random
using Distributions
using LogExpFunctions: logsumexp

@testset "ProgramHMM" begin
    include("test_core.jl")
    include("test_dsl.jl")
    include("test_execution.jl")
    include("test_emission.jl")
    include("test_dynamics.jl")
    include("test_inference.jl")
    include("test_sspa.jl")
    include("test_integration.jl")
end
