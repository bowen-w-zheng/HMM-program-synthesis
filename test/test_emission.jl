# Tests for Emission module: likelihood computations and numerical stability
# Tests: lapse_mixture, log_normal_density, softmax, numerical stability

@testset "Emission.lapse_mixture no lapse" begin
    # Test lapse_mixture with lapse_rate=0 (no lapse)
    model_lik = log(0.8)
    lapse_lik = log(0.1)

    result = lapse_mixture(model_lik, 0.0, lapse_lik)

    # Should equal model_lik when no lapse
    @test result ≈ model_lik atol=1e-10
end

@testset "Emission.lapse_mixture full lapse" begin
    # Test lapse_mixture with lapse_rate=1 (complete lapse)
    model_lik = log(0.8)
    lapse_lik = log(0.1)

    result = lapse_mixture(model_lik, 1.0, lapse_lik)

    # Should equal lapse_lik when complete lapse
    @test result ≈ lapse_lik atol=1e-10
end

@testset "Emission.lapse_mixture partial lapse" begin
    # Test lapse_mixture with 0 < lapse_rate < 1
    model_lik = log(0.9)
    lapse_lik = log(0.1)
    lapse_rate = 0.2

    result = lapse_mixture(model_lik, lapse_rate, lapse_lik)

    # Result should be between the two likelihoods
    @test lapse_lik < result < model_lik
    @test isfinite(result)
end

@testset "Emission.log_normal_density" begin
    # Test log_normal_density
    # At μ, density should be maximum
    at_mean = log_normal_density(0.0, 0.0, 1.0)
    at_offset = log_normal_density(1.0, 0.0, 1.0)

    @test at_mean > at_offset
    @test isfinite(at_mean)
    @test isfinite(at_offset)
end

@testset "Emission.log_normal_density scale dependence" begin
    # Test that larger sigma gives lower density at fixed distance
    x = 1.0
    mu = 0.0
    sigma_small = 0.1
    sigma_large = 1.0

    lik_small = log_normal_density(x, mu, sigma_small)
    lik_large = log_normal_density(x, mu, sigma_large)

    @test lik_small > lik_large  # Smaller sigma = sharper peak
end

@testset "Emission.log_logistic numerical stability positive" begin
    # Test log_logistic with large positive x
    x_large = 100.0
    result = log_logistic(x_large)

    @test isfinite(result)
    # For large x, log(logistic(x)) ≈ -exp(-x) ≈ 0 (very close to 0)
    @test result < 0
    @test result > -1e-30
end

@testset "Emission.log_logistic numerical stability negative" begin
    # Test log_logistic with large negative x
    x_small = -100.0
    result = log_logistic(x_small)

    @test isfinite(result)
    # For large negative x, log(logistic(x)) ≈ x
    @test result < -50
end

@testset "Emission.log_logistic boundary" begin
    # Test log_logistic at x=0
    result = log_logistic(0.0)

    # logistic(0) = 0.5, log(0.5) = -log(2)
    @test result ≈ -log(2.0) atol=1e-10
end

@testset "Emission.log_one_minus_logistic numerical stability" begin
    # Test log_one_minus_logistic with large positive x
    x_large = 100.0
    result = log_one_minus_logistic(x_large)

    @test isfinite(result)
    # For large positive x, log(1 - logistic(x)) ≈ -x
    @test result < -50
end

@testset "Emission.softmax_log_probs normalization" begin
    # Test that softmax_log_probs returns log probs that sum to 1 in probability space
    scores = [1.0, 2.0, 3.0]
    temperature = 1.0

    log_probs = softmax_log_probs(scores, temperature)

    # Convert back to probabilities and check sum
    probs = exp.(log_probs)
    @test sum(probs) ≈ 1.0 atol=1e-10
end

@testset "Emission.softmax_log_probs temperature effect" begin
    # Test that temperature affects softmax behavior
    scores = [1.0, 2.0, 3.0]

    log_probs_hot = softmax_log_probs(scores, 0.1)  # Low temperature: sharper
    log_probs_cold = softmax_log_probs(scores, 10.0)  # High temperature: flatter

    probs_hot = exp.(log_probs_hot)
    probs_cold = exp.(log_probs_cold)

    # Low temperature should give higher prob to max score
    @test probs_hot[3] > probs_cold[3]

    # High temperature should give flatter distribution
    @test maximum(probs_cold) < maximum(probs_hot)
end

@testset "Emission.softmax_log_probs numerical stability large scores" begin
    # Test numerical stability with large score differences
    scores = [1000.0, 1001.0, 1002.0]
    temperature = 1.0

    log_probs = softmax_log_probs(scores, temperature)

    # Should still sum to 1
    probs = exp.(log_probs)
    @test sum(probs) ≈ 1.0 atol=1e-10

    # Should not have inf or nan
    @test all(isfinite.(log_probs))
end

@testset "Emission.rt_log_likelihood finite values" begin
    # Test reaction time likelihood returns finite values
    rt = 0.5
    n_steps = 5
    evidence = 2.0
    base_rt = 0.1
    scaling_steps = 0.02
    scaling_evidence = 0.1
    sigma_rt = 0.05

    log_lik = rt_log_likelihood(rt, n_steps, evidence,
                               base_rt, scaling_steps, scaling_evidence, sigma_rt)

    @test isfinite(log_lik)
end

@testset "Emission.rt_log_likelihood zero rt" begin
    # Test reaction time likelihood with rt=0
    rt = 0.0
    n_steps = 5
    evidence = 2.0
    base_rt = 0.1
    scaling_steps = 0.02
    scaling_evidence = 0.1
    sigma_rt = 0.05

    log_lik = rt_log_likelihood(rt, n_steps, evidence,
                               base_rt, scaling_steps, scaling_evidence, sigma_rt)

    # Very small rt should have low likelihood (log likelihood is negative)
    @test log_lik < 0
end

@testset "Emission.softmax_log_probs length" begin
    # Test that softmax_log_probs returns correct length
    scores = [0.1, 0.2, 0.3, 0.4]
    log_probs = softmax_log_probs(scores, 1.0)

    @test length(log_probs) == length(scores)
end

@testset "Emission.softmax_log_probs single element" begin
    # Test softmax with single element
    scores = [5.0]
    log_probs = softmax_log_probs(scores, 1.0)

    @test length(log_probs) == 1
    @test log_probs[1] ≈ 0.0 atol=1e-10  # log(1.0) = 0
end

@testset "Emission.log_normal_density at mode" begin
    # Test that log_normal_density is maximum at the mean
    mu = 5.0
    sigma = 2.0

    mode_lik = log_normal_density(mu, mu, sigma)
    offset_lik = log_normal_density(mu + sigma, mu, sigma)

    @test mode_lik > offset_lik
end

@testset "Emission.lapse_mixture extreme rates" begin
    # Test boundary behavior of lapse_mixture
    model_lik = 0.0
    lapse_lik = -10.0

    # Very small lapse rate should approximate model_lik
    result_small = lapse_mixture(model_lik, 1e-10, lapse_lik)
    @test abs(result_small - model_lik) < 0.01

    # Very large lapse rate should approximate lapse_lik
    result_large = lapse_mixture(model_lik, 1.0 - 1e-10, lapse_lik)
    @test abs(result_large - lapse_lik) < 0.01
end

@testset "Emission.log_normal_density units" begin
    # Test log_normal_density with different units
    # Should be scale-invariant when properly normalized
    x = 1.0
    mu = 0.0
    sigma = 1.0

    lik1 = log_normal_density(x, mu, sigma)

    # At 2x distance with 2x sigma, relative probability should scale
    x2 = 2.0
    sigma2 = 2.0
    lik2 = log_normal_density(x2, mu, sigma2)

    # Both are at 1 sigma, should have same relative likelihood
    @test exp(lik1) ≈ exp(lik2) atol=1e-10
end

@testset "Emission.softmax_log_probs identical scores" begin
    # Test softmax with identical scores (uniform distribution)
    scores = [1.0, 1.0, 1.0]
    log_probs = softmax_log_probs(scores, 1.0)

    probs = exp.(log_probs)

    # Should be uniform
    @test all(p ≈ 1.0/3 for p in probs)
end
