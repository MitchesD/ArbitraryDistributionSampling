/**
 * Copyright (C) 2023 by Michal Vlnas <ivlnas@fit.vutbr.cz>
 *
 * Permission to use, copy, modify, and/or distribute this
 * software for any purpose with or without fee is hereby granted.
 *
 * THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL
 * WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL
 * THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR
 * CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING
 * FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF
 * CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT
 * OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
 */

/**
 * Performance comparison of the sampling methods on 1D to 5D, circular and spherical distributions.
 *
 * Benchmarks are named <dimension>/<distribution>/<method>/<phase>/<samples>, where the phase is
 *   sample        - only drawing of the samples is measured, all preprocessing is done beforehand,
 *   build_sample  - preprocessing (grid construction, filtering of the chain, setup of the
 *                   UNU.RAN generator) is measured together with drawing of the samples.
 *
 * The methods gridrs and gridrspav are piecewise rejection sampling over the same grid as rsbox (CLRS) and
 * rspav (DLRS), they evaluate the density during the sampling and show the contribution of the skipping sequence.
 *
 * Use --benchmark_filter to select a subset, e.g. --benchmark_filter='^3d/gmm/rs'.
 * Additional options:
 *   --quick       three sample counts and two repetitions, meant for smoke tests
 *   --full-sweep  full range of sample counts for every distribution (default: only for the normal ones)
 *   --params      adds benchmarks of grid parameters (grid size and number of nodes) in 1D
 *   --skips       adds benchmarks of the generator skips
 *   --verify      does not run benchmarks, compares moments of every sampler against rejection sampling
 *   --scaling[=file.csv]  does not run benchmarks, measures preprocessing time, sampling time and memory of
 *                 the grid buffers for increasing dimension and grid resolution, see scaling().
 *                 Further options: --scaling-dims=1d,2d  --scaling-samples=N  --scaling-reps=N
 */

#include <benchmark/benchmark.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <malloc.h>
#include <vector>
#include <generators/xorshift.h>
#include <generators/lcg.h>
#include <shared/distributions_1d.h>
#include <shared/distributions_2d.h>
#include <shared/mixture_distributions.h>
#include <shared/multi_distributions.h>
#include <shared/api.h>
#include <shared/circular_distributions.h>
#include <shared/spherical_distributions.h>

#include "bench/methods.h"
#include "bench/unuran_methods.h"

using namespace Importance;
using namespace Importance::Bench;

namespace
{

// ---------------------------------------------------------------------------------------------
// configuration
// ---------------------------------------------------------------------------------------------

struct Sweep
{
    std::vector<int64_t> sizes;
    int repetitions;
};

Sweep const fullSweepSizes = { { 50, 75, 100, 125, 150, 200, 250, 350, 500, 750, 1000, 1250, 1500,
                                 2000, 2500, 3000, 3500, 4000, 4500, 5000, 7500, 10000,
                                 12500, 15000, 17500, 20000, 25000, 30000, 40000, 50000, 75000, 100000,
                                 125000, 150000, 175000, 200000, 250000, 275000, 300000,
                                 350000, 400000, 450000, 500000 }, 20 };
Sweep const reducedSweepSizes = { { 100, 1000, 10000, 50000, 100000, 250000, 500000 }, 10 };
Sweep const quickSweepSizes = { { 100, 10000, 100000 }, 2 };

/// sweep of the reference (normal) distributions and of the remaining ones
Sweep referenceSweep = fullSweepSizes;
Sweep commonSweep = reducedSweepSizes;

/// tolerance of the advanced buffer, same value as in the rs_test_* applications
constexpr Float advancedErrorPct = 0.05f;

struct BufferVariant
{
    BufferType type;
    const char* name;
};

BufferVariant const bufferVariants[] = {
    { BUFFER_RS, "rsdef" },
    /*{ BUFFER_RS_ADV, "rsadv" },*/ // not needed to evaluate
    { BUFFER_RS_BOX, "rsbox" },
    { BUFFER_RS_BOX_PAV, "rspav" }
};

/// piecewise rejection sampling over the grid, baselines of rsbox (CLRS) and rspav (DLRS) without the skipping sequence
struct GridRejectionVariant
{
    GridRejectionMode mode;
    const char* name;
};

GridRejectionVariant const gridRejectionVariants[] = {
    { GRID_RS_CELL_FIRST, "gridrs" },
    { GRID_RS_ENVELOPE, "gridrspav" }
};

// ---------------------------------------------------------------------------------------------
// verification mode, see --verify
// ---------------------------------------------------------------------------------------------

struct Moments
{
    std::vector<double> mean;
    std::vector<double> deviation;
};

struct VerifyEntry
{
    std::string name;
    /// name of the group, moments are compared with the first entry of the group
    std::string group;
    std::function<Moments(uint32_t)> run;
};

std::vector<VerifyEntry> verifyEntries;

template<class TSample>
int sampleDim()
{
    if constexpr (std::is_arithmetic_v<TSample>)
        return 1;
    else
        return int(sizeof(TSample) / sizeof(std::declval<TSample>()[0]));
}

template<class TSample>
double sampleAt(TSample const& x, int axis)
{
    if constexpr (std::is_arithmetic_v<TSample>)
        return double(x);
    else
        return double(x[axis]);
}

template<class TFactory>
Moments measureMoments(TFactory const& factory, uint32_t n)
{
    auto sampler = factory(n);
    using TSample = decltype((*sampler)());
    int const dim = sampleDim<TSample>();

    std::vector<double> sum(dim, 0.0), sumSq(dim, 0.0);
    for (uint32_t i = 0; i < n; i++)
    {
        TSample const x = (*sampler)();
        for (int axis = 0; axis < dim; axis++)
        {
            double const value = sampleAt(x, axis);
            sum[axis] += value;
            sumSq[axis] += value * value;
        }
    }

    Moments m;
    for (int axis = 0; axis < dim; axis++)
    {
        double const mean = sum[axis] / n;
        m.mean.push_back(mean);
        m.deviation.push_back(std::sqrt(std::max(0.0, sumSq[axis] / n - mean * mean)));
    }

    return m;
}

// ---------------------------------------------------------------------------------------------
// registration
// ---------------------------------------------------------------------------------------------

void applySweep(benchmark::internal::Benchmark* b, Sweep const& sweep)
{
    b->Unit(benchmark::kMillisecond);
    for (auto const& size : sweep.sizes)
        b->Arg(size);
    b->Repetitions(sweep.repetitions)->DisplayAggregatesOnly(true);
}

/**
 * Preprocessed sampler shared by all sample counts and repetitions of one benchmark.
 * Only the sampler of the most recently run benchmark is kept alive.
 */
std::string preparedKey;
std::shared_ptr<void> preparedSampler;

/**
 * Measures drawing of the samples only, the sampler is prepared beforehand
 * @param factory callable (uint32_t n) -> std::unique_ptr<sampler>, n is the number of samples to prepare
 */
template<class TFactory>
void addSample(std::string const& name, std::string const& group, TFactory factory, Sweep const& sweep)
{
    using TSampler = typename decltype(factory(0u))::element_type;
    auto const prepared = static_cast<uint32_t>(*std::max_element(sweep.sizes.begin(), sweep.sizes.end()));
    std::string const fullName = name + "/sample";

    auto* b = benchmark::RegisterBenchmark(fullName.c_str(), [=](benchmark::State& state)
    {
        if (preparedKey != fullName)
        {
            preparedKey.clear();
            preparedSampler.reset();
            try
            {
                preparedSampler = std::shared_ptr<TSampler>(factory(prepared));
            }
            catch (std::exception const& e)
            {
                state.SkipWithError(e.what());
                return;
            }
            preparedKey = fullName;
        }

        auto& sampler = *static_cast<TSampler*>(preparedSampler.get());
        sampler.restart();

        auto const n = state.range(0);
        for (auto _ : state)
        {
            for (int64_t i = 0; i < n; i++)
            {
                auto sample = sampler();
                benchmark::DoNotOptimize(sample);
            }
        }

        for (auto const& [key, value] : sampler.counters())
            state.counters[key] = value;
    });
    applySweep(b, sweep);

    verifyEntries.push_back({ name, group, [=](uint32_t n) { return measureMoments(factory, n); } });
}

/**
 * Measures preprocessing for the given number of samples together with drawing of them
 */
template<class TFactory>
void addBuildSample(std::string const& name, TFactory factory, Sweep const& sweep)
{
    std::string const fullName = name + "/build_sample";

    auto* b = benchmark::RegisterBenchmark(fullName.c_str(), [=](benchmark::State& state)
    {
        // release the sampler kept by the previous benchmark, it only occupies caches
        preparedKey.clear();
        preparedSampler.reset();

        auto const n = state.range(0);
        for (auto _ : state)
        {
            try
            {
                auto sampler = factory(static_cast<uint32_t>(n));
                for (int64_t i = 0; i < n; i++)
                {
                    auto sample = (*sampler)();
                    benchmark::DoNotOptimize(sample);
                }
            }
            catch (std::exception const& e)
            {
                state.SkipWithError(e.what());
                break;
            }
        }
    });
    applySweep(b, sweep);
}

/**
 * Methods applicable to every distribution: rejection sampling, slice sampling and our buffers
 */
template<class TDistribution, class TGrid, class... TGridArgs>
void addGenericMethods(std::string const& prefix, std::shared_ptr<TDistribution> d, Sweep const& sweep,
                       TGridArgs... gridArgs)
{
    // rejection sampling goes first, it is the reference of the verification mode
    addSample(prefix + "/rejection", prefix,
              [d](uint32_t) { return std::make_unique<RejectionSampler<TDistribution>>(d); }, sweep);
    addSample(prefix + "/slice", prefix,
              [d](uint32_t) { return std::make_unique<SliceSampler<TDistribution>>(d); }, sweep);

    for (auto const& variant : bufferVariants)
    {
        auto const type = variant.type;
        auto factory = [=](uint32_t n)
        {
            return std::make_unique<BufferSampler<TDistribution, TGrid>>(d, type, n, advancedErrorPct, gridArgs...);
        };

        addSample(prefix + "/" + variant.name, prefix, factory, sweep);
        addBuildSample(prefix + "/" + variant.name, factory, sweep);
    }

    for (auto const& variant : gridRejectionVariants)
    {
        auto const mode = variant.mode;
        auto factory = [=](uint32_t)
        {
            return std::make_unique<GridRejectionSampler<TDistribution, Domain<TDistribution>, TGrid>>(d, mode, gridArgs...);
        };

        addSample(prefix + "/" + variant.name, prefix, factory, sweep);
        addBuildSample(prefix + "/" + variant.name, factory, sweep);
    }
}

struct UnurMethodEntry
{
    const char* name;
    UnurMethod method;
};

void addUnuran1D(std::string const& prefix, UnurDistributionFactory const& distribution, Sweep const& sweep)
{
    UnurMethodEntry const methods[] = {
        { "pinv", unur_pinv_new }, { "ninv", unur_ninv_new }, { "arou", unur_arou_new },
        { "nrou", unur_nrou_new }, { "srou", unur_srou_new }, { "ssr", unur_ssr_new }
    };

    for (auto const& entry : methods)
    {
        std::string const methodName = entry.name;
        auto const method = entry.method;
        auto factory = [=](uint32_t) { return std::make_unique<UnurSampler1D>(distribution, method, methodName); };

        addSample(prefix + "/unuran_" + methodName, prefix, factory, sweep);
        addBuildSample(prefix + "/unuran_" + methodName, factory, sweep);
    }
}

/**
 * UNU.RAN methods for a 1D distribution which has no built-in UNU.RAN counterpart, the PDF is evaluated
 * by our distribution object. Only the methods without assumptions on the shape of the density
 * and without need of its derivative or the CDF are used.
 */
template<class TDistribution>
void addUnuranGeneric1D(std::string const& prefix, std::shared_ptr<TDistribution> d, Sweep const& sweep)
{
    UnurMethodEntry const methods[] = { { "pinv", unur_pinv_new }, { "nrou", unurNrouWithRectangle(d) } };
    auto const distribution = unurGenericCont(d);
    for (auto const& entry : methods)
    {
        std::string const methodName = entry.name;
        auto const method = entry.method;
        auto factory = [=](uint32_t) { return std::make_unique<UnurSampler1D>(distribution, method, methodName); };

        addSample(prefix + "/unuran_" + methodName, prefix, factory, sweep);
        addBuildSample(prefix + "/unuran_" + methodName, factory, sweep);
    }
}

template<int TDim>
void addUnuranVec(std::string const& prefix, UnurDistributionFactory const& distribution,
                  std::vector<UnurMethodEntry> const& methods, Sweep const& sweep)
{
    for (auto const& entry : methods)
    {
        std::string const methodName = entry.name;
        auto const method = entry.method;
        auto factory = [=](uint32_t) { return std::make_unique<UnurSamplerVec<TDim>>(distribution, method, methodName); };

        addSample(prefix + "/unuran_" + methodName, prefix, factory, sweep);
        addBuildSample(prefix + "/unuran_" + methodName, factory, sweep);
    }
}

/// UNU.RAN methods for the multinormal distribution, the last two need log-concave density with derivatives
std::vector<UnurMethodEntry> const unurVecNormal = { { "vnrou", unur_vnrou_new }, { "hitro", unur_hitro_new },
                                                     { "gibbs", unur_gibbs_new }, { "mvtdr", unur_mvtdr_new } };

template<class TDomain>
std::array<double, dimOf<TDomain>> toArray(TDomain const& x)
{
    std::array<double, dimOf<TDomain>> result{};
    for (int axis = 0; axis < dimOf<TDomain>; axis++)
        result[axis] = at(x, axis);
    return result;
}

/**
 * Multivariate distribution without closed form sampling method
 */
template<class TDistribution, class TGrid, class... TGridArgs>
void addGenericVec(std::string const& prefix, std::shared_ptr<TDistribution> d, Sweep const& sweep, TGridArgs... gridArgs)
{
    constexpr int dim = dimOf<Domain<TDistribution>>;

    addGenericMethods<TDistribution, TGrid>(prefix, d, sweep, gridArgs..., d->getMin(), d->getMax());
    // the bounding rectangle of the ratio-of-uniforms method is given explicitly, see findRouRectangle,
    // HITRO adapts its rectangle while the chain is running
    std::vector<UnurMethodEntry> const methods = { { "vnrou", unurVnrouWithRectangle(d) },
                                                   { "hitro", unur_hitro_new } };
    addUnuranVec<dim>(prefix, unurGenericVec(d), methods, sweep);
}

/**
 * Multivariate normal distribution, adds Box-Muller transform and the UNU.RAN methods for log-concave densities
 */
template<class TDistribution, class TGrid, class... TGridArgs>
void addNormalVec(std::string const& prefix, std::shared_ptr<TDistribution> d,
                  NormalParameters<dimOf<Domain<TDistribution>>> const& parameters, Sweep const& sweep,
                  TGridArgs... gridArgs)
{
    using TDomain = Domain<TDistribution>;
    constexpr int dim = dimOf<TDomain>;

    TDomain const lo = d->getMin();
    TDomain const hi = d->getMax();

    addGenericMethods<TDistribution, TGrid>(prefix, d, sweep, gridArgs..., lo, hi);
    addSample(prefix + "/boxmuller", prefix,
              [=](uint32_t) { return std::make_unique<BoxMullerSampler<dim, TDomain>>(parameters, lo, hi); }, sweep);
    addUnuranVec<dim>(prefix, unurMultinormal<dim>(parameters, toArray(lo), toArray(hi)), unurVecNormal, sweep);
}

// ---------------------------------------------------------------------------------------------
// distributions, parameters are the same as in the rs_test_* applications
// ---------------------------------------------------------------------------------------------

using Grid1 = Grid1D<Constants::defaultVectorSize>;
using Grid2 = Grid2D<Constants::defaultVectorSize>;
using Grid3 = Grid3D<Constants::defaultVectorSize>;
using Grid4 = Grid4D<Constants::defaultVectorSize>;
using Grid5 = Grid5D<Constants::defaultVectorSize>;

template<class TDistribution, class TCdf, class TInverse>
void addInverse(std::string const& prefix, std::shared_ptr<TDistribution> d, TCdf cdf, TInverse inverse, Sweep const& sweep)
{
    Float const lo = d->getXMin();
    Float const hi = d->getXMax();
    addSample(prefix + "/inverse", prefix, [=](uint32_t)
    {
        return std::make_unique<InverseTransformSampler<TCdf, TInverse>>(cdf, inverse, lo, hi);
    }, sweep);
}

template<class TDistribution>
void addGeneric1D(std::string const& prefix, std::shared_ptr<TDistribution> d, uint32_t nodeCount, Sweep const& sweep)
{
    addGenericMethods<TDistribution, Grid1>(prefix, d, sweep, nodeCount, d->getXMin(), d->getXMax());
    addSample(prefix + "/rou", prefix,
              [d](uint32_t) { return std::make_unique<RatioOfUniformsSampler<TDistribution>>(d); }, sweep);
}

void register1D()
{
    {
        Float const mu = 0.0f, si = 1.0f, lo = -7.0f, hi = 7.0f;
        auto d = std::make_shared<NormalDistribution>(mu, si, lo, hi);
        std::string const prefix = "1d/normal";

        addGeneric1D(prefix, d, 10, referenceSweep);
        auto const parameters = makeNormalParameters<1>({ mu }, { si }, { });
        addSample(prefix + "/boxmuller", prefix,
                  [=](uint32_t) { return std::make_unique<BoxMullerSampler<1, Float>>(parameters, lo, hi); }, referenceSweep);
        addUnuran1D(prefix, unurStandard1D(unur_distr_normal, { mu, si }, lo, hi), referenceSweep);
    }

    {
        Float const x0 = 0.0f, gamma = 1.0f, lo = -100.0f, hi = 100.0f;
        auto d = std::make_shared<CauchyDistribution>(x0, gamma, lo, hi);
        std::string const prefix = "1d/cauchy";

        addGeneric1D(prefix, d, 25, commonSweep);
        addInverse(prefix, d,
                   [=](Float x) { return 0.5f + std::atan((x - x0) / gamma) / F_PI; },
                   [=](Float u) { return x0 + gamma * std::tan(F_PI * (u - 0.5f)); }, commonSweep);
        addUnuran1D(prefix, unurStandard1D(unur_distr_cauchy, { x0, gamma }, lo, hi), commonSweep);
    }

    {
        Float const mu = 1.5f, beta = 3.0f, lo = -20.0f, hi = 50.0f;
        auto d = std::make_shared<GumbelDistribution>(mu, beta, lo, hi);
        std::string const prefix = "1d/gumbel";

        addGeneric1D(prefix, d, 25, commonSweep);
        addInverse(prefix, d,
                   [=](Float x) { return std::exp(-std::exp(-(x - mu) / beta)); },
                   [=](Float u) { return mu - beta * std::log(-std::log(u)); }, commonSweep);
        // Gumbel distribution is the extreme value distribution of type I
        addUnuran1D(prefix, unurStandard1D(unur_distr_extremeI, { mu, beta }, lo, hi), commonSweep);
    }

    {
        Float const lambda = 1.0f, k = 5.0f, lo = 0.01f, hi = 3.0f;
        auto d = std::make_shared<WeibullDistribution>(lambda, k, lo, hi);
        std::string const prefix = "1d/weibull";

        addGeneric1D(prefix, d, 10, commonSweep);
        addInverse(prefix, d,
                   [=](Float x) { return 1.0f - std::exp(-std::pow(x / lambda, k)); },
                   [=](Float u) { return lambda * std::pow(-std::log(1.0f - u), 1.0f / k); }, commonSweep);
        // UNU.RAN parameters are (shape, scale)
        addUnuran1D(prefix, unurStandard1D(unur_distr_weibull, { k, lambda }, lo, hi), commonSweep);
    }

    {
        Float const mu = 2.0f, scale = 1.0f, lo = -10.0f, hi = 20.0f;
        auto d = std::make_shared<LogisticDistribution>(mu, scale, lo, hi);
        std::string const prefix = "1d/logistic";

        addGeneric1D(prefix, d, 25, commonSweep);
        addInverse(prefix, d,
                   [=](Float x) { return 1.0f / (1.0f + std::exp(-(x - mu) / scale)); },
                   [=](Float u) { return mu + scale * std::log(u / (1.0f - u)); }, commonSweep);
        addUnuran1D(prefix, unurStandard1D(unur_distr_logistic, { mu, scale }, lo, hi), commonSweep);
    }

    {
        Float const lambda = 1.5f, lo = 0.0f, hi = 7.0f;
        auto d = std::make_shared<ExponentialDistribution>(lambda, lo, hi);
        std::string const prefix = "1d/exponential";

        addGeneric1D(prefix, d, 10, commonSweep);
        addInverse(prefix, d,
                   [=](Float x) { return 1.0f - std::exp(-lambda * x); },
                   [=](Float u) { return -std::log(1.0f - u) / lambda; }, commonSweep);
        // UNU.RAN parameter is the scale
        addUnuran1D(prefix, unurStandard1D(unur_distr_exponential, { 1.0 / lambda }, lo, hi), commonSweep);
    }

    {
        Float const lo = -6.0f, hi = 6.0f;
        auto d = std::make_shared<HyperbolicSecantDistribution>(lo, hi);
        std::string const prefix = "1d/sech";

        addGeneric1D(prefix, d, 10, commonSweep);
        addInverse(prefix, d,
                   [=](Float x) { return 2.0f / F_PI * std::atan(std::exp(F_PI_2 * x)); },
                   [=](Float u) { return 2.0f / F_PI * std::log(std::tan(F_PI_2 * u)); }, commonSweep);
        // not available in UNU.RAN
        addUnuranGeneric1D(prefix, d, commonSweep);
    }

    {
        // the CDF has no closed form inverse and the distribution is not available in UNU.RAN
        auto d = std::make_shared<LandauDistribution>(-3.0f, 15.0f);
        std::string const prefix = "1d/landau";

        addGeneric1D(prefix, d, 25, commonSweep);
        addUnuranGeneric1D(prefix, d, commonSweep);
    }

    {
        Float const mu = 0.0f, b = 1.0f, lo = -10.0f, hi = 10.0f;
        auto d = std::make_shared<LaplaceDistribution>(mu, b, lo, hi);
        std::string const prefix = "1d/laplace";

        addGeneric1D(prefix, d, 25, commonSweep);
        addInverse(prefix, d,
                   [=](Float x) { return x < mu ? 0.5f * std::exp((x - mu) / b) : 1.0f - 0.5f * std::exp(-(x - mu) / b); },
                   [=](Float u) { return u < 0.5f ? mu + b * std::log(2.0f * u) : mu - b * std::log(2.0f * (1.0f - u)); },
                   commonSweep);
        addUnuran1D(prefix, unurStandard1D(unur_distr_laplace, { mu, b }, lo, hi), commonSweep);
    }

    {
        Float const sigma = 1.0f, lo = 0.0f, hi = 10.0f;
        auto d = std::make_shared<RayleighDistribution>(sigma, lo, hi);
        std::string const prefix = "1d/rayleigh";

        addGeneric1D(prefix, d, 10, commonSweep);
        addInverse(prefix, d,
                   [=](Float x) { return 1.0f - std::exp(-x * x / (2.0f * sigma * sigma)); },
                   [=](Float u) { return sigma * std::sqrt(-2.0f * std::log(1.0f - u)); }, commonSweep);
        addUnuran1D(prefix, unurStandard1D(unur_distr_rayleigh, { sigma }, lo, hi), commonSweep);
    }

    {
        Float const alpha = 2.0f, scale = 1.0f, m = 0.0f, lo = 0.001f, hi = 10.0f;
        auto d = std::make_shared<FrechetDistribution>(alpha, scale, m, lo, hi);
        std::string const prefix = "1d/frechet";

        addGeneric1D(prefix, d, 10, commonSweep);
        addInverse(prefix, d,
                   [=](Float x) { return std::exp(-std::pow((x - m) / scale, -alpha)); },
                   [=](Float u) { return m + scale * std::pow(-std::log(u), -1.0f / alpha); }, commonSweep);
        // Frechet distribution is the extreme value distribution of type II, parameters are (shape, location, scale)
        addUnuran1D(prefix, unurStandard1D(unur_distr_extremeII, { alpha, m, scale }, lo, hi), commonSweep);
    }
}

void register2D()
{
    {
        glm::vec2 const mu(0, 0), si(1, 1), lo(-15, -15), hi(15, 15);
        Float const ro = 0.5f;
        auto d = std::make_shared<BivariateNormalDistribution>(mu, si, ro, lo, hi);

        addNormalVec<BivariateNormalDistribution, Grid2>("2d/normal", d,
            makeNormalParameters<2>(toArray(mu), toArray(si), { ro }), referenceSweep, 10u, 10u);
    }

    {
        std::vector<glm::vec2> const mu = { { 0, 0 }, { -3, -3 }, { 0.5f, 2.0f }, { -1, -3 }, { 3, 0 } };
        std::vector<glm::vec2> const si = { { 1.5f, 1.5f }, { 0.5f, 0.5f }, { 1, 0.5f }, { 1, 0.95f }, { 1, 1 } };
        std::vector<Float> const ro = { 0.0f, 0.1f, -0.5f, 0.3f, 0.6f };
        std::vector<Float> const mix = { 0.45f, 0.2f, 0.2f, 0.05f, 0.1f };
        auto d = std::make_shared<GaussianMixtureModel>(mu, si, ro, mix, glm::vec2(-5, -5), glm::vec2(5, 5));

        addGenericVec<GaussianMixtureModel, Grid2>("2d/gmm", d, commonSweep, 30u, 30u);
    }

    {
        auto d = std::make_shared<HurjunDistribution>(glm::vec2(0, 0), glm::vec2(2, 1));
        addGenericVec<HurjunDistribution, Grid2>("2d/hurjun", d, commonSweep, 25u, 25u);
    }

    {
        auto d = std::make_shared<HatDistribution>(glm::vec2(-3, -3), glm::vec2(3, 3));
        addGenericVec<HatDistribution, Grid2>("2d/hat", d, commonSweep, 10u, 10u);
    }
}

void register3D()
{
    {
        glm::vec3 const mu(0.3f, -0.2f, 0.5f), si(1.0f, 0.5f, 0.8f), ro(0.6f, -0.3f, 0.2f), lo(-4, -4, -4), hi(4, 4, 4);
        auto d = std::make_shared<TrivariateNormalDistribution>(mu, si, ro, lo, hi);

        addNormalVec<TrivariateNormalDistribution, Grid3>("3d/normal", d,
            makeNormalParameters<3>(toArray(mu), toArray(si), toArray(ro)), referenceSweep, 16u, 16u, 16u);
    }

    {
        std::vector<glm::vec3> const mu = { { 0, 0, 0 }, { -2, -2, 1 }, { 0.5f, 2.0f, -1.5f }, { 2, -1, 2 } };
        std::vector<glm::vec3> const si = { { 1.0f, 1.0f, 1.0f }, { 0.5f, 0.5f, 0.5f }, { 1.0f, 0.5f, 0.7f }, { 0.6f, 0.9f, 0.4f } };
        std::vector<glm::vec3> const ro = { { 0.0f, 0.0f, 0.0f }, { 0.1f, 0.0f, 0.0f }, { -0.5f, 0.2f, 0.1f }, { 0.3f, -0.4f, 0.2f } };
        std::vector<Float> const mix = { 0.4f, 0.2f, 0.25f, 0.15f };
        auto d = std::make_shared<GaussianMixtureModel3D>(mu, si, ro, mix, glm::vec3(-5, -5, -5), glm::vec3(5, 5, 5));

        addGenericVec<GaussianMixtureModel3D, Grid3>("3d/gmm", d, commonSweep, 16u, 16u, 16u);
    }

    {
        auto d = std::make_shared<SphericalShellDistribution>(glm::vec3(0, 0, 0), 2.0f, 0.1f,
                                                              glm::vec3(-3, -3, -3), glm::vec3(3, 3, 3));
        addGenericVec<SphericalShellDistribution, Grid3>("3d/shell", d, commonSweep, 16u, 16u, 16u);
    }

    {
        auto d = std::make_shared<TrivariateCauchyDistribution>(glm::vec3(0.5f, 0.0f, -0.5f), glm::vec3(0.5f, 1.0f, 0.7f),
                                                                glm::vec3(-10, -10, -10), glm::vec3(10, 10, 10));
        addGenericVec<TrivariateCauchyDistribution, Grid3>("3d/cauchy", d, commonSweep, 16u, 16u, 16u);
    }

    {
        auto d = std::make_shared<HelixDistribution>(glm::vec3(0, 0, 0), 2.0f, 2.0f, 3.0f, 0.1f,
                                                     glm::vec3(-3, -3, -4), glm::vec3(3, 3, 4));
        addGenericVec<HelixDistribution, Grid3>("3d/helix", d, commonSweep, 16u, 16u, 16u);
    }

    {
        auto d = std::make_shared<RosenbrockDistribution>(100.0f, 20.0f, glm::vec3(-2, -1, -1), glm::vec3(2, 3, 5));
        addGenericVec<RosenbrockDistribution, Grid3>("3d/rosenbrock", d, commonSweep, 16u, 16u, 16u);
    }

    {
        auto d = std::make_shared<DirichletDistribution>(std::array<Float, 4>{ 2.0f, 3.0f, 4.0f, 5.0f },
                                                         glm::vec3(0, 0, 0), glm::vec3(1, 1, 1));
        addGenericVec<DirichletDistribution, Grid3>("3d/dirichlet", d, commonSweep, 16u, 16u, 16u);
    }
}

void register4D()
{
    {
        glm::vec4 const mu(0.3f, -0.2f, 0.5f, 0.0f), si(1.0f, 0.6f, 0.8f, 0.7f), lo(-4, -4, -4, -4), hi(4, 4, 4, 4);
        std::array<Float, 6> const ro = { 0.5f, -0.3f, 0.2f, 0.1f, 0.4f, -0.2f };
        auto d = std::make_shared<NormalDistribution4D>(mu, si, ro, lo, hi);

        std::array<double, 6> roDouble{};
        std::copy(ro.begin(), ro.end(), roDouble.begin());
        addNormalVec<NormalDistribution4D, Grid4>("4d/normal", d,
            makeNormalParameters<4>(toArray(mu), toArray(si), roDouble), referenceSweep, 8u, 8u, 8u, 8u);
    }

    {
        std::vector<glm::vec4> const mu = { { 0, 0, 0, 0 }, { -2, -2, 1, 2 }, { 0.5f, 2.0f, -1.5f, -1.0f }, { 2, -1, 2, -2 } };
        std::vector<glm::vec4> const si = { { 1.0f, 1.0f, 1.0f, 1.0f }, { 0.5f, 0.5f, 0.5f, 0.5f },
                                            { 1.0f, 0.5f, 0.7f, 0.8f }, { 0.6f, 0.9f, 0.5f, 0.7f } };
        std::vector<std::array<Float, 6>> const ro = {
            { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
            { 0.1f, 0.0f, 0.0f, 0.0f, 0.2f, 0.0f },
            { -0.5f, 0.2f, 0.1f, 0.0f, 0.3f, -0.2f },
            { 0.3f, -0.4f, 0.2f, 0.1f, 0.0f, 0.2f }
        };
        std::vector<Float> const mix = { 0.4f, 0.2f, 0.25f, 0.15f };
        auto d = std::make_shared<GaussianMixtureModel4D>(mu, si, ro, mix, glm::vec4(-5, -5, -5, -5), glm::vec4(5, 5, 5, 5));

        addGenericVec<GaussianMixtureModel4D, Grid4>("4d/gmm", d, commonSweep, 8u, 8u, 8u, 8u);
    }

    {
        auto d = std::make_shared<RosenbrockDistribution4D>(100.0f, 20.0f, glm::vec4(-2, -1, -1, -1), glm::vec4(2, 3, 5, 9));
        addGenericVec<RosenbrockDistribution4D, Grid4>("4d/rosenbrock", d, commonSweep, 8u, 8u, 8u, 8u);
    }

    {
        // product of independent 1D distributions, the domain is given by the marginals
        ProductDistribution4D::Marginals const marginals = {
            std::make_shared<GumbelDistribution>(0.0f, 1.0f, -3.0f, 8.0f),
            std::make_shared<LaplaceDistribution>(0.5f, 0.7f, -5.0f, 5.0f),
            std::make_shared<WeibullDistribution>(1.0f, 1.5f, 0.0f, 4.0f),
            std::make_shared<CauchyDistribution>(0.0f, 0.5f, -6.0f, 6.0f)
        };
        auto d = std::make_shared<ProductDistribution4D>(marginals);
        addGenericVec<ProductDistribution4D, Grid4>("4d/product", d, commonSweep, 8u, 8u, 8u, 8u);
    }

    {
        auto d = std::make_shared<SphericalShellDistribution4D>(glm::vec4(0, 0, 0, 0), 2.0f, 0.1f,
                                                                glm::vec4(-3, -3, -3, -3), glm::vec4(3, 3, 3, 3));
        addGenericVec<SphericalShellDistribution4D, Grid4>("4d/shell", d, commonSweep, 8u, 8u, 8u, 8u);
    }
}

/**
 * The box buffer addresses 4096 nodes, the 5D grids therefore have 5 nodes per axis
 */
void register5D()
{
    {
        glm::vec5 const mu(0.3f, -0.2f, 0.5f, 0.0f, -0.4f), si(1.0f, 0.6f, 0.8f, 0.7f, 0.9f), lo(-4.0f), hi(4.0f);
        // order (xy, xz, xw, xv, yz, yw, yv, zw, zv, wv)
        NormalLobe5D::Correlations const ro = { 0.5f, -0.3f, 0.2f, 0.1f, 0.1f, 0.4f, 0.0f, -0.2f, -0.1f, 0.2f };
        auto d = std::make_shared<NormalDistribution5D>(mu, si, ro, lo, hi);

        std::array<double, 10> roDouble{};
        std::copy(ro.begin(), ro.end(), roDouble.begin());
        addNormalVec<NormalDistribution5D, Grid5>("5d/normal", d,
            makeNormalParameters<5>(toArray(mu), toArray(si), roDouble), referenceSweep, 5u, 5u, 5u, 5u, 5u);
    }

    {
        std::vector<glm::vec5> const mu = { { 0, 0, 0, 0, 0 }, { -2, -2, 1, 2, -1 }, { 0.5f, 2.0f, -1.5f, -1.0f, 2.0f }, { 2, -1, 2, -2, 1 } };
        std::vector<glm::vec5> const si = { { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f }, { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f },
                                            { 1.0f, 0.5f, 0.7f, 0.8f, 0.6f }, { 0.6f, 0.9f, 0.5f, 0.7f, 0.8f } };
        std::vector<NormalLobe5D::Correlations> const ro = {
            { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
            { 0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.2f, 0.0f, 0.0f, 0.0f, 0.1f },
            { -0.5f, 0.2f, 0.1f, 0.0f, 0.0f, 0.3f, 0.1f, -0.2f, 0.0f, 0.2f },
            { 0.3f, -0.4f, 0.2f, 0.0f, 0.1f, 0.0f, -0.2f, 0.2f, 0.0f, 0.1f }
        };
        std::vector<Float> const mix = { 0.4f, 0.2f, 0.25f, 0.15f };
        auto d = std::make_shared<GaussianMixtureModel5D>(mu, si, ro, mix, glm::vec5(-5.0f), glm::vec5(5.0f));

        addGenericVec<GaussianMixtureModel5D, Grid5>("5d/gmm", d, commonSweep, 5u, 5u, 5u, 5u, 5u);
    }

    {
        // product of independent 1D distributions, the domain is given by the marginals
        ProductDistribution5D::Marginals const marginals = {
            // the first four are the marginals of the 4D product in rs_test_4d
            std::make_shared<GumbelDistribution>(0.0f, 1.0f, -3.0f, 8.0f),
            std::make_shared<LaplaceDistribution>(0.5f, 0.7f, -5.0f, 5.0f),
            std::make_shared<WeibullDistribution>(1.0f, 1.5f, 0.0f, 4.0f),
            std::make_shared<CauchyDistribution>(0.0f, 0.5f, -6.0f, 6.0f),
            std::make_shared<LogisticDistribution>(0.0f, 1.0f, -8.0f, 8.0f)
        };
        auto d = std::make_shared<ProductDistribution5D>(marginals);
        addGenericVec<ProductDistribution5D, Grid5>("5d/product", d, commonSweep, 5u, 5u, 5u, 5u, 5u);
    }

    {
        auto d = std::make_shared<RosenbrockDistribution5D>(100.0f, 20.0f, glm::vec5(-2, -1, -1, -1, -1), glm::vec5(2, 3, 4, 5, 8));
        addGenericVec<RosenbrockDistribution5D, Grid5>("5d/rosenbrock", d, commonSweep, 5u, 5u, 5u, 5u, 5u);
    }

    {
        auto d = std::make_shared<SphericalShellDistribution5D>(glm::vec5(0.0f), 2.0f, 0.1f, glm::vec5(-3.0f), glm::vec5(3.0f));
        addGenericVec<SphericalShellDistribution5D, Grid5>("5d/shell", d, commonSweep, 5u, 5u, 5u, 5u, 5u);
    }
}

// ---------------------------------------------------------------------------------------------
// circular and spherical distributions, parameters are the same as in the circular_distributions
// and spherical_distributions applications
// ---------------------------------------------------------------------------------------------

using GridCircle = GridCircular<Constants::defaultVectorSize>;
using GridSphere = GridSpherical<Constants::defaultVectorSize>;

/**
 * Distribution on the circle. The buffers and the rejection sampling use the distribution directly,
 * the other methods its density over the interval [0, 2 pi].
 */
template<class TDistribution>
void addCircular(std::string const& prefix, std::shared_ptr<TDistribution> d, uint32_t nodeCount, Sweep const& sweep)
{
    using TLine = CircularOnLine<TDistribution>;
    auto line = std::make_shared<TLine>(d);

    // rejection sampling goes first, it is the reference of the verification mode
    addSample(prefix + "/rejection", prefix,
              [d](uint32_t) { return std::make_unique<RejectionSampler<TDistribution>>(d); }, sweep);
    addSample(prefix + "/slice", prefix,
              [line](uint32_t) { return std::make_unique<SliceSampler<TLine>>(line); }, sweep);

    for (auto const& variant : bufferVariants)
    {
        auto const type = variant.type;
        auto factory = [=](uint32_t n)
        {
            return std::make_unique<AngularBufferSampler<TDistribution, Float, GridCircle>>(
                d, type, n, advancedErrorPct, nodeCount);
        };

        addSample(prefix + "/" + variant.name, prefix, factory, sweep);
        addBuildSample(prefix + "/" + variant.name, factory, sweep);
    }

    for (auto const& variant : gridRejectionVariants)
    {
        auto const mode = variant.mode;
        auto factory = [=](uint32_t)
        {
            return std::make_unique<GridRejectionSampler<TDistribution, Float, GridCircle>>(d, mode, nodeCount);
        };

        addSample(prefix + "/" + variant.name, prefix, factory, sweep);
        addBuildSample(prefix + "/" + variant.name, factory, sweep);
    }

    addSample(prefix + "/rou", prefix,
              [line](uint32_t) { return std::make_unique<RatioOfUniformsSampler<TLine>>(line); }, sweep);

    // the circular densities are not unimodal over the interval when their mode lies in zero
    addUnuranGeneric1D(prefix, line, sweep);
}

/// closed form sampling method of a circular or spherical distribution
template<class TTransform>
void addTransform(std::string const& name, std::string const& prefix, TTransform transform, Sweep const& sweep)
{
    addSample(name, prefix,
              [=](uint32_t) { return std::make_unique<TransformSampler<TTransform>>(transform); }, sweep);
}

void registerCircular()
{
    uint32_t const nodeCount = 10;

    {
        Float const mu = F_PI, k = 2.0f;
        std::string const prefix = "circular/vonmises";

        addCircular(prefix, std::make_shared<VonMisesDistribution>(mu, k), nodeCount, commonSweep);
        addSample(prefix + "/bestfisher", prefix,
                  [=](uint32_t) { return std::make_unique<BestFisherSampler>(mu, k); }, commonSweep);
    }

    {
        Float const mu = 0.0f, gamma = 0.25f;
        std::string const prefix = "circular/wrappedcauchy";

        addCircular(prefix, std::make_shared<WrappedCauchyDistribution>(mu, gamma), nodeCount, commonSweep);
        Float const scale = std::tanh(0.5f * gamma);
        addTransform(prefix + "/inverse", prefix, [=](FastLCG& gen)
        {
            return wrapAngle(mu + 2.0f * std::atan(scale * std::tan(F_PI * (gen.next1D() - 0.5f))));
        }, commonSweep);
    }

    {
        // the CDF of the cardioid distribution has no closed form inverse
        addCircular("circular/cardioid", std::make_shared<CardioidDistribution>(0.0f, 0.25f), nodeCount, commonSweep);
    }

    {
        Float const lambda = 1.0f;
        std::string const prefix = "circular/wrappedexp";

        addCircular(prefix, std::make_shared<WrappedExponentialDistribution>(lambda), nodeCount, commonSweep);
        Float const range = 1.0f - std::exp(-2.0f * F_PI * lambda);
        addTransform(prefix + "/inverse", prefix, [=](FastLCG& gen)
        {
            return -std::log(1.0f - gen.next1D() * range) / lambda;
        }, commonSweep);
    }
}

/**
 * Distribution on the sphere. The buffers and the rejection sampling use the distribution directly,
 * the other methods its density over the unit square, their samples are mapped to the sphere.
 */
template<class TDistribution>
void addSpherical(std::string const& prefix, std::shared_ptr<TDistribution> d, uint32_t phiNodes, uint32_t thetaNodes,
                  Sweep const& sweep)
{
    using TSquare = SphereOnSquare<TDistribution>;
    auto square = std::make_shared<TSquare>(d);

    // rejection sampling goes first, it is the reference of the verification mode
    addSample(prefix + "/rejection", prefix,
              [d](uint32_t) { return std::make_unique<RejectionSampler<TDistribution>>(d); }, sweep);
    addSample(prefix + "/slice", prefix, [square](uint32_t)
    {
        using TSlice = SliceSampler<TSquare>;
        return std::make_unique<MappedSampler<TSlice, SquareToSphere>>(std::make_unique<TSlice>(square));
    }, sweep);

    for (auto const& variant : bufferVariants)
    {
        auto const type = variant.type;
        auto factory = [=](uint32_t n)
        {
            return std::make_unique<AngularBufferSampler<TDistribution, glm::vec3, GridSphere>>(
                d, type, n, advancedErrorPct, phiNodes, thetaNodes);
        };

        addSample(prefix + "/" + variant.name, prefix, factory, sweep);
        addBuildSample(prefix + "/" + variant.name, factory, sweep);
    }

    for (auto const& variant : gridRejectionVariants)
    {
        auto const mode = variant.mode;
        auto factory = [=](uint32_t)
        {
            return std::make_unique<GridRejectionSampler<TDistribution, glm::vec3, GridSphere>>(d, mode, phiNodes, thetaNodes);
        };

        addSample(prefix + "/" + variant.name, prefix, factory, sweep);
        addBuildSample(prefix + "/" + variant.name, factory, sweep);
    }

    UnurMethodEntry const methods[] = { { "vnrou", unurVnrouWithRectangle(square) }, { "hitro", unur_hitro_new } };
    auto const distribution = unurGenericVec(square);
    for (auto const& entry : methods)
    {
        std::string const methodName = entry.name;
        auto const method = entry.method;
        auto factory = [=](uint32_t)
        {
            using TUnur = UnurSamplerVec<2>;
            return std::make_unique<MappedSampler<TUnur, SquareToSphere>>(
                std::make_unique<TUnur>(distribution, method, methodName));
        };

        addSample(prefix + "/unuran_" + methodName, prefix, factory, sweep);
        addBuildSample(prefix + "/unuran_" + methodName, factory, sweep);
    }
}

void registerSpherical()
{
    Float const k = 6.0f;
    glm::vec3 const m(0, 0, 1);
    std::string const prefix = "spherical/gaussian";

    addSpherical(prefix, std::make_shared<SphericalGaussian>(k, m), 15, 10, commonSweep);

    // inverse CDF of the cosine of the angle from the mean direction, uniform angle around it
    glm::vec3 const tangent = glm::normalize(glm::cross(std::abs(m.z) < 0.9f ? glm::vec3(0, 0, 1) : glm::vec3(1, 0, 0), m));
    glm::vec3 const bitangent = glm::cross(m, tangent);
    Float const tail = std::exp(-2.0f * k);
    addTransform(prefix + "/inverse", prefix, [=](FastLCG& gen)
    {
        glm::vec2 const u = gen.next2D();
        Float const w = 1.0f + std::log(u.x + (1.0f - u.x) * tail) / k;
        Float const r = std::sqrt(std::max(0.0f, 1.0f - w * w));
        Float const phi = 2.0f * F_PI * u.y;
        return r * std::cos(phi) * tangent + r * std::sin(phi) * bitangent + w * m;
    }, commonSweep);
}

// ---------------------------------------------------------------------------------------------
// grid parameters, see --params
// ---------------------------------------------------------------------------------------------

template<int TGridSize, class TDistribution>
void addGridParameters(std::string const& prefix, std::shared_ptr<TDistribution> d)
{
    for (uint32_t nodeCount : { 1u, 5u, 10u, 15u, 20u, 25u, 30u, 35u, 40u, 45u, 50u, 55u, 60u, 65u, 70u, 75u, 80u, 85u,
                                90u, 95u, 100u })
    {
        std::string const name = prefix + "/k" + std::to_string(TGridSize) + "/nodes" + std::to_string(nodeCount);
        // the chain is always prepared for 1M samples as in the original parameter benchmarks
        addSample(name, name, [=](uint32_t)
        {
            return std::make_unique<BufferSampler<TDistribution, Grid1D<TGridSize>>>(d, BUFFER_RS_BOX_PAV, 1000000u, 0.0f,
                                                                                    nodeCount, d->getXMin(), d->getXMax());
        }, fullSweepSizes);
    }
}

template<class TDistribution>
void addGridParameters(std::string const& prefix, std::shared_ptr<TDistribution> d)
{
    addGridParameters<1024>(prefix, d);
    addGridParameters<2048>(prefix, d);
    addGridParameters<4096>(prefix, d);
}

void registerParams()
{
    addGridParameters("params/normal", std::make_shared<NormalDistribution>(0.0f, 1.0f, -5.0f, 5.0f));
    addGridParameters("params/weibull", std::make_shared<WeibullDistribution>(1.0f, 5.0f, 0.01f, 3.0f));
    addGridParameters("params/gumbel", std::make_shared<GumbelDistribution>(1.5f, 3.0f, -20.0f, 50.0f));
    addGridParameters("params/cauchy", std::make_shared<CauchyDistribution>(0.0f, 0.5f, -50.0f, 50.0f));
}

// ---------------------------------------------------------------------------------------------
// generator skips, see --skips
// ---------------------------------------------------------------------------------------------

constexpr uint32_t JUMP_STEP = 200;

template<class TGenerator>
void registerSkips(std::string const& prefix)
{
    benchmark::RegisterBenchmark((prefix + "/jump_log").c_str(), [](benchmark::State& state)
    {
        TGenerator gen;
        for (auto _ : state)
        {
            gen.skipN(JUMP_STEP);
            // forces the state of the generator to be computed
            auto* state_ptr = &gen;
            benchmark::DoNotOptimize(state_ptr);
            benchmark::ClobberMemory();
        }
    });

    benchmark::RegisterBenchmark((prefix + "/jump_seq").c_str(), [](benchmark::State& state)
    {
        TGenerator gen;
        for (auto _ : state)
        {
            for (uint32_t i = 0; i < JUMP_STEP; i++)
                gen.skip1D();
            // forces the state of the generator to be computed
            auto* state_ptr = &gen;
            benchmark::DoNotOptimize(state_ptr);
            benchmark::ClobberMemory();
        }
    });

    benchmark::RegisterBenchmark((prefix + "/next").c_str(), [](benchmark::State& state)
    {
        TGenerator gen;
        for (auto _ : state)
        {
            auto value = gen.next1D();
            benchmark::DoNotOptimize(value);
        }
    });
}

// ---------------------------------------------------------------------------------------------
// verification
// ---------------------------------------------------------------------------------------------

/**
 * Compares mean and standard deviation of every sampler with the first sampler of its group
 * (rejection sampling). Not a statistical test, it is meant to catch wrongly set up methods.
 * Markov chain methods produce correlated samples, their moments converge slower and
 * they are compared with a larger tolerance.
 */
int verify(std::string const& filter)
{
    uint32_t const n = 400000;
    double const tolerance = 0.03;
    double const toleranceMarkovChain = 0.1;

    std::string group;
    Moments reference;
    int failures = 0;

    for (auto const& entry : verifyEntries)
    {
        bool const isReference = entry.group != group;
        if (!isReference && !filter.empty() && entry.name.find(filter) == std::string::npos)
            continue;

        Moments m;
        try
        {
            m = entry.run(n);
        }
        catch (std::exception const& e)
        {
            std::cout << std::left << std::setw(34) << entry.name << " SKIPPED  " << e.what() << std::endl;
            continue;
        }

        if (isReference)
        {
            group = entry.group;
            reference = m;
            if (!filter.empty() && entry.name.find(filter) == std::string::npos)
                continue;
        }

        // differences are related to the deviation of the reference
        double worst = 0.0;
        for (std::size_t axis = 0; axis < m.mean.size(); axis++)
        {
            double const s = reference.deviation[axis];
            worst = std::max(worst, std::abs(m.mean[axis] - reference.mean[axis]) / s);
            worst = std::max(worst, std::abs(m.deviation[axis] - reference.deviation[axis]) / s);
        }

        bool markovChain = false;
        for (const char* method : { "/slice", "/unuran_hitro", "/unuran_gibbs" })
            markovChain = markovChain || entry.name.find(method) != std::string::npos;

        bool const ok = worst <= (markovChain ? toleranceMarkovChain : tolerance);
        failures += ok ? 0 : 1;

        std::cout << std::left << std::setw(34) << entry.name << (ok ? " ok       " : " DIFFERS  ")
                  << "max difference " << std::fixed << std::setprecision(4) << worst << "  mean";
        for (auto const& value : m.mean)
            std::cout << " " << std::setw(8) << value;
        std::cout << " dev";
        for (auto const& value : m.deviation)
            std::cout << " " << std::setw(8) << value;
        std::cout << std::endl;
    }

    return failures == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------
// scaling with dimension and grid resolution, see --scaling
// ---------------------------------------------------------------------------------------------

struct Timing
{
    double mean = 0.0;
    double deviation = 0.0;
};

/// runs the function several times, returns mean and standard deviation of its duration in milliseconds
template<class TFunction>
Timing measureMs(int repetitions, TFunction function)
{
    std::vector<double> times;
    for (int i = 0; i < repetitions; i++)
    {
        auto const start = std::chrono::steady_clock::now();
        function();
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }

    Timing timing;
    for (double const time : times)
        timing.mean += time / double(times.size());
    for (double const time : times)
        timing.deviation += (time - timing.mean) * (time - timing.mean);
    timing.deviation = times.size() > 1 ? std::sqrt(timing.deviation / double(times.size() - 1)) : 0.0;
    return timing;
}

/// bytes allocated on the heap, including the blocks obtained by mmap
std::size_t heapBytes()
{
    struct mallinfo2 const info = mallinfo2();
    return info.uordblks + info.hblkhd;
}

template<class TSampler>
Timing measureSampling(TSampler& sampler, uint32_t n, int repetitions)
{
    auto const pass = [&]
    {
        sampler.restart();
        for (uint32_t i = 0; i < n; i++)
        {
            auto sample = sampler();
            benchmark::DoNotOptimize(sample);
        }
    };

    // warm-up of the caches
    pass();
    return measureMs(repetitions, pass);
}

constexpr const char* scalingHeader = "dimension,buffer,nodes_per_axis,nodes,samples,grid_ms,grid_ms_std,build_ms,build_ms_std,"
                                      "sample_ns,sample_ns_std,mean_skip,acceptance,chain_bytes,node_bytes,heap_bytes";

/**
 * One grid resolution of both grid buffers, writes
 *   grid_ms      construction of the grid alone (evaluation of the density in the nodes),
 *   build_ms     whole preprocessing, i.e. the grid and filtering of the chain of n samples,
 *   sample_ns    replay of the chain, time per sample,
 *   chain_bytes  size of the chain,
 *   node_bytes   size of the table of the grid nodes,
 *   heap_bytes   measured growth of the heap caused by the prepared buffer, includes the lookup array of
 *                the nodes and the unused capacity of the chain.
 */
template<class TDistribution, class TGrid, class... TGridArgs>
void scalingGrid(std::ostream& out, std::string const& dimension, std::shared_ptr<TDistribution> d, uint32_t nodesPerAxis,
                 uint32_t n, int repetitions, TGridArgs... gridArgs)
{
    BufferVariant const variants[] = { { BUFFER_RS_BOX, "rsbox" }, { BUFFER_RS_BOX_PAV, "rspav" } };
    for (auto const& variant : variants)
    {
        uint32_t nodes = 0;
        Timing const grid = measureMs(repetitions, [&]
        {
            TGrid g(gridArgs...);
            g.setHeuristic(variant.type == BUFFER_RS_BOX ? G_HEURISTIC_AREA : G_HEURISTIC_MAX);
            g.prepare(d.get());
            nodes = g.getNodesCount();
        });

        using TSampler = BufferSampler<TDistribution, TGrid>;
        Timing const build = measureMs(repetitions, [&]
        {
            TSampler sampler(d, variant.type, n, advancedErrorPct, gridArgs...);
            benchmark::DoNotOptimize(sampler);
        });

        std::size_t const heapBefore = heapBytes();
        auto sampler = std::make_unique<TSampler>(d, variant.type, n, advancedErrorPct, gridArgs...);
        std::size_t const heapAfter = heapBytes();

        Timing const sampling = measureSampling(*sampler, n, repetitions);
        Counters counters = sampler->counters();

        out << dimension << ',' << variant.name << ',' << nodesPerAxis << ',' << nodes << ',' << n << ','
            << grid.mean << ',' << grid.deviation << ',' << build.mean << ',' << build.deviation << ','
            << sampling.mean * 1e6 / double(n) << ',' << sampling.deviation * 1e6 / double(n) << ','
            << counters["mean_skip"] << ',' << counters["acceptance"] << ','
            << std::size_t(counters["chain_bytes"]) << ',' << std::size_t(nodes) * sizeof(GridNode) << ','
            << (heapAfter > heapBefore ? heapAfter - heapBefore : 0) << std::endl;
    }
}

/// plain rejection sampling as the baseline, it has no preprocessing and no memory
template<class TDistribution>
void scalingRejection(std::ostream& out, std::string const& dimension, std::shared_ptr<TDistribution> d, uint32_t n,
                      int repetitions)
{
    RejectionSampler<TDistribution> sampler(d);
    Timing const sampling = measureSampling(sampler, n, repetitions);
    out << dimension << ",rejection,0,0," << n << ",0,0,0,0," << sampling.mean * 1e6 / double(n) << ','
        << sampling.deviation * 1e6 / double(n) << ",nan,nan,0,0,0" << std::endl;
}

/**
 * Preprocessing time, sampling time and memory of the grid buffers for increasing dimension and
 * resolution of the grid. The distribution is the uncorrelated standard normal one on [-5, 5]^d
 * in every dimension, so only the dimension and the grid change. Resolution goes up to the 4096 nodes
 * which the box buffer can address.
 *
 * @param dimensions comma separated list of dimensions to run, e.g. "1d,3d", all of them if empty
 */
int scaling(std::string const& path, std::string const& dimensions, uint32_t n, int repetitions)
{
    std::ofstream file;
    if (!path.empty())
    {
        file.open(path);
        if (!file.is_open())
        {
            std::cerr << "Cannot write '" << path << "'\n";
            return 1;
        }
    }

    std::ostream& out = path.empty() ? std::cout : file;
    out << scalingHeader << std::endl;

    auto const enabled = [&](std::string const& dimension)
    {
        return dimensions.empty() || ("," + dimensions + ",").find("," + dimension + ",") != std::string::npos;
    };
    auto const progress = [&](std::string const& dimension, uint32_t k)
    {
        if (!path.empty())
            std::cout << dimension << ": " << k << " nodes per axis" << std::endl;
    };

    Float const lo = -5.0f, hi = 5.0f;

    if (enabled("1d"))
    {
        auto d = std::make_shared<NormalDistribution>(0.0f, 1.0f, lo, hi);
        scalingRejection(out, "1d", d, n, repetitions);
        for (uint32_t const k : { 1u, 4u, 16u, 64u, 256u, 1024u, 4096u })
        {
            progress("1d", k);
            scalingGrid<NormalDistribution, Grid1>(out, "1d", d, k, n, repetitions, k, lo, hi);
        }
    }

    if (enabled("2d"))
    {
        auto d = std::make_shared<BivariateNormalDistribution>(glm::vec2(0), glm::vec2(1), 0.0f, glm::vec2(lo), glm::vec2(hi));
        scalingRejection(out, "2d", d, n, repetitions);
        for (uint32_t const k : { 1u, 2u, 4u, 8u, 16u, 32u, 64u })
        {
            progress("2d", k);
            scalingGrid<BivariateNormalDistribution, Grid2>(out, "2d", d, k, n, repetitions, k, k, glm::vec2(lo), glm::vec2(hi));
        }
    }

    if (enabled("3d"))
    {
        auto d = std::make_shared<TrivariateNormalDistribution>(glm::vec3(0), glm::vec3(1), glm::vec3(0), glm::vec3(lo), glm::vec3(hi));
        scalingRejection(out, "3d", d, n, repetitions);
        for (uint32_t const k : { 1u, 2u, 4u, 8u, 16u })
        {
            progress("3d", k);
            scalingGrid<TrivariateNormalDistribution, Grid3>(out, "3d", d, k, n, repetitions, k, k, k, glm::vec3(lo), glm::vec3(hi));
        }
    }

    if (enabled("4d"))
    {
        auto d = std::make_shared<NormalDistribution4D>(glm::vec4(0), glm::vec4(1), std::array<Float, 6>{ }, glm::vec4(lo), glm::vec4(hi));
        scalingRejection(out, "4d", d, n, repetitions);
        for (uint32_t const k : { 1u, 2u, 4u, 8u })
        {
            progress("4d", k);
            scalingGrid<NormalDistribution4D, Grid4>(out, "4d", d, k, n, repetitions, k, k, k, k, glm::vec4(lo), glm::vec4(hi));
        }
    }

    if (enabled("5d"))
    {
        auto d = std::make_shared<NormalDistribution5D>(glm::vec5(0.0f), glm::vec5(1.0f), NormalLobe5D::Correlations{ },
                                                        glm::vec5(lo), glm::vec5(hi));
        scalingRejection(out, "5d", d, n, repetitions);
        // the box buffer addresses at most 4096 nodes, i.e. 5 nodes per axis
        for (uint32_t const k : { 1u, 2u, 3u, 4u, 5u })
        {
            progress("5d", k);
            scalingGrid<NormalDistribution5D, Grid5>(out, "5d", d, k, n, repetitions, k, k, k, k, k, glm::vec5(lo), glm::vec5(hi));
        }
    }

    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    bool params = false;
    bool skips = false;
    bool verifyMode = false;
    std::string verifyFilter;
    bool scalingMode = false;
    std::string scalingPath;
    std::string scalingDimensions;
    uint32_t scalingSamples = 1000000;
    int scalingRepetitions = 10;

    // own options are removed, the rest is passed to the benchmark library
    int kept = 1;
    for (int i = 1; i < argc; i++)
    {
        std::string const arg = argv[i];
        if (arg == "--quick")
            referenceSweep = commonSweep = quickSweepSizes;
        else if (arg == "--full-sweep")
            referenceSweep = commonSweep = fullSweepSizes;
        else if (arg == "--params")
            params = true;
        else if (arg == "--skips")
            skips = true;
        else if (arg == "--verify")
            verifyMode = true;
        else if (arg.rfind("--verify=", 0) == 0)
        {
            verifyMode = true;
            verifyFilter = arg.substr(std::strlen("--verify="));
        }
        else if (arg == "--scaling")
            scalingMode = true;
        else if (arg.rfind("--scaling=", 0) == 0)
        {
            scalingMode = true;
            scalingPath = arg.substr(std::strlen("--scaling="));
        }
        else if (arg.rfind("--scaling-dims=", 0) == 0)
            scalingDimensions = arg.substr(std::strlen("--scaling-dims="));
        else if (arg.rfind("--scaling-samples=", 0) == 0)
            scalingSamples = static_cast<uint32_t>(std::stoul(arg.substr(std::strlen("--scaling-samples="))));
        else if (arg.rfind("--scaling-reps=", 0) == 0)
            scalingRepetitions = std::stoi(arg.substr(std::strlen("--scaling-reps=")));
        else
            argv[kept++] = argv[i];
    }
    argc = kept;

    if (scalingMode)
        return scaling(scalingPath, scalingDimensions, scalingSamples, scalingRepetitions);

    // UNU.RAN reports methods which cannot be used for a distribution, these are shown as skipped benchmarks
    unur_set_default_debug(UNUR_DEBUG_OFF);
    unur_set_stream(std::fopen("/dev/null", "w"));

    register1D();
    register2D();
    register3D();
    register4D();
    register5D();
    registerCircular();
    registerSpherical();

    if (verifyMode)
        return verify(verifyFilter);

    if (params)
        registerParams();

    if (skips)
    {
        registerSkips<XorShiftGenerator>("generator/xorshift");
        registerSkips<FastLCG>("generator/lcg");
    }

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
        return 1;

    benchmark::RunSpecifiedBenchmarks();
    return 0;
}
