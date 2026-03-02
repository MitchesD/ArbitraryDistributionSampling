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

#include <benchmark/benchmark.h>
#include <vector>
#include <random>
#include <generators/xorshift.h>
#include <generators/lcg.h>
#include <shared/spherical_distributions.h>
#include <shared/distributions_1d.h>
#include <shared/api.h>

#include <unuran.h>

using namespace Importance;

#define RunSkips false
#define RunBasic true
#define RunParams false

#define RunMulti false

constexpr uint32_t JUMP_STEP = 200;

#if RunSkips

static void XS_JumpLog(benchmark::State& state)
{
    XorShiftGenerator gen;

    for (auto _ : state)
    {
        gen.skipN(JUMP_STEP);
    }
}

static void XS_JumpSeq(benchmark::State& state)
{
    XorShiftGenerator gen;

    for (auto _ : state)
    {
        for (uint32_t i = 0; i < JUMP_STEP; i++)
            gen.skip1D();
    }
}

static void LCG_JumpLog(benchmark::State& state)
{
    FastLCG gen;

    for (auto _ : state)
    {
        gen.skipN(JUMP_STEP);
    }
}

static void LCG_JumpSeq(benchmark::State& state)
{
    FastLCG gen;

    for (auto _ : state)
    {
        for (uint32_t i = 0; i < JUMP_STEP; i++)
            gen.skip1D();
    }
}

static void XS_Next(benchmark::State& state)
{
    XorShiftGenerator gen;

    for (auto _ : state)
    {
        gen.next1D();
    }
}

static void LCG_Next(benchmark::State& state)
{
    FastLCG gen;

    for (auto _ : state)
    {
        gen.next1D();
    }
}

BENCHMARK(XS_JumpLog);
BENCHMARK(XS_JumpSeq);
BENCHMARK(LCG_JumpLog);
BENCHMARK(LCG_JumpSeq);
BENCHMARK(XS_Next);
BENCHMARK(LCG_Next);
#endif

#if RunBasic

static void SliceSampling(benchmark::State& state)
{
    std::random_device rd;
    std::mt19937 gen(rd());

    auto pdf = [](Float x) -> Float
    {
        return std::exp(-x * x / 2.0f) / std::sqrt(2.0f * F_PI);
    };

    // initial 'x'
    Float x = 0.0f;
    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            // generate 'y' sample using 'x'
            std::uniform_real_distribution<float> d(0.0f, pdf(x));
            Float y = d(gen);

            // now we have sliced function on 'y' coordinate
            Float alpha = std::sqrt(-2.0f * std::log(y * std::sqrt(2.0f * F_PI)));

            // sample from the slice
            std::uniform_real_distribution<Float> slice_distribution(-alpha, alpha);
            x = slice_distribution(gen);
            benchmark::DoNotOptimize(x);
        }
    }
}

static void RatioOfUniforms(benchmark::State& state)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);

    Float e1 = 1./ 2.71828182845905f;

    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            while (true)
            {
                Float rn1 = uniform(gen);
                Float rn2 = uniform(gen);
                rn2 = (2.0f * rn2 - 1.0f) * std::sqrt(2.0f * e1);
                if (-4.0f * rn1 * rn1 * std::log(rn1) < rn2 * rn2)
                    continue;

                Float rn = rn2 / rn1;
                benchmark::DoNotOptimize(rn);
                break;
            }
        }
    }
}

static void BoxMueller(benchmark::State& state)
{
    Importance::SphericalGaussian sg(6, glm::vec3(0.0, 0, 1));
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> rng(0.0f, 1.0f);

    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            float a = rng(gen);
            float b = rng(gen);
            auto vec = sg.sample(glm::vec2(a, b));
            (void) vec;
        }
    }
}

static void InverseTransformMapping(benchmark::State& state)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> rng(0.0f, 1.0f);
    float lambda = 1.5f;

    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            float y0 = rng(gen);
            float x = -1 / lambda * std::log(1 - y0);
            (void) x;
        }
    }
}

static void RejectionSampling(benchmark::State& state)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> rng(0.0f, 1.0f);

    NormalDistribution d(0, 1, -5.0f, 5.0f);

    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            while (true)
            {
                Float x = rng(gen) * 10.0f - 5.0f;
                Float value = d.f(x);
                if (rng(gen) * d.max() > value)
                    continue;

                benchmark::DoNotOptimize(x);
                break;
            }
        }
    }
}

#endif

class WrappedAdvancedBufferBench : public benchmark::Fixture
{
public:
    WrappedAdvancedBufferBench()
    {
        NormalDistribution d(0, 1.0f, -5, 5);
        api = new API<FastLCG, NormalDistribution, Float, Grid1D<Constants::defaultVectorSize>>(BUFFER_RS_BOX,
                                                                                     0.0f, 50, d.getXMin(), d.getXMax());
        api->prepare(1000000, &d);
    }

    ~WrappedAdvancedBufferBench() { delete api; }

    void SetUp(const ::benchmark::State& /*state*/) override { api->getGenerator()->reset(); }

    void TearDown(const ::benchmark::State& /*state*/) override { }

    API<FastLCG, NormalDistribution, Float, Grid1D<Constants::defaultVectorSize>>* api;
};

BENCHMARK_DEFINE_F(WrappedAdvancedBufferBench, NormalDistribution)(benchmark::State& state)
{
    INormalDistribution<FastLCG> d(0, 1, -5, 5);
    api->getGenerator()->reset();
    // run
    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            auto sample = d.sample(api->getBuffer(), api->getGenerator());
            benchmark::DoNotOptimize(sample);
        }
    }
}

BENCHMARK_DEFINE_F(WrappedAdvancedBufferBench, NormalFilter)(benchmark::State& state)
{
    INormalDistribution<FastLCG> d(0, 1, -5, 5);
    // run
    for (auto _ : state)
    {
        api->getGenerator()->reset();
        api->getBuffer()->clearChain();
        api->prepare(state.range(0), &d);
        for (int i = 0; i < state.range(0); i++)
        {
            auto sample = d.sample(api->getBuffer(), api->getGenerator());
            benchmark::DoNotOptimize(sample);
        }
    }
}

class WrappedGridBufferBench : public benchmark::Fixture
{
public:
    WrappedGridBufferBench()
    {
        NormalDistribution d(0, 1.0f, -5, 5);

        api = new API<FastLCG, NormalDistribution, Float, Grid1D<Constants::defaultVectorSize>>(BUFFER_RS_BOX_PAV,
            0.0f, 10, d.getXMin(), d.getXMax());
        api->prepare(1000000, &d);
    }

    ~WrappedGridBufferBench() { delete api; }

    void SetUp(const ::benchmark::State& /*state*/) override { api->getGenerator()->reset(); }

    void TearDown(const ::benchmark::State& /*state*/) override { }

    API<FastLCG, NormalDistribution, Float, Grid1D<Constants::defaultVectorSize>>* api;
};

BENCHMARK_DEFINE_F(WrappedGridBufferBench, NormalDistribution)(benchmark::State& state)
{
    INormalDistribution<FastLCG> d(0, 1, -5, 5);
    api->getGenerator()->reset();
    // run
    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            auto sample = d.sample(api->getBuffer(), api->getGenerator());
            benchmark::DoNotOptimize(sample);
        }
    }
}

BENCHMARK_DEFINE_F(WrappedGridBufferBench, NormalFilter)(benchmark::State& state)
{
    INormalDistribution<FastLCG> d(0, 1, -5, 5);
    // run
    for (auto _ : state)
    {
        api->getGenerator()->reset();
        api->getBuffer()->clearChain();
        api->prepare(state.range(0), &d);
        for (int i = 0; i < state.range(0); i++)
        {
            auto sample = d.sample(api->getBuffer(), api->getGenerator());
            benchmark::DoNotOptimize(sample);
        }
    }
}

uint32_t constexpr repetitions = 20;

std::vector<int64_t> const sizes = { /*1, 2, 5, 7, 10, 15, 20, 25, 30, 35, 40, 45, */50, 75, 100,
                                     125, 150, 200, 250, 350, 500, 750, 1000, 1250, 1500,
                                     2000, 2500, 3000, 3500, 4000, 4500, 5000, 7500, 10000,
                                     12500, 15000, 17500, 20000, 25000, 30000, 40000, 50000, 75000, 100000,
                                     125000, 150000, 175000, 200000, 250000, 275000, 300000,
                                     350000, 400000, 450000, 500000/*, 550000, 600000, 650000,
                                     700000, 750000, 800000, 850000, 900000, 950000, 1000000*/};

static void measureArguments(benchmark::internal::Benchmark* b)
{
    for (auto const& item : sizes)
        b->Arg(item);
}

// UNU.RAN benchmarks
class UnuRan : public benchmark::Fixture
{
public:
    UnuRan()
    {
        double params[] = { 0.0,  1.0 };
        distribution = unur_distr_normal(params, 2);
    }

    ~UnuRan() = default;

    void SetUp(const ::benchmark::State& /*state*/) override
    {
    }

    template<typename Functor>
    void init(Functor f)
    {
        par = f(distribution);
        gen = unur_init(par);
    }

    void TearDown(const ::benchmark::State& /*state*/) override
    {
    }

    UNUR_DISTR* distribution;
    UNUR_PAR* par;
    UNUR_GEN* gen;
};

BENCHMARK_DEFINE_F(UnuRan, pinv)(benchmark::State& state)
{
    init(unur_pinv_new);
    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            double x = unur_sample_cont(gen);
            benchmark::DoNotOptimize(x);
        }
    }
}

BENCHMARK_DEFINE_F(UnuRan, arou)(benchmark::State& state)
{
    init(unur_arou_new);
    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            double x = unur_sample_cont(gen);
            benchmark::DoNotOptimize(x);
        }
    }
}

BENCHMARK_DEFINE_F(UnuRan, nrou)(benchmark::State& state)
{
    init(unur_nrou_new);
    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            double x = unur_sample_cont(gen);
            benchmark::DoNotOptimize(x);
        }
    }
}

BENCHMARK_DEFINE_F(UnuRan, srou)(benchmark::State& state)
{
    init(unur_srou_new);
    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            double x = unur_sample_cont(gen);
            benchmark::DoNotOptimize(x);
        }
    }
}

BENCHMARK_DEFINE_F(UnuRan, ssr)(benchmark::State& state)
{
    init(unur_ssr_new);
    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            double x = unur_sample_cont(gen);
            benchmark::DoNotOptimize(x);
        }
    }
}

BENCHMARK_DEFINE_F(UnuRan, ninv)(benchmark::State& state)
{
    init(unur_ninv_new);
    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            double x = unur_sample_cont(gen);
            benchmark::DoNotOptimize(x);
        }
    }
}

BENCHMARK_REGISTER_F(UnuRan, pinv)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK_REGISTER_F(UnuRan, arou)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK_REGISTER_F(UnuRan, nrou)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK_REGISTER_F(UnuRan, srou)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK_REGISTER_F(UnuRan, ssr)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK_REGISTER_F(UnuRan, ninv)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

#if RunBasic
BENCHMARK(SliceSampling)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK(RatioOfUniforms)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK(BoxMueller)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK(InverseTransformMapping)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK(RejectionSampling)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK_REGISTER_F(WrappedAdvancedBufferBench, NormalDistribution)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK_REGISTER_F(WrappedAdvancedBufferBench, NormalFilter)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK_REGISTER_F(WrappedGridBufferBench, NormalDistribution)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

BENCHMARK_REGISTER_F(WrappedGridBufferBench, NormalFilter)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

#endif

#if RunMulti

// TODO: benchmark ours 2D normal distribution sampler against UNU.RAN's vnrou

BENCHMARK_DEFINE_F(UnuRan, vnrou)(benchmark::State& state)
{
    double mean[2] = {1.0, 2.0};

    /* Covariance matrix (row-major) */
    double cov[4] = {
        1.0, 0.8,
        0.8, 2.0
    };

    distribution = unur_distr_multinormal(2, mean, cov);
    init(unur_vnrou_new);
    for (auto _ : state)
    {
        for (int i = 0; i < state.range(0); i++)
        {
            double x[2];
            unur_sample_vec(gen, x);
            benchmark::DoNotOptimize(x);
        }
    }
}

BENCHMARK_REGISTER_F(UnuRan, vnrou)
    ->Unit(benchmark::kMillisecond)
    ->Apply(measureArguments)
    ->Repetitions(repetitions)
    ->DisplayAggregatesOnly(true);

#endif

template<typename TDistribution, int TGridSize, int TNodeCount, int TSamples, Float ... Constants>
class SampleBench1D : public benchmark::Fixture
{
public:
    SampleBench1D()
    {
        distribution = new TDistribution(Constants...);
        api = new API<FastLCG, TDistribution, Float, Grid1D<TGridSize>>(BUFFER_RS_BOX_PAV,
            0.0f, // error pct (obsolete)
            TNodeCount,
            distribution->getXMin(),
            distribution->getXMax());
        api->prepare(TSamples, distribution);
    }

    void SetUp(benchmark::State &/*st*/) override
    {
    }

    void TearDown(const benchmark::State &) override
    {
    }

    API<FastLCG, TDistribution, Float, Grid1D<TGridSize>>* api;
    TDistribution* distribution;
};

#define BENCHMARK_RUN_SCOPE(state) \
api->getGenerator()->reset(); \
for (auto _ : state) \
{ \
    for (int i = 0; i < state.range(0); i++) \
    { \
        auto sample = distribution->sample(api->getBuffer(), api->getGenerator()); \
        benchmark::DoNotOptimize(sample); \
    } \
}

#define GENERATE_BENCHMARKS(distribution, gen, grid_size, node_count, samples, ...) \
    BENCHMARK_TEMPLATE_DEFINE_F(SampleBench1D, distribution##_##grid_size##_##node_count, distribution<gen>, grid_size, node_count, \
    samples, \
    __VA_ARGS__)(benchmark::State& state) \
    { \
        BENCHMARK_RUN_SCOPE(state); \
    } \
    BENCHMARK_REGISTER_F(SampleBench1D, distribution##_##grid_size##_##node_count)->Unit(benchmark::kMillisecond) \
    ->Apply(measureArguments)->Repetitions(repetitions)->DisplayAggregatesOnly(true);

#if RunParams

constexpr uint32_t k1 = 1024;
constexpr uint32_t k2 = 2048;
constexpr uint32_t k4 = 4096;
constexpr uint32_t k8 = 8192;
constexpr uint32_t samples = 1000000;

// Normal distribution
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 1, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 5, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 10, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 15, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 20, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 25, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 30, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 35, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 40, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 45, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 50, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 55, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 60, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 65, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 70, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 75, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 80, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 85, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 90, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 95, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k1, 100, samples, 0.0f, 1.0f, -5.0f, 5.0f);

GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 1, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 5, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 10, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 15, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 20, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 25, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 30, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 35, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 40, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 45, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 50, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 55, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 60, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 65, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 70, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 75, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 80, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 85, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 90, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 95, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k2, 100, samples, 0.0f, 1.0f, -5.0f, 5.0f);

GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 1, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 5, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 10, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 15, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 20, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 25, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 30, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 35, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 40, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 45, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 50, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 55, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 60, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 65, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 70, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 75, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 80, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 85, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 90, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 95, samples, 0.0f, 1.0f, -5.0f, 5.0f);
GENERATE_BENCHMARKS(INormalDistribution, FastLCG, k4, 100, samples, 0.0f, 1.0f, -5.0f, 5.0f);

// Weibull distribution
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 1, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 5, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 10, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 15, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 20, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 25, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 30, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 35, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 40, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 45, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 50, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 55, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 60, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 65, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 70, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 75, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 80, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 85, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 90, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 95, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k1, 100, samples, 1.0f, 5.0f, 0.01f, 3.0f);

GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 1, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 5, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 10, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 15, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 20, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 25, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 30, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 35, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 40, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 45, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 50, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 55, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 60, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 65, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 70, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 75, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 80, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 85, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 90, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 95, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k2, 100, samples, 1.0f, 5.0f, 0.01f, 3.0f);

GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 1, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 5, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 10, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 15, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 20, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 25, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 30, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 35, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 40, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 45, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 50, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 55, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 60, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 65, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 70, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 75, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 80, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 85, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 90, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 95, samples, 1.0f, 5.0f, 0.01f, 3.0f);
GENERATE_BENCHMARKS(IWeibullDistribution, FastLCG, k4, 100, samples, 1.0f, 5.0f, 0.01f, 3.0f);

// Gumbel distribution
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 1, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 5, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 10, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 15, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 20, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 25, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 30, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 35, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 40, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 45, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 50, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 55, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 60, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 65, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 70, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 75, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 80, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 85, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 90, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 95, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k1, 100, samples, 1.5f, 3.0f, -20.0f, 50.0f);

GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 1, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 5, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 10, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 15, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 20, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 25, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 30, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 35, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 40, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 45, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 50, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 55, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 60, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 65, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 70, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 75, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 80, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 85, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 90, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 95, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k2, 100, samples, 1.5f, 3.0f, -20.0f, 50.0f);

GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 1, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 5, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 10, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 15, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 20, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 25, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 30, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 35, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 40, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 45, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 50, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 55, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 60, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 65, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 70, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 75, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 80, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 85, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 90, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 95, samples, 1.5f, 3.0f, -20.0f, 50.0f);
GENERATE_BENCHMARKS(IGumbelDistribution, FastLCG, k4, 100, samples, 1.5f, 3.0f, -20.0f, 50.0f);

// Cauchy distribution
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 1, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 5, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 10, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 15, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 20, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 25, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 30, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 35, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 40, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 45, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 50, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 55, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 60, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 65, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 70, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 75, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 80, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 85, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 90, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 95, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k1, 100, samples, 0.0f, 0.5f, -50.0f, 50.0f);

GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 1, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 5, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 10, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 15, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 20, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 25, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 30, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 35, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 40, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 45, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 50, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 55, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 60, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 65, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 70, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 75, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 80, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 85, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 90, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 95, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k2, 100, samples, 0.0f, 0.5f, -50.0f, 50.0f);

GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 1, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 5, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 10, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 15, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 20, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 25, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 30, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 35, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 40, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 45, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 50, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 55, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 60, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 65, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 70, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 75, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 80, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 85, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 90, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 95, samples, 0.0f, 0.5f, -50.0f, 50.0f);
GENERATE_BENCHMARKS(ICauchyDistribution, FastLCG, k4, 100, samples, 0.0f, 0.5f, -50.0f, 50.0f);

#endif

BENCHMARK_MAIN();
