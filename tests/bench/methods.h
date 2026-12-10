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

#ifndef IMPORTANCE_BENCH_METHODS_H
#define IMPORTANCE_BENCH_METHODS_H

#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <generators/lcg.h>
#include <shared/api.h>
#include <shared/distribution.h>

/**
 * Sampling methods used by the benchmark, all of them are written against the common
 * distribution interface (f(), max() and the domain), so that each of them can be run on any
 * distribution of any dimension it is applicable to.
 *
 * Every sampler follows the same protocol:
 *   - the constructor does all the preprocessing,
 *   - operator() returns one sample,
 *   - restart() puts the sampler back to its initial state,
 *   - counters() returns additional values that are reported together with the timings.
 */
namespace Importance::Bench
{

using Counters = std::map<std::string, double>;

// ---------------------------------------------------------------------------------------------
// domain helpers, 1D distributions use Float, the others glm vectors
// ---------------------------------------------------------------------------------------------

template<class TDistribution>
constexpr bool is1D = std::is_base_of_v<Distribution1D, TDistribution>;

/// 1D and circular distributions use Float (angle in case of the circular ones)
template<class TDistribution, class = void>
struct DomainOf { using type = Float; };

/// spherical distributions are evaluated in directions
template<class TDistribution>
struct DomainOf<TDistribution, std::enable_if_t<std::is_base_of_v<SphericalDistribution, TDistribution>>>
{
    using type = glm::vec3;
};

template<class TDistribution>
struct DomainOf<TDistribution, std::void_t<decltype(std::declval<TDistribution const&>().getMin())>>
{
    using type = std::remove_cvref_t<decltype(std::declval<TDistribution const&>().getMin())>;
};

template<class TDistribution>
using Domain = typename DomainOf<TDistribution>::type;

template<class TDomain>
constexpr int dimOf = std::is_same_v<TDomain, Float> ? 1 : sizeof(TDomain) / sizeof(Float);

inline Float& at(Float& x, int /*axis*/) { return x; }
inline Float at(Float const& x, int /*axis*/) { return x; }
template<class TDomain> Float& at(TDomain& x, int axis) { return x[axis]; }
template<class TDomain> Float at(TDomain const& x, int axis) { return x[axis]; }

template<class TDistribution>
Domain<TDistribution> domainMin(TDistribution const& d)
{
    if constexpr (is1D<TDistribution>)
        return d.getXMin();
    else
        return d.getMin();
}

template<class TDistribution>
Domain<TDistribution> domainMax(TDistribution const& d)
{
    if constexpr (is1D<TDistribution>)
        return d.getXMax();
    else
        return d.getMax();
}

/**
 * Numerical maximization of an objective over the domain of the distribution,
 * random search followed by a compass search
 * @return point of the maximum
 */
template<class TDistribution, class TObjective>
Domain<TDistribution> maximize(TDistribution& d, TObjective const& objective)
{
    using TDomain = Domain<TDistribution>;
    int const dim = dimOf<TDomain>;

    TDomain const lo = domainMin(d);
    TDomain const hi = domainMax(d);

    FastLCG gen;
    TDomain best = d.domainSample(&gen);
    auto bestValue = objective(best);
    for (int i = 0; i < 20000 * dim; i++)
    {
        TDomain const x = d.domainSample(&gen);
        auto const value = objective(x);
        if (value > bestValue)
        {
            best = x;
            bestValue = value;
        }
    }

    TDomain h{};
    for (int axis = 0; axis < dim; axis++)
        at(h, axis) = (at(hi, axis) - at(lo, axis)) * 0.02f;

    for (int level = 0, moves = 0; level < 20 && moves < 100000;)
    {
        bool improved = false;
        for (int axis = 0; axis < dim; axis++)
        {
            for (Float const dir : { -1.0f, 1.0f })
            {
                TDomain candidate = best;
                at(candidate, axis) = std::min(std::max(at(best, axis) + dir * at(h, axis), at(lo, axis)), at(hi, axis));

                auto const value = objective(candidate);
                if (value > bestValue)
                {
                    best = candidate;
                    bestValue = value;
                    improved = true;
                    moves++;
                }
            }
        }

        if (!improved)
        {
            for (int axis = 0; axis < dim; axis++)
                at(h, axis) *= 0.5f;
            level++;
        }
    }

    return best;
}

/**
 * Numerical mode of the distribution, used as centre of the ratio-of-uniforms methods
 * and as start of the Markov chains
 */
template<class TDistribution>
Domain<TDistribution> findMode(TDistribution& d)
{
    return maximize(d, [&d](Domain<TDistribution> const& x) { return d.f(x); });
}

// ---------------------------------------------------------------------------------------------
// plain rejection sampling with uniform proposal over the whole domain
// ---------------------------------------------------------------------------------------------

template<class TDistribution>
class RejectionSampler
{
public:
    using TDomain = Domain<TDistribution>;

    explicit RejectionSampler(std::shared_ptr<TDistribution> d_) : d(std::move(d_)), maxValue(d->max()) { }

    FORCE_INLINE TDomain operator()()
    {
        while (true)
        {
            TDomain const x = d->domainSample(&gen);
            if (gen.next1D() * maxValue <= d->f(x))
                return x;
        }
    }

    void restart() { gen.reset(); }
    [[nodiscard]] Counters counters() const { return { }; }

private:
    std::shared_ptr<TDistribution> d;
    FastLCG gen;
    Float maxValue;
};

// ---------------------------------------------------------------------------------------------
// slice sampling (Neal 2003), the slice is sampled by shrinking a hyperrectangle which
// initially covers the whole (bounded) domain. Markov chain method, samples are correlated.
// ---------------------------------------------------------------------------------------------

template<class TDistribution>
class SliceSampler
{
public:
    using TDomain = Domain<TDistribution>;

    explicit SliceSampler(std::shared_ptr<TDistribution> d_)
        : d(std::move(d_)), lo(domainMin(*d)), hi(domainMax(*d)), start(findMode(*d)), x(start) { }

    FORCE_INLINE TDomain operator()()
    {
        int const dim = dimOf<TDomain>;

        // vertical step, level of the slice
        Float const y = gen.next1D() * d->f(x);

        // horizontal step
        TDomain left = lo;
        TDomain right = hi;
        for (int tries = 0; tries < maxShrinks; tries++)
        {
            TDomain candidate{};
            for (int axis = 0; axis < dim; axis++)
                at(candidate, axis) = at(left, axis) + gen.next1D() * (at(right, axis) - at(left, axis));

            if (d->f(candidate) >= y)
            {
                x = candidate;
                break;
            }

            // shrink the hyperrectangle towards the current point
            for (int axis = 0; axis < dim; axis++)
            {
                if (at(candidate, axis) < at(x, axis))
                    at(left, axis) = at(candidate, axis);
                else
                    at(right, axis) = at(candidate, axis);
            }
        }

        return x;
    }

    void restart()
    {
        gen.reset();
        x = start;
    }

    [[nodiscard]] Counters counters() const { return { }; }

private:
    static constexpr int maxShrinks = 200;

    std::shared_ptr<TDistribution> d;
    FastLCG gen;
    TDomain lo;
    TDomain hi;
    TDomain start;
    TDomain x;
};

// ---------------------------------------------------------------------------------------------
// ratio of uniforms (Kinderman & Monahan 1977) for arbitrary 1D density, the bounding
// rectangle of the acceptance region is found numerically
// ---------------------------------------------------------------------------------------------

template<class TDistribution>
class RatioOfUniformsSampler
{
public:
    explicit RatioOfUniformsSampler(std::shared_ptr<TDistribution> d_)
        : d(std::move(d_)), lo(d->getXMin()), hi(d->getXMax())
    {
        // the region is shifted to the mode, which makes the rectangle tighter
        center = findMode(*d);

        int const steps = 200000;
        Float fMax = d->f(center);
        vMin = 0.0f;
        vMax = 0.0f;
        for (int i = 0; i <= steps; i++)
        {
            Float const x = lo + (hi - lo) * Float(i) / Float(steps);
            Float const value = d->f(x);
            Float const v = (x - center) * std::sqrt(value);

            fMax = std::max(fMax, value);
            vMin = std::min(vMin, v);
            vMax = std::max(vMax, v);
        }

        // small margin covers the resolution of the search
        Float const margin = 1.001f;
        uMax = std::sqrt(fMax) * margin;
        vMin *= margin;
        vMax *= margin;
    }

    FORCE_INLINE Float operator()()
    {
        while (true)
        {
            Float const u = uMax * gen.next1D();
            Float const v = vMin + (vMax - vMin) * gen.next1D();
            if (u <= 0.0f)
                continue;

            Float const x = center + v / u;
            if (x < lo || x > hi)
                continue;

            if (u * u <= d->f(x))
                return x;
        }
    }

    void restart() { gen.reset(); }
    [[nodiscard]] Counters counters() const { return { }; }

private:
    std::shared_ptr<TDistribution> d;
    FastLCG gen;
    Float lo;
    Float hi;
    Float center;
    Float uMax;
    Float vMin;
    Float vMax;
};

// ---------------------------------------------------------------------------------------------
// inverse transform sampling with closed form CDF and its inverse, restricted to the domain
// ---------------------------------------------------------------------------------------------

template<class TCdf, class TInverse>
class InverseTransformSampler
{
public:
    InverseTransformSampler(TCdf cdf, TInverse inverse_, Float lo, Float hi)
        : inverse(std::move(inverse_)), cdfLo(cdf(lo)), cdfRange(cdf(hi) - cdf(lo)) { }

    FORCE_INLINE Float operator()()
    {
        return inverse(cdfLo + gen.next1D() * cdfRange);
    }

    void restart() { gen.reset(); }
    [[nodiscard]] Counters counters() const { return { }; }

private:
    TInverse inverse;
    FastLCG gen;
    Float cdfLo;
    Float cdfRange;
};

// ---------------------------------------------------------------------------------------------
// Box-Muller transform, for multivariate normal distributions combined with the Cholesky
// factor of the covariance matrix. Samples outside of the domain are rejected, so that the
// truncated distribution is sampled as in the other methods.
// ---------------------------------------------------------------------------------------------

template<int TDim>
struct NormalParameters
{
    std::array<double, TDim> mean;
    /// covariance matrix, row-major
    std::array<double, TDim * TDim> covariance;
};

/**
 * @param ro correlation coefficients of the upper triangle, row by row, i.e. (xy, xz, xw, yz, yw, zw) in 4D
 */
template<int TDim>
NormalParameters<TDim> makeNormalParameters(std::array<double, TDim> const& mean, std::array<double, TDim> const& si,
                                            std::array<double, TDim * (TDim - 1) / 2> const& ro)
{
    NormalParameters<TDim> p{};
    p.mean = mean;

    int k = 0;
    for (int i = 0; i < TDim; i++)
    {
        p.covariance[i * TDim + i] = si[i] * si[i];
        for (int j = i + 1; j < TDim; j++)
        {
            double const cov = ro[k++] * si[i] * si[j];
            p.covariance[i * TDim + j] = cov;
            p.covariance[j * TDim + i] = cov;
        }
    }

    return p;
}

template<int TDim, class TDomain>
class BoxMullerSampler
{
public:
    BoxMullerSampler(NormalParameters<TDim> const& p, TDomain lo_, TDomain hi_) : lo(lo_), hi(hi_)
    {
        // Cholesky decomposition of the covariance matrix
        std::array<double, TDim * TDim> l{};
        for (int i = 0; i < TDim; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double sum = p.covariance[i * TDim + j];
                for (int k = 0; k < j; k++)
                    sum -= l[i * TDim + k] * l[j * TDim + k];

                l[i * TDim + j] = (i == j) ? std::sqrt(sum) : sum / l[j * TDim + j];
            }
        }

        for (int i = 0; i < TDim; i++)
        {
            mean[i] = Float(p.mean[i]);
            for (int j = 0; j < TDim; j++)
                cholesky[i * TDim + j] = Float(l[i * TDim + j]);
        }
    }

    FORCE_INLINE TDomain operator()()
    {
        while (true)
        {
            if constexpr (TDim == 1)
            {
                // both variates of the pair are used in the univariate case
                if (hasSpare)
                {
                    hasSpare = false;
                    if (spare >= lo && spare <= hi)
                        return spare;
                    continue;
                }

                Float const radius = std::sqrt(-2.0f * std::log(1.0f - gen.next1D()));
                Float const angle = 2.0f * F_PI * gen.next1D();
                spare = mean[0] + cholesky[0] * radius * std::sin(angle);
                hasSpare = true;

                Float const value = mean[0] + cholesky[0] * radius * std::cos(angle);
                if (value >= lo && value <= hi)
                    return value;
                continue;
            }

            // independent standard normal variates, generated in pairs
            std::array<Float, TDim + 1> z;
            for (int i = 0; i < TDim; i += 2)
            {
                Float const radius = std::sqrt(-2.0f * std::log(1.0f - gen.next1D()));
                Float const angle = 2.0f * F_PI * gen.next1D();
                z[i] = radius * std::cos(angle);
                z[i + 1] = radius * std::sin(angle);
            }

            TDomain x{};
            bool inside = true;
            for (int i = 0; i < TDim; i++)
            {
                Float value = mean[i];
                for (int j = 0; j <= i; j++)
                    value += cholesky[i * TDim + j] * z[j];

                at(x, i) = value;
                inside = inside && value >= at(lo, i) && value <= at(hi, i);
            }

            if (inside)
                return x;
        }
    }

    void restart()
    {
        gen.reset();
        hasSpare = false;
    }

    [[nodiscard]] Counters counters() const { return { }; }

private:
    FastLCG gen;
    TDomain lo;
    TDomain hi;
    Float spare = 0.0f;
    bool hasSpare = false;
    std::array<Float, TDim> mean;
    std::array<Float, TDim * TDim> cholesky;
};

// ---------------------------------------------------------------------------------------------
// importance buffers, the preprocessing (grid construction and filtering of the chain)
// is done in the constructor, sampling only replays the chain
// ---------------------------------------------------------------------------------------------

/// size of the chain and statistics of the skips stored in it
inline Counters chainCounters(std::vector<BufferUnit> const& chain, BufferType type)
{
    // the box buffer keeps the grid node id in the upper bits of the chain items
    BufferUnit const mask = type == BUFFER_RS_BOX ? bitMask : ~BufferUnit(0);
    double skips = 0.0;
    for (auto const& item : chain)
        skips += double(item & mask);

    double const meanSkip = chain.empty() ? 0.0 : skips / double(chain.size());
    return {
        { "chain_bytes", double(chain.size() * sizeof(BufferUnit)) },
        { "mean_skip", meanSkip },
        { "acceptance", 1.0 / (1.0 + meanSkip) }
    };
}

template<class TDistribution, class TGrid>
class BufferSampler
{
public:
    using TDomain = Domain<TDistribution>;
    using TApi = API<FastLCG, TDistribution, TDomain, TGrid>;

    /**
     * @param n number of prepared samples, i.e. length of the chain
     * @param gridArgs arguments of the grid, used by the grid based buffers only
     */
    template<class... TGridArgs>
    BufferSampler(std::shared_ptr<TDistribution> d_, BufferType type_, uint32_t n, Float errorPct, TGridArgs... gridArgs)
        : d(std::move(d_)), type(type_), api(std::make_unique<TApi>(type_, errorPct, gridArgs...))
    {
        api->prepare(n, d.get());

        buffer = api->getBuffer();
        gen = api->getGenerator();

        TDomain const lo = domainMin(*d);
        TDomain const hi = domainMax(*d);
        min = lo;
        range = hi - lo;
    }

    FORCE_INLINE TDomain operator()()
    {
        if constexpr (dimOf<TDomain> == 1)
            return buffer->sample1D(seqId, gen, range, min);
        else if constexpr (dimOf<TDomain> == 2)
            return buffer->sample2D(seqId, gen, range, min);
        else if constexpr (dimOf<TDomain> == 3)
            return buffer->sample3D(seqId, gen, range, min);
        else if constexpr (dimOf<TDomain> == 4)
            return buffer->sample4D(seqId, gen, range, min);
        else
            return buffer->sample5D(seqId, gen, range, min);
    }

    void restart()
    {
        gen->reset();
        seqId = 0;
    }

    [[nodiscard]] Counters counters() const
    {
        return chainCounters(buffer->getChain(), type);
    }

private:
    std::shared_ptr<TDistribution> d;
    BufferType type;
    std::unique_ptr<TApi> api;
    AbstractImportanceBuffer<TDistribution, FastLCG, TDomain>* buffer;
    FastLCG* gen;
    TDomain min;
    TDomain range;
    uint32_t seqId = 0;
};

// ---------------------------------------------------------------------------------------------
// piecewise rejection sampling over the grid of the buffers, without the skipping sequence
//
// The samplers do during the sampling exactly what the grid buffers do in their preprocessing
// for every accepted sample, with the same grid, the same local maxima and the same generator,
// only the acceptance value is taken from the generator as well. They serve as the baseline
// which isolates the contribution of the skipping sequence:
//   GRID_RS_CELL_FIRST - counterpart of CLRS, the grid node is selected first (area heuristic)
//                        and the candidates are generated in it until one of them is accepted,
//   GRID_RS_ENVELOPE   - counterpart of DLRS, the grid node is selected by the upper bits of
//                        the first generated value for every candidate (max heuristic).
// ---------------------------------------------------------------------------------------------

enum GridRejectionMode
{
    GRID_RS_CELL_FIRST,
    GRID_RS_ENVELOPE
};

template<class TDistribution, class TDomain, class TGrid>
class GridRejectionSampler
{
public:
    static constexpr Float INV_UINT31_MAX = 1.0f / Float(0x7FFFFFFF);

    template<class... TGridArgs>
    GridRejectionSampler(std::shared_ptr<TDistribution> d_, GridRejectionMode mode_, TGridArgs... gridArgs)
        : d(std::move(d_)), mode(mode_), grid(std::make_unique<TGrid>(gridArgs...))
    {
        if (mode == GRID_RS_ENVELOPE)
            grid->setHeuristic(G_HEURISTIC_MAX);
        grid->prepare(d.get());
    }

    FORCE_INLINE TDomain operator()()
    {
        // the counter of evaluations is optimized out here
        uint64_t evaluations = 0;
        return draw(gen, evaluations);
    }

    void restart() { gen.reset(); }

    /// The acceptance is measured by a separate run, so that the sampling itself is not slowed down by counting.
    [[nodiscard]] Counters counters() const
    {
        if (meanEvaluations == 0.0)
        {
            uint64_t const samples = 100000;
            uint64_t evaluations = 0;
            FastLCG counterGen;
            for (uint64_t i = 0; i < samples; i++)
                draw(counterGen, evaluations);
            meanEvaluations = double(evaluations) / double(samples);
        }

        return {
            { "evaluations", meanEvaluations },
            { "mean_skip", meanEvaluations - 1.0 },
            { "acceptance", 1.0 / meanEvaluations }
        };
    }

private:
    FORCE_INLINE TDomain draw(FastLCG& g, uint64_t& evaluations) const
    {
        if (mode == GRID_RS_CELL_FIRST)
        {
            auto const grid_pair = grid->sampleNode(g.next1D());
            Float const localMax = grid_pair.second.localMax;
            while (true)
            {
                evaluations++;
                TDomain const x = d->domainSample(&g, grid_pair.first);
                if (g.next1D() * localMax <= gridDensity(d.get(), x))
                    return x;
            }
        }

        while (true)
        {
            evaluations++;
            Float localMax;
            TDomain const x = envelopeCandidate(g, localMax);
            if (g.next1D() * localMax <= gridDensity(d.get(), x))
                return x;
        }
    }

    /// same use of the generated values as in RSWrappedGridBuffer::generateSample()
    FORCE_INLINE TDomain envelopeCandidate(FastLCG& g, Float& localMax) const
    {
        if constexpr (std::is_same_v<TDomain, Float>)
        {
            uint64_t const u = g.next1DInt();
            auto const grid_pair = grid->sampleNode(left(u));
            localMax = grid_pair.second.localMax;
            return d->domainSample(right(u), grid_pair.first);
        }
        else if constexpr (std::is_base_of_v<Distribution3D, TDistribution>)
        {
            auto const [first, second, third] = g.next3DInt();
            auto const grid_pair = grid->sampleNode(left(first));
            localMax = grid_pair.second.localMax;
            return d->domainSample(glm::vec3(right(first), second * INV_UINT63_MAX, third * INV_UINT63_MAX),
                                   grid_pair.first);
        }
        else if constexpr (std::is_base_of_v<Distribution4D, TDistribution>)
        {
            auto const [first, second, third, fourth] = g.next4DInt();
            auto const grid_pair = grid->sampleNode(left(first));
            localMax = grid_pair.second.localMax;
            glm::vec4 const u(right(first), second * INV_UINT63_MAX, third * INV_UINT63_MAX, fourth * INV_UINT63_MAX);
            return d->domainSample(u, grid_pair.first);
        }
        else if constexpr (std::is_base_of_v<Distribution5D, TDistribution>)
        {
            auto const [first, second, third, fourth, fifth] = g.next5DInt();
            auto const grid_pair = grid->sampleNode(left(first));
            localMax = grid_pair.second.localMax;
            glm::vec5 const u(right(first), second * INV_UINT63_MAX, third * INV_UINT63_MAX, fourth * INV_UINT63_MAX,
                              fifth * INV_UINT63_MAX);
            return d->domainSample(u, grid_pair.first);
        }
        else
        {
            auto const [top, bottom] = g.next2DInt();
            auto const grid_pair = grid->sampleNode(left(top));
            localMax = grid_pair.second.localMax;
            return d->domainSample(glm::vec2(right(top), bottom * INV_UINT63_MAX), grid_pair.first);
        }
    }

    static FORCE_INLINE Float left(uint64_t u) { return ((u & 0x7FFFFFFF00000000u) >> 32u) * INV_UINT31_MAX; }
    static FORCE_INLINE Float right(uint64_t u) { return (u & 0xFFFFFFFFu) * INV_UNSIGNED_RAND_MAX; }

    std::shared_ptr<TDistribution> d;
    GridRejectionMode mode;
    std::unique_ptr<TGrid> grid;
    FastLCG gen;
    mutable double meanEvaluations = 0.0;
};

// ---------------------------------------------------------------------------------------------
// circular and spherical distributions
//
// The buffers and the rejection sampling work with these distributions directly. The remaining
// methods need a density over an interval or a rectangle, which is provided by the adapters:
//   circle  - angle in [0, 2 pi],
//   sphere  - unit square mapped to the sphere by the equal-area cylindrical mapping, so the
//             density over the square is the density over the sphere times its area 4 pi.
// ---------------------------------------------------------------------------------------------

template<class TDistribution>
class CircularOnLine : public Distribution1D
{
public:
    explicit CircularOnLine(std::shared_ptr<TDistribution> d_)
        : Distribution1D(0.0f, 2.0f * F_PI), d(std::move(d_)) { }

    Float f(Float const& x) const final { return d->f(x); }
    [[nodiscard]] Float max() const override { return d->max(); }

private:
    std::shared_ptr<TDistribution> d;
};

inline glm::vec3 squareToSphere(glm::vec2 const& u)
{
    Float const z = 1.0f - 2.0f * u.x;
    Float const r = std::sqrt(std::max(0.0f, 1.0f - z * z));
    Float const phi = 2.0f * F_PI * u.y;
    return { r * std::cos(phi), r * std::sin(phi), z };
}

/// function object version of squareToSphere, accepts any 2D sample type
struct SquareToSphere
{
    template<class TSample>
    FORCE_INLINE glm::vec3 operator()(TSample const& u) const
    {
        return squareToSphere(glm::vec2(Float(u[0]), Float(u[1])));
    }
};

template<class TDistribution>
class SphereOnSquare : public Distribution2D
{
public:
    explicit SphereOnSquare(std::shared_ptr<TDistribution> d_)
        : Distribution2D(glm::vec2(0.0f), glm::vec2(1.0f)), d(std::move(d_)) { }

    Float f(glm::vec2 const& u) const final { return 4.0f * F_PI * d->f(squareToSphere(u)); }
    [[nodiscard]] Float max() const override { return 4.0f * F_PI * d->max(); }

private:
    std::shared_ptr<TDistribution> d;
};

/**
 * Sampler whose samples are transformed by a function, e.g. from the unit square to the sphere
 */
template<class TSampler, class TMap>
class MappedSampler
{
public:
    explicit MappedSampler(std::unique_ptr<TSampler> sampler_, TMap map_ = TMap())
        : sampler(std::move(sampler_)), map(std::move(map_)) { }

    FORCE_INLINE auto operator()()
    {
        return map((*sampler)());
    }

    void restart() { sampler->restart(); }
    [[nodiscard]] Counters counters() const { return sampler->counters(); }

private:
    std::unique_ptr<TSampler> sampler;
    TMap map;
};

/**
 * Closed form sampling method, the transform gets the generator and returns one sample
 */
template<class TTransform>
class TransformSampler
{
public:
    explicit TransformSampler(TTransform transform_) : transform(std::move(transform_)) { }

    FORCE_INLINE auto operator()()
    {
        return transform(gen);
    }

    void restart() { gen.reset(); }
    [[nodiscard]] Counters counters() const { return { }; }

private:
    TTransform transform;
    FastLCG gen;
};

inline Float wrapAngle(Float x)
{
    Float const twoPi = 2.0f * F_PI;
    if (x < 0.0f)
        x += twoPi;
    else if (x >= twoPi)
        x -= twoPi;
    return x;
}

/**
 * Von Mises distribution sampled by the algorithm of Best & Fisher (1979),
 * rejection sampling with wrapped Cauchy envelope
 */
class BestFisherSampler
{
public:
    BestFisherSampler(Float mu_, Float k_) : mu(mu_), k(k_)
    {
        Float const tau = 1.0f + std::sqrt(1.0f + 4.0f * k * k);
        Float const rho = (tau - std::sqrt(2.0f * tau)) / (2.0f * k);
        r = (1.0f + rho * rho) / (2.0f * rho);
    }

    FORCE_INLINE Float operator()()
    {
        while (true)
        {
            Float const z = std::cos(F_PI * gen.next1D());
            Float const f = (1.0f + r * z) / (r + z);
            Float const c = k * (r - f);

            Float const u = gen.next1D();
            if (c * (2.0f - c) - u > 0.0f || std::log(c / u) + 1.0f - c >= 0.0f)
            {
                Float const angle = std::acos(std::min(std::max(f, -1.0f), 1.0f));
                return wrapAngle(gen.next1D() < 0.5f ? mu - angle : mu + angle);
            }
        }
    }

    void restart() { gen.reset(); }
    [[nodiscard]] Counters counters() const { return { }; }

private:
    FastLCG gen;
    Float mu;
    Float k;
    Float r;
};

/**
 * Importance buffers on the circle (TDomain = Float) and on the sphere (TDomain = glm::vec3)
 */
template<class TDistribution, class TDomain, class TGrid>
class AngularBufferSampler
{
public:
    using TApi = API<FastLCG, TDistribution, TDomain, TGrid>;

    /**
     * @param n number of prepared samples, i.e. length of the chain
     * @param gridArgs arguments of the grid, used by the grid based buffers only
     */
    template<class... TGridArgs>
    AngularBufferSampler(std::shared_ptr<TDistribution> d_, BufferType type_, uint32_t n, Float errorPct,
                         TGridArgs... gridArgs)
        : d(std::move(d_)), type(type_), api(std::make_unique<TApi>(type_, errorPct, gridArgs...))
    {
        api->prepare(n, d.get());

        buffer = api->getBuffer();
        gen = api->getGenerator();
    }

    FORCE_INLINE TDomain operator()()
    {
        if constexpr (std::is_same_v<TDomain, Float>)
            return buffer->sampleCircle(seqId, gen);
        else
            return buffer->sample(seqId, gen);
    }

    void restart()
    {
        gen->reset();
        seqId = 0;
    }

    [[nodiscard]] Counters counters() const
    {
        return chainCounters(buffer->getChain(), type);
    }

private:
    std::shared_ptr<TDistribution> d;
    BufferType type;
    std::unique_ptr<TApi> api;
    AbstractImportanceBuffer<TDistribution, FastLCG, TDomain>* buffer;
    FastLCG* gen;
    uint32_t seqId = 0;
};

} // namespace Importance::Bench

#endif // IMPORTANCE_BENCH_METHODS_H
