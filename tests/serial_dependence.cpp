/**
 * Copyright (C) 2026 by Michal Vlnas <ivlnas@fit.vutbr.cz>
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
 * Serial dependence test of the CLRS and DLRS variants
 *
 * Successive samples are mapped to uniform values by the CDF of the target distribution and tested by
 *  - Ljung-Box test of the autocorrelations at lags 1..20,
 *  - chi-square test of independence of successive (non-overlapping) pairs,
 *  - Wald-Wolfowitz runs test about the median.
 * Every configuration is repeated with a new seed of the generator and a new preprocessing, the number
 * of rejections at the 1% level should be close to 1% of the repetitions.
 *
 * Usage: serial_dependence [samples = 1000000] [repetitions = 20]
 *
 * Note that the samples are drawn in a single pass through the skipping sequence, the sequence
 * repeats exactly after it is exhausted.
 */

#include <shared/config.h>
#include <is/ibuffer.h>
#include <is/grid.h>
#include <generators/lcg.h>
#include <generators/xorshift.h>
#include <boost/math/distributions/chi_squared.hpp>
#include <boost/math/distributions/normal.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace Importance;

namespace
{

constexpr std::size_t vectorSize = Constants::defaultVectorSize;
constexpr int lags = 20;
constexpr int pairBins = 32;
constexpr double significance = 0.01;

double normalCdf(double x)
{
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

/// CDF of the standard normal distribution truncated to [a, b]
double truncatedNormalCdf(double x, double a, double b)
{
    return (normalCdf(x) - normalCdf(a)) / (normalCdf(b) - normalCdf(a));
}

struct Gaussian1D : Distribution1D
{
    Gaussian1D() : Distribution1D(-5.0f, 5.0f) { }
    Float f(Float const& x) const override { return std::exp(-0.5f * x * x); }
    Float max() const override { return 1.0f; }
};

struct Gaussian2D : Distribution2D
{
    Gaussian2D() : Distribution2D(glm::vec2(-3.0f), glm::vec2(3.0f)) { }
    Float f(glm::vec2 const& x) const override { return std::exp(-0.5f * glm::dot(x, x)); }
    Float max() const override { return 1.0f; }
};

struct TestResult
{
    double lag1;
    double maxAutocorrelation;
    double pLjungBox;
    double pPairs;
    double pRuns;
};

/// @param u sequence of values, uniform in [0, 1) and independent under the null hypothesis
TestResult analyse(std::vector<double> const& u)
{
    std::size_t const n = u.size();
    TestResult result { };

    double mean = 0.0;
    for (double const v : u)
        mean += v;
    mean /= double(n);

    double variance = 0.0;
    for (double const v : u)
        variance += (v - mean) * (v - mean);

    // Ljung-Box test
    double q = 0.0;
    for (int k = 1; k <= lags; k++)
    {
        double acc = 0.0;
        for (std::size_t i = 0; i + k < n; i++)
            acc += (u[i] - mean) * (u[i + k] - mean);

        double const r = acc / variance;
        if (k == 1)
            result.lag1 = r;
        result.maxAutocorrelation = std::max(result.maxAutocorrelation, std::fabs(r));
        q += r * r / double(n - k);
    }
    q *= double(n) * double(n + 2);
    result.pLjungBox = boost::math::cdf(boost::math::complement(boost::math::chi_squared(lags), q));

    // independence of successive values, contingency table of non-overlapping pairs with empirical marginals
    std::vector<double> table(pairBins * pairBins, 0.0), row(pairBins, 0.0), col(pairBins, 0.0);
    std::size_t const pairs = n / 2;
    for (std::size_t i = 0; i < pairs; i++)
    {
        int const a = std::min(pairBins - 1, int(u[2 * i] * pairBins));
        int const b = std::min(pairBins - 1, int(u[2 * i + 1] * pairBins));
        table[a * pairBins + b]++;
        row[a]++;
        col[b]++;
    }

    double chi = 0.0;
    for (int a = 0; a < pairBins; a++)
    {
        for (int b = 0; b < pairBins; b++)
        {
            double const expected = row[a] * col[b] / double(pairs);
            double const diff = table[a * pairBins + b] - expected;
            chi += diff * diff / expected;
        }
    }
    int const dof = (pairBins - 1) * (pairBins - 1);
    result.pPairs = boost::math::cdf(boost::math::complement(boost::math::chi_squared(dof), chi));

    // Wald-Wolfowitz runs test above / below the empirical median
    std::vector<double> sorted(u);
    std::nth_element(sorted.begin(), sorted.begin() + n / 2, sorted.end());
    double const median = sorted[n / 2];

    double above = 0.0, below = 0.0, runs = 1.0;
    for (std::size_t i = 0; i < n; i++)
    {
        bool const up = u[i] > median;
        (up ? above : below)++;
        if (i > 0 && up != (u[i - 1] > median))
            runs++;
    }
    double const nn = double(n);
    double const mu = 2.0 * above * below / nn + 1.0;
    double const sd = std::sqrt(2.0 * above * below * (2.0 * above * below - nn) / (nn * nn * (nn - 1.0)));
    result.pRuns = 2.0 * boost::math::cdf(boost::math::complement(boost::math::normal(), std::fabs((runs - mu) / sd)));

    return result;
}

struct Summary
{
    int repetitions = 0;
    int rejected[3] = { 0, 0, 0 };
    double minP[3] = { 1.0, 1.0, 1.0 };
    double maxAutocorrelation = 0.0;
    double lag1Sum = 0.0;
    std::size_t samples = 0;

    void add(TestResult const& r, std::size_t n)
    {
        double const p[3] = { r.pLjungBox, r.pPairs, r.pRuns };
        for (int i = 0; i < 3; i++)
        {
            rejected[i] += p[i] < significance;
            minP[i] = std::min(minP[i], p[i]);
        }
        maxAutocorrelation = std::max(maxAutocorrelation, r.maxAutocorrelation);
        lag1Sum += r.lag1;
        samples = n;
        repetitions++;
    }

    void print(std::string const& name) const
    {
        std::printf("%-28s lag-1 mean %+.2e (se %.1e)  max|r_k| %.2e  rejected at %.0f%% of %d: "
                    "Ljung-Box %d, pairs %d, runs %d  min p: %.2e %.2e %.2e\n",
                    name.c_str(), lag1Sum / repetitions, 1.0 / std::sqrt(double(samples) * repetitions),
                    maxAutocorrelation, significance * 100.0, repetitions, rejected[0], rejected[1], rejected[2],
                    minP[0], minP[1], minP[2]);
        std::fflush(stdout);
    }
};

/// Generators with a seed get a new one in each repetition, XorShift generator has a fixed initial state.
template<class TGenerator>
TGenerator makeGenerator(int repetition)
{
    if constexpr (std::is_constructible_v<TGenerator, uint64_t>)
    {
        std::mt19937_64 seeder(777 + repetition);
        return TGenerator(seeder() & TGenerator::mask);
    }
    else
        return TGenerator();
}

/// Reference: native rejection sampling driven by Mersenne Twister
void runReference(uint32_t n, int repetitions)
{
    Summary summary;
    std::mt19937_64 generator(12345);
    std::uniform_real_distribution<double> uniform;
    for (int rep = 0; rep < repetitions; rep++)
    {
        std::vector<double> u;
        u.reserve(n);
        while (u.size() < n)
        {
            double const x = uniform(generator) * 10.0 - 5.0;
            if (uniform(generator) <= std::exp(-0.5 * x * x))
                u.push_back(truncatedNormalCdf(x, -5.0, 5.0));
        }
        summary.add(analyse(u), n);
    }
    summary.print("reference RS mt19937 1D");
}

template<template<class, class, class, class> class TBuffer, class TGenerator>
void run1D(std::string const& name, uint32_t n, int repetitions)
{
    Summary summary;
    for (int rep = 0; rep < repetitions; rep++)
    {
        Gaussian1D distribution;
        TGenerator gen = makeGenerator<TGenerator>(rep);
        TBuffer<Gaussian1D, TGenerator, Float, Grid1D<vectorSize>> buffer(32, -5.0f, 5.0f);
        buffer.filterUniversal(n, &distribution, &gen, InputData{ });
        gen.reset();

        std::vector<double> u(n);
        uint32_t seq_index = 0;
        for (uint32_t i = 0; i < n; i++)
            u[i] = truncatedNormalCdf(buffer.sample1D(seq_index, &gen, 0.0f, 0.0f), -5.0, 5.0);

        summary.add(analyse(u), n);
    }
    summary.print(name);
}

template<template<class, class, class, class> class TBuffer, class TGenerator>
void run2D(std::string const& name, uint32_t n, int repetitions)
{
    // x and y sequences, and the interleaved sequence, which covers the dependence of the coordinates of one sample
    Summary summaryX, summaryY, summaryXY;
    for (int rep = 0; rep < repetitions; rep++)
    {
        Gaussian2D distribution;
        TGenerator gen = makeGenerator<TGenerator>(rep);
        TBuffer<Gaussian2D, TGenerator, glm::vec2, Grid2D<vectorSize>> buffer(16, 16, glm::vec2(-3.0f), glm::vec2(3.0f));
        buffer.filterUniversal(n, &distribution, &gen, InputData{ });
        gen.reset();

        std::vector<double> ux(n), uy(n), uxy(2 * std::size_t(n));
        uint32_t seq_index = 0;
        for (uint32_t i = 0; i < n; i++)
        {
            glm::vec2 const v = buffer.sample2D(seq_index, &gen, { }, { });
            ux[i] = uxy[2 * std::size_t(i)] = truncatedNormalCdf(v.x, -3.0, 3.0);
            uy[i] = uxy[2 * std::size_t(i) + 1] = truncatedNormalCdf(v.y, -3.0, 3.0);
        }

        summaryX.add(analyse(ux), n);
        summaryY.add(analyse(uy), n);
        summaryXY.add(analyse(uxy), 2 * std::size_t(n));
    }
    summaryX.print(name + " x");
    summaryY.print(name + " y");
    summaryXY.print(name + " x,y interleaved");
}

} // namespace

int main(int argc, const char** argv)
{
    uint32_t const n = argc > 1 ? uint32_t(std::strtoul(argv[1], nullptr, 10)) : 1000000u;
    int const repetitions = argc > 2 ? std::atoi(argv[2]) : 20;
    if (n < 10000u || repetitions < 1)
    {
        std::fprintf(stderr, "Usage: %s [samples >= 10000] [repetitions >= 1]\n", argv[0]);
        return 1;
    }

    std::printf("samples: %u, repetitions: %d\n", n, repetitions);
    runReference(n, repetitions);
    run1D<RSWrappedAdvancedBuffer, FastLCG>("CLRS 1D lcg", n, repetitions);
    // XorShift generator has a fixed seed, the repetitions differ only by the preprocessing
    run1D<RSWrappedAdvancedBuffer, XorShiftGenerator>("CLRS 1D xorshift", n, repetitions);
    run1D<RSWrappedGridBuffer, FastLCG>("DLRS 1D lcg", n, repetitions);
    run2D<RSWrappedAdvancedBuffer, FastLCG>("CLRS 2D lcg", n, repetitions);
    run2D<RSWrappedGridBuffer, FastLCG>("DLRS 2D lcg", n, repetitions);

    return 0;
}
