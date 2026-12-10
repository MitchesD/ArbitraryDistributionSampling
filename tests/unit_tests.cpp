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

#include <shared/config.h>
#include <is/ibuffer.h>
#include <gtest/gtest.h>
#include <shared/spherical_distributions.h>
#include <generators/lcg.h>
#include <generators/xorshift.h>
#include <is/grid.h>
#include <shared/api.h>
#include <shared/vec5.h>
#include <shared/distributions_1d.h>
#include <shared/distributions_2d.h>
#include <shared/multi_distributions.h>
#include <glm/exponential.hpp>
#include <glm/vector_relational.hpp>
#include <bitset>
#include <array>
#include <cstring>

using namespace Importance;

TEST(BitMasks, BasicTests) {
    EXPECT_EQ(boxBits + strideBits, sizeof(BufferUnit) * 8);
}

class SphericalBufferTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        buffer = new RSWrappedAdvancedBuffer<SphericalGaussian, FastLCG,
            glm::vec3, GridSpherical<Constants::defaultVectorSize>>(5, 5);

        gen = new FastLCG();
        distribution = new ISphericalGaussian<FastLCG>(6, glm::vec3(0, 0, 1));

        InputData const inputData = { };
        buffer->filterUniversal(100, distribution, gen, inputData);
        gen->reset();
    }

    RSWrappedAdvancedBuffer<SphericalGaussian, FastLCG, glm::vec3, GridSpherical<Constants::defaultVectorSize>>* buffer;
    FastLCG* gen;
    ISphericalGaussian<FastLCG>* distribution;
};

TEST_F(SphericalBufferTest, Initialization) {
    auto grid = buffer->getGrid();
    EXPECT_EQ(grid->getNodesCount(), 25);
    GridRange range = grid->getNodeGridRange(0);
    RangeVector r = std::get<RangeVector>(range);
    // phi
    EXPECT_FLOAT_EQ(r.min.x, 0.0f);
    EXPECT_FLOAT_EQ(r.max.x, 2.0f * F_PI / 5.0f);
    // theta
    EXPECT_FLOAT_EQ(r.min.y, 0.0f);
    EXPECT_FLOAT_EQ(r.max.y, F_PI / 5.0f);

    r = std::get<RangeVector>(grid->getNodeGridRange(1));
    // phi
    EXPECT_FLOAT_EQ(r.min.x, (2.0f * F_PI) / 5.0f);
    EXPECT_FLOAT_EQ(r.max.x, 2.0f * (2.0f * F_PI) / 5.0f);
    // theta
    EXPECT_FLOAT_EQ(r.min.y, 0.0f);
    EXPECT_FLOAT_EQ(r.max.y, F_PI / 5.0f);
}

TEST(Generators, JumpTest) {
    XorShiftGenerator g1;
    XorShiftGenerator g2;

    int to_skip = 1000;
    g1.skipN(to_skip);

    for (int i = 0; i < to_skip; ++i)
        g2.skip1D();

    // states should be equal
    EXPECT_EQ(g1.get_state_string(), g2.get_state_string());

    g1.reset();
    g1.skipN(to_skip);
    g1.reset();
    for (int i = 0; i < 100; i++)
    {
        g1.skipN(0);
        g1.next2D();
    }
    g1.reset();
    g1.skipN(to_skip);
    EXPECT_EQ(g1.get_state_string(), g2.get_state_string());

    Importance::FastLCG lcg;
    Importance::FastLCG lcg2;
    lcg.skipN(5000);

    for (int i = 0; i < 5000; ++i)
        lcg2.skip1D();

    EXPECT_EQ(lcg.get_state_string(), lcg2.get_state_string());
}

TEST(Generators, Uniformity) {
    std::uniform_int_distribution<uint32_t> seedGen;
    std::random_device rd;
    std::mt19937 gen(rd());
    auto seed = seedGen(gen);
#if DETAILED_DEBUG
    std::cout << "Seed: " << seed << std::endl;
#endif
    FastLCG lcg(seed);
    double sum_left = 0.0f;
    double sum_right = 0.0f;
    double main_sum = 0.0f;

    int const samples = 100000;
    std::ofstream str1("left.rng");
    std::ofstream str2("right.rng");

    Float max = 1.0f / Float(0x7FFFFFFF);

    for (int i = 0; i < samples; i++)
    {
        uint64_t r = lcg.next1DInt();
        uint32_t const left = (r & 0x7FFFFFFF00000000u) >> 32u;
        uint32_t const right = r & 0xFFFFFFFFu;
        sum_left += left * max;
        str1 << left * max << (i % 2 == 0 ? " " : "\n");
        sum_right += right * INV_UNSIGNED_RAND_MAX;
        str2 << right * INV_UNSIGNED_RAND_MAX << (i % 2 == 0 ? " " : "\n");
    }

    str1.close();
    str2.close();

    for (int i = 0; i < samples; i++)
        main_sum += lcg.next1D();

    sum_left /= samples;
    sum_right /= samples;
    main_sum /= samples;
    EXPECT_NEAR(sum_left, sum_right, 0.01);
    EXPECT_NEAR(sum_left, main_sum, 0.01);
    EXPECT_NEAR(sum_right, main_sum, 0.01);
}

TEST(Generators, Masking) {
    uint64_t x = 0x5555555555555555llu;
    uint64_t y = x;
    x = ((x >> 1llu) | x) & 0x3333333333333333llu;
    x = ((x >> 2llu) | x) & 0x0F0F0F0F0F0F0F0Fllu;
    x = ((x >> 4llu) | x) & 0x00FF00FF00FF00FFllu;
    x = ((x >> 8llu) | x) & 0x0000FFFF0000FFFFllu;
    x = ((x >> 16llu) | x) & 0x00000000FFFFFFFFllu;

    std::bitset<64>  b(x);
    std::cout << b << std::endl;
    b = y;
    std::cout << b << std::endl;
    EXPECT_EQ(x, 0xFFFFFFFF);
}

TEST(Generators, Ranges) {
    NormalDistribution d1(0, 1.0f, -5, 5);
    EXPECT_EQ(d1.getRange(), 10.0f);
    NormalDistribution d2(0, 1.0f, 0, 5);
    EXPECT_EQ(d2.getRange(), 5.0f);
    NormalDistribution d3(0, 1.0f, -5, 0);
    EXPECT_EQ(d3.getRange(), 5.0f);
    NormalDistribution d4(0, 1.0f, -5, -1);
    EXPECT_EQ(d4.getRange(), 4.0f);
    NormalDistribution d5(0, 1.0f, 5, 10);
    EXPECT_EQ(d5.getRange(), 5.0f);

    Float r1 = 0.5f;
    Float p1 = d1.getRange() * r1 + d1.getXMin();
    EXPECT_EQ(p1, 0.0f);

    Float r2 = 0.5f;
    Float p2 = d2.getRange() * r2 + d2.getXMin();
    EXPECT_EQ(p2, 2.5f);

    Float r3 = 0.5f;
    Float p3 = d3.getRange() * r3 + d3.getXMin();
    EXPECT_EQ(p3, -2.5f);

    Float r4 = 0.5f;
    Float p4 = d4.getRange() * r4 + d4.getXMin();
    EXPECT_EQ(p4, -3.0f);

    Float r5 = 0.5f;
    Float p5 = d5.getRange() * r5 + d5.getXMin();
    EXPECT_EQ(p5, 7.5f);

    r1 = r2 = r3 = r4 = r5 = 1.0f;
    p1 = d1.getRange() * r1 + d1.getXMin();
    EXPECT_EQ(p1, 5.0f);

    p2 = d2.getRange() * r2 + d2.getXMin();
    EXPECT_EQ(p2, 5.0f);

    p3 = d3.getRange() * r3 + d3.getXMin();
    EXPECT_EQ(p3, 0.0f);

    p4 = d4.getRange() * r4 + d4.getXMin();
    EXPECT_EQ(p4, -1.0f);

    p5 = d5.getRange() * r5 + d5.getXMin();
    EXPECT_EQ(p5, 10.0f);

    r1 = r2 = r3 = r4 = r5 = 0.0f;
    p1 = d1.getRange() * r1 + d1.getXMin();
    EXPECT_EQ(p1, -5.0f);

    p2 = d2.getRange() * r2 + d2.getXMin();
    EXPECT_EQ(p2, 0.0f);

    p3 = d3.getRange() * r3 + d3.getXMin();
    EXPECT_EQ(p3, -5.0f);

    p4 = d4.getRange() * r4 + d4.getXMin();
    EXPECT_EQ(p4, -5.0f);

    p5 = d5.getRange() * r5 + d5.getXMin();
    EXPECT_EQ(p5, 5.0f);
}

TEST(API, LoadStore) {
    NormalDistribution d(0, 1.0f, -5, 5);
    API<FastLCG, NormalDistribution, Float,
        Grid1D<Constants::defaultVectorSize>> api(BUFFER_RS_BOX_PAV, 0.0f, 10, d.getXMin(), d.getXMax());

    api.prepare(10000, &d);
    api.save("loadStoreTest");

    API<FastLCG, NormalDistribution, Float,
        Grid1D<Constants::defaultVectorSize>> apiLoad(BUFFER_RS_BOX_PAV, 0.0f, 10, d.getXMin(), d.getXMax());
    apiLoad.load("loadStoreTest");

    auto ch1 = api.getBuffer()->getChain();
    auto ch2 = apiLoad.getBuffer()->getChain();
    for (uint32_t i = 0; i < ch1.size(); ++i)
        EXPECT_EQ(ch1[i], ch2[i]);
}

TEST(IVector, Pick) {
    std::vector<Float> values = { 0.05f, 0.05f, 0.25f, 0.5f, 0.15f };
    StaticVector<Float, 4> vec(values);
    EXPECT_EQ(vec.sample(0.03f), 0.05f);
    EXPECT_EQ(vec.sample(0.06f), 0.05f);
    EXPECT_EQ(vec.sample(0.33f), 0.25f);
    EXPECT_EQ(vec.sample(0.4f), 0.5f);
    EXPECT_EQ(vec.sample(0.8f), 0.5f);
    EXPECT_EQ(vec.sample(0.9f), 0.15f);
}

/**
 * Replay tests
 *
 * The replay of a skipping sequence must reproduce exactly (bitwise) the samples, which were accepted
 * during the preprocessing. The test distributions log every evaluated point, the candidates of the
 * rejection sampling are the last evaluations (the grid preparation evaluates the density first),
 * and the accepted ones are located by the skips stored in the chain.
 */
namespace
{

using ReplayRecord = std::array<Float, 5>;
std::vector<ReplayRecord> replayLog;

struct ReplayDistribution1D : Distribution1D
{
    ReplayDistribution1D() : Distribution1D(-5.0f, 5.0f) { }
    Float f(Float const& x) const override { replayLog.push_back({ x }); return std::exp(-0.5f * x * x); }
};

struct ReplayDistributionCircular : CircularDistribution
{
    Float f(Float const& x) const override { replayLog.push_back({ x }); return std::exp(2.0f * std::cos(x - 1.0f)); }
};

struct ReplayDistribution2D : Distribution2D
{
    ReplayDistribution2D() : Distribution2D(glm::vec2(-3.0f), glm::vec2(3.0f)) { }
    Float f(glm::vec2 const& x) const override { replayLog.push_back({ x.x, x.y }); return std::exp(-0.5f * glm::dot(x, x)); }
};

struct ReplayDistributionSpherical : SphericalDistribution
{
    Float f(glm::vec3 const& x) const override { replayLog.push_back({ x.x, x.y, x.z }); return std::exp(6.0f * (x.z - 1.0f)); }
    Float f(glm::vec2 const& /*x*/) const override { return 0.0f; }
};

struct ReplayDistribution3D : Distribution3D
{
    ReplayDistribution3D() : Distribution3D(glm::vec3(-3.0f), glm::vec3(3.0f)) { }
    Float f(glm::vec3 const& x) const override { replayLog.push_back({ x.x, x.y, x.z }); return std::exp(-0.5f * glm::dot(x, x)); }
};

struct ReplayDistribution4D : Distribution4D
{
    ReplayDistribution4D() : Distribution4D(glm::vec4(-3.0f), glm::vec4(3.0f)) { }
    Float f(glm::vec4 const& x) const override { replayLog.push_back({ x.x, x.y, x.z, x.w }); return std::exp(-0.5f * glm::dot(x, x)); }
};

struct ReplayDistribution5D : Distribution5D
{
    ReplayDistribution5D() : Distribution5D(glm::vec5(-3.0f), glm::vec5(3.0f)) { }
    Float f(glm::vec5 const& x) const override { replayLog.push_back({ x.x, x.y, x.z, x.w, x.v }); return std::exp(-0.5f * glm::dot(x, x)); }
};

auto const replay1D = [](auto& b, uint32_t& i, auto* g) { return ReplayRecord{ b.sample1D(i, g, 0.0f, 0.0f) }; };
auto const replayCircle = [](auto& b, uint32_t& i, auto* g) { return ReplayRecord{ b.sampleCircle(i, g) }; };
auto const replay2D = [](auto& b, uint32_t& i, auto* g) { auto v = b.sample2D(i, g, {}, {}); return ReplayRecord{ v.x, v.y }; };
auto const replaySphere = [](auto& b, uint32_t& i, auto* g) { auto v = b.sample(i, g); return ReplayRecord{ v.x, v.y, v.z }; };
auto const replay3D = [](auto& b, uint32_t& i, auto* g) { auto v = b.sample3D(i, g, {}, {}); return ReplayRecord{ v.x, v.y, v.z }; };
auto const replay4D = [](auto& b, uint32_t& i, auto* g) { auto v = b.sample4D(i, g, {}, {}); return ReplayRecord{ v.x, v.y, v.z, v.w }; };
auto const replay5D = [](auto& b, uint32_t& i, auto* g) { auto v = b.sample5D(i, g, {}, {}); return ReplayRecord{ v.x, v.y, v.z, v.w, v.v }; };

/**
 * @param packed true for CLRS, where the grid node ID is stored in the upper bits of the chain items
 * @return number of replayed samples that differ from the accepted samples of the preprocessing
 */
template<template<class, class, class, class> class TBuffer, class TDistribution, class TDomain, class TGrid,
         class TGenerator, class TDraw, class... Args>
uint32_t replayMismatches(bool packed, TDraw draw, Args... args)
{
    uint32_t const n = 20000;

    replayLog.clear();
    TDistribution distribution;
    TGenerator gen;
    TBuffer<TDistribution, TGenerator, TDomain, TGrid> buffer(args...);
    buffer.filterUniversal(n, &distribution, &gen, InputData{ });
    gen.reset();

    auto const& chain = buffer.getChain();
    EXPECT_EQ(chain.size(), n);

    uint64_t candidates = 0;
    for (auto const& item : chain)
        candidates += (packed ? (item & bitMask) : item) + 1u;
    EXPECT_LE(candidates, replayLog.size());
    if (chain.size() != n || candidates > replayLog.size())
        return n;

    uint32_t mismatches = 0;
    uint32_t seq_index = 0;
    std::size_t pos = replayLog.size() - candidates;
    for (uint32_t i = 0; i < n; i++)
    {
        pos += packed ? (chain[i] & bitMask) : chain[i];
        ReplayRecord const replayed = draw(buffer, seq_index, &gen);
        if (std::memcmp(replayed.data(), replayLog[pos++].data(), sizeof(ReplayRecord)) != 0)
            mismatches++;
    }

    // the sequence wraps around after the last sample
    EXPECT_EQ(seq_index, 0u);
    return mismatches;
}

template<template<class, class, class, class> class TBuffer, class TGenerator>
void replayAllDomains(bool packed)
{
    constexpr std::size_t N = Constants::defaultVectorSize;

    EXPECT_EQ((replayMismatches<TBuffer, ReplayDistribution1D, Float, Grid1D<N>, TGenerator>(
        packed, replay1D, 32, -5.0f, 5.0f)), 0u);
    EXPECT_EQ((replayMismatches<TBuffer, ReplayDistributionCircular, Float, GridCircular<N>, TGenerator>(
        packed, replayCircle, 32)), 0u);
    EXPECT_EQ((replayMismatches<TBuffer, ReplayDistribution2D, glm::vec2, Grid2D<N>, TGenerator>(
        packed, replay2D, 16, 16, glm::vec2(-3.0f), glm::vec2(3.0f))), 0u);
    EXPECT_EQ((replayMismatches<TBuffer, ReplayDistributionSpherical, glm::vec3, GridSpherical<N>, TGenerator>(
        packed, replaySphere, 16, 8)), 0u);
    EXPECT_EQ((replayMismatches<TBuffer, ReplayDistribution3D, glm::vec3, Grid3D<N>, TGenerator>(
        packed, replay3D, 8, 8, 8, glm::vec3(-3.0f), glm::vec3(3.0f))), 0u);
    EXPECT_EQ((replayMismatches<TBuffer, ReplayDistribution4D, glm::vec4, Grid4D<N>, TGenerator>(
        packed, replay4D, 4, 4, 4, 4, glm::vec4(-3.0f), glm::vec4(3.0f))), 0u);
    EXPECT_EQ((replayMismatches<TBuffer, ReplayDistribution5D, glm::vec5, Grid5D<N>, TGenerator>(
        packed, replay5D, 3, 3, 3, 3, 3, glm::vec5(-3.0f), glm::vec5(3.0f))), 0u);
}

} // namespace

TEST(Replay, CLRS) {
    replayAllDomains<RSWrappedAdvancedBuffer, FastLCG>(true);
}

TEST(Replay, CLRSXorShift) {
    replayAllDomains<RSWrappedAdvancedBuffer, XorShiftGenerator>(true);
}

TEST(Replay, DLRS) {
    // XorShift generator is not supported by DLRS
    replayAllDomains<RSWrappedGridBuffer, FastLCG>(false);
}

TEST(Vec5, Construction) {
    static_assert(sizeof(glm::vec5) == 5 * sizeof(float));
    static_assert(std::is_trivially_copyable_v<glm::vec5>);
    static_assert(glm::vec5::length() == 5);

    constexpr glm::vec5 a(1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
    static_assert(a.v == 5.0f && a[4] == 5.0f && a[0] == 1.0f);

    EXPECT_EQ(glm::vec5(2.0f), glm::vec5(2.0f, 2.0f, 2.0f, 2.0f, 2.0f));
    EXPECT_EQ(glm::vec5(1, 2u, 3.0, 4.0f, 5l), a);
    EXPECT_EQ(glm::vec5(glm::vec4(1, 2, 3, 4), 5.0f), a);
    EXPECT_EQ(a.xyzw(), glm::vec4(1, 2, 3, 4));
    EXPECT_EQ(glm::vec5(glm::dvec5(1, 2, 3, 4, 5)), a);
    EXPECT_EQ(glm::ivec5(a), glm::ivec5(1, 2, 3, 4, 5));

    glm::vec5 b = a;
    b[4] = 7.0f;
    b.x = -1.0f;
    EXPECT_EQ(b, glm::vec5(-1, 2, 3, 4, 7));
    EXPECT_NE(a, b);
}

TEST(Vec5, Arithmetic) {
    glm::vec5 const a(1, 2, 3, 4, 5);
    glm::vec5 const b(5, 4, 3, 2, 1);

    EXPECT_EQ(a + b, glm::vec5(6.0f));
    EXPECT_EQ(a - b, glm::vec5(-4, -2, 0, 2, 4));
    EXPECT_EQ(a * b, glm::vec5(5, 8, 9, 8, 5));
    EXPECT_EQ(a / b, glm::vec5(0.2f, 0.5f, 1.0f, 2.0f, 5.0f));
    EXPECT_EQ(-a, glm::vec5(-1, -2, -3, -4, -5));

    EXPECT_EQ(a + 1.0f, glm::vec5(2, 3, 4, 5, 6));
    EXPECT_EQ(1.0f + a, glm::vec5(2, 3, 4, 5, 6));
    EXPECT_EQ(a - 1.0f, glm::vec5(0, 1, 2, 3, 4));
    EXPECT_EQ(6.0f - a, b);
    EXPECT_EQ(a * 2.0f, glm::vec5(2, 4, 6, 8, 10));
    EXPECT_EQ(2.0f * a, glm::vec5(2, 4, 6, 8, 10));
    EXPECT_EQ(a / 2.0f, glm::vec5(0.5f, 1.0f, 1.5f, 2.0f, 2.5f));
    EXPECT_EQ(60.0f / a, glm::vec5(60, 30, 20, 15, 12));

    glm::vec5 c = a;
    c += b;
    c -= 1.0f;
    c *= glm::vec5(1, 2, 3, 4, 5);
    c /= 5;
    EXPECT_EQ(c, a);

    // the same expression as in the grids
    glm::vec5 const lo(-5.0f), hi(5.0f);
    glm::vec5 const nodeRange = (hi - lo) / glm::vec5(2, 4, 5, 8, 10);
    EXPECT_EQ(lo + nodeRange * glm::vec5(1, 1, 1, 1, 1), glm::vec5(0.0f, -2.5f, -3.0f, -3.75f, -4.0f));
}

TEST(Vec5, GlmFunctions) {
    glm::vec5 const a(1, -2, 3, -4, 5);
    glm::vec5 const b(5, 4, 3, 2, 1);

    EXPECT_FLOAT_EQ(glm::dot(a, b), 5 - 8 + 9 - 8 + 5);
    EXPECT_FLOAT_EQ(glm::length(a), std::sqrt(55.0f));
    EXPECT_FLOAT_EQ(glm::distance(a, b), std::sqrt(16.0f + 36.0f + 0.0f + 36.0f + 16.0f));
    EXPECT_FLOAT_EQ(glm::length(glm::normalize(a)), 1.0f);
    EXPECT_FLOAT_EQ(glm::normalize(a).v, 5.0f / std::sqrt(55.0f));

    EXPECT_EQ(glm::min(a, b), glm::vec5(1, -2, 3, -4, 1));
    EXPECT_EQ(glm::max(a, b), glm::vec5(5, 4, 3, 2, 5));
    EXPECT_EQ(glm::min(a, 0.0f), glm::vec5(0, -2, 0, -4, 0));
    EXPECT_EQ(glm::max(a, 0.0f), glm::vec5(1, 0, 3, 0, 5));
    EXPECT_EQ(glm::clamp(a, -1.0f, 2.0f), glm::vec5(1, -1, 2, -1, 2));
    EXPECT_EQ(glm::clamp(a, glm::vec5(0.0f), b), glm::vec5(1, 0, 3, 0, 1));
    EXPECT_EQ(glm::abs(a), glm::vec5(1, 2, 3, 4, 5));
    EXPECT_EQ(glm::sign(a), glm::vec5(1, -1, 1, -1, 1));
    EXPECT_EQ(glm::floor(a * 0.5f), glm::vec5(0, -1, 1, -2, 2));
    EXPECT_EQ(glm::sqrt(glm::vec5(1, 4, 9, 16, 25)), glm::vec5(1, 2, 3, 4, 5));
    EXPECT_EQ(glm::pow(b, glm::vec5(2.0f)), glm::vec5(25, 16, 9, 4, 1));
    EXPECT_FLOAT_EQ(glm::exp(a).v, std::exp(5.0f));
    EXPECT_FLOAT_EQ(glm::log(b).x, std::log(5.0f));
    EXPECT_EQ(glm::mix(a, b, 0.5f), glm::vec5(3, 1, 3, -1, 3));

    EXPECT_EQ(glm::lessThan(a, b), glm::bvec5(true, true, false, true, false));
    EXPECT_EQ(glm::equal(a, b), glm::bvec5(false, false, true, false, false));
    EXPECT_TRUE(glm::all(glm::lessThanEqual(glm::abs(a), glm::vec5(5.0f))));
    EXPECT_TRUE(glm::any(glm::greaterThan(a, b)));
    EXPECT_FALSE(glm::all(glm::greaterThan(a, b)));
}

// reference value of the five-variate normal density with the same correlation of all the pairs,
// the inverse of the correlation matrix is (I - ro / (1 + 4 ro) J) / (1 - ro)
static double equicorrelatedNormal(glm::vec5 const& x, glm::vec5 const& mu, glm::vec5 const& si, double ro)
{
    double sum = 0.0, squares = 0.0, scale = 1.0;
    for (int i = 0; i < 5; i++)
    {
        double const t = (double(x[i]) - mu[i]) / si[i];
        sum += t;
        squares += t * t;
        scale *= si[i];
    }

    double const quadratic = (squares - ro / (1.0 + 4.0 * ro) * sum * sum) / (1.0 - ro);
    double const det = std::pow(1.0 - ro, 4.0) * (1.0 + 4.0 * ro);
    return std::exp(-0.5 * quadratic) / (std::pow(2.0 * M_PI, 2.5) * scale * std::sqrt(det));
}

TEST(Distributions5D, Normal) {
    glm::vec5 const mu(0.3f, -0.2f, 0.5f, 0.0f, -0.4f), si(1.0f, 0.6f, 0.8f, 0.7f, 1.2f), lo(-4.0f), hi(4.0f);

    for (float const ro : { 0.0f, 0.4f, -0.2f })
    {
        NormalLobe5D::Correlations correlations;
        correlations.fill(ro);
        NormalDistribution5D const d(mu, si, correlations, lo, hi);

        EXPECT_NEAR(d.max(), equicorrelatedNormal(mu, mu, si, ro), 1e-6 * d.max());
        EXPECT_FLOAT_EQ(d.f(mu), d.max());
        EXPECT_NEAR(d.getLobe().determinant, std::pow(1.0 - ro, 4.0) * (1.0 + 4.0 * ro), 1e-5);
        for (glm::vec5 const x : { glm::vec5(0.0f), glm::vec5(1, -1, 0.5f, 0.2f, -2), glm::vec5(-0.5f, 0.3f, 1.5f, -1, 1) })
        {
            double const expected = equicorrelatedNormal(x, mu, si, ro);
            EXPECT_NEAR(d.f(x), expected, 1e-4 * expected);
        }
    }

    // different correlation of every pair, only x and y are correlated: bivariate density times three 1D ones
    NormalDistribution5D const d(mu, si, { 0.6f, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, lo, hi);
    BivariateNormalDistribution const xy(glm::vec2(mu.x, mu.y), glm::vec2(si.x, si.y), 0.6f, glm::vec2(-4), glm::vec2(4));
    NormalDistribution const z(mu.z, si.z, -4, 4), w(mu.w, si.w, -4, 4), v(mu.v, si.v, -4, 4);
    glm::vec5 const x(0.9f, -0.6f, 0.1f, 0.4f, -1.0f);
    Float const expected = xy.f(glm::vec2(x.x, x.y)) * z.f(x.z) * w.f(x.w) * v.f(x.v);
    EXPECT_NEAR(d.f(x), expected, 1e-4f * expected);
}

TEST(Distributions5D, NormalRejectionSampling) {
    // plain rejection sampling over the domain, checks the base class together with the generator
    NormalLobe5D::Correlations correlations{ };
    correlations[0] = 0.5f;
    NormalDistribution5D d(glm::vec5(0.0f), glm::vec5(1.0f), correlations, glm::vec5(-3.0f), glm::vec5(3.0f));

    FastLCG gen;
    Float const max = d.max();
    double mean[5] = { }, xy = 0.0, zw = 0.0;
    uint32_t accepted = 0;
    for (uint32_t i = 0; i < 3000000; i++)
    {
        glm::vec5 const x = d.domainSample(&gen);
        if (gen.next1D() * max > d.f(x))
            continue;

        for (int k = 0; k < 5; k++)
        {
            EXPECT_GE(x[k], -3.0f);
            EXPECT_LE(x[k], 3.0f);
            mean[k] += x[k];
        }
        xy += x.x * x.y;
        zw += x.z * x.w;
        accepted++;
    }

    // acceptance is the integral of the density over the domain divided by max * volume
    EXPECT_NEAR(double(accepted) / 3000000.0, 1.0 / (double(max) * std::pow(6.0, 5.0)), 0.001);
    for (double const m : mean)
        EXPECT_NEAR(m / accepted, 0.0, 0.03);
    EXPECT_NEAR(xy / accepted, 0.5, 0.05);
    EXPECT_NEAR(zw / accepted, 0.0, 0.03);
}

TEST(Distributions5D, GaussianMixture) {
    std::vector<glm::vec5> const mu = { glm::vec5(0.0f), glm::vec5(-2, -2, 1, 2, -1), glm::vec5(2, -1, 2, -2, 1) };
    std::vector<glm::vec5> const si = { glm::vec5(1.0f), glm::vec5(0.5f), glm::vec5(0.6f, 0.9f, 0.4f, 0.7f, 0.8f) };
    std::vector<NormalLobe5D::Correlations> ro(3);
    ro[0].fill(0.0f);
    ro[1].fill(0.1f);
    ro[2] = { 0.3f, -0.4f, 0.2f, 0.0f, 0.1f, 0.0f, -0.2f, 0.3f, 0.0f, 0.1f };
    std::vector<Float> const mix = { 0.5f, 0.2f, 0.3f };

    GaussianMixtureModel5D const d(mu, si, ro, mix, glm::vec5(-5.0f), glm::vec5(5.0f));

    glm::vec5 const x(-1.5f, -1.8f, 0.7f, 1.6f, -0.8f);
    Float expected = 0.0f;
    for (int i = 0; i < 3; i++)
        expected += mix[i] * NormalLobe5D(mu[i], si[i], ro[i]).eval(x);
    EXPECT_FLOAT_EQ(d.f(x), expected);

    // the maximum bounds the density in all the modes and it is not far above the highest one
    Float highest = 0.0f;
    for (auto const& m : mu)
    {
        EXPECT_GE(d.max(), d.f(m));
        highest = std::max(highest, d.f(m));
    }
    EXPECT_LE(d.max(), 1.05f * highest);
}

TEST(Distributions5D, Product) {
    ProductDistribution5D::Marginals const marginals = {
        std::make_shared<NormalDistribution>(0.0f, 1.0f, -5.0f, 5.0f),
        std::make_shared<ExponentialDistribution>(1.5f, 0.0f, 7.0f),
        std::make_shared<LaplaceDistribution>(0.0f, 1.0f, -10.0f, 10.0f),
        std::make_shared<LogisticDistribution>(2.0f, 1.0f, -10.0f, 20.0f),
        std::make_shared<RayleighDistribution>(1.0f, 0.0f, 10.0f)
    };
    ProductDistribution5D const d(marginals);

    EXPECT_EQ(d.getMin(), glm::vec5(-5, 0, -10, -10, 0));
    EXPECT_EQ(d.getMax(), glm::vec5(5, 7, 10, 20, 10));
    EXPECT_EQ(d.getRange(), glm::vec5(10, 7, 20, 30, 10));

    glm::vec5 const x(0.5f, 1.0f, -2.0f, 3.0f, 1.5f);
    Float expected = 1.0f, max = 1.0f;
    for (int i = 0; i < 5; i++)
    {
        expected *= marginals[i]->f(x[i]);
        max *= marginals[i]->max();
    }
    EXPECT_FLOAT_EQ(d.f(x), expected);
    EXPECT_FLOAT_EQ(d.max(), max);
    EXPECT_GT(d.f(x), 0.0f);
}

TEST(Distributions5D, RosenbrockAndShell) {
    RosenbrockDistribution5D const rosenbrock(5.0f, 2.0f, glm::vec5(-2.0f), glm::vec5(3.0f));
    EXPECT_FLOAT_EQ(rosenbrock.f(glm::vec5(1.0f)), 1.0f);
    EXPECT_FLOAT_EQ(rosenbrock.max(), 1.0f);
    // R(0) = 4, the terms (1 - x_i)^2 only
    EXPECT_FLOAT_EQ(rosenbrock.f(glm::vec5(0.0f)), std::exp(-4.0f / 2.0f));
    // R(0, 0, 0, 0, 2) = 4 + b * 4
    EXPECT_FLOAT_EQ(rosenbrock.f(glm::vec5(0, 0, 0, 0, 2)), std::exp(-(4.0f + 5.0f * 4.0f) / 2.0f));

    glm::vec5 const center(0.5f, 0.0f, -0.5f, 0.0f, 0.25f);
    SphericalShellDistribution5D const shell(center, 2.0f, 0.1f, glm::vec5(-3.0f), glm::vec5(3.0f));
    EXPECT_FLOAT_EQ(shell.max(), 1.0f);
    EXPECT_NEAR(shell.f(center + glm::vec5(0, 0, 0, 0, 2)), 1.0f, 1e-4f);
    EXPECT_NEAR(shell.f(center + 2.0f * glm::normalize(glm::vec5(1, -2, 3, -4, 5))), 1.0f, 1e-4f);
    // one sigma away from the surface
    EXPECT_NEAR(shell.f(center + glm::vec5(2.1f, 0, 0, 0, 0)), std::exp(-0.5f), 1e-3f);
    EXPECT_FLOAT_EQ(shell.f(center), 0.0f);
}

TEST(Grid5D, NodeLayoutAndBounds) {
    constexpr std::size_t N = Constants::defaultVectorSize;
    glm::vec5 const mu(0.3f, -0.2f, 0.5f, 0.0f, -0.4f), si(1.0f, 0.6f, 0.8f, 0.7f, 1.2f), lo(-4.0f), hi(4.0f);
    NormalLobe5D::Correlations const ro = { 0.5f, -0.3f, 0.2f, 0.1f, 0.4f, -0.2f, 0.0f, 0.3f, -0.1f, 0.2f };
    NormalDistribution5D d(mu, si, ro, lo, hi);

    Grid5D<N> grid(5, 4, 3, 2, 2, lo, hi);
    EXPECT_EQ(grid.getNodesCount(), 240u);

    // node ID is x + 5 * (y + 4 * (z + 3 * (w + 2 * v)))
    RangeVector5 const first = std::get<RangeVector5>(grid.getNodeGridRange(0));
    EXPECT_EQ(first.min, lo);
    EXPECT_EQ(first.max, glm::vec5(-4.0f + 8.0f / 5.0f, -2.0f, -4.0f + 8.0f / 3.0f, 0.0f, 0.0f));
    RangeVector5 const node = std::get<RangeVector5>(grid.getNodeGridRange(1 + 5 * (2 + 4 * (1 + 3 * (1 + 2 * 1)))));
    EXPECT_NEAR(node.min.x, -4.0f + 8.0f / 5.0f, 1e-5f);
    EXPECT_NEAR(node.min.y, 0.0f, 1e-5f);
    EXPECT_NEAR(node.min.z, -4.0f + 8.0f / 3.0f, 1e-5f);
    EXPECT_NEAR(node.min.w, 0.0f, 1e-5f);
    EXPECT_NEAR(node.min.v, 0.0f, 1e-5f);
    RangeVector5 const last = std::get<RangeVector5>(grid.getNodeGridRange(239));
    for (int i = 0; i < 5; i++)
        EXPECT_NEAR(last.max[i], 4.0f, 1e-5f);

    // the maximum of a node is the bound of the rejection sampling, the density must not exceed it
    for (auto const heuristic : { G_HEURISTIC_AREA, G_HEURISTIC_MAX })
    {
        grid.setHeuristic(heuristic);
        grid.prepare(&d);

        FastLCG gen;
        uint32_t exceeded = 0;
        Float largestNodeMax = 0.0f;
        for (uint32_t i = 0; i < 400000; i++)
        {
            auto const [range, gridNode] = grid.sampleNode(gen.next1D());
            RangeVector5 const r = std::get<RangeVector5>(range);
            glm::vec5 const x = r.min + (r.max - r.min) * gen.next5D();
            if (d.f(x) > gridNode.localMax)
                exceeded++;
            largestNodeMax = std::max(largestNodeMax, gridNode.localMax);
        }

        EXPECT_EQ(exceeded, 0u);
        // the bound of the node with the mode is tight
        EXPECT_GE(largestNodeMax, d.max());
        EXPECT_LE(largestNodeMax, 1.02f * d.max());
    }
}
