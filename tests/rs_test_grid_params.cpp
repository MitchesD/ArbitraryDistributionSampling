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
 * Measures the impact of the grid parameters on the skips stored in the chain of the grid based
 * buffers (rsbox and rspav): the number of grid nodes and the size of the static array which
 * is used to pick a grid node.
 *
 * For every distribution, buffer, array size and number of nodes one chain is filtered and the mean,
 * minimal and maximal skip (number of rejected candidates per stored sample) are written to a CSV file:
 *
 *   dimension,distribution,buffer,array_size,grid,nodes,samples,mean_skip,min_skip,max_skip,stddev_skip,acceptance
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>
#include <boost/program_options.hpp>
#include <generators/lcg.h>
#include <is/grid.h>
#include <is/ibuffer.h>
#include <shared/circular_distributions.h>
#include <shared/distributions_1d.h>
#include <shared/distributions_2d.h>
#include <shared/mixture_distributions.h>
#include <shared/multi_distributions.h>
#include <shared/spherical_distributions.h>

using namespace Importance;
namespace po = boost::program_options;

namespace
{

/// sizes of the static array, the size is a template parameter of the grid, so the set is fixed
std::vector<int> const supportedArraySizes = { 128, 256, 512, 1024, 2048, 4096, 8192 };

/// the box buffer stores the node id in boxBits of the chain item, larger grids cannot be used
constexpr uint32_t maxNodes = 1u << boxBits;

struct SkipStats
{
    double mean = 0.0;
    double stddev = 0.0;
    uint32_t min = 0;
    uint32_t max = 0;
};

SkipStats evalSkips(std::vector<BufferUnit> const& chain, BufferUnit mask)
{
    SkipStats stats;
    if (chain.empty())
        return stats;

    stats.min = std::numeric_limits<uint32_t>::max();
    double sum = 0.0;
    double sumSq = 0.0;
    for (auto const& item : chain)
    {
        uint32_t const skip = item & mask;
        stats.min = std::min(stats.min, skip);
        stats.max = std::max(stats.max, skip);
        sum += double(skip);
        sumSq += double(skip) * double(skip);
    }

    stats.mean = sum / double(chain.size());
    stats.stddev = std::sqrt(std::max(0.0, sumSq / double(chain.size()) - stats.mean * stats.mean));
    return stats;
}

/**
 * Filters one chain with the grid of the given array size
 * @param gridArgs constructor arguments of the grid
 */
template<int TArraySize, class TDistribution, class TDomain, template<int> class TGrid, class... TGridArgs>
SkipStats measure(BufferType type, TDistribution& distribution, uint32_t samples, TGridArgs... gridArgs)
{
    FastLCG gen;
    InputData const inputData = { };

    if (type == BUFFER_RS_BOX)
    {
        RSWrappedAdvancedBuffer<TDistribution, FastLCG, TDomain, TGrid<TArraySize>> buffer(gridArgs...);
        buffer.filterUniversal(samples, &distribution, &gen, inputData);
        // the grid node id is stored in the upper bits of the chain items
        return evalSkips(buffer.getChain(), bitMask);
    }

    RSWrappedGridBuffer<TDistribution, FastLCG, TDomain, TGrid<TArraySize>> buffer(gridArgs...);
    buffer.filterUniversal(samples, &distribution, &gen, inputData);
    return evalSkips(buffer.getChain(), ~BufferUnit(0));
}

template<class TDistribution, class TDomain, template<int> class TGrid, class... TGridArgs>
SkipStats measure(int arraySize, BufferType type, TDistribution& distribution, uint32_t samples, TGridArgs... gridArgs)
{
    switch (arraySize)
    {
        case 128:  return measure<128, TDistribution, TDomain, TGrid>(type, distribution, samples, gridArgs...);
        case 256:  return measure<256, TDistribution, TDomain, TGrid>(type, distribution, samples, gridArgs...);
        case 512:  return measure<512, TDistribution, TDomain, TGrid>(type, distribution, samples, gridArgs...);
        case 1024: return measure<1024, TDistribution, TDomain, TGrid>(type, distribution, samples, gridArgs...);
        case 2048: return measure<2048, TDistribution, TDomain, TGrid>(type, distribution, samples, gridArgs...);
        case 4096: return measure<4096, TDistribution, TDomain, TGrid>(type, distribution, samples, gridArgs...);
        case 8192: return measure<8192, TDistribution, TDomain, TGrid>(type, distribution, samples, gridArgs...);
        default:
            throw std::invalid_argument("unsupported array size " + std::to_string(arraySize));
    }
}

/**
 * One grid configuration of a test case
 */
struct GridSetup
{
    /// description of the grid, e.g. 16x16x16
    std::string grid;
    uint32_t nodes;
    std::function<SkipStats(int arraySize, BufferType type, uint32_t samples)> run;
};

struct TestCase
{
    std::string dimension;
    std::string name;
    std::vector<GridSetup> setups;
};

std::vector<TestCase> testCases;

std::string gridName(uint32_t n, int axes)
{
    std::string name = std::to_string(n);
    for (int i = 1; i < axes; i++)
        name += "x" + std::to_string(n);
    return name;
}

// numbers of nodes (per axis), the total number of nodes is limited by maxNodes
std::vector<uint32_t> const nodes1D = { 1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500,
                                        1000, 2000, 4096 };
std::vector<uint32_t> const nodes2D = { 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64 };
std::vector<uint32_t> const nodes3D = { 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 25 };
std::vector<uint32_t> const nodes4D = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
std::vector<uint32_t> const nodes5D = { 1, 2, 3, 4, 5, 6 };
// spherical grid has 2n x n nodes (phi x theta)
std::vector<uint32_t> const nodesSpherical = { 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32, 45 };

template<class TDistribution, class... TArgs>
void add1D(std::string const& name, TArgs... args)
{
    auto d = std::make_shared<TDistribution>(args...);

    TestCase testCase = { "1d", name, { } };
    for (uint32_t n : nodes1D)
    {
        testCase.setups.push_back({ gridName(n, 1), n, [d, n](int arraySize, BufferType type, uint32_t samples)
        {
            return measure<TDistribution, Float, Grid1D>(arraySize, type, *d, samples, n, d->getXMin(), d->getXMax());
        } });
    }
    testCases.push_back(std::move(testCase));
}

template<class TDistribution, class... TArgs>
void addCircular(std::string const& name, TArgs... args)
{
    auto d = std::make_shared<TDistribution>(args...);

    TestCase testCase = { "circular", name, { } };
    for (uint32_t n : nodes1D)
    {
        testCase.setups.push_back({ gridName(n, 1), n, [d, n](int arraySize, BufferType type, uint32_t samples)
        {
            return measure<TDistribution, Float, GridCircular>(arraySize, type, *d, samples, n);
        } });
    }
    testCases.push_back(std::move(testCase));
}

template<class TDistribution, class... TArgs>
void addSpherical(std::string const& name, TArgs... args)
{
    auto d = std::make_shared<TDistribution>(args...);

    TestCase testCase = { "spherical", name, { } };
    for (uint32_t n : nodesSpherical)
    {
        std::string const grid = std::to_string(2 * n) + "x" + std::to_string(n);
        testCase.setups.push_back({ grid, 2 * n * n, [d, n](int arraySize, BufferType type, uint32_t samples)
        {
            return measure<TDistribution, glm::vec3, GridSpherical>(arraySize, type, *d, samples, 2 * n, n);
        } });
    }
    testCases.push_back(std::move(testCase));
}

template<class TDistribution>
void add2D(std::string const& name, std::shared_ptr<TDistribution> d)
{
    TestCase testCase = { "2d", name, { } };
    for (uint32_t n : nodes2D)
    {
        testCase.setups.push_back({ gridName(n, 2), n * n, [d, n](int arraySize, BufferType type, uint32_t samples)
        {
            return measure<TDistribution, glm::vec2, Grid2D>(arraySize, type, *d, samples, n, n, d->getMin(), d->getMax());
        } });
    }
    testCases.push_back(std::move(testCase));
}

template<class TDistribution>
void add3D(std::string const& name, std::shared_ptr<TDistribution> d)
{
    TestCase testCase = { "3d", name, { } };
    for (uint32_t n : nodes3D)
    {
        testCase.setups.push_back({ gridName(n, 3), n * n * n, [d, n](int arraySize, BufferType type, uint32_t samples)
        {
            return measure<TDistribution, glm::vec3, Grid3D>(arraySize, type, *d, samples, n, n, n, d->getMin(), d->getMax());
        } });
    }
    testCases.push_back(std::move(testCase));
}

template<class TDistribution>
void add4D(std::string const& name, std::shared_ptr<TDistribution> d)
{
    TestCase testCase = { "4d", name, { } };
    for (uint32_t n : nodes4D)
    {
        testCase.setups.push_back({ gridName(n, 4), n * n * n * n, [d, n](int arraySize, BufferType type, uint32_t samples)
        {
            return measure<TDistribution, glm::vec4, Grid4D>(arraySize, type, *d, samples, n, n, n, n, d->getMin(), d->getMax());
        } });
    }
    testCases.push_back(std::move(testCase));
}

template<class TDistribution>
void add5D(std::string const& name, std::shared_ptr<TDistribution> d)
{
    TestCase testCase = { "5d", name, { } };
    for (uint32_t n : nodes5D)
    {
        testCase.setups.push_back({ gridName(n, 5), n * n * n * n * n, [d, n](int arraySize, BufferType type, uint32_t samples)
        {
            return measure<TDistribution, glm::vec5, Grid5D>(arraySize, type, *d, samples, n, n, n, n, n, d->getMin(), d->getMax());
        } });
    }
    testCases.push_back(std::move(testCase));
}

/**
 * Parameters of the distributions are the same as in the rs_test_* applications,
 * the ones which are not part of them use the parameters of misc_distributions
 */
void registerCases()
{
    // 1D
    add1D<NormalDistribution>("normal", 0.0f, 1.0f, -7.0f, 7.0f);
    add1D<GumbelDistribution>("gumbel", 1.5f, 3.0f, -20.0f, 50.0f);
    add1D<LogisticDistribution>("logistic", 2.0f, 1.0f, -10.0f, 20.0f);
    add1D<ExponentialDistribution>("exponential", 1.5f, 0.0f, 7.0f);
    add1D<CauchyDistribution>("cauchy", 0.0f, 1.0f, -100.0f, 100.0f);
    add1D<WeibullDistribution>("weibull", 1.0f, 5.0f, 0.01f, 3.0f);
    add1D<HyperbolicSecantDistribution>("sech", -6.0f, 6.0f);
    add1D<LandauDistribution>("landau", -3.0f, 15.0f);
    add1D<LaplaceDistribution>("laplace", 0.0f, 1.0f, -10.0f, 10.0f);
    add1D<RayleighDistribution>("rayleigh", 1.0f, 0.0f, 10.0f);
    add1D<FrechetDistribution>("frechet", 2.0f, 1.0f, 0.0f, 0.001f, 10.0f);

    // circular
    addCircular<VonMisesDistribution>("vonmises", F_PI, 2.0f);
    addCircular<WrappedCauchyDistribution>("wrappedcauchy", 0.0f, 0.25f);
    addCircular<CardioidDistribution>("cardioid", 0.0f, 0.25f);
    addCircular<WrappedExponentialDistribution>("wrappedexp", 1.0f);

    // spherical
    addSpherical<SphericalGaussian>("gaussian", 6.0f, glm::vec3(0, 0, 1));

    // 2D
    add2D("bivariatenormal", std::make_shared<BivariateNormalDistribution>(glm::vec2(0, 0), glm::vec2(1, 1), 0.5f,
                                                                           glm::vec2(-15, -15), glm::vec2(15, 15)));
    add2D("hat", std::make_shared<HatDistribution>(glm::vec2(-3, -3), glm::vec2(3, 3)));
    add2D("hurjun", std::make_shared<HurjunDistribution>(glm::vec2(0, 0), glm::vec2(2, 1)));
    {
        std::vector<glm::vec2> const mu = { { 0, 0 }, { -3, -3 }, { 0.5f, 2.0f }, { -1, -3 }, { 3, 0 } };
        std::vector<glm::vec2> const si = { { 1.5f, 1.5f }, { 0.5f, 0.5f }, { 1, 0.5f }, { 1, 0.95f }, { 1, 1 } };
        std::vector<Float> const ro = { 0.0f, 0.1f, -0.5f, 0.3f, 0.6f };
        std::vector<Float> const mix = { 0.45f, 0.2f, 0.2f, 0.05f, 0.1f };
        add2D("gmm", std::make_shared<GaussianMixtureModel>(mu, si, ro, mix, glm::vec2(-5, -5), glm::vec2(5, 5)));
    }

    // 3D
    add3D("trivariatenormal", std::make_shared<TrivariateNormalDistribution>(
        glm::vec3(0.3f, -0.2f, 0.5f), glm::vec3(1.0f, 0.5f, 0.8f), glm::vec3(0.6f, -0.3f, 0.2f),
        glm::vec3(-4, -4, -4), glm::vec3(4, 4, 4)));
    {
        std::vector<glm::vec3> const mu = { { 0, 0, 0 }, { -2, -2, 1 }, { 0.5f, 2.0f, -1.5f }, { 2, -1, 2 } };
        std::vector<glm::vec3> const si = { { 1.0f, 1.0f, 1.0f }, { 0.5f, 0.5f, 0.5f }, { 1.0f, 0.5f, 0.7f }, { 0.6f, 0.9f, 0.4f } };
        std::vector<glm::vec3> const ro = { { 0.0f, 0.0f, 0.0f }, { 0.1f, 0.0f, 0.0f }, { -0.5f, 0.2f, 0.1f }, { 0.3f, -0.4f, 0.2f } };
        std::vector<Float> const mix = { 0.4f, 0.2f, 0.25f, 0.15f };
        add3D("gmm", std::make_shared<GaussianMixtureModel3D>(mu, si, ro, mix, glm::vec3(-5, -5, -5), glm::vec3(5, 5, 5)));
    }
    add3D("cauchy", std::make_shared<TrivariateCauchyDistribution>(
        glm::vec3(0.5f, 0.0f, -0.5f), glm::vec3(0.5f, 1.0f, 0.7f), glm::vec3(-10, -10, -10), glm::vec3(10, 10, 10)));
    add3D("shell", std::make_shared<SphericalShellDistribution>(
        glm::vec3(0, 0, 0), 2.0f, 0.1f, glm::vec3(-3, -3, -3), glm::vec3(3, 3, 3)));
    add3D("helix", std::make_shared<HelixDistribution>(
        glm::vec3(0, 0, 0), 2.0f, 2.0f, 3.0f, 0.1f, glm::vec3(-3, -3, -4), glm::vec3(3, 3, 4)));
    add3D("rosenbrock", std::make_shared<RosenbrockDistribution>(100.0f, 20.0f, glm::vec3(-2, -1, -1), glm::vec3(2, 3, 5)));
    add3D("dirichlet", std::make_shared<DirichletDistribution>(
        std::array<Float, 4>{ 2.0f, 3.0f, 4.0f, 5.0f }, glm::vec3(0, 0, 0), glm::vec3(1, 1, 1)));

    // 4D
    add4D("normal", std::make_shared<NormalDistribution4D>(
        glm::vec4(0.3f, -0.2f, 0.5f, 0.0f), glm::vec4(1.0f, 0.6f, 0.8f, 0.7f),
        std::array<Float, 6>{ 0.5f, -0.3f, 0.2f, 0.1f, 0.4f, -0.2f }, glm::vec4(-4, -4, -4, -4), glm::vec4(4, 4, 4, 4)));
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
        add4D("gmm", std::make_shared<GaussianMixtureModel4D>(mu, si, ro, mix, glm::vec4(-5, -5, -5, -5), glm::vec4(5, 5, 5, 5)));
    }
    {
        ProductDistribution4D::Marginals const marginals = {
            std::make_shared<GumbelDistribution>(0.0f, 1.0f, -3.0f, 8.0f),
            std::make_shared<LaplaceDistribution>(0.5f, 0.7f, -5.0f, 5.0f),
            std::make_shared<WeibullDistribution>(1.0f, 1.5f, 0.0f, 4.0f),
            std::make_shared<CauchyDistribution>(0.0f, 0.5f, -6.0f, 6.0f)
        };
        add4D("product", std::make_shared<ProductDistribution4D>(marginals));
    }
    add4D("rosenbrock", std::make_shared<RosenbrockDistribution4D>(100.0f, 20.0f, glm::vec4(-2, -1, -1, -1), glm::vec4(2, 3, 5, 9)));
    add4D("shell", std::make_shared<SphericalShellDistribution4D>(
        glm::vec4(0, 0, 0, 0), 2.0f, 0.1f, glm::vec4(-3, -3, -3, -3), glm::vec4(3, 3, 3, 3)));

    // 5D
    add5D("normal", std::make_shared<NormalDistribution5D>(
        glm::vec5(0.3f, -0.2f, 0.5f, 0.0f, -0.4f), glm::vec5(1.0f, 0.6f, 0.8f, 0.7f, 0.9f),
        NormalLobe5D::Correlations{ 0.5f, -0.3f, 0.2f, 0.1f, 0.1f, 0.4f, 0.0f, -0.2f, -0.1f, 0.2f },
        glm::vec5(-4.0f), glm::vec5(4.0f)));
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
        add5D("gmm", std::make_shared<GaussianMixtureModel5D>(mu, si, ro, mix, glm::vec5(-5.0f), glm::vec5(5.0f)));
    }
    {
        ProductDistribution5D::Marginals const marginals = {
            std::make_shared<GumbelDistribution>(0.0f, 1.0f, -3.0f, 8.0f),
            std::make_shared<LaplaceDistribution>(0.5f, 0.7f, -5.0f, 5.0f),
            std::make_shared<WeibullDistribution>(1.0f, 1.5f, 0.0f, 4.0f),
            std::make_shared<CauchyDistribution>(0.0f, 0.5f, -6.0f, 6.0f),
            std::make_shared<LogisticDistribution>(0.0f, 1.0f, -8.0f, 8.0f)
        };
        add5D("product", std::make_shared<ProductDistribution5D>(marginals));
    }
    add5D("rosenbrock", std::make_shared<RosenbrockDistribution5D>(100.0f, 20.0f, glm::vec5(-2, -1, -1, -1, -1), glm::vec5(2, 3, 4, 5, 8)));
    add5D("shell", std::make_shared<SphericalShellDistribution5D>(
        glm::vec5(0.0f), 2.0f, 0.1f, glm::vec5(-3.0f), glm::vec5(3.0f)));
}

struct Job
{
    TestCase const* testCase;
    GridSetup const* setup;
    BufferType type;
    std::string buffer;
    int arraySize;
    SkipStats stats;
    // the chain could not be built, e.g. a skip did not fit into the chain item of the box buffer
    bool failed = false;
};

} // namespace

int main(int argc, char** argv)
{
    uint32_t samples = 100000;
    std::string output = "grid_params.csv";
    std::vector<std::string> only;
    std::vector<std::string> grids;
    std::vector<std::string> buffers = { "rsbox", "rspav" };
    std::vector<int> arraySizes = supportedArraySizes;
    uint32_t threads = std::max(1u, std::thread::hardware_concurrency());

    po::options_description desc("Allowed options");
    desc.add_options()
        ("help,h", "Shows this help")
        ("samples,s", po::value<uint32_t>(&samples), "Number of samples in the chain (default 100000)")
        ("output,o", po::value<std::string>(&output), "Output CSV file (default grid_params.csv)")
        ("only", po::value<std::vector<std::string>>(&only)->multitoken(),
            "Runs only the cases whose name <dimension>/<distribution> contains one of the texts")
        ("grids,g", po::value<std::vector<std::string>>(&grids)->multitoken(),
            "Runs only the grids with these names, e.g. 10 16x16x16 6x6x6x6x6")
        ("buffers,b", po::value<std::vector<std::string>>(&buffers)->multitoken(), "Buffers to measure: rsbox rspav")
        ("array-sizes,a", po::value<std::vector<int>>(&arraySizes)->multitoken(),
            "Sizes of the static array: 128 256 512 1024 2048 4096 8192")
        ("jobs,j", po::value<uint32_t>(&threads), "Number of threads (default: all cores)")
        ("list,l", "Lists the test cases");

    po::variables_map vm;
    po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
    po::notify(vm);

    if (vm.count("help"))
    {
        std::cout << desc << std::endl;
        return 0;
    }

    for (int size : arraySizes)
    {
        if (std::find(supportedArraySizes.begin(), supportedArraySizes.end(), size) == supportedArraySizes.end())
        {
            std::cerr << "Unsupported array size " << size << std::endl;
            return 1;
        }
    }

    std::vector<std::pair<BufferType, std::string>> bufferTypes;
    for (auto const& buffer : buffers)
    {
        if (buffer == "rsbox")
            bufferTypes.emplace_back(BUFFER_RS_BOX, buffer);
        else if (buffer == "rspav")
            bufferTypes.emplace_back(BUFFER_RS_BOX_PAV, buffer);
        else
        {
            std::cerr << "Unknown buffer " << buffer << ", only the grid based buffers rsbox and rspav are supported" << std::endl;
            return 1;
        }
    }

    registerCases();

    // jobs are sorted in the order of the output
    std::vector<Job> jobs;
    for (auto const& testCase : testCases)
    {
        std::string const fullName = testCase.dimension + "/" + testCase.name;
        bool const selected = only.empty() || std::any_of(only.begin(), only.end(), [&](std::string const& text)
        {
            return fullName.find(text) != std::string::npos;
        });

        if (!selected)
            continue;

        if (vm.count("list"))
        {
            std::cout << fullName << std::endl;
            continue;
        }

        for (auto const& [type, buffer] : bufferTypes)
        {
            for (int arraySize : arraySizes)
            {
                for (auto const& setup : testCase.setups)
                {
                    bool const gridSelected = grids.empty()
                        || std::find(grids.begin(), grids.end(), setup.grid) != grids.end();
                    if (setup.nodes <= maxNodes && gridSelected)
                        jobs.push_back({ &testCase, &setup, type, buffer, arraySize, { } });
                }
            }
        }
    }

    if (vm.count("list"))
        return 0;

    std::ofstream str(output);
    if (!str.is_open())
    {
        std::cerr << "Failed to open file '" << output << "'" << std::endl;
        return 1;
    }

    // the measurements are independent, every job has own buffer, grid and generator
    std::atomic<std::size_t> next{0};
    std::atomic<std::size_t> finished{0};
    std::mutex printMutex;
    auto worker = [&]()
    {
        while (true)
        {
            std::size_t const index = next++;
            if (index >= jobs.size())
                break;

            Job& job = jobs[index];
            std::string error;
            try
            {
                job.stats = job.setup->run(job.arraySize, job.type, samples);
            }
            catch (std::exception const& e)
            {
                job.failed = true;
                error = e.what();
            }

            std::size_t const done = ++finished;
            std::lock_guard<std::mutex> lock(printMutex);
            std::cout << "[" << done << "/" << jobs.size() << "] " << job.testCase->dimension << "/" << job.testCase->name
                      << " " << job.buffer << " array " << job.arraySize << " grid " << job.setup->grid;
            if (job.failed)
                std::cout << ": FAILED, " << error << std::endl;
            else
                std::cout << ": mean skip " << job.stats.mean << std::endl;
        }
    };

    std::vector<std::thread> pool;
    for (uint32_t i = 0; i < std::min<std::size_t>(threads, jobs.size()); i++)
        pool.emplace_back(worker);
    for (auto& thread : pool)
        thread.join();

    str << "dimension,distribution,buffer,array_size,grid,nodes,samples,mean_skip,min_skip,max_skip,stddev_skip,acceptance\n";
    str << std::setprecision(9);
    for (auto const& job : jobs)
    {
        // failed jobs have no row
        if (job.failed)
            continue;

        str << job.testCase->dimension << "," << job.testCase->name << "," << job.buffer << "," << job.arraySize << ","
            << job.setup->grid << "," << job.setup->nodes << "," << samples << ","
            << job.stats.mean << "," << job.stats.min << "," << job.stats.max << "," << job.stats.stddev << ","
            << 1.0 / (1.0 + job.stats.mean) << "\n";
    }
    str.close();

    std::cout << "Written " << jobs.size() << " rows to " << output << std::endl;
    return 0;
}
