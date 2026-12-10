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

#include <is/grid.h>
#include <generators/lcg.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <shared/test_setup.h>
#include <shared/distributions_1d.h>
#include <shared/multi_distributions.h>
#include <boost/program_options/options_description.hpp>
#include <boost/program_options/parsers.hpp>
#include <boost/program_options/variables_map.hpp>
#include <fmt/core.h>

using namespace Importance;
namespace po = boost::program_options;

struct TestData
{
    uint64_t samples;
    std::string output;
    BufferType bufferType;
    Float error;
    // sampled sub intervals of samples
    std::vector<uint64_t> intervals;
    uint32_t iterations;
    // note that BUFFER_RS_BOX is limited to 4096 grid nodes in total
    uint32_t xNodes;
    uint32_t yNodes;
    uint32_t zNodes;
    uint32_t wNodes;
};

template<typename TGenerator, typename TDistribution, template<class> class TIDistribution, class... Args>
void test_distribution(TestData const& data, Args... args)
{
    std::stringstream ss;
    ss << __func__ << "<" << TypeName<TGenerator>::Get() << ", " << TypeName<TDistribution>::Get() << ", " <<
       TypeName<TIDistribution<TDistribution>>::Get() << ">";
    TDistribution distribution(args...);
    TestSetupUniversal<TGenerator, TDistribution, glm::vec4, Grid4D<Constants::defaultVectorSize>> const setup(&distribution,
                                                                                      ss.str(), data.output, data.samples,
                                                                                      data.bufferType, data.error,
                                                                                      data.xNodes, data.yNodes, data.zNodes, data.wNodes,
                                                                                      distribution.getMin(), distribution.getMax());

    std::random_device rd;
    std::mt19937 generator(rd());
    std::uniform_real_distribution<Float> uni_dis;

    for (std::size_t int_id = 0; int_id < data.intervals.size(); ++int_id)
    {
        auto const interval = data.intervals[int_id];
        if (interval > data.samples)
            continue;

        for (uint32_t iter = 1; iter < data.iterations + 1; iter++)
        {
            // reset state and seq. id, every sub interval starts at a random offset of the sequence
            // in the same manner as in 1D tests
            uint32_t seq_id = 0;
            setup.gen->reset();

            auto maxOffset = data.samples - interval;
            auto offset = static_cast<uint32_t>(uni_dis(generator) * (Float)maxOffset);
            if (offset > 0)
            {
                // skip to offset -> strides + samples, each of them consumes 4 random numbers
                auto skips = setup.buffer->getSkipsUpToIndex(offset);
                setup.gen->skipN(4 * (skips + offset));
                seq_id = offset;
            }

            std::string const s = fmt::format(fmt::runtime(data.output), int_id + 1, iter);
            std::ofstream str(s);
            // single precision floats need 9 significant digits to be stored without loss
            str << std::setprecision(9);
            std::cout << s << std::endl;
            std::cout << "offset: " << offset << " out of " << maxOffset << ", interval: " << interval
                      << ", max seq id: " << data.samples - 1 << std::endl << std::endl;
            for (uint64_t j = 0; j < interval; ++j)
            {
                glm::vec4 const sample = setup.buffer->sample4D(seq_id, setup.gen, distribution.getRange(), distribution.getMin());
                str << sample.x << ", " << sample.y << ", " << sample.z << ", " << sample.w << "\n";
            }
            str.close();
        }
    }

    std::string const chainFile = fmt::format(fmt::runtime(data.output), 0, 0);
    setup.dumpBufferSequence(chainFile, false, data.bufferType == Importance::BUFFER_RS_BOX);
}

int main(int argc, char** argv)
{
    uint32_t iterations = 1;
    BufferType bufferType = BUFFER_RS;
    std::string testName = "rsdef";
    Float error = 0.05f;

    std::vector<uint64_t> const pre_defined_samples = { 100, 500, 1000, 1500, 2000, 2500, 5000,
                                                        7500, 10000, 12500, 15000, 25000, 50000,
                                                        75000, 100000, 250000, 500000,
                                                        750000, 1000000, 1250000, 1500000, 2000000 };

    // sub intervals longer than the number of samples are skipped
    uint64_t samples = *std::max_element(pre_defined_samples.begin(), pre_defined_samples.end());

    std::string dataDir = defaultDataDirectory();

    po::options_description desc("Allowed options");
    desc.add_options()
        ("data-dir,d", po::value<std::string>(&dataDir),
         "Directory of the output data files (default: $IMPORTANCE_DATA_DIR, or ./data)")
        ("samples,s", po::value<uint64_t>(&samples)->implicit_value(200000), "Number of samples per test")
        ("iter,i", po::value<uint32_t>(&iterations)->implicit_value(1), "Number of iterations per test")
        ("error,e", po::value<Float>(&error)->implicit_value(0.05f), "Accept samples with error")
        ("advanced,a", "Enables advanced buffer")
        ("box,b", "Enables RS box buffer")
        ("pav,p", "Enables 2nd variant of RS box buffer");

    po::variables_map vm;
    po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
    po::notify(vm);

    // prefix of all the data files
    std::string const dataPrefix = prepareDataDirectory(dataDir);

    if (vm.count("advanced"))
    {
        bufferType = BUFFER_RS_ADV;
        testName = "rsadv";
    }
    else if (vm.count("box"))
    {
        bufferType = BUFFER_RS_BOX;
        testName = "rsbox";
    }
    else if (vm.count("pav"))
    {
        bufferType = BUFFER_RS_BOX_PAV;
        testName = "rspav";
    }

    // the output files are named in the same manner as in 1D tests,
    // i.e. <data dir>/test-<buffer>-<name>-<interval id>-<iteration>.data

    std::array<Float, 6> const roNormal = { 0.5f, -0.3f, 0.2f, 0.1f, 0.4f, -0.2f };
    test_distribution<FastLCG, NormalDistribution4D, INormalDistribution4D>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-4d-normal-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 8, .yNodes = 8, .zNodes = 8, .wNodes = 8 },
        glm::vec4(0.3f, -0.2f, 0.5f, 0.0f), glm::vec4(1.0f, 0.6f, 0.8f, 0.7f), roNormal,
        glm::vec4(-4, -4, -4, -4), glm::vec4(4, 4, 4, 4));

    // Gaussian mixture model
    std::vector<glm::vec4> const mu = {
        glm::vec4(0, 0, 0, 0),
        glm::vec4(-2, -2, 1, 2),
        glm::vec4(0.5f, 2.0f, -1.5f, -1.0f),
        glm::vec4(2, -1, 2, -2)
    };
    std::vector<glm::vec4> const si = {
        glm::vec4(1.0f, 1.0f, 1.0f, 1.0f),
        glm::vec4(0.5f, 0.5f, 0.5f, 0.5f),
        glm::vec4(1.0f, 0.5f, 0.7f, 0.8f),
        glm::vec4(0.6f, 0.9f, 0.5f, 0.7f)
    };
    std::vector<std::array<Float, 6>> const ro = {
        { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
        { 0.1f, 0.0f, 0.0f, 0.0f, 0.2f, 0.0f },
        { -0.5f, 0.2f, 0.1f, 0.0f, 0.3f, -0.2f },
        { 0.3f, -0.4f, 0.2f, 0.1f, 0.0f, 0.2f }
    };
    std::vector<Float> const mix = { 0.4f, 0.2f, 0.25f, 0.15f };
    test_distribution<FastLCG, GaussianMixtureModel4D, IGaussianMixtureModel4D>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-4d-gmm-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 8, .yNodes = 8, .zNodes = 8, .wNodes = 8 },
        mu, si, ro, mix, glm::vec4(-5, -5, -5, -5), glm::vec4(5, 5, 5, 5));

    // product of independent 1D distributions, the domain is given by the marginals
    ProductDistribution4D::Marginals const marginals = {
        std::make_shared<GumbelDistribution>(0.0f, 1.0f, -3.0f, 8.0f),
        std::make_shared<LaplaceDistribution>(0.5f, 0.7f, -5.0f, 5.0f),
        std::make_shared<WeibullDistribution>(1.0f, 1.5f, 0.0f, 4.0f),
        std::make_shared<CauchyDistribution>(0.0f, 0.5f, -6.0f, 6.0f)
    };
    test_distribution<FastLCG, ProductDistribution4D, IProductDistribution4D>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-4d-product-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 8, .yNodes = 8, .zNodes = 8, .wNodes = 8 },
        marginals);

    test_distribution<FastLCG, RosenbrockDistribution4D, IRosenbrockDistribution4D>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-4d-rosenbrock-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 8, .yNodes = 8, .zNodes = 8, .wNodes = 8 },
        100.0f, 20.0f, glm::vec4(-2, -1, -1, -1), glm::vec4(2, 3, 5, 9));

    test_distribution<FastLCG, SphericalShellDistribution4D, ISphericalShellDistribution4D>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-4d-shell-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 8, .yNodes = 8, .zNodes = 8, .wNodes = 8 },
        glm::vec4(0, 0, 0, 0), 2.0f, 0.1f, glm::vec4(-3, -3, -3, -3), glm::vec4(3, 3, 3, 3));

    return 0;
}
