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
};

template<typename TGenerator, typename TDistribution, template<class> class TIDistribution, class... Args>
void test_distribution(TestData const& data, Args... args)
{
    std::stringstream ss;
    ss << __func__ << "<" << TypeName<TGenerator>::Get() << ", " << TypeName<TDistribution>::Get() << ", " <<
       TypeName<TIDistribution<TDistribution>>::Get() << ">";
    TDistribution distribution(args...);
    TestSetupUniversal<TGenerator, TDistribution, glm::vec3, Grid3D<Constants::defaultVectorSize>> const setup(&distribution,
                                                                                      ss.str(), data.output, data.samples,
                                                                                      data.bufferType, data.error,
                                                                                      data.xNodes, data.yNodes, data.zNodes,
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
                // skip to offset -> strides + samples, each of them consumes 3 random numbers
                auto skips = setup.buffer->getSkipsUpToIndex(offset);
                setup.gen->skipN(3 * (skips + offset));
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
                glm::vec3 const sample = setup.buffer->sample3D(seq_id, setup.gen, distribution.getRange(), distribution.getMin());
                str << sample.x << ", " << sample.y << ", " << sample.z << "\n";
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
    BufferType bufferType = Importance::BUFFER_RS;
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

    test_distribution<FastLCG, TrivariateNormalDistribution, ITrivariateNormalDistribution>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-3d-trivariatenormal-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 16, .yNodes = 16, .zNodes = 16 },
        glm::vec3(0.3f, -0.2f, 0.5f), glm::vec3(1.0f, 0.5f, 0.8f), glm::vec3(0.6f, -0.3f, 0.2f),
        glm::vec3(-4, -4, -4), glm::vec3(4, 4, 4));

    // Gaussian mixture model
    std::vector<glm::vec3> const mu = {
        glm::vec3(0, 0, 0),
        glm::vec3(-2, -2, 1),
        glm::vec3(0.5f, 2.0f, -1.5f),
        glm::vec3(2, -1, 2)
    };
    std::vector<glm::vec3> const si = {
        glm::vec3(1.0f, 1.0f, 1.0f),
        glm::vec3(0.5f, 0.5f, 0.5f),
        glm::vec3(1.0f, 0.5f, 0.7f),
        glm::vec3(0.6f, 0.9f, 0.4f)
    };
    std::vector<glm::vec3> const ro = {
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(0.1f, 0.0f, 0.0f),
        glm::vec3(-0.5f, 0.2f, 0.1f),
        glm::vec3(0.3f, -0.4f, 0.2f)
    };
    std::vector<Float> const mix = { 0.4f, 0.2f, 0.25f, 0.15f };
    test_distribution<FastLCG, GaussianMixtureModel3D, IGaussianMixtureModel3D>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-3d-gmm-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 16, .yNodes = 16, .zNodes = 16 },
        mu, si, ro, mix, glm::vec3(-5, -5, -5), glm::vec3(5, 5, 5));

    test_distribution<FastLCG, TrivariateCauchyDistribution, ITrivariateCauchyDistribution>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-3d-cauchy-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 16, .yNodes = 16, .zNodes = 16 },
        glm::vec3(0.5f, 0.0f, -0.5f), glm::vec3(0.5f, 1.0f, 0.7f), glm::vec3(-10, -10, -10), glm::vec3(10, 10, 10));

    test_distribution<FastLCG, SphericalShellDistribution, ISphericalShellDistribution>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-3d-shell-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 16, .yNodes = 16, .zNodes = 16 },
        glm::vec3(0, 0, 0), 2.0f, 0.1f, glm::vec3(-3, -3, -3), glm::vec3(3, 3, 3));

    test_distribution<FastLCG, HelixDistribution, IHelixDistribution>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-3d-helix-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 16, .yNodes = 16, .zNodes = 16 },
        glm::vec3(0, 0, 0), 2.0f, 2.0f, 3.0f, 0.1f, glm::vec3(-3, -3, -4), glm::vec3(3, 3, 4));

    test_distribution<FastLCG, RosenbrockDistribution, IRosenbrockDistribution>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-3d-rosenbrock-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 16, .yNodes = 16, .zNodes = 16 },
        100.0f, 20.0f, glm::vec3(-2, -1, -1), glm::vec3(2, 3, 5));

    test_distribution<FastLCG, DirichletDistribution, IDirichletDistribution>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-3d-dirichlet-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 16, .yNodes = 16, .zNodes = 16 },
        std::array<Float, 4>{ 2.0f, 3.0f, 4.0f, 5.0f }, glm::vec3(0, 0, 0), glm::vec3(1, 1, 1));

    return 0;
}
