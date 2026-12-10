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

#include <is/grid.h>
#include <generators/lcg.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <shared/test_setup.h>
#include <shared/distributions_2d.h>
#include <shared/mixture_distributions.h>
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
    uint32_t xNodes;
    uint32_t yNodes;
};

template<typename TGenerator, typename TDistribution, template<class> class TIDistribution, class... Args>
void test_distribution(TestData const& data, Args... args)
{
    std::stringstream ss;
    ss << __func__ << "<" << TypeName<TGenerator>::Get() << ", " << TypeName<TDistribution>::Get() << ", " <<
       TypeName<TIDistribution<TDistribution>>::Get() << ">";
    TDistribution distribution(args...);
    TestSetupUniversal<TGenerator, TDistribution, glm::vec2, Grid2D<Constants::defaultVectorSize>> const setup(&distribution,
                                                                                      ss.str(), data.output, data.samples,
                                                                                      data.bufferType, data.error,
                                                                                      data.xNodes, data.yNodes,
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
                // skip to offset -> strides + samples, each of them consumes 2 random numbers
                auto skips = setup.buffer->getSkipsUpToIndex(offset);
                setup.gen->skipN(2 * (skips + offset));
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
                glm::vec2 const sample = setup.buffer->sample2D(seq_id, setup.gen, distribution.getRange(), distribution.getMin());
                str << sample.x << ", " << sample.y << "\n";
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
        bufferType = Importance::BUFFER_RS_ADV;
        testName = "rsadv";
    }
    else if (vm.count("box"))
    {
        bufferType = Importance::BUFFER_RS_BOX;
        testName = "rsbox";
    }
    else if (vm.count("pav"))
    {
        bufferType = Importance::BUFFER_RS_BOX_PAV;
        testName = "rspav";
    }

    // the output files are named in the same manner as in 1D tests,
    // i.e. <data dir>/test-<buffer>-<name>-<interval id>-<iteration>.data

    test_distribution<FastLCG, BivariateNormalDistribution, IBivariateNormalDistribution>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-2d-bivariatenormal-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 10, .yNodes = 10 },
        glm::vec2(0, 0), glm::vec2(1, 1), 0.5f, glm::vec2(-15, -15), glm::vec2(15, 15));

    test_distribution<FastLCG, HatDistribution, IHatDistribution>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-2d-hat-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 10, .yNodes = 10 },
        glm::vec2(-3, -3), glm::vec2(3, 3));

    test_distribution<FastLCG, HurjunDistribution, IHurjunDistribution>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-2d-hurjun-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 25, .yNodes = 25 },
        glm::vec2(0, 0), glm::vec2(2, 1));

    // 2D mixture distributions

    // Gaussian mixture model
    std::vector<glm::vec2> const mu = {
        glm::vec2(0, 0),
        glm::vec2(-3, -3),
        glm::vec2(0.5, 2.0),
        glm::vec2(-1, -3),
        glm::vec2(3, 0)
    };
    std::vector<glm::vec2> const si = {
        glm::vec2(1.5f, 1.5f),
        glm::vec2(0.5, 0.5),
        glm::vec2(1, 0.5),
        glm::vec2(1, 0.95),
        glm::vec2(1, 1)
    };
    std::vector<Float> const ro = { 0.0f, 0.1f, -0.5f, 0.3f, 0.6f };
    std::vector<Float> const mix = { 0.45f, 0.2f, 0.2f, 0.05f, 0.1f };
    test_distribution<FastLCG, GaussianMixtureModel, IGaussianMixtureModel>({
        .samples = samples,
        .output = dataPrefix + "test-" + testName + "-2d-gmm-{}-{}.data",
        .bufferType = bufferType, .error = error,
        .intervals = pre_defined_samples, .iterations = iterations, .xNodes = 30, .yNodes = 30 },
        mu, si, ro, mix, glm::vec2(-5, -5), glm::vec2(5, 5));

    return 0;
}