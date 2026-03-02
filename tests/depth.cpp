/**
 * Copyright (C) 2024 by Michal Vlnas <ivlnas@fit.vutbr.cz>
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

#include <fstream>
#include <is/ibuffer.h>
#include <generators/lcg.h>
#include <map>
#include <shared/api.h>
#include <shared/distributions_2d.h>

using namespace Importance;

int main(int argc, char** argv)
{
    if (argc < 3)
        return 1;

    std::string const depthMapName = "../resources/depth/0002.hdr";
    std::string const output = depthMapName + "-out.ppm";

    IEnvironmentMap<FastLCG> map(depthMapName, glm::vec2(0, 0), glm::vec2(420, 560), true);
    map.setDepthOfField(std::stof(argv[2]));

    int const generate = std::stoi(argv[1]);
    int const samples = std::stoi(argv[1]);
    constexpr glm::vec3 blue(0.0f, 0.2f, 1.0f);

    auto buffer = new RSWrappedGridBuffer<EnvironmentMap, FastLCG, glm::vec2, Grid2D<Constants::defaultVectorSize>>(50, 50, map.getMax(), map.getMin());
    auto gen = new FastLCG();
    std::cout << "Grid ready ..\n";

    InputData inputData = { };
    buffer->filterUniversal(generate, &map, gen, inputData);
    gen->reset();

    std::cout << "Filtering done ..\n";

    std::vector<glm::vec2> points;
    std::vector<glm::vec3> colors;
    std::ofstream str_default("depthmap.data");
    for (int i = 0; i < samples; i++)
    {
        auto sample = map.sample(buffer, gen);
        points.push_back(sample);
        auto color = blue;
        colors.push_back(color);

        str_default << sample.x << ", " << -sample.y << "\n";
    }
    str_default.close();
    gen->reset();

    map.store(output, points, colors);

    return 0;
}