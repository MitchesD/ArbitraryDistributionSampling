/*
 * Copyright (C) 2012, Tomas Davidovic (http://www.davidovic.cz)
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom
 * the Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
 * DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
 * OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * (The above is MIT License: http://en.wikipedia.org/wiki/MIT_License)
 */

#include <vector>
#include <time.h>
#include <smallvcm/math.h>
#include <smallvcm/ray.h>
#include <smallvcm/geometry.h>
#include <smallvcm/camera.h>
#include <smallvcm/framebuffer.h>
#include <smallvcm/scene.h>
#include <smallvcm/eyelight.h>
#include <smallvcm/pathtracer.h>
#include <smallvcm/bsdf.h>
#include <smallvcm/vertexcm.h>
#include <smallvcm/config.hxx>

#include <is/ibuffer.h>
#include <is/grid.h>
#include <shared/distributions_2d.h>

#ifndef NO_OMP
#include <omp.h>
#endif
#include <string>
#include <set>
#include <sstream>
#include <iomanip>

//////////////////////////////////////////////////////////////////////////
// The main rendering function, renders what is in aConfig

float render(
    const Config &aConfig,
    std::string const& outPrefix,
    int *oUsedIterations = NULL)
{
    // Set number of used threads
#ifndef NO_OMP
    omp_set_num_threads(aConfig.mNumThreads);
#endif

    int generate = aConfig.mScene->mCamera.mResolution.x * aConfig.mScene->mCamera.mResolution.y * aConfig.mFocusesSamples;
    std::cout << "Generating " << generate << " additional samples .." << std::endl;
    // generate offsets for each thread
    int samples_per_thread = generate / aConfig.mNumThreads;
    std::cout << "Samples per thread: " << samples_per_thread << std::endl;
    std::cout << "Sum: " << samples_per_thread * aConfig.mNumThreads << std::endl;
    // add to last thread
    int remaining = generate - samples_per_thread * aConfig.mNumThreads;
    std::cout << "Diff: " << remaining << std::endl;

    if (aConfig.mDepthFocus)
        std::cout << "Depth focus enabled ..\n";

    // Create 1 renderer per thread
    typedef AbstractRenderer* AbstractRendererPtr;
    AbstractRendererPtr *renderers;
    renderers = new AbstractRendererPtr[aConfig.mNumThreads];

    for (int i = 0; i < aConfig.mNumThreads; i++)
    {
        renderers[i] = CreateRenderer(aConfig, aConfig.mBaseSeed + i);
        renderers[i]->mMaxPathLength = aConfig.mMaxPathLength;
        renderers[i]->mMinPathLength = aConfig.mMinPathLength;
    }

    std::vector<float> depthMap = renderers[0]->CreateDepthMap();

    Importance::IEnvironmentMap<Importance::FastLCG> map(depthMap,
                                                         aConfig.mScene->mCamera.mResolution.x,
                                                         aConfig.mScene->mCamera.mResolution.y,
                                                         glm::vec2(0,0),
                                                         glm::vec2(aConfig.mScene->mCamera.mResolution.x, aConfig.mScene->mCamera.mResolution.y));
    map.setDepthOfField(aConfig.mFocusDistance);
    //auto buffer = new Importance::RSWrappedGridBuffer<Importance::EnvironmentMap, Importance::FastLCG, glm::vec2,
    //        Importance::Grid2D<Importance::Constants::defaultVectorSize>>(90, 90, map.getMax(), map.getMin());
    auto gen = new Importance::FastLCG();

    // create vector of generators with the same seed
    std::vector<Importance::FastLCG*> gens;
    for (int i = 0; i < aConfig.mNumThreads; i++)
        gens.push_back(new Importance::FastLCG());

    Importance::InputData inputData = { };
    std::vector<Importance::IEnvironmentMap<Importance::FastLCG>*> maps;
    /*if (aConfig.mDepthFocus)
    {
        buffer->filterUniversal(generate, &map, gen, inputData);
        gen->reset();

        for (int i = 0; i < aConfig.mNumThreads; i++)
        {
            auto offset = i * samples_per_thread;
            auto skips = buffer->getSkipsUpToIndex(offset);
            gen->skipN(2 * skips + 2 * offset); // 2D - 2x skips + 2x samples (offset = number of samples)

            auto gen_state = gen->get_state();

            gens[i]->set_state(gen_state);
            maps.push_back(new Importance::IEnvironmentMap<Importance::FastLCG>(glm::vec2(0, 0),
                        glm::vec2(aConfig.mScene->mCamera.mResolution.x,
                             aConfig.mScene->mCamera.mResolution.y),
                             offset));

            gen->reset();
        }
    }*/

    auto pixels = map.getPixels();
    float focus_sum = std::accumulate(pixels.begin(), pixels.end(), 0.0f);
    float tp = float(generate) / focus_sum;
    int total = 0;
    for (auto& pixel : pixels)
    {
        //if (pixel <= 0.0f)
        //    continue;
        float spp = pixel * tp;
        total += (int)std::round(spp);
        pixel = spp;
    }
    std::cout << "Total vs generate : " << total << " vs " << generate << std::endl;
    std::cout << "Total per thread: " << total / aConfig.mNumThreads << std::endl;

    if (aConfig.mDepthMapPrint)
    {
        std::vector<glm::vec2> points;
        std::vector<glm::vec3> colors;
        /*std::ofstream str_default("envmap.data");
        for (int i = 0; i < aConfig.mNumThreads; i++)
        {
            for (int j = 0; j < samples_per_thread; j++)
            {
                auto sample = maps[i]->sample(buffer, gens[i]);
                points.push_back(sample);
                glm::vec3 color = glm::vec3(0.0f, 0.2f, 1.0f);
                colors.push_back(color);

                str_default << sample.x << ", " << -sample.y << "\n";
            }
        }
        str_default.close();*/
        std::uniform_real_distribution<float> uni_dis(0.0f, 1.0f);
        std::mt19937 rng(std::random_device{}());
        float maxPixel = *std::max_element(pixels.begin(), pixels.end());
        for (int i = 0; i < aConfig.mScene->mCamera.mResolution.x; i++)
        {
            for (int j = 0; j < aConfig.mScene->mCamera.mResolution.y; j++)
            {
                int numberOfSamples = (int) std::round(pixels[i + j * aConfig.mScene->mCamera.mResolution.x]);
                for (int k = 0; k < numberOfSamples; k++)
                {
                    auto sample = glm::vec2(i + uni_dis(rng), j + uni_dis(rng));
                    points.push_back(sample);
                    glm::vec3 color = glm::vec3(0.0f, 0.2f, numberOfSamples / maxPixel);
                    colors.push_back(color);
                }
            }
        }
        gen->reset();

        map.store(outPrefix + "depth.ppm", points, colors);
        return 0;
    }

    clock_t startT = clock();
    int iter = 0;

    // Rendering loop, when we have any time limit, use time-based loop,
    // otherwise go with required iterations
    if (aConfig.mMaxTime > 0)
    {
        // Time based loop
#pragma omp parallel
        while(clock() < startT + aConfig.mMaxTime*CLOCKS_PER_SEC)
        {
#ifndef NO_OMP
            int threadId = omp_get_thread_num();
#else
            int threadId = 0;
#endif
            renderers[threadId]->RunIteration(iter);

#pragma omp atomic
            iter++; // counts number of iterations
        }
    }
    else
    {
        // Iterations based loop
#pragma omp parallel for
        for(iter=0; iter < aConfig.mIterations; iter++)
        {
#ifndef NO_OMP
            int threadId = omp_get_thread_num();
#else
            int threadId = 0;
#endif
            renderers[threadId]->RunIteration(iter);
        }

        if (aConfig.mDepthFocus)
        {
            std::cout << "Rendering focused samples ..\n";
            /*std::vector<std::thread> threads;
            for (int i = 0; i < aConfig.mNumThreads; i++)
            {
                threads.emplace_back([i, maps, gens, buffer, renderers, samples_per_thread](){
                    for (int j = 0; j < samples_per_thread; j++)
                    {
                        auto sample = maps[i]->sample(buffer, gens[i]);
                        auto sampleVcm = Vec2f(sample.x, sample.y);
                        renderers[i]->RenderSample(sampleVcm);
                    }
                });
            }

            for (auto& t : threads)
                t.join();*/

            // compute number of pixels per thread with respect to number of samples
            int spt = total / aConfig.mNumThreads;
            std::vector<int> pixel_offset_per_thread_idx(aConfig.mNumThreads, 0);
            int local_offset = 0;
            for (int i = 0; i < aConfig.mNumThreads; i++)
            {
                int sum = 0;
                for (; local_offset < pixels.size(); local_offset++)
                {
                    int numberOfSamples = (int) std::round(pixels[local_offset]);
                    sum += numberOfSamples;
                    if (sum >= spt)
                        break;
                }
                pixel_offset_per_thread_idx[i] = local_offset;
            }

            std::vector<std::thread> threads;
            for (int i = 0; i < aConfig.mNumThreads; i++)
            {
                int start = i == 0 ? 0 : pixel_offset_per_thread_idx[i - 1];
                int end = pixel_offset_per_thread_idx[i];
                std::cout << "Thread #" << i << " start: " << start << " end: " << end << std::endl;

                threads.emplace_back([renderers, aConfig, i, pixels, start, end](){
                    std::uniform_real_distribution<float> uni_dis(0.0f, 1.0f);
                    std::mt19937 rng(std::random_device{}());
                    for (int offset = start; offset < end; offset++)
                    {
                        int numberOfSamples = (int) std::round(pixels[offset]);
                        for (int j = 0; j < numberOfSamples; j++)
                        {
                            float x = offset % aConfig.mResolution.x + uni_dis(rng);
                            float y = offset / aConfig.mResolution.x + uni_dis(rng);
                            auto sample = glm::vec2(x, y);
                            auto sampleVcm = Vec2f(sample.x, sample.y);
                            renderers[i]->RenderSample(sampleVcm);
                        }
                    }
                });
            }

            for (auto& t : threads)
                t.join();
        }
    }

    clock_t endT = clock();

    if(oUsedIterations)
        *oUsedIterations = iter+1;

    // Accumulate from all renderers into a common framebuffer
    int usedRenderers = 0;

    // With very low number of iterations and high number of threads
    // not all created renderers had to have been used.
    // Those must not participate in accumulation.
    for(int i=0; i<aConfig.mNumThreads; i++)
    {
        if(!renderers[i]->WasUsed())
            continue;

        if(usedRenderers == 0)
        {
            renderers[i]->GetFramebuffer(*aConfig.mFramebuffer, aConfig.mDepthFocus);
        }
        else
        {
            Framebuffer tmp;
            renderers[i]->GetFramebuffer(tmp, aConfig.mDepthFocus);
            aConfig.mFramebuffer->Add(tmp);
        }

        usedRenderers++;
    }

    // TODO: toto nesedi v pripade jeden renderer ma vic samplu nez ostatni - aspon myslim
    // Scale framebuffer by the number of used renderers
    //aConfig.mFramebuffer->Scale(1.f / usedRenderers);
    aConfig.mFramebuffer->ScaleDepth(0);

    // Clean up renderers
    for(int i=0; i<aConfig.mNumThreads; i++)
        delete renderers[i];

    delete [] renderers;
    delete gen;
    //delete buffer;
    for (auto m : maps)
        delete m;
    for (auto g : gens)
        delete g;

    return float(endT - startT) / CLOCKS_PER_SEC;
}

//////////////////////////////////////////////////////////////////////////
// Main

int main(int argc, const char *argv[])
{
    // Warns when not using C++11 Mersenne Twister
    PrintRngWarning();

    // Setups config based on command line
    Config config;
    ParseCommandline(argc, argv, config);

    // If number of threads is invalid, set 1 thread per processor
    if(config.mNumThreads <= 0)
#ifndef NO_OMP
        config.mNumThreads = std::max(1, omp_get_num_procs());
#else
        config.mNumThreads = 1;
#endif

    // When some error has been encountered, exits
    if (!config.mScene)
        return 1;

    //int i = 0;
    for (int i = 0; i < config.mScene->mCameras.size(); i++)
    {
        // Sets up framebuffer and number of threads
        Framebuffer fbuffer;
        config.mFramebuffer = &fbuffer;
        std::stringstream outputStr;
        outputStr << std::setfill('0') << std::setw(2) << i;
        auto output = outputStr.str() + "_"  + config.mOutputName;
        std::cout << "Output: " << output << std::endl;

        // Prints what we are doing
        std::cout << "Camera #" << i << std::endl;
        std::cout << "Scene: " << config.mScene->mSceneName << std::endl;
        if (config.mMaxTime > 0)
            std::cout << "Target: " << config.mMaxTime << " seconds render time\n";
        else
            std::cout << "Target: " << config.mIterations << " iteration(s)\n";

        // Renders the image
        std::cout << "Running: " << config.GetName(config.mAlgorithm) << " ...\n";
        config.mScene->SetActiveCamera(i);
        float time = render(config, outputStr.str() + "_");
        std::cout << "Done in " << time << " s\n";

        if (config.mDepthMapPrint)
            continue;

        // Saves the image
        std::string extension = output.substr(output.length() - 3, 3);

        if (extension == "bmp")
            fbuffer.SaveBMP(output.c_str(), 2.2f /*gamma*/);
        else if (extension == "hdr")
            fbuffer.SaveHDR(output.c_str());
        else
            std::cout << "Used unknown extension: " << extension << std::endl;
    }

    // Scene cleanup
    delete config.mScene;

    return 0;
}
