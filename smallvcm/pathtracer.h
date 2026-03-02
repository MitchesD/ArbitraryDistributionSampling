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

#ifndef __PATHTRACER_HXX__
#define __PATHTRACER_HXX__

#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include "renderer.h"
#include "bsdf.h"
#include "rng.h"

class PathTracer : public AbstractRenderer
{
public:

    PathTracer(
        const Scene& aScene,
        int aSeed = 1234
    ) :
        AbstractRenderer(aScene), mRng(aSeed)
    {}

    std::vector<float> CreateDepthMap() override
    {
        std::vector<float> depthMap(mScene.mCamera.mResolution.x * mScene.mCamera.mResolution.y, 0.f);

        const int resX = int(mScene.mCamera.mResolution.x);
        const int resY = int(mScene.mCamera.mResolution.y);

        for (int pixID = 0; pixID < resX * resY; pixID++)
        {
            const int x = pixID % resX;
            const int y = pixID / resX;

            const Vec2f sample = Vec2f(float(x), float(y)) + mRng.GetVec2f();

            Ray ray = mScene.mCamera.GenerateRay(sample);
            Isect isect;
            isect.dist = 1e36f;

            if (!mScene.Intersect(ray, isect))
            {
                depthMap[pixID] = -1.0f;
            }
            else
            {
                Vec3f h = ray.org + ray.dir * isect.dist;
                isect.dist += EPS_RAY;
                // perpendicular distance to camera
                Vec3f cn = mScene.mCamera.mForward;
                //float distance = Dot(cn, h);

                float d1 = std::abs(Dot(mScene.mCamera.mForward, mScene.mCamera.mPosition));
                float d2 = cn.x * h.x + cn.y * h.y + cn.z * h.z + d1;

                depthMap[pixID] = std::abs(d2);
                //std::cout << "Depth: " << depthMap[pixID] << " " << isect.dist << " " << dist << " " << d2 << std::endl;
            }
        }

        float maxDepth = *std::ranges::max_element(depthMap);
        for (float& d : depthMap)
        {
            if (d < 0.0f)
                d = std::numeric_limits<float>::max();
            else
                d /= maxDepth;
        }

        return depthMap;
    }

    void RenderSample(Vec2f const& sample) override
    {
        const int   lightCount    = mScene.GetLightCount();
        const float lightPickProb = 1.f / lightCount;

        // generate ray
        Ray ray = mScene.mCamera.GenerateRay(sample);
        Isect isect;
        isect.dist = 1e36f;

        Vec3f pathWeight(1.f);
        Vec3f color(0.f);
        uint  pathLength   = 1;
        bool  lastSpecular = true;
        float lastPdfW     = 1;

        for(;; ++pathLength)
        {
            if(!mScene.Intersect(ray, isect))
            {
                if(pathLength < mMinPathLength)
                    break;

                const BackgroundLight* background = mScene.GetBackground();
                if(!background)
                    break;
                // For background we cheat with the A/W suffixes,
                // and GetRadiance actually returns W instead of A
                float directPdfW;
                Vec3f contrib = background->GetRadiance(mScene.mSceneSphere,
                                                        ray.dir, Vec3f(0), &directPdfW);
                if(contrib.IsZero())
                    break;

                float misWeight = 1.f;
                if(pathLength > 1 && !lastSpecular)
                {
                    misWeight = Mis2(lastPdfW, directPdfW * lightPickProb);
                }

                color += pathWeight * misWeight * contrib;
                break;
            }

            Vec3f hitPoint = ray.org + ray.dir * isect.dist;
            isect.dist += EPS_RAY;

            BSDF<false> bsdf(ray, isect, mScene);
            if(!bsdf.IsValid())
                break;

            // directly hit some light, lights do not reflect
            if(isect.lightID >= 0)
            {
                if(pathLength < mMinPathLength)
                    break;

                const AbstractLight *light = mScene.GetLightPtr(isect.lightID);
                float directPdfA;
                Vec3f contrib = light->GetRadiance(mScene.mSceneSphere,
                                                   ray.dir, hitPoint, &directPdfA);
                if(contrib.IsZero())
                    break;

                float misWeight = 1.f;
                if(pathLength > 1 && !lastSpecular)
                {
                    const float directPdfW = PdfAtoW(directPdfA, isect.dist,
                                                     bsdf.CosThetaFix());
                    misWeight = Mis2(lastPdfW, directPdfW * lightPickProb);
                }

                color += pathWeight * misWeight * contrib;
                break;
            }

            if (pathLength >= mMaxPathLength)
                break;

            if (bsdf.ContinuationProb() == 0)
                break;

            // next event estimation
            if(!bsdf.IsDelta() && pathLength + 1 >= mMinPathLength)
            {
                int lightID = int(mRng.GetFloat() * lightCount);
                const AbstractLight *light = mScene.GetLightPtr(lightID);

                Vec3f directionToLight;
                float distance, directPdfW;
                Vec3f radiance = light->Illuminate(mScene.mSceneSphere, hitPoint,
                                                   mRng.GetVec2f(), directionToLight, distance, directPdfW);

                if(!radiance.IsZero())
                {
                    float bsdfPdfW, cosThetaOut;
                    const Vec3f factor = bsdf.Evaluate(mScene,
                                                       directionToLight, cosThetaOut, &bsdfPdfW);

                    if(!factor.IsZero())
                    {
                        float weight = 1.f;
                        if(!light->IsDelta())
                        {
                            const float contProb = bsdf.ContinuationProb();
                            bsdfPdfW *= contProb;
                            weight = Mis2(directPdfW * lightPickProb, bsdfPdfW);
                        }

                        Vec3f contrib = (weight * cosThetaOut / (lightPickProb * directPdfW)) *
                                        (radiance * factor);

                        if(!mScene.Occluded(hitPoint, directionToLight, distance))
                        {
                            color += pathWeight * contrib;
                        }
                    }
                }
            }

            // continue random walk
            {
                Vec3f rndTriplet = mRng.GetVec3f();
                float pdf, cosThetaOut;
                uint  sampledEvent;

                Vec3f factor = bsdf.Sample(mScene, rndTriplet, ray.dir,
                                           pdf, cosThetaOut, &sampledEvent);

                if(factor.IsZero())
                    break;

                // Russian roulette
                const float contProb = bsdf.ContinuationProb();

                lastSpecular = (sampledEvent & BSDF<true>::kSpecular) != 0;
                lastPdfW     = pdf * contProb;

                if(contProb < 1.f)
                {
                    if(mRng.GetFloat() > contProb)
                    {
                        break;
                    }
                    pdf *= contProb;
                }

                pathWeight *= factor * (cosThetaOut / pdf);
                // We offset ray origin instead of setting tmin due to numeric
                // issues in ray-sphere intersection. The isect.dist has to be
                // extended by this EPS_RAY after hitpoint is determined
                ray.org    = hitPoint + EPS_RAY * ray.dir;
                ray.tmin   = 0.f;
                isect.dist = 1e36f;
            }
        }

        // increment pixel sample count
        mFramebuffer.AddColor(sample, color);

    }

    void RunIteration(int /*aIteration*/) override
    {
        // We sample lights uniformly
        const int   lightCount    = mScene.GetLightCount();
        const float lightPickProb = 1.f / lightCount;

        const int resX = int(mScene.mCamera.mResolution.x);
        const int resY = int(mScene.mCamera.mResolution.y);

        for(int pixID = 0; pixID < resX * resY; pixID++)
        {
            const int x = pixID % resX;
            const int y = pixID / resX;

            const Vec2f sample = Vec2f(float(x), float(y)) + mRng.GetVec2f();

            Ray   ray = mScene.mCamera.GenerateRay(sample);
            Isect isect;
            isect.dist = 1e36f;

            Vec3f pathWeight(1.f);
            Vec3f color(0.f);
            uint  pathLength   = 1;
            bool  lastSpecular = true;
            float lastPdfW     = 1;

            for(;; ++pathLength)
            {
                if(!mScene.Intersect(ray, isect))
                {
                    if(pathLength < mMinPathLength)
                        break;

                    const BackgroundLight* background = mScene.GetBackground();
                    if(!background)
                        break;
                    // For background we cheat with the A/W suffixes,
                    // and GetRadiance actually returns W instead of A
                    float directPdfW;
                    Vec3f contrib = background->GetRadiance(mScene.mSceneSphere,
                        ray.dir, Vec3f(0), &directPdfW);
                    if(contrib.IsZero())
                        break;

                    float misWeight = 1.f;
                    if(pathLength > 1 && !lastSpecular)
                    {
                        misWeight = Mis2(lastPdfW, directPdfW * lightPickProb);
                    }

                    color += pathWeight * misWeight * contrib;
                    break;
                }

                Vec3f hitPoint = ray.org + ray.dir * isect.dist;
                isect.dist += EPS_RAY;

                BSDF<false> bsdf(ray, isect, mScene);
                if(!bsdf.IsValid())
                    break;

                // directly hit some light, lights do not reflect
                if(isect.lightID >= 0)
                {
                    if(pathLength < mMinPathLength)
                        break;

                    const AbstractLight *light = mScene.GetLightPtr(isect.lightID);
                    float directPdfA;
                    Vec3f contrib = light->GetRadiance(mScene.mSceneSphere,
                        ray.dir, hitPoint, &directPdfA);
                    if(contrib.IsZero())
                        break;

                    float misWeight = 1.f;
                    if(pathLength > 1 && !lastSpecular)
                    {
                        const float directPdfW = PdfAtoW(directPdfA, isect.dist,
                            bsdf.CosThetaFix());
                        misWeight = Mis2(lastPdfW, directPdfW * lightPickProb);
                    }

                    color += pathWeight * misWeight * contrib;
                    break;
                }

                if(pathLength >= mMaxPathLength)
                    break;

                if(bsdf.ContinuationProb() == 0)
                    break;

                // next event estimation
                if(!bsdf.IsDelta() && pathLength + 1 >= mMinPathLength)
                {
                    int lightID = int(mRng.GetFloat() * lightCount);
                    const AbstractLight *light = mScene.GetLightPtr(lightID);

                    Vec3f directionToLight;
                    float distance, directPdfW;
                    Vec3f radiance = light->Illuminate(mScene.mSceneSphere, hitPoint,
                        mRng.GetVec2f(), directionToLight, distance, directPdfW);

                    if(!radiance.IsZero())
                    {
                        float bsdfPdfW, cosThetaOut;
                        const Vec3f factor = bsdf.Evaluate(mScene,
                            directionToLight, cosThetaOut, &bsdfPdfW);

                        if(!factor.IsZero())
                        {
                            float weight = 1.f;
                            if(!light->IsDelta())
                            {
                                const float contProb = bsdf.ContinuationProb();
                                bsdfPdfW *= contProb;
                                weight = Mis2(directPdfW * lightPickProb, bsdfPdfW);
                            }

                            Vec3f contrib = (weight * cosThetaOut / (lightPickProb * directPdfW)) *
                                (radiance * factor);

                            if(!mScene.Occluded(hitPoint, directionToLight, distance))
                            {
                                color += pathWeight * contrib;
                            }
                        }
                    }
                }

                // continue random walk
                {
                    Vec3f rndTriplet = mRng.GetVec3f();
                    float pdf, cosThetaOut;
                    uint  sampledEvent;

                    Vec3f factor = bsdf.Sample(mScene, rndTriplet, ray.dir,
                        pdf, cosThetaOut, &sampledEvent);

                    if(factor.IsZero())
                        break;

                    // Russian roulette
                    const float contProb = bsdf.ContinuationProb();

                    lastSpecular = (sampledEvent & BSDF<true>::kSpecular) != 0;
                    lastPdfW     = pdf * contProb;

                    if(contProb < 1.f)
                    {
                        if(mRng.GetFloat() > contProb)
                        {
                            break;
                        }
                        pdf *= contProb;
                    }

                    pathWeight *= factor * (cosThetaOut / pdf);
                    // We offset ray origin instead of setting tmin due to numeric
                    // issues in ray-sphere intersection. The isect.dist has to be
                    // extended by this EPS_RAY after hitpoint is determined
                    ray.org    = hitPoint + EPS_RAY * ray.dir;
                    ray.tmin   = 0.f;
                    isect.dist = 1e36f;
                }
            }
            mFramebuffer.AddColor(sample, color);
        }

        mIterations++;
    }

private:

    // Mis power (1 for balance heuristic)
    float Mis(float aPdf) const
    {
        return aPdf;
    }

    // Mis weight for 2 pdfs
    float Mis2(
        float aSamplePdf,
        float aOtherPdf) const
    {
        return Mis(aSamplePdf) / (Mis(aSamplePdf) + Mis(aOtherPdf));
    }

private:

    Rng mRng;
};

#endif //__PATHTRACER_HXX__
