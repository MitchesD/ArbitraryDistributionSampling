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

#ifndef __LIGHTS_HXX__
#define __LIGHTS_HXX__

#include <vector>
#include <cmath>
#include "math.h"
#include <shared/distributions_2d.h>
#include <is/grid.h>
#include <shared/sobol.h>

struct SceneSphere
{
    // Center of the scene's bounding sphere
    Vec3f mSceneCenter;
    // Radius of the scene's bounding sphere
    float mSceneRadius;
    // 1.f / (mSceneRadius^2)
    float mInvSceneRadiusSqr;
};

class AbstractLight
{
public:

    virtual ~AbstractLight()
    {}

    /* \brief Illuminates a given point in the scene.
     *
     * Given a point and two random samples (e.g., for position on area lights),
     * this method returns direction from point to light, distance,
     * pdf of having chosen this direction (e.g., 1 / area).
     * Optionally also returns pdf of emitting particle in this direction,
     * and cosine from lights normal (helps with PDF of hitting the light,
     * but set to 1 for point lights).
     *
     * Returns radiance.
     */
    virtual Vec3f Illuminate(
        const SceneSphere &aSceneSphere,
        const Vec3f       &aReceivingPosition,
        const Vec2f       &aRndTuple,
        Vec3f             &oDirectionToLight,
        float             &oDistance,
        float             &oDirectPdfW,
        float             *oEmissionPdfW = NULL,
        float             *oCosAtLight = NULL) const = 0;

    /* \brief Emits particle from the light.
     *
     * Given two sets of random numbers (e.g., position and direction on area light),
     * this method generates a position and direction for light particle, along
     * with the pdf.
     *
     * Can also supply pdf (w.r.t. area) of choosing this position when calling
     * Illuminate. Also provides cosine on the light (this is 1 for point lights etc.).
     *
     * Returns "energy" that particle carries
     */
    virtual Vec3f Emit(
        const SceneSphere &aSceneSphere,
        const Vec2f       &aDirRndTuple,
        const Vec2f       &aPosRndTuple,
        Vec3f             &oPosition,
        Vec3f             &oDirection,
        float             &oEmissionPdfW,
        float             *oDirectPdfA,
        float             *oCosThetaLight) const = 0;

    /* \brief Returns radiance for ray randomly hitting the light
     *
     * Given ray direction and hitpoint, it returns radiance.
     * Can also provide area pdf of sampling hitpoint in Illuminate,
     * and of emitting particle along the ray (in opposite direction).
     */
    virtual Vec3f GetRadiance(
        const SceneSphere &aSceneSphere,
        const Vec3f       &aRayDirection,
        const Vec3f       &aHitPoint,
        float             *oDirectPdfA = NULL,
        float             *oEmissionPdfW = NULL) const = 0;

    // Whether the light has a finite extent (area, point) or not (directional, env. map)
    virtual bool IsFinite() const = 0;

    // Whether the light has delta function (point, directional) or not (area)
    virtual bool IsDelta() const = 0;
};

//////////////////////////////////////////////////////////////////////////
class AreaLight : public AbstractLight
{
public:

    AreaLight(
        const Vec3f &aP0,
        const Vec3f &aP1,
        const Vec3f &aP2)
    {
        p0 = aP0;
        e1 = aP1 - aP0;
        e2 = aP2 - aP0;

        Vec3f normal = Cross(e1, e2);
        float len    = normal.Length();
        mInvArea     = 2.f / len;
        mFrame.SetFromZ(normal);
    }

    virtual Vec3f Illuminate(
        const SceneSphere &/*aSceneSphere*/,
        const Vec3f       &aReceivingPosition,
        const Vec2f       &aRndTuple,
        Vec3f             &oDirectionToLight,
        float             &oDistance,
        float             &oDirectPdfW,
        float             *oEmissionPdfW = NULL,
        float             *oCosAtLight = NULL) const
    {
        const Vec2f uv = SampleUniformTriangle(aRndTuple);
        const Vec3f lightPoint = p0 + e1 * uv.x + e2 * uv.y;

        oDirectionToLight     = lightPoint - aReceivingPosition;
        const float distSqr   = oDirectionToLight.LenSqr();
        oDistance             = std::sqrt(distSqr);
        oDirectionToLight     = oDirectionToLight / oDistance;

        const float cosNormalDir = Dot(mFrame.Normal(), -oDirectionToLight);

        // too close to, or under, tangent
        if(cosNormalDir < EPS_COSINE)
        {
            return Vec3f(0.f);
        }

        oDirectPdfW = mInvArea * distSqr / cosNormalDir;

        if(oCosAtLight)
            *oCosAtLight = cosNormalDir;

        if(oEmissionPdfW)
            *oEmissionPdfW = mInvArea * cosNormalDir * INV_PI_F;

        return mIntensity;
    }

    virtual Vec3f Emit(
        const SceneSphere &/*aSceneSphere*/,
        const Vec2f       &aDirRndTuple,
        const Vec2f       &aPosRndTuple,
        Vec3f             &oPosition,
        Vec3f             &oDirection,
        float             &oEmissionPdfW,
        float             *oDirectPdfA,
        float             *oCosThetaLight) const
    {
        const Vec2f uv = SampleUniformTriangle(aPosRndTuple);
        oPosition = p0 + e1 * uv.x + e2 * uv.y;

        Vec3f localDirOut = SampleCosHemisphereW(aDirRndTuple, &oEmissionPdfW);

        oEmissionPdfW *= mInvArea;

        // cannot really not emit the particle, so just bias it to the correct angle
        localDirOut.z = std::max(localDirOut.z, EPS_COSINE);
        oDirection      = mFrame.ToWorld(localDirOut);

        if(oDirectPdfA)
            *oDirectPdfA = mInvArea;

        if(oCosThetaLight)
            *oCosThetaLight = localDirOut.z;

        return mIntensity * localDirOut.z;
    }

    virtual Vec3f GetRadiance(
        const SceneSphere &/*aSceneSphere*/,
        const Vec3f       &aRayDirection,
        const Vec3f       &/*aHitPoint*/,
        float             *oDirectPdfA = NULL,
        float             *oEmissionPdfW = NULL) const
    {
        const float cosOutL = std::max(0.f, Dot(mFrame.Normal(), -aRayDirection));

        if(cosOutL == 0)
            return Vec3f(0);

        if(oDirectPdfA)
            *oDirectPdfA = mInvArea;

        if(oEmissionPdfW)
        {
            *oEmissionPdfW = CosHemispherePdfW(mFrame.Normal(), -aRayDirection);
            *oEmissionPdfW *= mInvArea;
        }

        return mIntensity;
    }
    // Whether the light has a finite extent (area, point) or not (directional, env. map)
    virtual bool IsFinite() const { return true; }

    // Whether the light has delta function (point, directional) or not (area)
    virtual bool IsDelta() const { return false; }

public:

    Vec3f p0, e1, e2;
    Frame mFrame;
    Vec3f mIntensity;
    float mInvArea;
};

//////////////////////////////////////////////////////////////////////////
class DirectionalLight : public AbstractLight
{
public:
    DirectionalLight(const Vec3f& aDirection)
    {
        mFrame.SetFromZ(aDirection);
    }

    virtual Vec3f Illuminate(
        const SceneSphere &aSceneSphere,
        const Vec3f       &/*aReceivingPosition*/,
        const Vec2f       &/*aRndTuple*/,
        Vec3f             &oDirectionToLight,
        float             &oDistance,
        float             &oDirectPdfW,
        float             *oEmissionPdfW = NULL,
        float             *oCosAtLight = NULL) const
    {
        oDirectionToLight     = -mFrame.Normal();
        oDistance             = 1e36f;
        oDirectPdfW           = 1.f;

        if(oCosAtLight)
            *oCosAtLight = 1.f;

        if(oEmissionPdfW)
            *oEmissionPdfW = ConcentricDiscPdfA() * aSceneSphere.mInvSceneRadiusSqr;

        return mIntensity;
    }

    virtual Vec3f Emit(
        const SceneSphere &aSceneSphere,
        const Vec2f       &/*aDirRndTuple*/,
        const Vec2f       &aPosRndTuple,
        Vec3f             &oPosition,
        Vec3f             &oDirection,
        float             &oEmissionPdfW,
        float             *oDirectPdfA,
        float             *oCosThetaLight) const
    {
        const Vec2f xy = SampleConcentricDisc(aPosRndTuple);

        oPosition = aSceneSphere.mSceneCenter +
            aSceneSphere.mSceneRadius * (
            -mFrame.Normal() + mFrame.Binormal() * xy.x + mFrame.Tangent() * xy.y);

        oDirection = mFrame.Normal();
        oEmissionPdfW = ConcentricDiscPdfA() * aSceneSphere.mInvSceneRadiusSqr;

        if(oDirectPdfA)
            *oDirectPdfA = 1.f;

        // Not used for infinite or delta lights
        if(oCosThetaLight)
            *oCosThetaLight = 1.f;

        return mIntensity;
    }

    virtual Vec3f GetRadiance(
        const SceneSphere &/*aSceneSphere*/,
        const Vec3f       &/*aRayDirection*/,
        const Vec3f       &/*aHitPoint*/,
        float             *oDirectPdfA = NULL,
        float             *oEmissionPdfW = NULL) const
    {
        (void)oDirectPdfA;
        (void)oEmissionPdfW;
        return Vec3f(0);
    }

    // Whether the light has a finite extent (area, point) or not (directional, env. map)
    virtual bool IsFinite() const { return false; }
    
    // Whether the light has delta function (point, directional) or not (area)
    virtual bool IsDelta() const  { return true; }

public:

    Frame mFrame;
    Vec3f mIntensity;
};


//////////////////////////////////////////////////////////////////////////
class PointLight : public AbstractLight
{
public:

    PointLight(const Vec3f& aPosition)
    {
        mPosition = aPosition;
    }

    virtual Vec3f Illuminate(
        const SceneSphere &/*aSceneSphere*/,
        const Vec3f       &aReceivingPosition,
        const Vec2f       &/*aRndTuple*/,
        Vec3f             &oDirectionToLight,
        float             &oDistance,
        float             &oDirectPdfW,
        float             *oEmissionPdfW = NULL,
        float             *oCosAtLight = NULL) const
    {
        oDirectionToLight   = mPosition - aReceivingPosition;
        const float distSqr = oDirectionToLight.LenSqr();
        oDirectPdfW         = distSqr;
        oDistance           = std::sqrt(distSqr);
        oDirectionToLight   = oDirectionToLight / oDistance;

        if(oCosAtLight)
            *oCosAtLight = 1.f;

        if(oEmissionPdfW)
            *oEmissionPdfW = UniformSpherePdfW();

        return mIntensity;
    }

    virtual Vec3f Emit(
        const SceneSphere &/*aSceneSphere*/,
        const Vec2f       &aDirRndTuple,
        const Vec2f       &/*aPosRndTuple*/,
        Vec3f             &oPosition,
        Vec3f             &oDirection,
        float             &oEmissionPdfW,
        float             *oDirectPdfA,
        float             *oCosThetaLight) const
    {
        oPosition  = mPosition;
        oDirection = SampleUniformSphereW(aDirRndTuple, &oEmissionPdfW);

        if(oDirectPdfA)
            *oDirectPdfA = 1.f;

        // Not used for infinite or delta lights
        if(oCosThetaLight)
            *oCosThetaLight = 1.f;

        return mIntensity;
    }

    virtual Vec3f GetRadiance(
        const SceneSphere &/*aSceneSphere*/,
        const Vec3f       &/*aRayDirection*/,
        const Vec3f       &/*aHitPoint*/,
        float             *oDirectPdfA = NULL,
        float             *oEmissionPdfW = NULL) const
    {
        (void)oDirectPdfA;
        (void)oEmissionPdfW;
        return Vec3f(0);
    }
    
    // Whether the light has a finite extent (area, point) or not (directional, env. map)
    virtual bool IsFinite() const { return true; }
    
    // Whether the light has delta function (point, directional) or not (area)
    virtual bool IsDelta() const  { return true; }

public:

    Vec3f mPosition;
    Vec3f mIntensity;
};

#define USE_DEFAULT 0
#define USE_OURS 1
#define USE_SOBOL 0

//////////////////////////////////////////////////////////////////////////
class BackgroundLight : public AbstractLight
{
public:
    BackgroundLight()
    {
        mBackgroundColor = Vec3f(135, 206, 250) / Vec3f(255.f);
        mScale = 1.f;
    }

    BackgroundLight(std::string const& filename, uint64_t generate, int w, int h)
    {
        map = new Importance::IEnvironmentMap<Importance::FastLCG>(filename, glm::vec2(0,0), glm::vec2(w,h));
#if USE_OURS
        buffer = new Importance::RSWrappedGridBuffer<Importance::EnvironmentMap,
            Importance::FastLCG,
            glm::vec2,
            Importance::Grid2D<>>(150, 150, map->getMax(), map->getMin());
        //buffer = new Importance::RSBuffer<Importance::EnvironmentMap, Importance::FastLCG, glm::vec2>();
        gen = new Importance::FastLCG();

        Importance::InputData inputData = { };
        buffer->filterUniversal(generate, map, gen, inputData);
        gen->reset();
#endif

#if USE_SOBOL
        sampler = new Importance::SobolSampler(1000);
        sampler->setFilmResolution(glm::vec2(w,h), false);
        sampler->generate(glm::vec2(0));
#endif
    }

    ~BackgroundLight() override
    {
        delete map;
#if USE_OURS
        delete buffer;
        delete gen;
#endif

#if USE_SOBOL
        delete sampler;
#endif
    }

    inline Vec3f sphericalDirection(float theta, float phi) const
    {
        //double sinTheta, cosTheta, sinPhi, cosPhi;
        float sinTheta = std::sin(theta);
        float cosTheta = std::cos(theta);
        float sinPhi = std::sin(phi);
        float cosPhi = std::cos(phi);

        return {
            sinTheta * cosPhi,
            sinTheta * sinPhi,
            cosTheta
        };
    }

    inline glm::vec2 toSphericalCoordinates(Vec3f const& v) const
    {
        glm::vec2 result(
            std::acos(v.z),
            std::atan2(v.y, v.x)
        );
        if (result.y < 0)
            result.y += 2 * F_PI;
        return result;
    }

    virtual Vec3f Illuminate(
        const SceneSphere &aSceneSphere,
        const Vec3f       &/*aReceivingPosition*/,
        const Vec2f       &aRndTuple,
        Vec3f             &oDirectionToLight,
        float             &oDistance,
        float             &oDirectPdfW,
        float             *oEmissionPdfW = NULL,
        float             *oCosAtLight = NULL) const
    {
#if USE_DEFAULT
        oDirectionToLight = SampleUniformSphereW(aRndTuple, &oDirectPdfW);
        auto theta_phi = toSphericalCoordinates(oDirectionToLight);
        auto sample = map->to_xy(theta_phi.y, theta_phi.x);
#endif

#if USE_OURS
        auto sample = map->sample(buffer, gen);
        auto [phi, theta] = map->phi_theta(sample);
        //oDirectPdfW = INV_PI_F * 0.25f;
        oDirectPdfW = map->pdf(sample);
        oDirectionToLight = sphericalDirection(theta, phi);
#endif

#if USE_SOBOL
        auto sample = sampler->next2D() * map->getMax();
        sampler->advance();
        auto [phi, theta] = map->phi_theta(sample);
        oDirectPdfW = INV_PI_F * 0.25f;
        oDirectionToLight = sphericalDirection(theta, phi);
#endif

        //oDirectionToLight = Vec3f(0.16123600f, -0.98195398f, 0.098840252f);
        glm::vec3 radiance_glm = map->f_rgb(sample) * mScale;
        Vec3f radiance = Vec3f(radiance_glm.x, radiance_glm.y, radiance_glm.z);

        // This stays even with image sampling
        oDistance = 1e36f;
        if(oEmissionPdfW)
            *oEmissionPdfW = oDirectPdfW * ConcentricDiscPdfA() *
                aSceneSphere.mInvSceneRadiusSqr;

        if(oCosAtLight)
            *oCosAtLight = 1.f;

        return radiance;
    }

    virtual Vec3f Emit(
        const SceneSphere &aSceneSphere,
        const Vec2f       &aDirRndTuple,
        const Vec2f       &aPosRndTuple,
        Vec3f             &oPosition,
        Vec3f             &oDirection,
        float             &oEmissionPdfW,
        float             *oDirectPdfA,
        float             *oCosThetaLight) const
    {
        float directPdf;

#if USE_DEFAULT
        oDirection = SampleUniformSphereW(aDirRndTuple, &directPdf);
        auto theta_phi = toSphericalCoordinates(oDirection);
        auto sample = map->to_xy(theta_phi.y, theta_phi.x);
#endif

#if USE_OURS
        auto sample = map->sample(buffer, gen);
        auto [phi, theta] = map->phi_theta(sample);
        //directPdf = INV_PI_F * 0.25f;
        directPdf = map->pdf(sample);
        oDirection = sphericalDirection(theta, phi);
#endif

#if USE_SOBOL
        auto sample = sampler->next2D() * map->getMax();
        sampler->advance();
        auto [phi, theta] = map->phi_theta(sample);
        directPdf = INV_PI_F * 0.25f;
        oDirection = sphericalDirection(theta, phi);
#endif

        glm::vec3 radiance_glm = map->f_rgb(sample) * mScale;
        Vec3f radiance = Vec3f(radiance_glm.x, radiance_glm.y, radiance_glm.z);

        // Stays even with image sampling
        const Vec2f xy = SampleConcentricDisc(aPosRndTuple);

        Frame frame;
        frame.SetFromZ(oDirection);
        
        oPosition = aSceneSphere.mSceneCenter + aSceneSphere.mSceneRadius * (
            -oDirection + frame.Binormal() * xy.x + frame.Tangent() * xy.y);

        //oPosition = Vec3f(-1.109054f, -2.15064538f, -1.087019148f);

        oEmissionPdfW = directPdf * ConcentricDiscPdfA() *
            aSceneSphere.mInvSceneRadiusSqr;

        // For background we lie about Pdf being in area measure
        if(oDirectPdfA)
            *oDirectPdfA = directPdf;
        
        // Not used for infinite or delta lights
        if(oCosThetaLight)
            *oCosThetaLight = 1.f;

        return radiance;
    }

    virtual Vec3f GetRadiance(
        const SceneSphere &aSceneSphere,
        const Vec3f       &aRayDirection,
        const Vec3f       &/*aHitPoint*/,
        float             *oDirectPdfA = NULL,
        float             *oEmissionPdfW = NULL) const
    {
        // Replace this with image lookup (proper pdf and such)
        // use aRayDirection

        glm::vec2 pos = toSphericalCoordinates(aRayDirection);
        glm::vec2 xy = map->to_xy(pos.y, pos.x);
        glm::vec3 radiance_glm = map->f_rgb(xy) * mScale;
        Vec3f radiance = Vec3f(radiance_glm.x, radiance_glm.y, radiance_glm.z);

#if USE_DEFAULT | USE_SOBOL
        float directPdf = UniformSpherePdfW();
#endif
#if USE_OURS
        float directPdf = map->pdf(xy);
#endif

        const float positionPdf = ConcentricDiscPdfA() *
            aSceneSphere.mInvSceneRadiusSqr;

        if(oDirectPdfA)
            *oDirectPdfA   = directPdf;

        if(oEmissionPdfW)
            *oEmissionPdfW = directPdf * positionPdf;
        
        return radiance;
    }

    // Whether the light has a finite extent (area, point) or not (directional, env. map)
    virtual bool IsFinite() const { return false; }
    
    // Whether the light has delta function (point, directional) or not (area)
    virtual bool IsDelta() const  { return false; }

public:

    Vec3f mBackgroundColor;
    float mScale;
    Importance::IEnvironmentMap<Importance::FastLCG>* map;

#if USE_OURS
    Importance::RSWrappedGridBuffer<Importance::EnvironmentMap,
            Importance::FastLCG,
            glm::vec2,
            Importance::Grid2D<>>* buffer;

    /*Importance::RSBuffer<Importance::EnvironmentMap,
            Importance::FastLCG,
            glm::vec2>* buffer;*/
    Importance::FastLCG* gen;
#endif

#if USE_SOBOL
    Importance::SobolSampler* sampler;
#endif
};

#endif //__LIGHTS_HXX__
