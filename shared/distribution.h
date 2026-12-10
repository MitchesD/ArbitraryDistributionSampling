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

#ifndef IMPORTANCE_DISTRIBUTION_H__
#define IMPORTANCE_DISTRIBUTION_H__

#include <shared/config.h>
#include <glm/vec4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec2.hpp>
#include <is/range.h>
#include <glm/common.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace Importance
{

/**
 * Numerical maximum of a multi-modal density, used where no closed form exists (mixtures).
 * Runs a derivative-free compass search from every start point (for mixtures the lobe means,
 * which reach every mode in practice) and returns the largest value found, enlarged by a small
 * safety margin so the result can be used as rejection sampling bound.
 *
 * @param f density functor, TDomain -> Float
 * @param starts start points of the search
 * @param steps initial per-axis step for each start point (for mixtures the lobe deviations)
 * @param lo,hi domain bounds, the search never leaves them
 */
template<class TDomain, class TFunctor>
[[nodiscard]] Float searchMaximum(TFunctor const& f, std::vector<TDomain> const& starts,
                                  std::vector<TDomain> const& steps, TDomain const& lo, TDomain const& hi)
{
    Float const safetyMargin = 1.01f;
    int const halvings = 16;
    int const maxMoves = 100000;

    Float best = 0.0f;
    for (std::size_t i = 0; i < starts.size(); i++)
    {
        TDomain x = glm::clamp(starts[i], lo, hi);
        TDomain h = steps[i];
        Float value = f(x);

        int moves = 0;
        for (int level = 0; level < halvings && moves < maxMoves;)
        {
            bool improved = false;
            for (int axis = 0; axis < TDomain::length(); axis++)
            {
                for (Float const dir : { -1.0f, 1.0f })
                {
                    TDomain candidate = x;
                    candidate[axis] = glm::clamp(x[axis] + dir * h[axis], lo[axis], hi[axis]);

                    Float const candidateValue = f(candidate);
                    if (candidateValue > value)
                    {
                        x = candidate;
                        value = candidateValue;
                        improved = true;
                        moves++;
                    }
                }
            }

            if (!improved)
            {
                h *= 0.5f;
                level++;
            }
        }

        best = std::max(best, value);
    }

    return best * safetyMargin;
}

class Distribution
{
public:
    virtual ~Distribution() = default;

    Distribution() = default;

    virtual Float max() const { ASSERT_MESSAGE("", "Distribution1D::max not implemented"); return 0.0f; };
};

class Distribution1D : public Distribution
{
public:
    Distribution1D(Float x_min_, Float x_max_) : x_min(x_min_), x_max(x_max_)
    {
        x_range = x_max - x_min;
    }

    virtual Float f(Float const& /*x*/) const { ASSERT_MESSAGE("", "Distribution1D::f not implemented"); return 0.0f; }

    template<typename TGenerator>
    Float domainSample(TGenerator* gen)
    {
        return gen->next1D() * x_range + x_min;
    }

    template<typename TGenerator>
    Float domainSample(TGenerator* gen, GridRange const& range)
    {
        auto r = std::get<RangeScalar>(range);
        return gen->next1D() * (r.max - r.min) + r.min;
    }

    Float domainSample(Float u, GridRange const& range)
    {
        auto r = std::get<RangeScalar>(range);
        return u * (r.max - r.min) + r.min;
    }

    Float getXMin() const { return x_min; }
    Float getXMax() const { return x_max; }
    Float getRange() const { return x_range; }

protected:
    /// domain limits and range
    Float x_min;
    Float x_max;
    Float x_range;
};

class SphericalDistribution : public Distribution
{
public:
    SphericalDistribution() = default;

    /**
     * Spherical coordinates
     * @return
     */
    virtual Float f(glm::vec3 const& /*x*/) const { ASSERT_MESSAGE("", "SphericalDistribution::f not implemented"); return 0.0f; }

    /**
     * Cartesian coordinates
     * @return
     */
    virtual Float f(glm::vec2 const& /*x*/) const { ASSERT_MESSAGE("", "SphericalDistribution::f not implemented"); return 0.0f; }

    template<typename TGenerator>
    glm::vec3 domainSample(TGenerator* gen)
    {
        glm::vec2 u = gen->next2D();
        Float z = 1.0f - 2.0f * u[0];
        Float r = std::sqrt(std::max((Float)0, (Float)1. - z * z));
        Float phi = 2.0f * M_PI * u[1];
        return { r * std::cos(phi), r * std::sin(phi), z };
    }

    template<typename TGenerator>
    glm::vec3 domainSample(TGenerator* gen, GridRange const& range)
    {
        auto r = std::get<RangeVector>(range);
        glm::vec2 u = gen->next2D();

        // note that this formula does not follow proper conformal mapping
        Float theta = (r.max.y - r.min.y) * u[0] + r.min.y;
        ASSERT_MESSAGE(theta >= r.min.y && theta <= r.max.y, theta);
        Float cosTheta = std::cos(theta);
        Float sinTheta = std::sin(theta);
        Float phi = u[1] * (r.max.x - r.min.x) + r.min.x;

        ASSERT_MESSAGE(phi >= r.min.x && phi <= r.max.x, phi);

        return { sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta };
    }

    glm::vec3 domainSample(glm::vec2 u, GridRange const& range)
    {
        auto r = std::get<RangeVector>(range);

        // note that this formula does not follow proper conformal mapping
        Float theta = (r.max.y - r.min.y) * u[0] + r.min.y;
        ASSERT_MESSAGE(!(theta < r.min.y && theta > r.max.y), theta << " " << r.min.y << " " << r.max.y);
        Float cosTheta = std::cos(theta);
        Float sinTheta = std::sin(theta);
        Float phi = u[1] * (r.max.x - r.min.x) + r.min.x;

        ASSERT_MESSAGE(phi >= r.min.x && phi <= r.max.x, phi);

        return { sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta };
    }
};

class CircularDistribution : public Distribution
{
public:
    CircularDistribution() = default;

    virtual Float f(Float const& /*x*/) const { ASSERT_MESSAGE("", "CircularDistribution::f not implemented"); return 0.0f; }

    template<typename TGenerator>
    Float domainSample(TGenerator* gen)
    {
        return 2.0f * F_PI * gen->next1D();
    }

    template<typename TGenerator>
    Float domainSample(TGenerator* gen, GridRange const& range)
    {
        auto r = std::get<RangeScalar>(range);
        return gen->next1D() * (r.max - r.min) + r.min;
    }

    Float domainSample(Float u, GridRange const& range)
    {
        auto r = std::get<RangeScalar>(range);
        return u * (r.max - r.min) + r.min;
    }
};

class Distribution2D : public Distribution
{
public:
    Distribution2D(glm::vec2 min_, glm::vec2 max_) : min(min_), maxDomain(max_)
    {
        Float const xRange = maxDomain.x - min.x;
        Float const yRange = maxDomain.y - min.y;

        xyRange = { xRange, yRange };
    }

    virtual Float f(glm::vec2 const& /*x*/) const { ASSERT_MESSAGE("", "Distribution2D::f not implemented"); return 0.0f; }

    template<typename TGenerator>
    glm::vec2 domainSample(TGenerator* gen)
    {
        glm::vec2 u = gen->next2D();
        return { u[0] * xyRange.x + min.x, u[1] * xyRange.y + min.y };
    }

    template<typename TGenerator>
    glm::vec2 domainSample(TGenerator* gen, GridRange const& range)
    {
        auto r = std::get<RangeVector>(range);
        glm::vec2 u = gen->next2D();

        Float const x = (r.max.x - r.min.x) * u[0] + r.min.x;
        Float const y = (r.max.y - r.min.y) * u[1] + r.min.y;
        return { x, y };
    }

    glm::vec2 domainSample(glm::vec2 u, GridRange const& range)
    {
        auto r = std::get<RangeVector>(range);

        Float const x = (r.max.x - r.min.x) * u[0] + r.min.x;
        Float const y = (r.max.y - r.min.y) * u[1] + r.min.y;
        return { x, y };
    }

    glm::vec2 getMin() const { return min; }
    glm::vec2 getMax() const { return maxDomain; }
    glm::vec2 getRange() const { return xyRange; }

protected:
    glm::vec2 min;
    glm::vec2 maxDomain;
    glm::vec2 xyRange;
};

class Distribution3D : public Distribution
{
public:
    Distribution3D(glm::vec3 min_, glm::vec3 max_) : min(min_), maxDomain(max_)
    {
        Float const xRange = maxDomain.x - min.x;
        Float const yRange = maxDomain.y - min.y;
        Float const zRange = maxDomain.z - min.z;

        xyzRange = { xRange, yRange, zRange };
    }

    virtual Float f(glm::vec3 const& /*x*/) const { ASSERT_MESSAGE("", "Distribution3D::f not implemented"); return 0.0f; }

    template<typename TGenerator>
    glm::vec3 domainSample(TGenerator* gen)
    {
        const glm::vec3 u = gen->next3D();
        return { u.x * xyzRange.x + min.x, u.y * xyzRange.y + min.y, u.z * xyzRange.z + min.z };
    }

    template<typename TGenerator>
    glm::vec3 domainSample(TGenerator* gen, GridRange const& range)
    {
        return domainSample(gen->next3D(), range);
    }

    glm::vec3 domainSample(glm::vec3 u, GridRange const& range)
    {
        auto r = std::get<RangeVector3>(range);

        Float const x = (r.max.x - r.min.x) * u.x + r.min.x;
        Float const y = (r.max.y - r.min.y) * u.y + r.min.y;
        Float const z = (r.max.z - r.min.z) * u.z + r.min.z;
        return { x, y, z };
    }

    [[nodiscard]] glm::vec3 getMin() const { return min; }
    [[nodiscard]] glm::vec3 getMax() const { return maxDomain; }
    [[nodiscard]] glm::vec3 getRange() const { return xyzRange; }

protected:
    glm::vec3 min;
    glm::vec3 maxDomain;
    glm::vec3 xyzRange;
};

class Distribution4D : public Distribution
{
public:
    Distribution4D(glm::vec4 min_, glm::vec4 max_) : min(min_), maxDomain(max_)
    {
        xyzwRange = maxDomain - min;
    }

    virtual Float f(glm::vec4 const& /*x*/) const { ASSERT_MESSAGE("", "Distribution4D::f not implemented"); return 0.0f; }

    template<typename TGenerator>
    glm::vec4 domainSample(TGenerator* gen)
    {
        const glm::vec4 u = gen->next4D();
        return u * xyzwRange + min;
    }

    template<typename TGenerator>
    glm::vec4 domainSample(TGenerator* gen, GridRange const& range)
    {
        return domainSample(gen->next4D(), range);
    }

    glm::vec4 domainSample(glm::vec4 u, GridRange const& range)
    {
        auto r = std::get<RangeVector4>(range);
        return (r.max - r.min) * u + r.min;
    }

    [[nodiscard]] glm::vec4 getMin() const { return min; }
    [[nodiscard]] glm::vec4 getMax() const { return maxDomain; }
    [[nodiscard]] glm::vec4 getRange() const { return xyzwRange; }

protected:
    glm::vec4 min;
    glm::vec4 maxDomain;
    glm::vec4 xyzwRange;
};

class Distribution5D : public Distribution
{
public:
    Distribution5D(glm::vec5 min_, glm::vec5 max_) : min(min_), maxDomain(max_)
    {
        xyzwvRange = maxDomain - min;
    }

    virtual Float f(glm::vec5 const& /*x*/) const { ASSERT_MESSAGE("", "Distribution5D::f not implemented"); return 0.0f; }

    template<typename TGenerator>
    glm::vec5 domainSample(TGenerator* gen)
    {
        const glm::vec5 u = gen->next5D();
        return u * xyzwvRange + min;
    }

    template<typename TGenerator>
    glm::vec5 domainSample(TGenerator* gen, GridRange const& range)
    {
        return domainSample(gen->next5D(), range);
    }

    glm::vec5 domainSample(glm::vec5 u, GridRange const& range)
    {
        auto r = std::get<RangeVector5>(range);
        return (r.max - r.min) * u + r.min;
    }

    [[nodiscard]] glm::vec5 getMin() const { return min; }
    [[nodiscard]] glm::vec5 getMax() const { return maxDomain; }
    [[nodiscard]] glm::vec5 getRange() const { return xyzwvRange; }

protected:
    glm::vec5 min;
    glm::vec5 maxDomain;
    glm::vec5 xyzwvRange;
};

} // namespace Importance

#endif // IMPORTANCE_DISTRIBUTION_H__
