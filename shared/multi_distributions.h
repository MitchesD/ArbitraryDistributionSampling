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

#ifndef IMPORTANCE_DISTRIBUTIONS_MULTI_DISTRIBUTIONS_H
#define IMPORTANCE_DISTRIBUTIONS_MULTI_DISTRIBUTIONS_H

#include <shared/distribution.h>
#include <is/ibuffer.h>
#include <glm/geometric.hpp>
#include <glm/mat2x2.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>
#include <glm/matrix.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace Importance
{

/**
 * Single trivariate normal lobe with precomputed inverse correlation matrix,
 * shared by TrivariateNormalDistribution and GaussianMixtureModel3D
 */
struct TrivariateNormalLobe
{
    /**
     * @param mu_ mean
     * @param si_ standard deviations
     * @param ro_ correlation coefficients (ro_xy, ro_xz, ro_yz)
     */
    TrivariateNormalLobe(glm::vec3 mu_, glm::vec3 si_, glm::vec3 ro_) : mu(mu_), si(si_)
    {
        Float const a = ro_.x;
        Float const b = ro_.y;
        Float const c = ro_.z;

        Float const det = 1.0f + 2.0f * a * b * c - a * a - b * b - c * c;
        ASSERT_MESSAGE(det > 0.0f, "correlation matrix is not positive definite, det = " << det);

        diag = { (1.0f - c * c) / det, (1.0f - b * b) / det, (1.0f - a * a) / det };
        offDiag = { (b * c - a) / det, (a * c - b) / det, (a * b - c) / det };

        Float const twoPi = 2.0f * F_PI;
        norm = 1.0f / (twoPi * std::sqrt(twoPi) * si.x * si.y * si.z * std::sqrt(det));
    }

    [[nodiscard]] Float eval(glm::vec3 const& x) const
    {
        Float const xt = (x.x - mu.x) / si.x;
        Float const yt = (x.y - mu.y) / si.y;
        Float const zt = (x.z - mu.z) / si.z;

        Float const quad = diag.x * xt * xt + diag.y * yt * yt + diag.z * zt * zt
            + 2.0f * (offDiag.x * xt * yt + offDiag.y * xt * zt + offDiag.z * yt * zt);

        return norm * std::exp(-0.5f * quad);
    }

    [[nodiscard]] Float peak() const { return norm; }

    glm::vec3 mu;
    glm::vec3 si;
    /// diagonal (xx, yy, zz) and off-diagonal (xy, xz, yz) entries of the inverse correlation matrix
    glm::vec3 diag;
    glm::vec3 offDiag;
    Float norm;
};

class TrivariateNormalDistribution : public Distribution3D
{
public:
    /**
     * @param ro_ correlation coefficients (ro_xy, ro_xz, ro_yz)
     */
    TrivariateNormalDistribution(glm::vec3 mu_, glm::vec3 si_, glm::vec3 ro_, glm::vec3 min, glm::vec3 max)
        : Distribution3D(min, max), lobe(mu_, si_, ro_) { }

    [[nodiscard]] Float f(glm::vec3 const& x) const override
    {
        return lobe.eval(x);
    }

    [[nodiscard]] Float max() const final
    {
        return lobe.peak();
    }

private:
    TrivariateNormalLobe lobe;
};

template<class TGenerator>
class ITrivariateNormalDistribution : public TrivariateNormalDistribution
{
public:
    ITrivariateNormalDistribution(glm::vec3 mu_, glm::vec3 si_, glm::vec3 ro_, glm::vec3 min, glm::vec3 max)
        : TrivariateNormalDistribution(mu_, si_, ro_, min, max), seq_id(0) { }

    glm::vec3 sample(AbstractImportanceBuffer<TrivariateNormalDistribution, TGenerator, glm::vec3>* buffer, TGenerator* gen)
    {
        return buffer->sample3D(seq_id, gen, xyzRange, min);
    }

private:
    uint32_t seq_id;
};

class GaussianMixtureModel3D : public Distribution3D
{
public:
    /**
     * @param roVec_ per-lobe correlation coefficients (ro_xy, ro_xz, ro_yz)
     */
    GaussianMixtureModel3D(std::vector<glm::vec3> const& muVec_, std::vector<glm::vec3> const& siVec_,
                           std::vector<glm::vec3> const& roVec_, std::vector<Float> mixVec_,
                           glm::vec3 min_, glm::vec3 max_)
                           : Distribution3D(min_, max_), mix(std::move(mixVec_))
    {
        ASSERT(muVec_.size() == siVec_.size() && muVec_.size() == roVec_.size() && muVec_.size() == mix.size());

        lobes.reserve(muVec_.size());
        for (std::size_t i = 0; i < muVec_.size(); i++)
            lobes.emplace_back(muVec_[i], siVec_[i], roVec_[i]);

        maxValue = searchMaximum([this](glm::vec3 const& x) { return f(x); }, muVec_, siVec_, min, maxDomain);
    }

    [[nodiscard]] Float f(glm::vec3 const& x) const final
    {
        Float value = 0.0f;
        for (std::size_t i = 0; i < lobes.size(); i++)
            value += mix[i] * lobes[i].eval(x);

        return value;
    }

    /**
     * Numerical maximum over the domain, see searchMaximum
     */
    [[nodiscard]] Float max() const override
    {
        return maxValue;
    }

private:
    std::vector<TrivariateNormalLobe> lobes;
    std::vector<Float> mix;
    Float maxValue = 0.0f;
};

template<class TGenerator>
class IGaussianMixtureModel3D : public GaussianMixtureModel3D
{
public:
    IGaussianMixtureModel3D(std::vector<glm::vec3> const& muVec_, std::vector<glm::vec3> const& siVec_,
                            std::vector<glm::vec3> const& roVec_, std::vector<Float> mixVec_,
                            glm::vec3 min_, glm::vec3 max_)
                            : GaussianMixtureModel3D(muVec_, siVec_, roVec_, std::move(mixVec_), min_, max_), seq_id(0) { }

    glm::vec3 sample(AbstractImportanceBuffer<GaussianMixtureModel3D, TGenerator, glm::vec3>* buffer, TGenerator* gen)
    {
        return buffer->sample3D(seq_id, gen, xyzRange, min);
    }

private:
    uint32_t seq_id;
};

class TrivariateCauchyDistribution : public Distribution3D
{
public:
    /**
     * @param mu_ location
     * @param gamma_ per-axis scale
     */
    TrivariateCauchyDistribution(glm::vec3 mu_, glm::vec3 gamma_, glm::vec3 min, glm::vec3 max)
        : Distribution3D(min, max), mu(mu_), gamma(gamma_) { }

    [[nodiscard]] Float f(glm::vec3 const& x) const override
    {
        glm::vec3 const t = (x - mu) / gamma;
        Float const base = 1.0f + glm::dot(t, t);

        return 1.0f / (F_PI * F_PI * gamma.x * gamma.y * gamma.z * base * base);
    }

    [[nodiscard]] Float max() const final
    {
        return f(mu);
    }

private:
    glm::vec3 mu;
    glm::vec3 gamma;
};

template<class TGenerator>
class ITrivariateCauchyDistribution : public TrivariateCauchyDistribution
{
public:
    ITrivariateCauchyDistribution(glm::vec3 mu_, glm::vec3 gamma_, glm::vec3 min, glm::vec3 max)
        : TrivariateCauchyDistribution(mu_, gamma_, min, max), seq_id(0) { }

    glm::vec3 sample(AbstractImportanceBuffer<TrivariateCauchyDistribution, TGenerator, glm::vec3>* buffer, TGenerator* gen)
    {
        return buffer->sample3D(seq_id, gen, xyzRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Unnormalized Gaussian falloff around a sphere surface
 */
class SphericalShellDistribution : public Distribution3D
{
public:
    SphericalShellDistribution(glm::vec3 center_, Float radius_, Float sigma_, glm::vec3 min, glm::vec3 max)
        : Distribution3D(min, max), center(center_), radius(radius_), sigma(sigma_) { }

    [[nodiscard]] Float f(glm::vec3 const& x) const override
    {
        Float const d = (glm::distance(x, center) - radius) / sigma;
        return std::exp(-0.5f * d * d);
    }

    [[nodiscard]] Float max() const final
    {
        return 1.0f;
    }

private:
    glm::vec3 center;
    Float radius;
    Float sigma;
};

template<class TGenerator>
class ISphericalShellDistribution : public SphericalShellDistribution
{
public:
    ISphericalShellDistribution(glm::vec3 center_, Float radius_, Float sigma_, glm::vec3 min, glm::vec3 max)
        : SphericalShellDistribution(center_, radius_, sigma_, min, max), seq_id(0) { }

    glm::vec3 sample(AbstractImportanceBuffer<SphericalShellDistribution, TGenerator, glm::vec3>* buffer, TGenerator* gen)
    {
        return buffer->sample3D(seq_id, gen, xyzRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Unnormalized Gaussian falloff around a helix with its axis parallel to z, centered at given point.
 * The helix is approximated by a polyline.
 */
class HelixDistribution : public Distribution3D
{
public:
    /**
     * @param center_ center of the helix axis
     * @param radius_ helix radius
     * @param pitch_ height of one complete turn
     * @param turns_ number of turns
     * @param sigma_ falloff width
     */
    HelixDistribution(glm::vec3 center_, Float radius_, Float pitch_, Float turns_, Float sigma_,
                      glm::vec3 min, glm::vec3 max)
        : Distribution3D(min, max), sigma(sigma_)
    {
        auto const segments = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(turns_ * segmentsPerTurn)));
        Float const height = pitch_ * turns_;

        points.reserve(segments + 1);
        for (std::size_t i = 0; i <= segments; i++)
        {
            Float const t = static_cast<Float>(i) / static_cast<Float>(segments);
            Float const angle = 2.0f * F_PI * turns_ * t;
            points.push_back(center_ + glm::vec3(radius_ * std::cos(angle), radius_ * std::sin(angle), height * (t - 0.5f)));
        }
    }

    [[nodiscard]] Float f(glm::vec3 const& x) const override
    {
        Float d2 = std::numeric_limits<Float>::max();
        for (std::size_t i = 0; i + 1 < points.size(); i++)
            d2 = std::min(d2, sdf_line2(points[i], points[i + 1], x));

        return std::exp(-0.5f * d2 / (sigma * sigma));
    }

    [[nodiscard]] Float max() const final
    {
        return 1.0f;
    }

private:
    /// squared distance to a line segment AB
    static Float sdf_line2(glm::vec3 const& A, glm::vec3 const& B, glm::vec3 const& X)
    {
        glm::vec3 const AB = B - A;
        Float t = glm::dot(X - A, AB) / glm::dot(AB, AB);
        t = glm::clamp(t, 0.0f, 1.0f);
        glm::vec3 const L = A + t * AB - X;
        return glm::dot(L, L);
    }

    static constexpr std::size_t segmentsPerTurn = 32;

    std::vector<glm::vec3> points;
    Float sigma;
};

template<class TGenerator>
class IHelixDistribution : public HelixDistribution
{
public:
    IHelixDistribution(glm::vec3 center_, Float radius_, Float pitch_, Float turns_, Float sigma_,
                       glm::vec3 min, glm::vec3 max)
        : HelixDistribution(center_, radius_, pitch_, turns_, sigma_, min, max), seq_id(0) { }

    glm::vec3 sample(AbstractImportanceBuffer<HelixDistribution, TGenerator, glm::vec3>* buffer, TGenerator* gen)
    {
        return buffer->sample3D(seq_id, gen, xyzRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Unnormalized density exp(-R(x) / scale), where R is 3D Rosenbrock function
 * R(x) = (1 - x)^2 + b (y - x^2)^2 + (1 - y)^2 + b (z - y^2)^2
 */
class RosenbrockDistribution : public Distribution3D
{
public:
    RosenbrockDistribution(Float b_, Float scale_, glm::vec3 min, glm::vec3 max)
        : Distribution3D(min, max), b(b_), scale(scale_) { }

    [[nodiscard]] Float f(glm::vec3 const& x) const override
    {
        Float const xa = 1.0f - x.x;
        Float const ya = 1.0f - x.y;
        Float const yx = x.y - x.x * x.x;
        Float const zy = x.z - x.y * x.y;

        return std::exp(-(xa * xa + b * yx * yx + ya * ya + b * zy * zy) / scale);
    }

    /**
     * Maximum is located at (1, 1, 1)
     */
    [[nodiscard]] Float max() const final
    {
        return 1.0f;
    }

private:
    Float b;
    Float scale;
};

template<class TGenerator>
class IRosenbrockDistribution : public RosenbrockDistribution
{
public:
    IRosenbrockDistribution(Float b_, Float scale_, glm::vec3 min, glm::vec3 max)
        : RosenbrockDistribution(b_, scale_, min, max), seq_id(0) { }

    glm::vec3 sample(AbstractImportanceBuffer<RosenbrockDistribution, TGenerator, glm::vec3>* buffer, TGenerator* gen)
    {
        return buffer->sample3D(seq_id, gen, xyzRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Dirichlet distribution of order 4 defined on the 3-simplex x + y + z <= 1, x, y, z >= 0,
 * the fourth coordinate is 1 - x - y - z. Zero outside of the simplex.
 */
class DirichletDistribution : public Distribution3D
{
public:
    /**
     * @param alpha_ concentration parameters, all must be greater than 1
     */
    DirichletDistribution(std::array<Float, 4> alpha_, glm::vec3 min, glm::vec3 max)
        : Distribution3D(min, max), alpha(alpha_)
    {
        Float alphaSum = 0.0f;
        logNorm = 0.0f;
        for (Float const a : alpha)
        {
            ASSERT_MESSAGE(a > 1.0f, "alpha must be greater than 1, got " << a);
            alphaSum += a;
            logNorm -= std::lgamma(a);
        }
        logNorm += std::lgamma(alphaSum);

        mode = { (alpha[0] - 1.0f) / (alphaSum - 4.0f),
                 (alpha[1] - 1.0f) / (alphaSum - 4.0f),
                 (alpha[2] - 1.0f) / (alphaSum - 4.0f) };
    }

    [[nodiscard]] Float f(glm::vec3 const& x) const override
    {
        Float const w = 1.0f - x.x - x.y - x.z;
        if (x.x <= 0.0f || x.y <= 0.0f || x.z <= 0.0f || w <= 0.0f)
            return 0.0f;

        Float const exponent = logNorm
            + (alpha[0] - 1.0f) * std::log(x.x)
            + (alpha[1] - 1.0f) * std::log(x.y)
            + (alpha[2] - 1.0f) * std::log(x.z)
            + (alpha[3] - 1.0f) * std::log(w);

        return std::exp(exponent);
    }

    [[nodiscard]] Float max() const final
    {
        return f(mode);
    }

private:
    std::array<Float, 4> alpha;
    glm::vec3 mode;
    Float logNorm;
};

template<class TGenerator>
class IDirichletDistribution : public DirichletDistribution
{
public:
    IDirichletDistribution(std::array<Float, 4> alpha_, glm::vec3 min, glm::vec3 max)
        : DirichletDistribution(alpha_, min, max), seq_id(0) { }

    glm::vec3 sample(AbstractImportanceBuffer<DirichletDistribution, TGenerator, glm::vec3>* buffer, TGenerator* gen)
    {
        return buffer->sample3D(seq_id, gen, xyzRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Single quadrivariate normal lobe with precomputed inverse correlation matrix,
 * shared by NormalDistribution4D and GaussianMixtureModel4D
 */
struct NormalLobe4D
{
    /**
     * @param mu_ mean
     * @param si_ standard deviations
     * @param ro_ correlation coefficients in order (xy, xz, xw, yz, yw, zw)
     */
    NormalLobe4D(glm::vec4 mu_, glm::vec4 si_, std::array<Float, 6> const& ro_) : mu(mu_), si(si_)
    {
        // symmetric correlation matrix
        glm::mat4 const corr(1.0f,   ro_[0], ro_[1], ro_[2],
                             ro_[0], 1.0f,   ro_[3], ro_[4],
                             ro_[1], ro_[3], 1.0f,   ro_[5],
                             ro_[2], ro_[4], ro_[5], 1.0f);

        // Sylvester's criterion, all leading principal minors must be positive
        ASSERT_MESSAGE(glm::determinant(glm::mat2(corr)) > 0.0f && glm::determinant(glm::mat3(corr)) > 0.0f,
                       "correlation matrix is not positive definite");
        Float const det = glm::determinant(corr);
        ASSERT_MESSAGE(det > 0.0f, "correlation matrix is not positive definite, det = " << det);

        inverse = glm::inverse(corr);

        Float const twoPi = 2.0f * F_PI;
        norm = 1.0f / (twoPi * twoPi * si.x * si.y * si.z * si.w * std::sqrt(det));
    }

    [[nodiscard]] Float eval(glm::vec4 const& x) const
    {
        glm::vec4 const t = (x - mu) / si;
        return norm * std::exp(-0.5f * glm::dot(t, inverse * t));
    }

    [[nodiscard]] Float peak() const { return norm; }

    glm::vec4 mu;
    glm::vec4 si;
    /// inverse of the correlation matrix
    glm::mat4 inverse;
    Float norm;
};

class NormalDistribution4D : public Distribution4D
{
public:
    /**
     * @param ro_ correlation coefficients in order (xy, xz, xw, yz, yw, zw)
     */
    NormalDistribution4D(glm::vec4 mu_, glm::vec4 si_, std::array<Float, 6> ro_, glm::vec4 min, glm::vec4 max)
        : Distribution4D(min, max), lobe(mu_, si_, ro_) { }

    [[nodiscard]] Float f(glm::vec4 const& x) const override
    {
        return lobe.eval(x);
    }

    [[nodiscard]] Float max() const final
    {
        return lobe.peak();
    }

private:
    NormalLobe4D lobe;
};

template<class TGenerator>
class INormalDistribution4D : public NormalDistribution4D
{
public:
    INormalDistribution4D(glm::vec4 mu_, glm::vec4 si_, std::array<Float, 6> ro_, glm::vec4 min, glm::vec4 max)
        : NormalDistribution4D(mu_, si_, ro_, min, max), seq_id(0) { }

    glm::vec4 sample(AbstractImportanceBuffer<NormalDistribution4D, TGenerator, glm::vec4>* buffer, TGenerator* gen)
    {
        return buffer->sample4D(seq_id, gen, xyzwRange, min);
    }

private:
    uint32_t seq_id;
};

class GaussianMixtureModel4D : public Distribution4D
{
public:
    /**
     * @param roVec_ per-lobe correlation coefficients in order (xy, xz, xw, yz, yw, zw)
     */
    GaussianMixtureModel4D(std::vector<glm::vec4> const& muVec_, std::vector<glm::vec4> const& siVec_,
                           std::vector<std::array<Float, 6>> const& roVec_, std::vector<Float> mixVec_,
                           glm::vec4 min_, glm::vec4 max_)
                           : Distribution4D(min_, max_), mix(std::move(mixVec_))
    {
        ASSERT(muVec_.size() == siVec_.size() && muVec_.size() == roVec_.size() && muVec_.size() == mix.size());

        lobes.reserve(muVec_.size());
        for (std::size_t i = 0; i < muVec_.size(); i++)
            lobes.emplace_back(muVec_[i], siVec_[i], roVec_[i]);

        maxValue = searchMaximum([this](glm::vec4 const& x) { return f(x); }, muVec_, siVec_, min, maxDomain);
    }

    [[nodiscard]] Float f(glm::vec4 const& x) const final
    {
        Float value = 0.0f;
        for (std::size_t i = 0; i < lobes.size(); i++)
            value += mix[i] * lobes[i].eval(x);

        return value;
    }

    /**
     * Numerical maximum over the domain, see searchMaximum
     */
    [[nodiscard]] Float max() const override
    {
        return maxValue;
    }

private:
    std::vector<NormalLobe4D> lobes;
    std::vector<Float> mix;
    Float maxValue = 0.0f;
};

template<class TGenerator>
class IGaussianMixtureModel4D : public GaussianMixtureModel4D
{
public:
    IGaussianMixtureModel4D(std::vector<glm::vec4> const& muVec_, std::vector<glm::vec4> const& siVec_,
                            std::vector<std::array<Float, 6>> const& roVec_, std::vector<Float> mixVec_,
                            glm::vec4 min_, glm::vec4 max_)
                            : GaussianMixtureModel4D(muVec_, siVec_, roVec_, std::move(mixVec_), min_, max_), seq_id(0) { }

    glm::vec4 sample(AbstractImportanceBuffer<GaussianMixtureModel4D, TGenerator, glm::vec4>* buffer, TGenerator* gen)
    {
        return buffer->sample4D(seq_id, gen, xyzwRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Product of four independent 1D distributions, f(x) = f_0(x.x) f_1(x.y) f_2(x.z) f_3(x.w).
 * The domain is given by the domains of the marginal distributions.
 */
class ProductDistribution4D : public Distribution4D
{
public:
    using Marginals = std::array<std::shared_ptr<Distribution1D const>, 4>;

    explicit ProductDistribution4D(Marginals marginals_)
        : Distribution4D({ marginals_[0]->getXMin(), marginals_[1]->getXMin(), marginals_[2]->getXMin(), marginals_[3]->getXMin() },
                         { marginals_[0]->getXMax(), marginals_[1]->getXMax(), marginals_[2]->getXMax(), marginals_[3]->getXMax() }),
          marginals(std::move(marginals_)) { }

    [[nodiscard]] Float f(glm::vec4 const& x) const override
    {
        return marginals[0]->f(x.x) * marginals[1]->f(x.y) * marginals[2]->f(x.z) * marginals[3]->f(x.w);
    }

    [[nodiscard]] Float max() const final
    {
        return marginals[0]->max() * marginals[1]->max() * marginals[2]->max() * marginals[3]->max();
    }

private:
    Marginals marginals;
};

template<class TGenerator>
class IProductDistribution4D : public ProductDistribution4D
{
public:
    explicit IProductDistribution4D(Marginals marginals_) : ProductDistribution4D(std::move(marginals_)), seq_id(0) { }

    glm::vec4 sample(AbstractImportanceBuffer<ProductDistribution4D, TGenerator, glm::vec4>* buffer, TGenerator* gen)
    {
        return buffer->sample4D(seq_id, gen, xyzwRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Unnormalized density exp(-R(x) / scale), where R is 4D Rosenbrock function
 * R(x) = sum_{i=0}^{2} (1 - x_i)^2 + b (x_{i+1} - x_i^2)^2
 */
class RosenbrockDistribution4D : public Distribution4D
{
public:
    RosenbrockDistribution4D(Float b_, Float scale_, glm::vec4 min, glm::vec4 max)
        : Distribution4D(min, max), b(b_), scale(scale_) { }

    [[nodiscard]] Float f(glm::vec4 const& x) const override
    {
        Float sum = 0.0f;
        for (int i = 0; i < 3; i++)
        {
            Float const a = 1.0f - x[i];
            Float const c = x[i + 1] - x[i] * x[i];
            sum += a * a + b * c * c;
        }

        return std::exp(-sum / scale);
    }

    /**
     * Maximum is located at (1, 1, 1, 1)
     */
    [[nodiscard]] Float max() const final
    {
        return 1.0f;
    }

private:
    Float b;
    Float scale;
};

template<class TGenerator>
class IRosenbrockDistribution4D : public RosenbrockDistribution4D
{
public:
    IRosenbrockDistribution4D(Float b_, Float scale_, glm::vec4 min, glm::vec4 max)
        : RosenbrockDistribution4D(b_, scale_, min, max), seq_id(0) { }

    glm::vec4 sample(AbstractImportanceBuffer<RosenbrockDistribution4D, TGenerator, glm::vec4>* buffer, TGenerator* gen)
    {
        return buffer->sample4D(seq_id, gen, xyzwRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Unnormalized Gaussian falloff around the surface of a 4D hypersphere (3-sphere)
 */
class SphericalShellDistribution4D : public Distribution4D
{
public:
    SphericalShellDistribution4D(glm::vec4 center_, Float radius_, Float sigma_, glm::vec4 min, glm::vec4 max)
        : Distribution4D(min, max), center(center_), radius(radius_), sigma(sigma_) { }

    [[nodiscard]] Float f(glm::vec4 const& x) const override
    {
        Float const d = (glm::distance(x, center) - radius) / sigma;
        return std::exp(-0.5f * d * d);
    }

    [[nodiscard]] Float max() const final
    {
        return 1.0f;
    }

private:
    glm::vec4 center;
    Float radius;
    Float sigma;
};

template<class TGenerator>
class ISphericalShellDistribution4D : public SphericalShellDistribution4D
{
public:
    ISphericalShellDistribution4D(glm::vec4 center_, Float radius_, Float sigma_, glm::vec4 min, glm::vec4 max)
        : SphericalShellDistribution4D(center_, radius_, sigma_, min, max), seq_id(0) { }

    glm::vec4 sample(AbstractImportanceBuffer<SphericalShellDistribution4D, TGenerator, glm::vec4>* buffer, TGenerator* gen)
    {
        return buffer->sample4D(seq_id, gen, xyzwRange, min);
    }

private:
    uint32_t seq_id;
};

// ---------------------------------------------------------------------------------------------
// 5D distributions, the domain type is glm::vec5 from shared/vec5.h with components (x, y, z, w, v)
// ---------------------------------------------------------------------------------------------

/**
 * Single five-variate normal lobe, shared by NormalDistribution5D and GaussianMixtureModel5D.
 * GLM has no 5x5 matrices, the lobe keeps Cholesky factor L of the correlation matrix C = L L^T,
 * the quadratic form t^T C^-1 t is then |y|^2 for L y = t.
 */
struct NormalLobe5D
{
    static constexpr int dim = 5;
    /// correlation coefficients in order (xy, xz, xw, xv, yz, yw, yv, zw, zv, wv)
    using Correlations = std::array<Float, 10>;

    /**
     * @param mu_ mean
     * @param si_ standard deviations
     * @param ro_ correlation coefficients, see Correlations
     */
    NormalLobe5D(glm::vec5 mu_, glm::vec5 si_, Correlations const& ro_) : mu(mu_), si(si_)
    {
        // symmetric correlation matrix
        double corr[dim][dim];
        int k = 0;
        for (int i = 0; i < dim; i++)
        {
            corr[i][i] = 1.0;
            for (int j = i + 1; j < dim; j++)
                corr[i][j] = corr[j][i] = ro_[k++];
        }

        // Cholesky decomposition, it exists only for a positive definite matrix
        double l[dim][dim] = { };
        double det = 1.0;
        for (int i = 0; i < dim; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double sum = corr[i][j];
                for (int m = 0; m < j; m++)
                    sum -= l[i][m] * l[j][m];

                if (i == j)
                {
                    ASSERT_MESSAGE(sum > 0.0, "correlation matrix is not positive definite");
                    // keeps the factor finite also in the release build, where the assert is removed
                    l[i][i] = std::sqrt(std::max(sum, 1e-12));
                    det *= l[i][i] * l[i][i];
                }
                else
                    l[i][j] = sum / l[j][j];
            }
        }

        for (int i = 0; i < dim; i++)
        {
            invDiagonal[i] = Float(1.0 / l[i][i]);
            for (int j = 0; j < dim; j++)
                cholesky[i][j] = Float(l[i][j]);
        }

        determinant = Float(det);
        norm = Float(1.0 / (std::pow(2.0 * M_PI, 0.5 * dim) * double(si.x) * si.y * si.z * si.w * si.v * std::sqrt(det)));
    }

    [[nodiscard]] Float eval(glm::vec5 const& x) const
    {
        glm::vec5 const t = (x - mu) / si;

        // forward substitution L y = t
        Float const y0 = t.x * invDiagonal[0];
        Float const y1 = (t.y - cholesky[1][0] * y0) * invDiagonal[1];
        Float const y2 = (t.z - cholesky[2][0] * y0 - cholesky[2][1] * y1) * invDiagonal[2];
        Float const y3 = (t.w - cholesky[3][0] * y0 - cholesky[3][1] * y1 - cholesky[3][2] * y2) * invDiagonal[3];
        Float const y4 = (t.v - cholesky[4][0] * y0 - cholesky[4][1] * y1 - cholesky[4][2] * y2 - cholesky[4][3] * y3) * invDiagonal[4];

        return norm * std::exp(-0.5f * (y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3 + y4 * y4));
    }

    [[nodiscard]] Float peak() const { return norm; }

    glm::vec5 mu;
    glm::vec5 si;
    /// lower triangular Cholesky factor of the correlation matrix, x = mu + si * (L z) maps standard normal z to the lobe
    std::array<std::array<Float, dim>, dim> cholesky;
    std::array<Float, dim> invDiagonal;
    /// determinant of the correlation matrix
    Float determinant;
    Float norm;
};

class NormalDistribution5D : public Distribution5D
{
public:
    /**
     * @param ro_ correlation coefficients in order (xy, xz, xw, xv, yz, yw, yv, zw, zv, wv)
     */
    NormalDistribution5D(glm::vec5 mu_, glm::vec5 si_, NormalLobe5D::Correlations ro_, glm::vec5 min, glm::vec5 max)
        : Distribution5D(min, max), lobe(mu_, si_, ro_) { }

    [[nodiscard]] Float f(glm::vec5 const& x) const override
    {
        return lobe.eval(x);
    }

    [[nodiscard]] Float max() const final
    {
        return lobe.peak();
    }

    [[nodiscard]] NormalLobe5D const& getLobe() const { return lobe; }

private:
    NormalLobe5D lobe;
};

template<class TGenerator>
class INormalDistribution5D : public NormalDistribution5D
{
public:
    INormalDistribution5D(glm::vec5 mu_, glm::vec5 si_, NormalLobe5D::Correlations ro_, glm::vec5 min, glm::vec5 max)
        : NormalDistribution5D(mu_, si_, ro_, min, max), seq_id(0) { }

    glm::vec5 sample(AbstractImportanceBuffer<NormalDistribution5D, TGenerator, glm::vec5>* buffer, TGenerator* gen)
    {
        return buffer->sample5D(seq_id, gen, xyzwvRange, min);
    }

private:
    uint32_t seq_id;
};

class GaussianMixtureModel5D : public Distribution5D
{
public:
    /**
     * @param roVec_ per-lobe correlation coefficients in order (xy, xz, xw, xv, yz, yw, yv, zw, zv, wv)
     */
    GaussianMixtureModel5D(std::vector<glm::vec5> const& muVec_, std::vector<glm::vec5> const& siVec_,
                           std::vector<NormalLobe5D::Correlations> const& roVec_, std::vector<Float> mixVec_,
                           glm::vec5 min_, glm::vec5 max_)
                           : Distribution5D(min_, max_), mix(std::move(mixVec_))
    {
        ASSERT(muVec_.size() == siVec_.size() && muVec_.size() == roVec_.size() && muVec_.size() == mix.size());

        lobes.reserve(muVec_.size());
        for (std::size_t i = 0; i < muVec_.size(); i++)
            lobes.emplace_back(muVec_[i], siVec_[i], roVec_[i]);

        maxValue = searchMaximum([this](glm::vec5 const& x) { return f(x); }, muVec_, siVec_, min, maxDomain);
    }

    [[nodiscard]] Float f(glm::vec5 const& x) const final
    {
        Float value = 0.0f;
        for (std::size_t i = 0; i < lobes.size(); i++)
            value += mix[i] * lobes[i].eval(x);

        return value;
    }

    /**
     * Numerical maximum over the domain, see searchMaximum
     */
    [[nodiscard]] Float max() const override
    {
        return maxValue;
    }

    [[nodiscard]] std::vector<NormalLobe5D> const& getLobes() const { return lobes; }
    [[nodiscard]] std::vector<Float> const& getMix() const { return mix; }

private:
    std::vector<NormalLobe5D> lobes;
    std::vector<Float> mix;
    Float maxValue = 0.0f;
};

template<class TGenerator>
class IGaussianMixtureModel5D : public GaussianMixtureModel5D
{
public:
    IGaussianMixtureModel5D(std::vector<glm::vec5> const& muVec_, std::vector<glm::vec5> const& siVec_,
                            std::vector<NormalLobe5D::Correlations> const& roVec_, std::vector<Float> mixVec_,
                            glm::vec5 min_, glm::vec5 max_)
        : GaussianMixtureModel5D(muVec_, siVec_, roVec_, std::move(mixVec_), min_, max_), seq_id(0) { }

    glm::vec5 sample(AbstractImportanceBuffer<GaussianMixtureModel5D, TGenerator, glm::vec5>* buffer, TGenerator* gen)
    {
        return buffer->sample5D(seq_id, gen, xyzwvRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Product of five independent 1D distributions, f(x) = f_0(x.x) f_1(x.y) f_2(x.z) f_3(x.w) f_4(x.v).
 * The domain is given by the domains of the marginal distributions.
 */
class ProductDistribution5D : public Distribution5D
{
public:
    using Marginals = std::array<std::shared_ptr<Distribution1D const>, 5>;

    explicit ProductDistribution5D(Marginals marginals_)
        : Distribution5D({ marginals_[0]->getXMin(), marginals_[1]->getXMin(), marginals_[2]->getXMin(),
                           marginals_[3]->getXMin(), marginals_[4]->getXMin() },
                         { marginals_[0]->getXMax(), marginals_[1]->getXMax(), marginals_[2]->getXMax(),
                           marginals_[3]->getXMax(), marginals_[4]->getXMax() }),
          marginals(std::move(marginals_)) { }

    [[nodiscard]] Float f(glm::vec5 const& x) const override
    {
        return marginals[0]->f(x.x) * marginals[1]->f(x.y) * marginals[2]->f(x.z) * marginals[3]->f(x.w) * marginals[4]->f(x.v);
    }

    [[nodiscard]] Float max() const final
    {
        return marginals[0]->max() * marginals[1]->max() * marginals[2]->max() * marginals[3]->max() * marginals[4]->max();
    }

private:
    Marginals marginals;
};

template<class TGenerator>
class IProductDistribution5D : public ProductDistribution5D
{
public:
    explicit IProductDistribution5D(Marginals marginals_)
        : ProductDistribution5D(std::move(marginals_)), seq_id(0) { }

    glm::vec5 sample(AbstractImportanceBuffer<ProductDistribution5D, TGenerator, glm::vec5>* buffer, TGenerator* gen)
    {
        return buffer->sample5D(seq_id, gen, xyzwvRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Unnormalized density exp(-R(x) / scale), where R is 5D Rosenbrock function
 * R(x) = sum_{i=0}^{3} (1 - x_i)^2 + b (x_{i+1} - x_i^2)^2
 */
class RosenbrockDistribution5D : public Distribution5D
{
public:
    RosenbrockDistribution5D(Float b_, Float scale_, glm::vec5 min, glm::vec5 max)
        : Distribution5D(min, max), b(b_), scale(scale_) { }

    [[nodiscard]] Float f(glm::vec5 const& x) const override
    {
        Float sum = 0.0f;
        for (int i = 0; i < 4; i++)
        {
            Float const a = 1.0f - x[i];
            Float const c = x[i + 1] - x[i] * x[i];
            sum += a * a + b * c * c;
        }

        return std::exp(-sum / scale);
    }

    /**
     * Maximum is located at (1, 1, 1, 1, 1)
     */
    [[nodiscard]] Float max() const final
    {
        return 1.0f;
    }

private:
    Float b;
    Float scale;
};

template<class TGenerator>
class IRosenbrockDistribution5D : public RosenbrockDistribution5D
{
public:
    IRosenbrockDistribution5D(Float b_, Float scale_, glm::vec5 min, glm::vec5 max)
        : RosenbrockDistribution5D(b_, scale_, min, max), seq_id(0) { }

    glm::vec5 sample(AbstractImportanceBuffer<RosenbrockDistribution5D, TGenerator, glm::vec5>* buffer, TGenerator* gen)
    {
        return buffer->sample5D(seq_id, gen, xyzwvRange, min);
    }

private:
    uint32_t seq_id;
};

/**
 * Unnormalized Gaussian falloff around the surface of a 5D hypersphere (4-sphere)
 */
class SphericalShellDistribution5D : public Distribution5D
{
public:
    SphericalShellDistribution5D(glm::vec5 center_, Float radius_, Float sigma_, glm::vec5 min, glm::vec5 max)
        : Distribution5D(min, max), center(center_), radius(radius_), sigma(sigma_) { }

    [[nodiscard]] Float f(glm::vec5 const& x) const override
    {
        Float const d = (glm::distance(x, center) - radius) / sigma;
        return std::exp(-0.5f * d * d);
    }

    [[nodiscard]] Float max() const final
    {
        return 1.0f;
    }

private:
    glm::vec5 center;
    Float radius;
    Float sigma;
};

template<class TGenerator>
class ISphericalShellDistribution5D : public SphericalShellDistribution5D
{
public:
    ISphericalShellDistribution5D(glm::vec5 center_, Float radius_, Float sigma_, glm::vec5 min, glm::vec5 max)
        : SphericalShellDistribution5D(center_, radius_, sigma_, min, max), seq_id(0) { }

    glm::vec5 sample(AbstractImportanceBuffer<SphericalShellDistribution5D, TGenerator, glm::vec5>* buffer, TGenerator* gen)
    {
        return buffer->sample5D(seq_id, gen, xyzwvRange, min);
    }

private:
    uint32_t seq_id;
};

} // namespace Importance

#endif //IMPORTANCE_DISTRIBUTIONS_MULTI_DISTRIBUTIONS_H
