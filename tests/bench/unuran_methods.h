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

#ifndef IMPORTANCE_BENCH_UNURAN_METHODS_H
#define IMPORTANCE_BENCH_UNURAN_METHODS_H

#include <array>
#include <cmath>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <unuran.h>
#include "methods.h"

/**
 * UNU.RAN generators wrapped into the sampler protocol of methods.h.
 *
 * Univariate distributions use the built-in UNU.RAN distribution objects restricted to
 * the domain, multivariate ones either the built-in multinormal distribution or a generic
 * distribution object whose PDF calls f() of our distribution.
 */
namespace Importance::Bench
{

using UnurMethod = std::function<UNUR_PAR*(const UNUR_DISTR*)>;
using UnurDistributionFactory = std::function<UNUR_DISTR*()>;

/**
 * Owns UNU.RAN generator, throws when the method cannot be initialized for the distribution
 */
class UnurGenerator
{
public:
    UnurGenerator(UnurDistributionFactory const& makeDistribution, UnurMethod const& method, std::string const& name)
    {
        UNUR_DISTR* distribution = makeDistribution();
        if (distribution == nullptr)
            throw std::runtime_error("UNU.RAN: distribution object could not be created");

        UNUR_PAR* parameters = method(distribution);
        if (parameters == nullptr)
        {
            unur_distr_free(distribution);
            throw std::runtime_error("UNU.RAN: method " + name + " is not applicable to the distribution");
        }

        // parameter object is consumed by the init call, generator keeps own copy of the distribution
        gen = unur_init(parameters);
        unur_distr_free(distribution);
        if (gen == nullptr)
            throw std::runtime_error("UNU.RAN: method " + name + " failed to initialize");
    }

    ~UnurGenerator()
    {
        if (gen != nullptr)
            unur_free(gen);
    }

    UnurGenerator(UnurGenerator const&) = delete;
    UnurGenerator& operator=(UnurGenerator const&) = delete;

    // generator is intentionally not reinitialized, failed reinit would leave it in unusable state
    void restart() { }
    [[nodiscard]] Counters counters() const { return { }; }

protected:
    UNUR_GEN* gen = nullptr;
};

class UnurSampler1D : public UnurGenerator
{
public:
    using UnurGenerator::UnurGenerator;

    FORCE_INLINE double operator()()
    {
        return unur_sample_cont(gen);
    }
};

template<int TDim>
class UnurSamplerVec : public UnurGenerator
{
public:
    using UnurGenerator::UnurGenerator;

    FORCE_INLINE std::array<double, TDim> operator()()
    {
        std::array<double, TDim> x;
        unur_sample_vec(gen, x.data());
        return x;
    }
};

/**
 * Built-in univariate distribution restricted to the domain
 * @param create one of the unur_distr_* functions
 */
inline UnurDistributionFactory unurStandard1D(UNUR_DISTR* (*create)(const double*, int), std::vector<double> params,
                                              double lo, double hi)
{
    return [=]() -> UNUR_DISTR*
    {
        UNUR_DISTR* distribution = create(params.data(), int(params.size()));
        if (distribution == nullptr)
            return nullptr;

        unur_distr_cont_set_domain(distribution, lo, hi);
        // mode and area below the PDF of the truncated distribution, required by some of the methods
        unur_distr_cont_upd_mode(distribution);
        unur_distr_cont_upd_pdfarea(distribution);
        return distribution;
    };
}

/**
 * Built-in multinormal distribution restricted to the rectangular domain
 */
template<int TDim>
UnurDistributionFactory unurMultinormal(NormalParameters<TDim> const& p, std::array<double, TDim> const& lo,
                                        std::array<double, TDim> const& hi)
{
    return [=]() -> UNUR_DISTR*
    {
        UNUR_DISTR* distribution = unur_distr_multinormal(TDim, p.mean.data(), p.covariance.data());
        if (distribution == nullptr)
            return nullptr;

        unur_distr_cvec_set_domain_rect(distribution, lo.data(), hi.data());
        return distribution;
    };
}

template<class TDistribution>
double unurPdfCallback(const double* x, UNUR_DISTR* distribution)
{
    auto const* d = static_cast<TDistribution const*>(unur_distr_get_extobj(distribution));

    Domain<TDistribution> v{};
    for (int axis = 0; axis < dimOf<Domain<TDistribution>>; axis++)
        at(v, axis) = Float(x[axis]);

    return double(d->f(v));
}

/**
 * Generic multivariate distribution, the PDF is evaluated by our distribution object
 */
template<class TDistribution>
UnurDistributionFactory unurGenericVec(std::shared_ptr<TDistribution> d)
{
    return [d]() -> UNUR_DISTR*
    {
        using TDomain = Domain<TDistribution>;
        constexpr int dim = dimOf<TDomain>;

        UNUR_DISTR* distribution = unur_distr_cvec_new(dim);
        if (distribution == nullptr)
            return nullptr;

        TDomain const min = domainMin(*d);
        TDomain const max = domainMax(*d);
        TDomain const mode = findMode(*d);

        std::array<double, dim> lo{}, hi{}, center{};
        for (int axis = 0; axis < dim; axis++)
        {
            lo[axis] = at(min, axis);
            hi[axis] = at(max, axis);
            center[axis] = at(mode, axis);
        }

        unur_distr_set_extobj(distribution, d.get());
        unur_distr_cvec_set_pdf(distribution, unurPdfCallback<TDistribution>);
        unur_distr_cvec_set_domain_rect(distribution, lo.data(), hi.data());
        unur_distr_cvec_set_mode(distribution, center.data());
        unur_distr_cvec_set_center(distribution, center.data());
        return distribution;
    };
}

/**
 * Bounding rectangle of the acceptance region of the multivariate ratio-of-uniforms method (r = 1)
 * with the centre in the mode of the distribution:
 *   v = f(x)^(1/(dim+1)),  u_i = (x_i - mode_i) * f(x)^(1/(dim+1))
 */
template<int TDim>
struct RouRectangle
{
    double vMax;
    std::array<double, TDim> uMin;
    std::array<double, TDim> uMax;
};

/**
 * UNU.RAN searches the rectangle by local optimization started in the centre, which does not
 * find the right one for multi-modal or strongly curved densities and the generated samples
 * then do not follow the distribution. The rectangle is therefore searched over the whole domain.
 */
template<class TDistribution>
RouRectangle<dimOf<Domain<TDistribution>>> findRouRectangle(TDistribution& d)
{
    using TDomain = Domain<TDistribution>;
    constexpr int dim = dimOf<TDomain>;

    TDomain const mode = findMode(d);
    double const exponent = 1.0 / double(dim + 1);
    // small margin covers the resolution of the search
    double const margin = 1.02;

    RouRectangle<dim> r{};
    r.vMax = std::pow(double(d.f(mode)), exponent) * margin;
    for (int axis = 0; axis < dim; axis++)
    {
        for (double const dir : { -1.0, 1.0 })
        {
            auto objective = [&](TDomain const& x)
            {
                return dir * double(at(x, axis) - at(mode, axis)) * std::pow(double(d.f(x)), exponent);
            };

            double const bound = dir * objective(maximize(d, objective)) * margin;
            (dir < 0.0 ? r.uMin : r.uMax)[axis] = bound;
        }
    }

    return r;
}

/**
 * VNROU method with explicitly given bounding rectangle. The rectangle is searched once
 * and shared by all generators, so the search is not part of the measured setup of the generator.
 */
template<class TDistribution>
UnurMethod unurVnrouWithRectangle(std::shared_ptr<TDistribution> d)
{
    constexpr int dim = dimOf<Domain<TDistribution>>;
    auto rectangle = std::make_shared<std::optional<RouRectangle<dim>>>();

    return [d, rectangle](const UNUR_DISTR* distribution) -> UNUR_PAR*
    {
        if (!rectangle->has_value())
            *rectangle = findRouRectangle(*d);

        UNUR_PAR* parameters = unur_vnrou_new(distribution);
        if (parameters == nullptr)
            return nullptr;

        auto& r = **rectangle;
        unur_vnrou_set_u(parameters, r.uMin.data(), r.uMax.data());
        unur_vnrou_set_v(parameters, r.vMax);
        return parameters;
    };
}

/**
 * Generic univariate distribution, the PDF is evaluated by our distribution object.
 * The mode is searched once and shared by all generators.
 */
template<class TDistribution>
double unurPdfCallback1D(double x, const UNUR_DISTR* distribution)
{
    auto const* d = static_cast<TDistribution const*>(unur_distr_get_extobj(distribution));
    return double(d->f(Float(x)));
}

template<class TDistribution>
UnurDistributionFactory unurGenericCont(std::shared_ptr<TDistribution> d)
{
    auto mode = std::make_shared<std::optional<Float>>();

    return [d, mode]() -> UNUR_DISTR*
    {
        if (!mode->has_value())
            *mode = findMode(*d);

        UNUR_DISTR* distribution = unur_distr_cont_new();
        if (distribution == nullptr)
            return nullptr;

        unur_distr_set_extobj(distribution, d.get());
        unur_distr_cont_set_pdf(distribution, unurPdfCallback1D<TDistribution>);
        unur_distr_cont_set_domain(distribution, double(d->getXMin()), double(d->getXMax()));
        unur_distr_cont_set_mode(distribution, double(**mode));
        unur_distr_cont_set_center(distribution, double(**mode));
        // densities of our distributions are normalized
        unur_distr_cont_set_pdfarea(distribution, 1.0);
        return distribution;
    };
}

/**
 * NROU method with explicitly given bounding rectangle, see unurVnrouWithRectangle
 */
template<class TDistribution>
UnurMethod unurNrouWithRectangle(std::shared_ptr<TDistribution> d)
{
    struct Setup
    {
        RouRectangle<1> rectangle;
        double center;
    };
    auto setup = std::make_shared<std::optional<Setup>>();

    return [d, setup](const UNUR_DISTR* distribution) -> UNUR_PAR*
    {
        if (!setup->has_value())
            *setup = Setup{ findRouRectangle(*d), double(findMode(*d)) };

        UNUR_PAR* parameters = unur_nrou_new(distribution);
        if (parameters == nullptr)
            return nullptr;

        auto& s = **setup;
        unur_nrou_set_center(parameters, s.center);
        unur_nrou_set_u(parameters, s.rectangle.uMin[0], s.rectangle.uMax[0]);
        unur_nrou_set_v(parameters, s.rectangle.vMax);
        return parameters;
    };
}

} // namespace Importance::Bench

#endif // IMPORTANCE_BENCH_UNURAN_METHODS_H
