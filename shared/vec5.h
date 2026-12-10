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

#pragma once

/**
 * Five-component vector for GLM, which ends with vec4.
 *
 * GLM declares the generic template glm::vec<L, T, Q> and defines it for L = 1..4. This header adds
 * the definition for L = 5 together with the aliases glm::vec5, glm::dvec5, glm::ivec5, glm::uvec5
 * and glm::bvec5. Components are named x, y, z, w, v.
 *
 * The component-wise GLM functions are written for any L and are dispatched over small helper
 * structures of glm::detail, these are defined here for L = 5 as well. Therefore the usual functions
 * work with vec5 without any other code, e.g. glm::dot, glm::length, glm::distance, glm::normalize,
 * glm::min, glm::max, glm::clamp, glm::abs, glm::sign, glm::floor, glm::sqrt, glm::pow, glm::exp,
 * glm::log, glm::mix, glm::lessThan, glm::equal, glm::all and glm::any, see the unit tests.
 * Matrices (mat5) and the functions written for the particular sizes (glm::cross, swizzles,
 * glm::value_ptr, glm::to_string) are not available.
 *
 * Written for GLM 0.9.9 and 1.0, it relies on the helpers functor1, functor2, functor2_vec_sca
 * and compute_dot of glm::detail.
 */

#include <cassert>
#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/vec4.hpp>
#include <glm/detail/_vectorize.hpp>

namespace glm
{

template<typename T, qualifier Q>
struct vec<5, T, Q>
{
    typedef T value_type;
    typedef vec<5, T, Q> type;
    typedef vec<5, bool, Q> bool_type;

    T x, y, z, w, v;

    // -- Component accesses --

    typedef length_t length_type;
    static constexpr length_type length() { return 5; }

    constexpr T& operator[](length_type i)
    {
        assert(i >= 0 && i < length());
        switch (i)
        {
            default:
            case 0: return x;
            case 1: return y;
            case 2: return z;
            case 3: return w;
            case 4: return v;
        }
    }

    constexpr T const& operator[](length_type i) const
    {
        assert(i >= 0 && i < length());
        switch (i)
        {
            default:
            case 0: return x;
            case 1: return y;
            case 2: return z;
            case 3: return w;
            case 4: return v;
        }
    }

    // -- Constructors --

    /// components are not initialized, same as the other GLM vectors
    vec() = default;
    constexpr vec(vec const&) = default;
    constexpr vec& operator=(vec const&) = default;

    constexpr explicit vec(T scalar) : x(scalar), y(scalar), z(scalar), w(scalar), v(scalar) { }
    constexpr vec(T x_, T y_, T z_, T w_, T v_) : x(x_), y(y_), z(z_), w(w_), v(v_) { }

    template<typename X, typename Y, typename Z, typename W, typename V>
    constexpr vec(X x_, Y y_, Z z_, W w_, V v_)
        : x(static_cast<T>(x_)), y(static_cast<T>(y_)), z(static_cast<T>(z_)), w(static_cast<T>(w_)), v(static_cast<T>(v_)) { }

    /// first four components from vec4
    template<typename A, typename B, qualifier P>
    constexpr vec(vec<4, A, P> const& xyzw, B v_)
        : x(static_cast<T>(xyzw.x)), y(static_cast<T>(xyzw.y)), z(static_cast<T>(xyzw.z)), w(static_cast<T>(xyzw.w)),
          v(static_cast<T>(v_)) { }

    /// conversion of the component type and of the qualifier
    template<typename U, qualifier P>
    constexpr explicit vec(vec<5, U, P> const& o)
        : x(static_cast<T>(o.x)), y(static_cast<T>(o.y)), z(static_cast<T>(o.z)), w(static_cast<T>(o.w)), v(static_cast<T>(o.v)) { }

    /// first four components
    [[nodiscard]] constexpr vec<4, T, Q> xyzw() const { return vec<4, T, Q>(x, y, z, w); }

    // -- Unary arithmetic operators --

    template<typename U>
    constexpr vec& operator+=(U scalar)
    {
        x += static_cast<T>(scalar); y += static_cast<T>(scalar); z += static_cast<T>(scalar);
        w += static_cast<T>(scalar); v += static_cast<T>(scalar);
        return *this;
    }

    template<typename U>
    constexpr vec& operator+=(vec<5, U, Q> const& o)
    {
        x += static_cast<T>(o.x); y += static_cast<T>(o.y); z += static_cast<T>(o.z);
        w += static_cast<T>(o.w); v += static_cast<T>(o.v);
        return *this;
    }

    template<typename U>
    constexpr vec& operator-=(U scalar)
    {
        x -= static_cast<T>(scalar); y -= static_cast<T>(scalar); z -= static_cast<T>(scalar);
        w -= static_cast<T>(scalar); v -= static_cast<T>(scalar);
        return *this;
    }

    template<typename U>
    constexpr vec& operator-=(vec<5, U, Q> const& o)
    {
        x -= static_cast<T>(o.x); y -= static_cast<T>(o.y); z -= static_cast<T>(o.z);
        w -= static_cast<T>(o.w); v -= static_cast<T>(o.v);
        return *this;
    }

    template<typename U>
    constexpr vec& operator*=(U scalar)
    {
        x *= static_cast<T>(scalar); y *= static_cast<T>(scalar); z *= static_cast<T>(scalar);
        w *= static_cast<T>(scalar); v *= static_cast<T>(scalar);
        return *this;
    }

    template<typename U>
    constexpr vec& operator*=(vec<5, U, Q> const& o)
    {
        x *= static_cast<T>(o.x); y *= static_cast<T>(o.y); z *= static_cast<T>(o.z);
        w *= static_cast<T>(o.w); v *= static_cast<T>(o.v);
        return *this;
    }

    template<typename U>
    constexpr vec& operator/=(U scalar)
    {
        x /= static_cast<T>(scalar); y /= static_cast<T>(scalar); z /= static_cast<T>(scalar);
        w /= static_cast<T>(scalar); v /= static_cast<T>(scalar);
        return *this;
    }

    template<typename U>
    constexpr vec& operator/=(vec<5, U, Q> const& o)
    {
        x /= static_cast<T>(o.x); y /= static_cast<T>(o.y); z /= static_cast<T>(o.z);
        w /= static_cast<T>(o.w); v /= static_cast<T>(o.v);
        return *this;
    }
};

// -- Unary operators --

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator+(vec<5, T, Q> const& a)
{
    return a;
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator-(vec<5, T, Q> const& a)
{
    return vec<5, T, Q>(-a.x, -a.y, -a.z, -a.w, -a.v);
}

// -- Binary operators --

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator+(vec<5, T, Q> const& a, vec<5, T, Q> const& b)
{
    return vec<5, T, Q>(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w, a.v + b.v);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator+(vec<5, T, Q> const& a, T scalar)
{
    return vec<5, T, Q>(a.x + scalar, a.y + scalar, a.z + scalar, a.w + scalar, a.v + scalar);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator+(T scalar, vec<5, T, Q> const& a)
{
    return vec<5, T, Q>(scalar + a.x, scalar + a.y, scalar + a.z, scalar + a.w, scalar + a.v);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator-(vec<5, T, Q> const& a, vec<5, T, Q> const& b)
{
    return vec<5, T, Q>(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w, a.v - b.v);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator-(vec<5, T, Q> const& a, T scalar)
{
    return vec<5, T, Q>(a.x - scalar, a.y - scalar, a.z - scalar, a.w - scalar, a.v - scalar);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator-(T scalar, vec<5, T, Q> const& a)
{
    return vec<5, T, Q>(scalar - a.x, scalar - a.y, scalar - a.z, scalar - a.w, scalar - a.v);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator*(vec<5, T, Q> const& a, vec<5, T, Q> const& b)
{
    return vec<5, T, Q>(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w, a.v * b.v);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator*(vec<5, T, Q> const& a, T scalar)
{
    return vec<5, T, Q>(a.x * scalar, a.y * scalar, a.z * scalar, a.w * scalar, a.v * scalar);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator*(T scalar, vec<5, T, Q> const& a)
{
    return vec<5, T, Q>(scalar * a.x, scalar * a.y, scalar * a.z, scalar * a.w, scalar * a.v);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator/(vec<5, T, Q> const& a, vec<5, T, Q> const& b)
{
    return vec<5, T, Q>(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w, a.v / b.v);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator/(vec<5, T, Q> const& a, T scalar)
{
    return vec<5, T, Q>(a.x / scalar, a.y / scalar, a.z / scalar, a.w / scalar, a.v / scalar);
}

template<typename T, qualifier Q>
constexpr vec<5, T, Q> operator/(T scalar, vec<5, T, Q> const& a)
{
    return vec<5, T, Q>(scalar / a.x, scalar / a.y, scalar / a.z, scalar / a.w, scalar / a.v);
}

// -- Boolean operators --

template<typename T, qualifier Q>
constexpr bool operator==(vec<5, T, Q> const& a, vec<5, T, Q> const& b)
{
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w && a.v == b.v;
}

template<typename T, qualifier Q>
constexpr bool operator!=(vec<5, T, Q> const& a, vec<5, T, Q> const& b)
{
    return !(a == b);
}

// -- Aliases --

typedef vec<5, float, defaultp> vec5;
typedef vec<5, double, defaultp> dvec5;
typedef vec<5, int, defaultp> ivec5;
typedef vec<5, unsigned int, defaultp> uvec5;
typedef vec<5, bool, defaultp> bvec5;

// -- Helpers of the generic GLM functions --

namespace detail
{

template<template<length_t L, typename T, qualifier Q> class vec, typename R, typename T, qualifier Q>
struct functor1<vec, 5, R, T, Q>
{
    constexpr static vec<5, R, Q> call(R (*Func)(T x), vec<5, T, Q> const& a)
    {
        return vec<5, R, Q>(Func(a.x), Func(a.y), Func(a.z), Func(a.w), Func(a.v));
    }
};

template<template<length_t L, typename T, qualifier Q> class vec, typename T, qualifier Q>
struct functor2<vec, 5, T, Q>
{
    static vec<5, T, Q> call(T (*Func)(T x, T y), vec<5, T, Q> const& a, vec<5, T, Q> const& b)
    {
        return vec<5, T, Q>(Func(a.x, b.x), Func(a.y, b.y), Func(a.z, b.z), Func(a.w, b.w), Func(a.v, b.v));
    }
};

template<template<length_t L, typename T, qualifier Q> class vec, typename T, qualifier Q>
struct functor2_vec_sca<vec, 5, T, Q>
{
    static vec<5, T, Q> call(T (*Func)(T x, T y), vec<5, T, Q> const& a, T b)
    {
        return vec<5, T, Q>(Func(a.x, b), Func(a.y, b), Func(a.z, b), Func(a.w, b), Func(a.v, b));
    }
};

template<typename T, qualifier Q, bool Aligned>
struct compute_dot<vec<5, T, Q>, T, Aligned>
{
    constexpr static T call(vec<5, T, Q> const& a, vec<5, T, Q> const& b)
    {
        return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w + a.v * b.v;
    }
};

} // namespace detail

} // namespace glm
