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

#ifndef IMPORTANCE_DISTRIBUTIONS_GRID_H
#define IMPORTANCE_DISTRIBUTIONS_GRID_H

#include <cmath>
#include <vector>
#include <variant>
#include <shared/config.h>
#include <shared/distributions_1d.h>
#include <is/ivector.h>
#include <is/range.h>

namespace Importance
{

struct GridNode
{
    operator Float() const
    {
        return weight;
    }

    uint32_t id;
    // local function maximal value, for thresholding
    Float localMax;
    // spatial weight for combinatorics
    Float weight;
    // local function minimal value
    Float localMin;
};

/**
 * Points and weights of the Gauss-Legendre quadrature with n points, mapped to the interval [0, 1],
 * the weights sum to one. The rule integrates polynomials up to the degree 2n - 1 exactly.
 *
 * It is used by the grids of the higher dimensions, which can afford only a few points per axis
 * of a node: the trapezoidal and Simpson's rules are not accurate enough there, and the error of the
 * integral of a node is an error of its probability in the CLRS variant. The points lie inside of the
 * interval, the borders of the nodes are thus not evaluated.
 */
struct GaussLegendre
{
    explicit GaussLegendre(uint32_t n) : points(n), weights(n)
    {
        for (uint32_t i = 0; i < n; i++)
        {
            // Newton iterations from the Chebyshev estimate of the i-th root of the Legendre polynomial P_n
            double x = std::cos(M_PI * (double(i) + 0.75) / (double(n) + 0.5));
            double derivative = 1.0;
            for (int iteration = 0; iteration < 100; iteration++)
            {
                // p1 = P_n(x), p0 = P_{n-1}(x)
                double p0 = 1.0, p1 = x;
                for (uint32_t k = 2; k <= n; k++)
                {
                    double const p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / double(k);
                    p0 = p1;
                    p1 = p2;
                }

                derivative = n * (x * p1 - p0) / (x * x - 1.0);
                double const dx = p1 / derivative;
                x -= dx;
                if (std::abs(dx) < 1e-15)
                    break;
            }

            // the roots are found in the descending order
            points[n - 1 - i] = Float(0.5 * (x + 1.0));
            weights[n - 1 - i] = Float(1.0 / ((1.0 - x * x) * derivative * derivative));
        }
    }

    std::vector<Float> points;
    std::vector<Float> weights;
};

constexpr Float simpsonWeight(uint32_t idx, uint32_t intervals)
{
    return (idx == 0 || idx == intervals) ? 1.0f / 3.0f : (idx % 2 == 1 ? 4.0f / 3.0f : 2.0f / 3.0f);
}

static_assert(Constants::intervalSamples % 2 == 0, "Simpson's rule requires an even number of intervals");

template<typename TDistribution, int N = Constants::defaultVectorSize>
class AbstractGrid
{
public:
    explicit AbstractGrid(uint32_t nodeCount_) : nodeCount(nodeCount_), nodeVector(nullptr),
        heuristic(G_HEURISTIC_AREA) { }
    AbstractGrid() = default;
    virtual ~AbstractGrid()
    {
        delete nodeVector;
    }

    // grid owns the node vector
    AbstractGrid(AbstractGrid const&) = delete;
    AbstractGrid& operator=(AbstractGrid const&) = delete;

    virtual void prepare(TDistribution* /*distribution*/)
    {
        ASSERT_MESSAGE("", "AbstractGrid::prepare() not implemented");
    }

    virtual std::pair<GridRange, GridNode> sampleNode(Float const& /*r1*/)
    {
        ASSERT_MESSAGE("", "AbstractGrid::sampleNode() not implemented");
        return { GridRange{}, GridNode{} };
    }

    uint32_t getNodesCount() const
    {
        return nodeCount;
    }

    virtual GridRange getNodeGridRange(uint32_t /*nodeId*/)
    {
        ASSERT_MESSAGE("", "AbstractGrid::getNodeGridRange() not implemented");
        return {};
    }

    void setHeuristic(GridHeuristics heuristic_)
    {
        heuristic = heuristic_;
    }

    void clear()
    {
        nodes.clear();
        if (nodeVector)
        {
            nodeVector->clear();
            delete nodeVector;
            nodeVector = nullptr;
        }
    }

protected:
    uint32_t nodeCount;
    // index represents node ID
    std::vector<GridNode> nodes;
    StaticVector<GridNode, N>* nodeVector = nullptr;

    GridHeuristics heuristic;
};

template<int N = Constants::defaultVectorSize>
class Grid1D : public AbstractGrid<Distribution1D, N>
{
public:
    Grid1D(uint32_t nodeCount_, Float min_, Float max_) : AbstractGrid<Distribution1D, N>(nodeCount_),
        min(min_), max(max_)
    {
        ASSERT(min < max);
        nodeRange = (max - min) / Float(this->nodeCount);
    }

    Float weightHeuristic(Float nodeMax, Float acc)
    {
        switch (this->heuristic)
        {
            case G_HEURISTIC_AREA:
                return acc / Constants::intervalSamples;
            case G_HEURISTIC_MAX:
                return nodeMax;
            default:
                return 0.0f;
        }
    }

    void prepare(Distribution1D* distribution) override
    {
        this->clear();
        Float norm = 0.0f;
        Float offset = min;

        // fill node list with sampled values over the domain intervals
        for (uint32_t i = 0; i < this->nodeCount; ++i)
        {
            GridNode node {i, 0.0f, 0.0f, std::numeric_limits<Float>::max() };
            Float acc = 0.0f;
            // both borders of the node are included
            for (uint32_t j = 0; j <= Constants::intervalSamples; ++j)
            {
                Float value = distribution->f(offset + Float(j) * nodeRange / Float(Constants::intervalSamples));
                node.localMax = std::max(node.localMax, value);
                node.localMin = std::min(node.localMin, value);
                acc += value * simpsonWeight(j, Constants::intervalSamples);
            }
            node.weight = weightHeuristic(node.localMax, acc);
            offset += nodeRange;
            norm += node.weight;
            this->nodes.push_back(node);
        }

        // set node weight to be normalized value
        for (auto& node : this->nodes)
            node.weight = node.weight / norm;

#if DETAILED_DEBUG
        for (auto const& node : this->nodes)
            std::cout << node.weight << "\t\t" << node.localMax << std::endl;
#endif

        // release the vector of the previous preparation
        delete this->nodeVector;
        this->nodeVector = new StaticVector<GridNode, N>(this->nodes);
    }

    std::pair<GridRange, GridNode> sampleNode(Float const& r1) override
    {
        GridNode node = this->nodeVector->sample(r1);
        return { getNodeGridRange(node.id), node };
    }

    GridRange getNodeGridRange(uint32_t nodeId) override
    {
        Float const offset = min + nodeRange * Float(nodeId);
        RangeScalar range {offset, offset + nodeRange };
        return range;
    }

private:
    Float min;
    Float max;
    Float nodeRange;
};

template<int N = Constants::defaultVectorSize>
class GridCircular : public AbstractGrid<CircularDistribution, N>
{
public:
    explicit GridCircular(uint32_t nodeCount_) : AbstractGrid<CircularDistribution, N>(nodeCount_)
    {
        nodeRange = 2.0f * F_PI / Float(this->nodeCount);
    }

    Float weightHeuristic(Float nodeMax, Float acc)
    {
        switch (this->heuristic)
        {
            case G_HEURISTIC_AREA:
                return acc / Constants::intervalSamples;
            case G_HEURISTIC_MAX:
                return nodeMax;
            default:
                return 0.0f;
        }
    }

    void prepare(CircularDistribution* distribution) override
    {
        this->clear();
        Float norm = 0.0f;
        Float offset = 0.0f;

        // fill node list with sampled values over the domain intervals
        for (uint32_t i = 0; i < this->nodeCount; ++i)
        {
            GridNode node {i, 0.0f, 0.0f, std::numeric_limits<Float>::max() };
            Float acc = 0.0f;
            // both borders of the node are included
            for (uint32_t j = 0; j <= Constants::intervalSamples; ++j)
            {
                Float value = distribution->f(offset + Float(j) * nodeRange / Float(Constants::intervalSamples));
                node.localMax = std::max(node.localMax, value);
                node.localMin = std::min(node.localMin, value);
                acc += value * simpsonWeight(j, Constants::intervalSamples);
            }
            node.weight = weightHeuristic(node.localMax, acc);
            offset += nodeRange;
            norm += node.weight;
            this->nodes.push_back(node);
        }

        // set node weight to be normalized value
        for (auto& node : this->nodes)
            node.weight = node.weight / norm;

#if DETAILED_DEBUG
        for (auto const& node : this->nodes)
            std::cout << node.weight << "\t\t" << node.localMax << std::endl;
#endif

        // release the vector of the previous preparation
        delete this->nodeVector;
        this->nodeVector = new StaticVector<GridNode, N>(this->nodes);
    }

    std::pair<GridRange, GridNode> sampleNode(Float const& r1) override
    {
        GridNode node = this->nodeVector->sample(r1);
        return { getNodeGridRange(node.id), node };
    }

    GridRange getNodeGridRange(uint32_t nodeId) override
    {
        Float const offset = nodeRange * Float(nodeId);
        RangeScalar range {offset, offset + nodeRange };
        return range;
    }

private:
    Float nodeRange;
};

template<int N = Constants::defaultVectorSize>
class GridSpherical : public AbstractGrid<SphericalDistribution, N>
{
public:
    GridSpherical(uint32_t phiNodes_, uint32_t thetaNodes_)
        : AbstractGrid<SphericalDistribution, N>(phiNodes_ * thetaNodes_),
        phiNodes(phiNodes_), thetaNodes(thetaNodes_)
    {
        Float phiRange = (2.0f * F_PI) / phiNodes;
        Float thetaRange = F_PI / thetaNodes;
        nodeRange = { phiRange, thetaRange };
    }

    Float weightHeuristic(Float nodeMax, Float acc)
    {
        switch (this->heuristic)
        {
            case G_HEURISTIC_AREA:
                return acc / (Constants::intervalSamples * Constants::intervalSamples);
            case G_HEURISTIC_MAX:
                return nodeMax;
            default:
                return 0.0f;
        }
    }

    void prepare(SphericalDistribution* distribution) override
    {
        // prepare spherical grid
        this->clear();
        Float norm = 0.0f;
        glm::vec2 offset = { 0.0f, 0.0f };

        uint32_t nodeId = 0;
        for (uint32_t j = 0; j < thetaNodes; j++)
        {
            offset.x = 0;
            for (uint32_t i = 0; i < phiNodes; i++)
            {
                GridNode node {nodeId++, 0.0f, 0.0f, std::numeric_limits<Float>::max() };
                Float acc = 0.0f;

                // The nodes are sampled uniformly in the angles, see gridDensity() in ibuffer.h, the density
                // is thus multiplied by sin(theta) of the solid angle. The product is not monotone in theta
                // even for unimodal distributions, so the maximum is searched including the far borders
                // of the node.
                for (uint32_t x = 0; x <= Constants::intervalSamples; x++)
                {
                    for (uint32_t y = 0; y <= Constants::intervalSamples; y++)
                    {
                        Float phi = offset.x + Float(x) * nodeRange.x / Constants::intervalSamples;
                        Float theta = offset.y + Float(y) * nodeRange.y / Constants::intervalSamples;
                        Float sinTheta = std::sin(theta);

                        Float value = sinTheta * distribution->f(glm::vec3(std::cos(phi) * sinTheta,
                                                                           std::sin(phi) * sinTheta,
                                                                           std::cos(theta)));
                        node.localMax = std::max(node.localMax, value);
                        node.localMin = std::min(node.localMin, value);
                        acc += value * simpsonWeight(x, Constants::intervalSamples)
                               * simpsonWeight(y, Constants::intervalSamples);
                    }
                }

                offset.x += nodeRange.x;
                node.weight = weightHeuristic(node.localMax, acc);
                norm += node.weight;
                this->nodes.push_back(node);
            }
            offset.y += nodeRange.y;
        }

        // set node weight to be normalized value
        for (auto& node : this->nodes)
            node.weight = node.weight / norm;

#if DETAILED_DEBUG
        std::cout << "norm: " << norm << std::endl;
        for (auto const& node : this->nodes)
            std::cout << node.weight << "\t\t" << node.localMax << std::endl;
#endif

        // release the vector of the previous preparation
        delete this->nodeVector;
        this->nodeVector = new StaticVector<GridNode, N>(this->nodes);
    }

    std::pair<GridRange, GridNode> sampleNode(Float const& r1) override
    {
        GridNode node = this->nodeVector->sample(r1);
        return { getNodeGridRange(node.id), node };
    }

    GridRange getNodeGridRange(uint32_t nodeId) override
    {
        uint32_t col_offset = nodeId % phiNodes;
        uint32_t row_offset = nodeId / phiNodes;
        glm::vec2 const offset = glm::vec2(nodeRange.x * Float(col_offset), nodeRange.y * Float(row_offset));
        RangeVector range {offset, offset + nodeRange };
        return range;
    }

private:
    glm::vec2 nodeRange;

    uint32_t phiNodes;
    uint32_t thetaNodes;
};

template<int N = Constants::defaultVectorSize>
class Grid2D : public AbstractGrid<Distribution2D, N>
{
public:
    Grid2D(uint32_t xNodes_, uint32_t yNodes_, glm::vec2 min_, glm::vec2 max_)
        : AbstractGrid<Distribution2D, N>(xNodes_ * yNodes_),
          xNodes(xNodes_), yNodes(yNodes_), min(min_), max(max_)
    {
        nodeRange = (max - min) / glm::vec2(xNodes, yNodes);
    }

    virtual ~Grid2D() = default;

    Float weightHeuristic(Float nodeMax, Float acc)
    {
        switch (this->heuristic)
        {
            case G_HEURISTIC_AREA:
                return acc / (Constants::intervalSamples * Constants::intervalSamples);
            case G_HEURISTIC_MAX:
                return nodeMax;
            default:
                return 0.0f;
        }
    }

    void prepare(Distribution2D* distribution) override
    {
        // prepare 2D grid
        this->clear();
        Float norm = 0.0f;
        glm::vec2 offset = { min.x, min.y };

        uint32_t nodeId = 0;
        for (uint32_t j = 0; j < yNodes; j++)
        {
            offset.x = min.x;
            for (uint32_t i = 0; i < xNodes; i++)
            {
                GridNode node { nodeId++, 0.0f, 0.0f, std::numeric_limits<Float>::max() };
                Float acc = 0.0f;

                // both borders of the node are included
                for (uint32_t x = 0; x <= Constants::intervalSamples; x++)
                {
                    for (uint32_t y = 0; y <= Constants::intervalSamples; y++)
                    {
                        Float currentX = offset.x + Float(x) * nodeRange.x / Constants::intervalSamples;
                        Float currentY = offset.y + Float(y) * nodeRange.y / Constants::intervalSamples;

                        Float value = distribution->f(glm::vec2(currentX, currentY));
                        node.localMax = std::max(node.localMax, value);
                        node.localMin = std::min(node.localMin, value);
                        acc += value * simpsonWeight(x, Constants::intervalSamples)
                               * simpsonWeight(y, Constants::intervalSamples);
                    }
                }

                node.weight = weightHeuristic(node.localMax, acc);
                norm += node.weight;
                offset.x += nodeRange.x;
                this->nodes.push_back(node);
            }
            offset.y += nodeRange.y;
        }

        // set node weight to be normalized value
        for (auto& node : this->nodes)
            node.weight = node.weight / norm;

#if DETAILED_DEBUG
        std::cout << "norm: " << norm << std::endl;
        for (auto const& node : this->nodes)
            std::cout << node.weight << "\t\t" << node.localMax << std::endl;
#endif

        // release the vector of the previous preparation
        delete this->nodeVector;
        this->nodeVector = new StaticVector<GridNode, N>(this->nodes);
    }

    std::pair<GridRange, GridNode> sampleNode(Float const& r1) override
    {
        GridNode node = this->nodeVector->sample(r1);
        return { getNodeGridRange(node.id), node };
    }

    GridRange getNodeGridRange(uint32_t nodeId) override
    {
        uint32_t col_offset = nodeId % xNodes;
        uint32_t row_offset = nodeId / xNodes;
        glm::vec2 const offset = glm::vec2(min.x + nodeRange.x * Float(col_offset), min.y + nodeRange.y * Float(row_offset));
        RangeVector range {offset, offset + nodeRange };
        return range;
    }

private:
    glm::vec2 nodeRange;
    uint32_t xNodes;
    uint32_t yNodes;
    glm::vec2 min;
    glm::vec2 max;
};

/**
 * Regular 3D grid over an axis aligned box.
 * Each node is evaluated at Constants::intervalSamples3D^3 points, which cover the node including
 * its boundary, so that the neighbouring nodes share the values on their common faces.
 * The area heuristic integrates these values with the trapezoidal rule.
 */
template<int N = Constants::defaultVectorSize>
class Grid3D : public AbstractGrid<Distribution3D, N>
{
public:
    Grid3D(uint32_t xNodes_, uint32_t yNodes_, uint32_t zNodes_, glm::vec3 min_, glm::vec3 max_)
        : AbstractGrid<Distribution3D, N>(xNodes_ * yNodes_ * zNodes_),
          xNodes(xNodes_), yNodes(yNodes_), zNodes(zNodes_), min(min_), max(max_)
    {
        nodeRange = (max - min) / glm::vec3(xNodes, yNodes, zNodes);
    }

    virtual ~Grid3D() = default;

    Float weightHeuristic(Float nodeMax, Float acc)
    {
        uint32_t const s = Constants::intervalSamples3D;
        switch (this->heuristic)
        {
            case G_HEURISTIC_AREA:
                return acc / Float((s - 1) * (s - 1) * (s - 1));
            case G_HEURISTIC_MAX:
                return nodeMax;
            default:
                return 0.0f;
        }
    }

    void prepare(Distribution3D* distribution) override
    {
        // prepare 3D grid
        this->clear();
        this->nodes.reserve(this->nodeCount);
        Float norm = 0.0f;

        uint32_t const s = Constants::intervalSamples3D;
        glm::vec3 const step = nodeRange / Float(s - 1);

        uint32_t nodeId = 0;
        for (uint32_t k = 0; k < zNodes; k++)
        {
            for (uint32_t j = 0; j < yNodes; j++)
            {
                for (uint32_t i = 0; i < xNodes; i++)
                {
                    GridNode node { nodeId++, 0.0f, 0.0f, std::numeric_limits<Float>::max() };
                    glm::vec3 const offset = min + nodeRange * glm::vec3(i, j, k);
                    Float acc = 0.0f;

                    // boundary samples are shared with the neighbouring nodes, they are thus accumulated
                    // with half weight per axis (trapezoidal rule) to keep the node integral unbiased
                    auto const boundaryWeight = [s](uint32_t idx) { return (idx == 0 || idx == s - 1) ? 0.5f : 1.0f; };

                    for (uint32_t z = 0; z < s; z++)
                    {
                        for (uint32_t y = 0; y < s; y++)
                        {
                            for (uint32_t x = 0; x < s; x++)
                            {
                                Float value = distribution->f(offset + step * glm::vec3(x, y, z));
                                node.localMax = std::max(node.localMax, value);
                                node.localMin = std::min(node.localMin, value);
                                acc += value * boundaryWeight(x) * boundaryWeight(y) * boundaryWeight(z);
                            }
                        }
                    }

                    node.weight = weightHeuristic(node.localMax, acc);
                    norm += node.weight;
                    this->nodes.push_back(node);
                }
            }
        }

        // set node weight to be normalized value
        for (auto& node : this->nodes)
            node.weight = node.weight / norm;

#if DETAILED_DEBUG
        std::cout << "norm: " << norm << std::endl;
        for (auto const& node : this->nodes)
            std::cout << node.weight << "\t\t" << node.localMax << std::endl;
#endif

        // release the vector of the previous preparation
        delete this->nodeVector;
        this->nodeVector = new StaticVector<GridNode, N>(this->nodes);
    }

    std::pair<GridRange, GridNode> sampleNode(Float const& r1) override
    {
        GridNode node = this->nodeVector->sample(r1);
        return { getNodeGridRange(node.id), node };
    }

    GridRange getNodeGridRange(uint32_t nodeId) override
    {
        uint32_t const x = nodeId % xNodes;
        uint32_t const y = (nodeId / xNodes) % yNodes;
        uint32_t const z = nodeId / (xNodes * yNodes);
        glm::vec3 const offset = min + nodeRange * glm::vec3(x, y, z);
        RangeVector3 range { offset, offset + nodeRange };
        return range;
    }

private:
    glm::vec3 nodeRange;
    uint32_t xNodes;
    uint32_t yNodes;
    uint32_t zNodes;
    glm::vec3 min;
    glm::vec3 max;
};

/**
 * Regular 4D grid over an axis aligned box.
 * Each node is evaluated at Constants::intervalSamples4D^4 points of the Gauss-Legendre quadrature,
 * the area heuristic integrates these values. The nodes are selected with the probabilities given by
 * these integrals in the CLRS variant, an equidistant rule with the same number of points is not
 * accurate enough.
 *
 * The points do not cover the borders of the node and the density can exceed the largest of the
 * evaluated values. As the maximum of the node is the bound of the rejection sampling, it is refined
 * by a local search which starts in the point with the largest evaluated value, see searchMaximum.
 */
template<int N = Constants::defaultVectorSize>
class Grid4D : public AbstractGrid<Distribution4D, N>
{
public:
    Grid4D(uint32_t xNodes_, uint32_t yNodes_, uint32_t zNodes_, uint32_t wNodes_, glm::vec4 min_, glm::vec4 max_)
        : AbstractGrid<Distribution4D, N>(xNodes_ * yNodes_ * zNodes_ * wNodes_),
          xNodes(xNodes_), yNodes(yNodes_), zNodes(zNodes_), wNodes(wNodes_), min(min_), max(max_)
    {
        nodeRange = (max - min) / glm::vec4(xNodes, yNodes, zNodes, wNodes);
    }

    virtual ~Grid4D() = default;

    Float weightHeuristic(Float nodeMax, Float acc)
    {
        switch (this->heuristic)
        {
            // the weights of the quadrature sum to one, acc is the mean of the density over the node
            case G_HEURISTIC_AREA:
                return acc;
            case G_HEURISTIC_MAX:
                return nodeMax;
            default:
                return 0.0f;
        }
    }

    void prepare(Distribution4D* distribution) override
    {
        // prepare 4D grid
        this->clear();
        this->nodes.reserve(this->nodeCount);
        Float norm = 0.0f;

        uint32_t const s = Constants::intervalSamples4D;
        GaussLegendre const rule(s);
        std::vector<Float> const& p = rule.points;
        std::vector<Float> const& q = rule.weights;
        // initial step of the search of the maximum, about the distance of the evaluated points
        glm::vec4 const step = nodeRange / Float(s);
        auto const density = [distribution](glm::vec4 const& x) { return distribution->f(x); };

        for (uint32_t nodeId = 0; nodeId < this->nodeCount; nodeId++)
        {
            GridNode node { nodeId, 0.0f, 0.0f, std::numeric_limits<Float>::max() };
            glm::vec4 const offset = nodeOffset(nodeId);
            glm::vec4 maxPosition = offset;
            Float acc = 0.0f;

            for (uint32_t w = 0; w < s; w++)
            {
                for (uint32_t z = 0; z < s; z++)
                {
                    for (uint32_t y = 0; y < s; y++)
                    {
                        Float const outerWeight = q[w] * q[z] * q[y];
                        for (uint32_t x = 0; x < s; x++)
                        {
                            glm::vec4 const position = offset + nodeRange * glm::vec4(p[x], p[y], p[z], p[w]);
                            Float value = distribution->f(position);
                            if (value > node.localMax)
                            {
                                node.localMax = value;
                                maxPosition = position;
                            }
                            node.localMin = std::min(node.localMin, value);
                            acc += value * outerWeight * q[x];
                        }
                    }
                }
            }

            // the density can be larger between the evaluated points and on the borders of the node
            if (node.localMax > 0.0f)
                node.localMax = std::max(node.localMax, searchMaximum<glm::vec4>(density, { maxPosition }, { step },
                                                                                offset, offset + nodeRange));

            node.weight = weightHeuristic(node.localMax, acc);
            norm += node.weight;
            this->nodes.push_back(node);
        }

        // set node weight to be normalized value
        for (auto& node : this->nodes)
            node.weight = node.weight / norm;

#if DETAILED_DEBUG
        std::cout << "norm: " << norm << std::endl;
        for (auto const& node : this->nodes)
            std::cout << node.weight << "\t\t" << node.localMax << std::endl;
#endif

        // release the vector of the previous preparation
        delete this->nodeVector;
        this->nodeVector = new StaticVector<GridNode, N>(this->nodes);
    }

    std::pair<GridRange, GridNode> sampleNode(Float const& r1) override
    {
        GridNode node = this->nodeVector->sample(r1);
        return { getNodeGridRange(node.id), node };
    }

    GridRange getNodeGridRange(uint32_t nodeId) override
    {
        glm::vec4 const offset = nodeOffset(nodeId);
        RangeVector4 range { offset, offset + nodeRange };
        return range;
    }

private:
    /// node ID is x + xNodes * (y + yNodes * (z + zNodes * w))
    [[nodiscard]] glm::vec4 nodeOffset(uint32_t nodeId) const
    {
        uint32_t const x = nodeId % xNodes;
        uint32_t const y = (nodeId / xNodes) % yNodes;
        uint32_t const z = (nodeId / (xNodes * yNodes)) % zNodes;
        uint32_t const w = nodeId / (xNodes * yNodes * zNodes);
        return min + nodeRange * glm::vec4(x, y, z, w);
    }

    glm::vec4 nodeRange;
    uint32_t xNodes;
    uint32_t yNodes;
    uint32_t zNodes;
    uint32_t wNodes;
    glm::vec4 min;
    glm::vec4 max;
};

/**
 * Regular 5D grid over an axis aligned box.
 * Each node is evaluated at Constants::intervalSamples5D^5 points of the Gauss-Legendre quadrature,
 * the area heuristic integrates these values. The nodes are selected with the probabilities given by
 * these integrals in the CLRS variant, the equidistant rules are not accurate enough for the large
 * nodes of the 5D grid.
 *
 * The box buffer addresses at most 4096 nodes, i.e. 5 nodes per axis, the nodes are therefore large
 * and the density can exceed the largest of the evaluated values inside of a node. As the maximum of
 * the node is the bound of the rejection sampling, it is refined by a local search which starts in
 * the point with the largest evaluated value, see searchMaximum.
 */
template<int N = Constants::defaultVectorSize>
class Grid5D : public AbstractGrid<Distribution5D, N>
{
public:
    Grid5D(uint32_t xNodes_, uint32_t yNodes_, uint32_t zNodes_, uint32_t wNodes_, uint32_t vNodes_, glm::vec5 min_, glm::vec5 max_)
        : AbstractGrid<Distribution5D, N>(xNodes_ * yNodes_ * zNodes_ * wNodes_ * vNodes_),
          xNodes(xNodes_), yNodes(yNodes_), zNodes(zNodes_), wNodes(wNodes_), vNodes(vNodes_), min(min_), max(max_)
    {
        nodeRange = (max - min) / glm::vec5(xNodes, yNodes, zNodes, wNodes, vNodes);
    }

    virtual ~Grid5D() = default;

    Float weightHeuristic(Float nodeMax, Float acc)
    {
        switch (this->heuristic)
        {
            // the weights of the quadrature sum to one, acc is the mean of the density over the node
            case G_HEURISTIC_AREA:
                return acc;
            case G_HEURISTIC_MAX:
                return nodeMax;
            default:
                return 0.0f;
        }
    }

    void prepare(Distribution5D* distribution) override
    {
        // prepare 5D grid
        this->clear();
        this->nodes.reserve(this->nodeCount);
        Float norm = 0.0f;

        uint32_t const s = Constants::intervalSamples5D;
        GaussLegendre const rule(s);
        std::vector<Float> const& p = rule.points;
        std::vector<Float> const& q = rule.weights;
        // initial step of the search of the maximum, about the distance of the evaluated points
        glm::vec5 const step = nodeRange / Float(s);
        auto const density = [distribution](glm::vec5 const& x) { return distribution->f(x); };

        for (uint32_t nodeId = 0; nodeId < this->nodeCount; nodeId++)
        {
            GridNode node { nodeId, 0.0f, 0.0f, std::numeric_limits<Float>::max() };
            glm::vec5 const offset = nodeOffset(nodeId);
            glm::vec5 maxPosition = offset;
            Float acc = 0.0f;

            for (uint32_t v = 0; v < s; v++)
            {
                for (uint32_t w = 0; w < s; w++)
                {
                    Float const outerWeight = q[v] * q[w];
                    for (uint32_t z = 0; z < s; z++)
                    {
                        for (uint32_t y = 0; y < s; y++)
                        {
                            Float const innerWeight = outerWeight * q[z] * q[y];
                            for (uint32_t x = 0; x < s; x++)
                            {
                                glm::vec5 const position = offset + nodeRange * glm::vec5(p[x], p[y], p[z], p[w], p[v]);
                                Float value = distribution->f(position);
                                if (value > node.localMax)
                                {
                                    node.localMax = value;
                                    maxPosition = position;
                                }
                                node.localMin = std::min(node.localMin, value);
                                acc += value * innerWeight * q[x];
                            }
                        }
                    }
                }
            }

            // the density can be larger between the evaluated points and on the borders of the node
            if (node.localMax > 0.0f)
                node.localMax = std::max(node.localMax, searchMaximum<glm::vec5>(density, { maxPosition }, { step },
                                                                                offset, offset + nodeRange));

            node.weight = weightHeuristic(node.localMax, acc);
            norm += node.weight;
            this->nodes.push_back(node);
        }

        // set node weight to be normalized value
        for (auto& node : this->nodes)
            node.weight = node.weight / norm;

        // release the vector of the previous preparation
        delete this->nodeVector;
        this->nodeVector = new StaticVector<GridNode, N>(this->nodes);
    }

    std::pair<GridRange, GridNode> sampleNode(Float const& r1) override
    {
        GridNode node = this->nodeVector->sample(r1);
        return { getNodeGridRange(node.id), node };
    }

    GridRange getNodeGridRange(uint32_t nodeId) override
    {
        glm::vec5 const offset = nodeOffset(nodeId);
        RangeVector5 range { offset, offset + nodeRange };
        return range;
    }

private:
    /// node ID is x + xNodes * (y + yNodes * (z + zNodes * (w + wNodes * v)))
    [[nodiscard]] glm::vec5 nodeOffset(uint32_t nodeId) const
    {
        uint32_t const x = nodeId % xNodes;
        uint32_t const y = (nodeId / xNodes) % yNodes;
        uint32_t const z = (nodeId / (xNodes * yNodes)) % zNodes;
        uint32_t const w = (nodeId / (xNodes * yNodes * zNodes)) % wNodes;
        uint32_t const v = nodeId / (xNodes * yNodes * zNodes * wNodes);
        return min + nodeRange * glm::vec5(x, y, z, w, v);
    }

    glm::vec5 nodeRange;
    uint32_t xNodes;
    uint32_t yNodes;
    uint32_t zNodes;
    uint32_t wNodes;
    uint32_t vNodes;
    glm::vec5 min;
    glm::vec5 max;
};

} // namespace Importance

#endif // IMPORTANCE_DISTRIBUTIONS_GRID_H
