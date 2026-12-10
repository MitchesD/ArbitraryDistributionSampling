#include <shared/config.h>
#include <shared/sobolseq.h>

#ifndef SOBOL_H
#define SOBOL_H

namespace Importance
{

inline uint64_t sampleTEA(uint32_t v0, uint32_t v1, int rounds = 4)
{
	uint32_t sum = 0;

	for (int i=0; i<rounds; ++i) {
		sum += 0x9e3779b9;
		v0 += ((v1 << 4) + 0xA341316C) ^ (v1 + sum) ^ ((v1 >> 5) + 0xC8013EA4);
		v1 += ((v0 << 4) + 0xAD90777D) ^ (v0 + sum) ^ ((v0 >> 5) + 0x7E95761E);
	}

	return ((uint64_t) v1 << 32) + v0;
}

namespace math
{
inline int log2i(uint32_t value)
{
	int r = 0;
	while ((value >> r) != 0)
		r++;
	return r-1;
}

inline uint32_t roundToPowerOfTwo(uint32_t i)
{
	i--;
	i |= i >> 1; i |= i >> 2;
	i |= i >> 4; i |= i >> 8;
	i |= i >> 16;
	return i+1;
}

}

class SobolSampler
{
public:
	explicit SobolSampler(uint32_t samples) : m_sampleCount(samples), m_scramble(0)
	{
		m_resolution = 1; m_logResolution = 0;
		m_arrayStartDim = m_arrayEndDim = 5;
		m_pixelPosition = glm::vec2(0,0);
	}

	void setFilmResolution(const glm::vec2 &res, bool bucketed)
	{
		if (!bucketed) {
			m_resolution = 1;
			m_logResolution = 0;
		} else {
			uint32_t resolution = math::roundToPowerOfTwo(
				(uint32_t) std::max(res.x, res.y));

			m_resolution = (Float) resolution;
			m_logResolution = math::log2i(resolution);
		}
	}

	template <typename Iterator> void shuffle(uint32_t seed, Iterator it1, Iterator it2)
	{
		uint32_t ctr = 0;
		for (Iterator it = it2 - 1; it > it1; --it) {
			size_t size = it - it1;
			size_t value = std::max((size_t) (size * (sampleTEA(seed, ctr++)
					/ (Float) std::numeric_limits<uint64_t>::max())), size-1);
			std::iter_swap(it, it1 + value);
		}
	}

	void generate(const glm::vec2 &pos)
	{
		m_pixelPosition = pos;
		setSampleIndex(0);

		/* Dimensions reserved to sample array requests */
		m_arrayStartDim = 5;
		m_arrayEndDim = m_arrayStartDim +
				static_cast<uint32_t>(m_req1D.size() + 2 * m_req2D.size());

		uint32_t dim = m_arrayStartDim;
		for (size_t i=0; i<m_req1D.size(); i++) {
			for (size_t j=0; j<m_sampleCount * m_req1D[i]; ++j) {
				uint64_t idx = sobol::look_up(m_logResolution, (uint32_t) j, m_pixelPosition.x, m_pixelPosition.y, m_scramble);
				m_sampleArrays1D[i][j] = sobol::sample(idx, dim, m_scramble);
			}
			dim += 1;
		}

		for (size_t i=0; i<m_req2D.size(); i++) {
			for (size_t j=0; j<m_sampleCount * m_req2D[i]; ++j) {
				uint64_t idx = sobol::look_up(m_logResolution, (uint32_t) j, m_pixelPosition.x, m_pixelPosition.y, m_scramble);
				m_sampleArrays2D[i][j] = glm::vec2(
					sobol::sample(idx, dim, m_scramble),
					sobol::sample(idx, dim+1, m_scramble));
			}
			dim += 2;
		}
	}

	void advance()
	{
		setSampleIndex(m_sampleIndex + 1);
	}

	void setSampleIndex(size_t sampleIndex)
	{
		m_dimension = 0;
		m_dimension1DArray = m_dimension2DArray = 0;
		m_sampleIndex = sampleIndex;

		if (m_logResolution > 1 && m_pixelPosition.x >= 0) {
			/* Find the next sample that is located in the current pixel */
			m_sobolSampleIndex = sobol::look_up(m_logResolution, (uint32_t) m_sampleIndex,
					m_pixelPosition.x, m_pixelPosition.y, m_scramble);
		} else {
			m_sobolSampleIndex = (uint64_t) m_sampleIndex;
		}
	}

	Float next1D()
	{
		/* Skip over dimensions that were reserved to arrays */
		if (m_dimension >= m_arrayStartDim && m_dimension < m_arrayEndDim)
			m_dimension = m_arrayEndDim;

		if (m_dimension >= sobol::Matrices::num_dimensions)
			std::cerr << "Lookup dimension exceeds the direction number table size!\n";

		return sobol::sample(m_sobolSampleIndex, m_dimension++, m_scramble);
	}

	glm::vec2 next2D()
	{
		Float value1, value2;

		/* Skip over dimensions that were reserved to arrays */
		if (m_dimension + 1 >= m_arrayStartDim && m_dimension < m_arrayEndDim)
			m_dimension = m_arrayEndDim;

		if (m_dimension + 1 >= sobol::Matrices::num_dimensions)
			std::cerr << "Lookup dimension exceeds the direction number table size!\n";

		if (m_dimension == 0 && m_sobolSampleIndex != (uint64_t) m_sampleIndex) {
			value1 = sobol::sample(m_sobolSampleIndex, m_dimension++, m_scramble) * m_resolution - m_pixelPosition.x;
			value2 = sobol::sample(m_sobolSampleIndex, m_dimension++, m_scramble) * m_resolution - m_pixelPosition.y;
		} else {
			value1 = sobol::sample(m_sobolSampleIndex, m_dimension++, m_scramble);
			value2 = sobol::sample(m_sobolSampleIndex, m_dimension++, m_scramble);
		}

		return glm::vec2(value1, value2);
	}

	glm::vec3 next3D()
	{
		return { next1D(), next1D(), next1D() };
	}

	glm::vec4 next4D()
	{
		return { next1D(), next1D(), next1D(), next1D() };
	}

private:
	uint32_t m_sampleCount;
	uint32_t m_dimension;
	uint64_t m_scramble;
	uint64_t m_sobolSampleIndex;
	Float m_resolution;
	uint32_t m_logResolution;
	uint32_t m_arrayStartDim;
	uint32_t m_arrayEndDim;
	glm::vec2 m_pixelPosition;

	size_t m_sampleIndex;
	std::vector<size_t> m_req1D, m_req2D;
	std::vector<Float *> m_sampleArrays1D;
	std::vector<glm::vec2 *> m_sampleArrays2D;
	size_t m_dimension1DArray, m_dimension2DArray;
};

} // namespace Importance

#endif //SOBOL_H
