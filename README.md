# Fast and Robust Arbitrary Distribution Sampling

## Abstract
This paper proposes a novel, fast and precise sampling algorithm for arbitrary n-dimensional probability distributions.
State-of-the-art methods that can be used for general distributions are usually inefficient and fast methods are restricted typically to 1D or transformed distributins.
The proposed algorithm requires only probability density function and therefore is not limited to subset of distributions for which the cumulative distribution function and its inverse is known.
The proposed algorithm is faster at least 4$\times$ than any of common methods which are usable on general distributions.
Its precision and fitting to the desired distribution is comparable to the state-of-the-art and satisfy the statistical tests with typical errors less than 1\%.
The main idea is based on skipping unfitting samples from a uniform pseudo-random number generator to make it proportional to the sampled probability density.
The function is split into regions where each part utilizes a domain-limited rejection sampling that filters out unimportant states and counts the number of skips and stores them into a structure called a skipping sequence.
Skipping utilizes a compact precomputed acceleration structure, represented as an N-D grid.
The sampling from such a moderated generator selects the cell of the grid and jumps ahead a few states, according to a skipping sequence.
The skipping sequence can be computed just once, effectively stored on a drive and re-used whenever afterward.
The presented solution can be used in several graphical applications, as discussed in this paper.

# Authors
### Michal Vlnas<sup>1</sup>
* ivlnas@fit.vutbr.cz

### Pavel Zemčík<sup>1,2</sup>
* zemcik@fit.vutbr.cz
* Pavel.Zemcik@lut.fi

### Tomáš Milet<sup>1</sup>
* imilet@fit.vutbr.cz

<sup>1</sup>Brno Unviersity of Technology,
Faculty of Information Technology, Czech Republic

<sup>2</sup>Lappeenranta-Lahti University of Technology, School of Engineering Science, Finland

# Requirements
* C++20 compiler
* CMake 3.16 or higher
* Boost 1.58 or higher
* GLM
* NTL

# Notes
* The CLRS variant proposed in the paper is implemented in the class `RSWrappedAdvancedBuffer`
* And the DLRS is implemented in the class `RSWrappedGridBuffer`
* There are 3 more variants implemented in the project:
  * `RSBuffer` - the global rejection sampling with skipping sequence, it produces samples 1:1 with native RS
  * `RSAdvancedBuffer` - modified version of the previous method with skipping sequences average step size tuning parameters
  * `SetBuffer` - an experimental buffer based on sets, it is not recommended to use it, it is just for experimental purposes