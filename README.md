# Fast and Robust Arbitrary Distribution Sampling
This repository contains the implementation of the methods described in the paper "Fast and Robust Arbitrary Distribution Sampling" by Michal Vlnas et al. The methods are based on rejection sampling and are designed to efficiently sample from arbitrary distributions in multiple dimensions.

## Authors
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