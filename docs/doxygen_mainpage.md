# apoCHARMM

apoCHARMM runs molecular dynamics with the CHARMM force fields on NVIDIA GPUs.
It reads CHARMM topology, parameter, and coordinate files, minimizes and
propagates the system on the GPU, and writes DCD trajectories, restart files,
and energy tables in CHARMM's formats. The `apocharmm` Python package runs a
simulation from a script.

**Contents**

The manual has five sections. Getting Started takes you from installation to a
first simulation. The examples are complete scripts for common tasks. The User
Guide explains each subsystem on its own page: how to set it up from Python,
how to use it, and what to watch out for. The API Reference indexes the
reference entries generated from the Python and C++ code. The Developer Guide
is for people working on apoCHARMM itself: the architecture, the coding
conventions, the C ABI, and the internals of each subsystem.

- @subpage getting_started
- @subpage example_scripts
- @subpage user_guide
- @subpage api_reference
- @subpage developer_guide

**Citing apoCHARMM**

Any work that uses apoCHARMM should cite:

S. Prasad, F. Aviat, J. E. Gonzales II, and B. R. Brooks, "apoCHARMM:
High-performance molecular dynamics simulations on GPUs for advanced simulation
methods,"
[J. Chem. Phys. 162, 182501 (2025)](https://pubs.aip.org/aip/jcp/article/162/18/182501/3346618).
