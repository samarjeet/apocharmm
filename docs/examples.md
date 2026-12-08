# Examples {#example_scripts}

Each page in this section shows one script from the `examples/` directory and
explains what it does. Build apoCHARMM and set up Python as described in the
[Installation section of the README](https://github.com/samarjeet/apocharmm#installation),
then run the scripts from the repository root, because they read `toppar/` and
`test/data/` by relative path. The scripts that write files name them `tmp_*`
in the current directory. Every script ends with the timer report, which
[Timer and Timer Report](@ref timer) describes.

**Energy and Minimization**

- @subpage example_energy
- @subpage example_minimization

**Dynamics**

- @subpage example_nve_leap_frog
- @subpage example_nve_velocity_verlet
- @subpage example_nvt_nose_hoover
- @subpage example_nvt_langevin_thermostat
- @subpage example_npt_langevin_piston

**Output and Restarts**

- @subpage example_restart
- @subpage example_dyna_subscriber

**Restraints**

- @subpage example_cons_harm
- @subpage example_distance_restraint
- @subpage example_geometric_restraint
