# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

import apocharmm as apo
import sys


def main(argc: int, argv: list[str]) -> int:
    # Input variables
    box_dims: list[float] = [50.0, 50.0, 50.0]
    random_seed: int = 314159
    temperature: float = 300.0
    use_holonomic_constraints: bool = True
    num_steps: int = 1000
    time_step: float = 0.001
    report_frequency: int = 100

    # Load CHARMM force field
    prm = apo.CharmmParameters("toppar/toppar_water_ions.str")

    # Load PSF and coordinates
    psf = apo.CharmmPsf("test/data/waterbox.psf")
    crd = apo.CharmmCrd("test/data/waterbox.crd")

    # Setup the CharmmContext
    ctx = apo.CharmmContext(psf, prm)
    ctx.setCrystalType(apo.CrystalType.CUBIC)
    ctx.setBoxDimensions(box_dims)
    ctx.setCoordinates(crd)
    ctx.setRandomSeed(random_seed)
    ctx.assignVelocitiesAtTemperature(temperature)
    ctx.useHolonomicConstraints(use_holonomic_constraints)

    # Setup the integrator. Dynamics with particle-mesh Ewald needs the
    # center-of-mass removal, here every 1000 steps. Without a thermostat, the
    # integrator conserves the total energy.
    integrator = apo.CudaVelocityVerletIntegrator(time_step)
    integrator.setRemoveCenterOfMassFrequency(1000)
    integrator.setCharmmContext(ctx)

    # Without a path, the DynaSubscriber writes CHARMM's DYNA energy blocks to
    # standard output: the header and a step-0 block when the run starts, then a
    # block every report_frequency steps. The total energy in the TOTEner column
    # stays nearly constant while the kinetic and potential energies exchange.
    dyna = apo.DynaSubscriber(report_frequency=report_frequency)
    integrator.subscribe(dyna)

    # Run simulation
    integrator.propagate(num_steps)

    print("T_avg  = {}".format(integrator.getAverageTemperature()))
    print("T_inst = {}".format(integrator.getInstantaneousTemperature()))

    return 0


if __name__ == "__main__":
    main(len(sys.argv), sys.argv)
