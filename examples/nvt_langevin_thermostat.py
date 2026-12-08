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
    box_dims = [50.0, 50.0, 50.0]
    random_seed = 314159
    temperature = 300.0
    use_holonomic_constraints = True
    num_steps = 10000
    time_step = 0.002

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

    # Setup the integrator
    integrator = apo.CudaLangevinThermostatIntegrator(time_step)
    integrator.setThermostatFriction(1.0)
    integrator.setThermostatRngSeed(random_seed)
    integrator.setCharmmContext(ctx)
    integrator.setReferenceTemperature(temperature)

    # Create a DCD and restart file subscriber
    dcd = apo.DcdSubscriber("tmp_nvt_langevin_thermostat.dcd", 1000)
    rst = apo.RestartSubscriber("tmp_nvt_langevin_thermostat.rst", num_steps)

    # Subscribe the DCD and restart subscribers to the integrator
    integrator.subscribe(dcd)
    integrator.subscribe(rst)

    # Run simulation
    integrator.propagate(num_steps)

    print("T_ref  = {}".format(integrator.getReferenceTemperature()))
    print("T_avg  = {}".format(integrator.getAverageTemperature()))
    print("T_inst = {}".format(integrator.getInstantaneousTemperature()))

    return 0


if __name__ == "__main__":
    main(len(sys.argv), sys.argv)
