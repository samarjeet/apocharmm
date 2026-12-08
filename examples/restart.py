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


def run0(
    box_dims: list[float],
    random_seed: int,
    temperature: float,
    use_holonomic_constraints: bool,
    time_step: float,
    num_steps: int,
) -> None:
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
    # center-of-mass removal, here every 1000 steps, and the thermostat mass is
    # the estimate, 0.2 times the total mass.
    integrator = apo.CudaNoseHooverIntegrator(time_step)
    integrator.setRemoveCenterOfMassFrequency(1000)
    integrator.setCharmmContext(ctx)
    integrator.setReferenceTemperature(temperature)
    integrator.setThermostatMass(integrator.estimateThermostatMass())

    # Create a DCD and restart file subscriber
    dcd = apo.DcdSubscriber("tmp_nvt_nose_hoover_0.dcd", 1000)
    rst = apo.RestartSubscriber("tmp_nvt_nose_hoover_0.rst", num_steps)

    # Subscribe the DCD and restart subscribers to the integrator
    integrator.subscribe(dcd)
    integrator.subscribe(rst)

    # Run simulation
    integrator.propagate(num_steps)

    print("T_ref  = {}".format(integrator.getReferenceTemperature()))
    print("T_avg  = {}".format(integrator.getAverageTemperature()))
    print("T_inst = {}".format(integrator.getInstantaneousTemperature()))

    return


def run1(
    box_dims: list[float],
    temperature: float,
    use_holonomic_constraints: bool,
    time_step: float,
    num_steps: int,
) -> None:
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
    ctx.useHolonomicConstraints(use_holonomic_constraints)

    # Setup the integrator. The restart file holds the state of the heat bath
    # but not its mass or the reference temperature.
    integrator = apo.CudaNoseHooverIntegrator(time_step)
    integrator.setRemoveCenterOfMassFrequency(1000)
    integrator.setCharmmContext(ctx)
    integrator.setReferenceTemperature(temperature)
    integrator.setThermostatMass(integrator.estimateThermostatMass())
    integrator.initializeFromRestartFile("tmp_nvt_nose_hoover_0.rst")

    # Create a DCD and restart file subscriber
    dcd = apo.DcdSubscriber("tmp_nvt_nose_hoover_1.dcd", 1000)
    rst = apo.RestartSubscriber("tmp_nvt_nose_hoover_1.rst", num_steps)

    # Subscribe the DCD and restart subscribers to the integrator
    integrator.subscribe(dcd)
    integrator.subscribe(rst)

    # Run simulation
    integrator.propagate(num_steps)

    print("T_ref  = {}".format(integrator.getReferenceTemperature()))
    print("T_avg  = {}".format(integrator.getAverageTemperature()))
    print("T_inst = {}".format(integrator.getInstantaneousTemperature()))

    return


def main(argc: int, argv: list[str]) -> int:
    # Input variables
    box_dims = [50.0, 50.0, 50.0]
    random_seed = 314159
    temperature = 300.0
    use_holonomic_constraints = True
    num_steps = 10000
    time_step = 0.002

    # Set up simulation, run, and generate a restart file
    run0(
        box_dims,
        random_seed,
        temperature,
        use_holonomic_constraints,
        time_step,
        num_steps,
    )

    # Set up simulation from restart file and continue running
    run1(
        box_dims,
        temperature,
        use_holonomic_constraints,
        time_step,
        num_steps,
    )

    return 0


if __name__ == "__main__":
    main(len(sys.argv), sys.argv)
