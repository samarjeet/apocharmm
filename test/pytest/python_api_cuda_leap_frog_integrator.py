# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

from __future__ import annotations

import sys

import apocharmm as apo

import apo_test_helpers as apo_test

BOX_DIMENSIONS: list[float] = [50.0, 50.0, 50.0]
RANDOM_SEED: int = 314159
TEMPERATURE: float = 300.0
TIME_STEP: float = 0.001
NUM_STEPS: int = 5
TOLERANCE: float = 1.0e-10
DETERMINISTIC_TOLERANCE: float = 0.0


def create_context() -> apo.CharmmContext:
    prm_path: str = apo_test.require_file(
        apo_test.get_toppar_dir() / "toppar_water_ions.str"
    )
    psf_path: str = apo_test.require_file(apo_test.get_data_dir() / "nacl_pair.psf")
    crd_path: str = apo_test.require_file(apo_test.get_data_dir() / "nacl_pair.cor")

    prm = apo.CharmmParameters(prm_path)
    psf = apo.CharmmPsf(psf_path)
    crd = apo.CharmmCrd(crd_path)

    ctx = apo.CharmmContext(psf, prm)
    ctx.setBoxDimensions(BOX_DIMENSIONS)
    ctx.setCoordinates(crd)
    ctx.useHolonomicConstraints(False)
    ctx.setRandomSeed(RANDOM_SEED)
    ctx.assignVelocitiesAtTemperature(TEMPERATURE)

    return ctx


def create_integrator() -> apo.CudaLeapFrogIntegrator:
    integrator = apo.CudaLeapFrogIntegrator(TIME_STEP)
    integrator.setRemoveCenterOfMassFrequency(1000)
    return integrator


def check_construction() -> None:
    print("Checking CudaLeapFrogIntegrator construction...")

    integrator = apo.CudaLeapFrogIntegrator(TIME_STEP)
    apo_test.assert_equal(
        "CudaLeapFrogIntegrator.getIntegratorName",
        integrator.getIntegratorName(),
        "CudaLeapFrogIntegrator",
    )
    apo_test.assert_close(
        "CudaLeapFrogIntegrator default reference temperature",
        integrator.getReferenceTemperature(),
        298.15,
        TOLERANCE,
    )
    apo_test.assert_equal(
        "CudaLeapFrogIntegrator default center-of-mass removal frequency",
        integrator.getRemoveCenterOfMassFrequency(),
        0,
    )
    integrator.close()

    # The thermostat and piston integrators derive from the leapfrog one, as
    # they do in C++.
    for derived_class in (
        apo.CudaLangevinThermostatIntegrator,
        apo.CudaNoseHooverIntegrator,
        apo.CudaLangevinPistonIntegrator,
    ):
        derived: apo.CudaLeapFrogIntegrator = derived_class(TIME_STEP)
        apo_test.assert_equal(
            f"{derived_class.__name__} is a CudaLeapFrogIntegrator",
            isinstance(derived, apo.CudaLeapFrogIntegrator),
            True,
        )
        derived.close()

    apo_test.expect_apo_error(
        "CudaLeapFrogIntegrator construction rejects zero time step",
        lambda: apo.CudaLeapFrogIntegrator(0.0),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Time step must be positive; observed 0.000000",
        "CudaLeapFrogIntegrator construction",
    )

    return


def check_validation() -> None:
    print("Checking CudaLeapFrogIntegrator validation...")

    integrator = create_integrator()

    apo_test.expect_apo_error(
        "CudaLeapFrogIntegrator.propagate rejects missing CharmmContext",
        lambda: integrator.propagate(1),
        apo.APO_STATUS_NOT_INITIALIZED,
        "CharmmContext must be set before propagation",
        "CudaIntegrator.propagate(num_steps)",
    )

    ctx = create_context()
    integrator.setCharmmContext(ctx)

    integrator.setRemoveCenterOfMassFrequency(0)
    apo_test.expect_apo_error(
        "CudaLeapFrogIntegrator.propagate requires center-of-mass removal",
        lambda: integrator.propagate(1),
        apo.APO_STATUS_NOT_INITIALIZED,
        "Dynamics with particle-mesh Ewald needs a positive center-of-mass "
        "removal frequency",
        "CudaIntegrator.propagate(num_steps)",
    )

    integrator.close()

    return


def check_short_propagation() -> None:
    print("Checking CudaLeapFrogIntegrator short propagation...")

    ctx = create_context()
    integrator = create_integrator()

    integrator.setCharmmContext(ctx)
    integrator.setPressureFrequency(1)

    initial_coordinates_charges: list[list[float]] = ctx.getCoordinatesCharges()

    integrator.propagate(NUM_STEPS)

    final_coordinates_charges: list[list[float]] = ctx.getCoordinatesCharges()

    # The integrator removes the three net translations.
    apo_test.assert_equal(
        "CudaLeapFrogIntegrator.getNumDegreesOfFreedom",
        integrator.getNumDegreesOfFreedom(),
        ctx.getNumDegreesOfFreedom() - 3,
    )

    # The only completed call makes up the total.
    wall_time: float = integrator.getPropagationWallTime()
    if not wall_time > 0.0:
        raise AssertionError(f"wall time is not positive: {wall_time}")
    apo_test.assert_equal(
        "CudaLeapFrogIntegrator.getTotalPropagationWallTime",
        integrator.getTotalPropagationWallTime(),
        wall_time,
    )
    apo_test.assert_finite_nonnegative_scalar(
        "CudaLeapFrogIntegrator.getHighFrequencyCorrectedKineticEnergy",
        integrator.getHighFrequencyCorrectedKineticEnergy(),
    )
    apo_test.assert_finite_temperature(
        "CudaLeapFrogIntegrator.getInstantaneousTemperature",
        integrator.getInstantaneousTemperature(),
    )
    apo_test.assert_finite_temperature(
        "CudaLeapFrogIntegrator.getAverageTemperature",
        integrator.getAverageTemperature(),
    )
    apo_test.assert_finite_nested_sequence(
        "CudaLeapFrogIntegrator.getInstantaneousPressureTensor",
        integrator.getInstantaneousPressureTensor(),
    )
    apo_test.assert_finite_scalar(
        "CudaLeapFrogIntegrator.getAveragePressureScalar",
        integrator.getAveragePressureScalar(),
    )

    if final_coordinates_charges[0][:3] == initial_coordinates_charges[0][:3]:
        raise AssertionError("short propagation did not move atom 0 coordinates")

    integrator.close()

    return


def check_deterministic_trajectories() -> None:
    print("Checking deterministic leapfrog trajectories...")

    ctx1 = create_context()
    ctx2 = create_context()

    integrator1 = create_integrator()
    integrator2 = create_integrator()

    integrator1.setCharmmContext(ctx1)
    integrator2.setCharmmContext(ctx2)

    integrator1.propagate(NUM_STEPS)
    integrator2.propagate(NUM_STEPS)

    apo_test.assert_nested_sequence_close(
        "deterministic final coordinates/charges",
        ctx1.getCoordinatesCharges(),
        ctx2.getCoordinatesCharges(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_nested_sequence_close(
        "deterministic final velocities/masses",
        ctx1.getVelocityMass(),
        ctx2.getVelocityMass(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_close(
        "deterministic final instantaneous temperature",
        integrator1.getInstantaneousTemperature(),
        integrator2.getInstantaneousTemperature(),
        DETERMINISTIC_TOLERANCE,
    )

    integrator1.close()
    integrator2.close()

    return


def check_velocities_assigned_after_attaching() -> None:
    print("Checking leapfrog velocities assigned after attaching...")

    # The second context is attached at rest and gets the same velocities
    # afterwards, as in a heating loop.
    ctx1 = create_context()
    ctx2 = create_context()
    ctx2.setVelocities([[0.0, 0.0, 0.0] for _ in range(ctx2.getNumAtoms())])

    integrator1 = create_integrator()
    integrator2 = create_integrator()

    integrator1.setCharmmContext(ctx1)
    integrator2.setCharmmContext(ctx2)

    ctx2.setRandomSeed(RANDOM_SEED)
    ctx2.assignVelocitiesAtTemperature(TEMPERATURE)

    integrator1.propagate(NUM_STEPS)
    integrator2.propagate(NUM_STEPS)

    apo_test.assert_nested_sequence_close(
        "velocities assigned after attaching give the same coordinates",
        ctx1.getCoordinatesCharges(),
        ctx2.getCoordinatesCharges(),
        TOLERANCE,
    )

    integrator1.close()
    integrator2.close()

    return


def main(argc: int, argv: list[str]) -> int:
    check_construction()
    check_validation()
    check_short_propagation()
    check_deterministic_trajectories()
    check_velocities_assigned_after_attaching()

    print(
        "\033[32m"
        + "PASS: CudaLeapFrogIntegrator Python API tests completed."
        + "\033[0m"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(len(sys.argv), sys.argv))
