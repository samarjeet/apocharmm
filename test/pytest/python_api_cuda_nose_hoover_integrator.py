# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

from __future__ import annotations

from pathlib import Path
import sys

import apocharmm as apo

import apo_test_helpers as apo_test

BOX_DIMENSIONS: list[float] = [50.0, 50.0, 50.0]
RANDOM_SEED: int = 314159
TEMPERATURE: float = 300.0
TIME_STEP: float = 0.001
REFERENCE_TEMPERATURE: float = 315.0
NOSE_HOOVER_PISTON_MASS: float = 500.0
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


def create_integrator() -> apo.CudaNoseHooverIntegrator:
    integrator = apo.CudaNoseHooverIntegrator(TIME_STEP)
    integrator.setTimeStep(TIME_STEP)
    integrator.setReferenceTemperature(REFERENCE_TEMPERATURE)
    integrator.setThermostatMass(NOSE_HOOVER_PISTON_MASS)
    integrator.useLegacyTemperature(False)
    integrator.setRemoveCenterOfMassFrequency(1000)
    return integrator


def check_setters_and_getters() -> None:
    print("Checking CudaNoseHooverIntegrator setters/getters...")

    # The defaults: 298.15 K, a heat bath of mass 100 at rest, and no
    # extended-system energies before a step.
    default_integrator = apo.CudaNoseHooverIntegrator(TIME_STEP)
    apo_test.assert_close(
        "CudaNoseHooverIntegrator default reference temperature",
        default_integrator.getReferenceTemperature(),
        298.15,
        TOLERANCE,
    )
    apo_test.assert_close(
        "CudaNoseHooverIntegrator default thermostat mass",
        default_integrator.getThermostatMass(),
        100.0,
        TOLERANCE,
    )
    apo_test.assert_close(
        "CudaNoseHooverIntegrator default thermostat position",
        default_integrator.getThermostatPosition(),
        0.0,
        TOLERANCE,
    )
    apo_test.assert_close(
        "CudaNoseHooverIntegrator default crystal total energy",
        default_integrator.getCrystalTotalEnergy(),
        0.0,
        TOLERANCE,
    )
    apo_test.assert_close(
        "CudaNoseHooverIntegrator default crystal potential energy",
        default_integrator.getCrystalPotentialEnergy(),
        0.0,
        TOLERANCE,
    )
    default_integrator.close()

    integrator = create_integrator()

    apo_test.assert_close(
        "CudaNoseHooverIntegrator.getReferenceTemperature",
        integrator.getReferenceTemperature(),
        REFERENCE_TEMPERATURE,
        TOLERANCE,
    )
    apo_test.assert_close(
        "CudaNoseHooverIntegrator.getThermostatMass",
        integrator.getThermostatMass(),
        NOSE_HOOVER_PISTON_MASS,
        TOLERANCE,
    )

    integrator.resetAverages()
    apo_test.assert_close(
        "CudaNoseHooverIntegrator.getAverageTemperature after reset",
        integrator.getAverageTemperature(),
        0.0,
        TOLERANCE,
    )

    integrator.close()

    return


def check_validation() -> None:
    print("Checking CudaNoseHooverIntegrator validation...")

    integrator = create_integrator()

    apo_test.expect_exception(
        "CudaNoseHooverIntegrator.setCharmmContext rejects non-CharmmContext",
        TypeError,
        lambda: integrator.setCharmmContext(object()),
    )
    apo_test.expect_apo_error(
        "CudaNoseHooverIntegrator.propagate rejects negative step count",
        lambda: integrator.propagate(-1),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Number of propagation steps must be positive; observed -1",
        "CudaIntegrator.propagate(num_steps)",
    )
    apo_test.expect_apo_error(
        "CudaNoseHooverIntegrator.propagate rejects missing CharmmContext",
        lambda: integrator.propagate(1),
        apo.APO_STATUS_NOT_INITIALIZED,
        "CharmmContext must be set before propagation",
        "CudaIntegrator.propagate(num_steps)",
    )
    apo_test.expect_exception(
        "CudaNoseHooverIntegrator.initializeFromRestartFile rejects missing CharmmContext",
        apo.ApoCharmmError,
        lambda: integrator.initializeFromRestartFile("missing.rst"),
    )
    apo_test.expect_apo_error(
        "CudaNoseHooverIntegrator.estimateThermostatMass rejects missing CharmmContext",
        lambda: integrator.estimateThermostatMass(),
        apo.APO_STATUS_NOT_INITIALIZED,
        "CharmmContext must be set before estimating the thermostat mass",
        "CudaNoseHooverIntegrator.estimateThermostatMass()",
    )

    ctx = create_context()
    integrator.setCharmmContext(ctx)

    apo_test.assert_close(
        "CudaNoseHooverIntegrator.estimateThermostatMass",
        integrator.estimateThermostatMass(),
        0.2 * (22.9898 + 35.45),
        1.0e-4,
    )

    apo_test.expect_apo_error(
        "CudaNoseHooverIntegrator.setCharmmContext rejects second context",
        lambda: integrator.setCharmmContext(ctx),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "A CharmmContext object was already set for this CudaIntegrator.",
        "CudaIntegrator.setCharmmContext(context)",
    )

    integrator.setRemoveCenterOfMassFrequency(0)
    apo_test.expect_apo_error(
        "CudaNoseHooverIntegrator.propagate requires center-of-mass removal",
        lambda: integrator.propagate(1),
        apo.APO_STATUS_NOT_INITIALIZED,
        "Dynamics with particle-mesh Ewald needs a positive center-of-mass "
        "removal frequency",
        "CudaIntegrator.propagate(num_steps)",
    )
    integrator.setRemoveCenterOfMassFrequency(1000)
    apo_test.expect_exception(
        "CudaNoseHooverIntegrator.initializeFromRestartFile rejects missing restart file",
        apo.ApoCharmmError,
        lambda: integrator.initializeFromRestartFile("missing.rst"),
    )

    integrator.close()

    return


def check_short_propagation() -> None:
    print("Checking CudaNoseHooverIntegrator short propagation...")

    ctx = create_context()
    integrator = create_integrator()

    integrator.setCharmmContext(ctx)
    integrator.resetAverages()

    initial_coordinates_charges: list[list[float]] = ctx.getCoordinatesCharges()

    integrator.propagate(NUM_STEPS)

    final_coordinates_charges: list[list[float]] = ctx.getCoordinatesCharges()

    # The integrator removes the three net translations.
    apo_test.assert_equal(
        "CudaNoseHooverIntegrator.getNumDegreesOfFreedom",
        integrator.getNumDegreesOfFreedom(),
        ctx.getNumDegreesOfFreedom() - 3,
    )
    apo_test.assert_equal(
        "CudaNoseHooverIntegrator.getIntegratorName",
        integrator.getIntegratorName(),
        "CudaNoseHooverIntegrator",
    )

    # The only completed call makes up the total.
    wall_time: float = integrator.getPropagationWallTime()
    if not wall_time > 0.0:
        raise AssertionError(f"wall time is not positive: {wall_time}")
    apo_test.assert_equal(
        "CudaNoseHooverIntegrator.getTotalPropagationWallTime",
        integrator.getTotalPropagationWallTime(),
        wall_time,
    )
    apo_test.assert_finite_scalar(
        "CudaNoseHooverIntegrator.getThermostatPosition",
        integrator.getThermostatPosition(),
    )
    apo_test.assert_finite_scalar(
        "CudaNoseHooverIntegrator.getCrystalTotalEnergy",
        integrator.getCrystalTotalEnergy(),
    )
    apo_test.assert_finite_temperature(
        "CudaNoseHooverIntegrator.getInstantaneousTemperature",
        integrator.getInstantaneousTemperature(),
    )
    apo_test.assert_finite_temperature(
        "CudaNoseHooverIntegrator.getAverageTemperature",
        integrator.getAverageTemperature(),
    )

    if final_coordinates_charges[0][:3] == initial_coordinates_charges[0][:3]:
        raise AssertionError("short propagation did not move atom 0 coordinates")

    integrator.close()

    return


def check_deterministic_trajectories() -> None:
    print("Checking deterministic Nose-Hoover trajectories...")

    ctx1 = create_context()
    ctx2 = create_context()

    apo_test.assert_nested_sequence_close(
        "initial coordinates/charges",
        ctx1.getCoordinatesCharges(),
        ctx2.getCoordinatesCharges(),
        DETERMINISTIC_TOLERANCE,
    )

    integrator1 = create_integrator()
    integrator2 = create_integrator()

    integrator1.setCharmmContext(ctx1)
    integrator2.setCharmmContext(ctx2)

    apo_test.assert_close(
        "deterministic initial reference temperature",
        integrator1.getReferenceTemperature(),
        integrator2.getReferenceTemperature(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_close(
        "deterministic initial piston mass",
        integrator1.getThermostatMass(),
        integrator2.getThermostatMass(),
        DETERMINISTIC_TOLERANCE,
    )

    initial_coordinates_charges1: list[list[float]] = ctx1.getCoordinatesCharges()
    initial_coordinates_charges2: list[list[float]] = ctx2.getCoordinatesCharges()

    integrator1.propagate(NUM_STEPS)
    integrator2.propagate(NUM_STEPS)

    final_coordinates_charges1: list[list[float]] = ctx1.getCoordinatesCharges()
    final_coordinates_charges2: list[list[float]] = ctx2.getCoordinatesCharges()

    apo_test.assert_nested_sequence_close(
        "deterministic final coordinates/charges",
        final_coordinates_charges1,
        final_coordinates_charges2,
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_close(
        "deterministic final average temperature",
        integrator1.getAverageTemperature(),
        integrator2.getAverageTemperature(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_close(
        "deterministic final instantaneous temperature",
        integrator1.getInstantaneousTemperature(),
        integrator2.getInstantaneousTemperature(),
        DETERMINISTIC_TOLERANCE,
    )

    if final_coordinates_charges1[0][:3] == initial_coordinates_charges1[0][:3]:
        raise AssertionError("deterministic trajectory 1 did not move atom 0")
    if final_coordinates_charges2[0][:3] == initial_coordinates_charges2[0][:3]:
        raise AssertionError("deterministic trajectory 2 did not move atom 0")

    integrator1.close()
    integrator2.close()

    return


def main(argc: int, argv: list[str]) -> int:
    check_setters_and_getters()
    check_validation()
    check_short_propagation()
    check_deterministic_trajectories()

    print(
        "\033[32m"
        + "PASS: CudaNoseHooverIntegrator Python API tests completed."
        + "\033[0m"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(len(sys.argv), sys.argv))
