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
LANGEVIN_PISTON_MASS: list[float] = [5.0]
LANGEVIN_PISTON_FRICTION: float = 5.0
LANGEVIN_PISTON_SEED: int = 987654321
REFERENCE_PRESSURE_TENSOR: list[list[float]] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
]
NUM_STEPS: int = 3
TOLERANCE: float = 1.0e-10
DETERMINISTIC_TOLERANCE: float = 1.0e-14


def create_context(configure_crystal: bool = True) -> apo.CharmmContext:
    prm_path: str = apo_test.require_file(
        apo_test.get_toppar_dir() / "toppar_water_ions.str"
    )
    psf_path: str = apo_test.require_file(apo_test.get_data_dir() / "nacl_pair.psf")
    crd_path: str = apo_test.require_file(apo_test.get_data_dir() / "nacl_pair.cor")

    prm = apo.CharmmParameters(prm_path)
    psf = apo.CharmmPsf(psf_path)
    crd = apo.CharmmCrd(crd_path)

    ctx = apo.CharmmContext(psf, prm)
    if configure_crystal:
        ctx.setCrystalType(apo.CrystalType.CUBIC)
    ctx.setBoxDimensions(BOX_DIMENSIONS)
    ctx.setCoordinates(crd)
    ctx.useHolonomicConstraints(False)
    ctx.setRandomSeed(RANDOM_SEED)
    ctx.assignVelocitiesAtTemperature(TEMPERATURE)

    return ctx


def create_integrator(context: apo.CharmmContext) -> apo.CudaLangevinPistonIntegrator:
    integrator = apo.CudaLangevinPistonIntegrator(TIME_STEP)
    integrator.useNoseHooverThermostat(True)
    integrator.setReferenceTemperature(REFERENCE_TEMPERATURE)
    integrator.setThermostatMass(NOSE_HOOVER_PISTON_MASS)
    integrator.setReferencePressureTensor(REFERENCE_PRESSURE_TENSOR)
    integrator.setPistonRngSeed(LANGEVIN_PISTON_SEED)
    integrator.setRemoveCenterOfMassFrequency(1000)
    integrator.setCharmmContext(context)
    integrator.setPistonMass(LANGEVIN_PISTON_MASS)
    integrator.setPistonFriction(LANGEVIN_PISTON_FRICTION)
    return integrator


def check_setters_and_getters() -> None:
    print("Checking CudaLangevinPistonIntegrator setters/getters...")

    context = create_context()
    integrator = create_integrator(context)

    apo_test.assert_close(
        "CudaLangevinPistonIntegrator.getReferenceTemperature",
        integrator.getReferenceTemperature(),
        REFERENCE_TEMPERATURE,
        TOLERANCE,
    )
    apo_test.assert_close(
        "CudaLangevinPistonIntegrator.getThermostatMass",
        integrator.getThermostatMass(),
        NOSE_HOOVER_PISTON_MASS,
        TOLERANCE,
    )
    apo_test.assert_nested_sequence_close(
        "CudaLangevinPistonIntegrator.getReferencePressureTensor",
        integrator.getReferencePressureTensor(),
        REFERENCE_PRESSURE_TENSOR,
        TOLERANCE,
    )
    apo_test.assert_equal(
        "CudaLangevinPistonIntegrator.getCrystalType",
        integrator.getCrystalType(),
        apo.CrystalType.CUBIC,
    )
    apo_test.assert_sequence_close(
        "CudaLangevinPistonIntegrator.getPistonMass",
        integrator.getPistonMass(),
        LANGEVIN_PISTON_MASS,
        TOLERANCE,
    )
    apo_test.assert_equal(
        "CudaLangevinPistonIntegrator.getPistonRngSeed",
        integrator.getPistonRngSeed(),
        LANGEVIN_PISTON_SEED,
    )
    apo_test.assert_close(
        "CudaLangevinPistonIntegrator.getPistonFriction",
        integrator.getPistonFriction(),
        LANGEVIN_PISTON_FRICTION,
        TOLERANCE,
    )
    apo_test.assert_equal(
        "CudaLangevinPistonIntegrator.usingNoseHooverThermostat",
        integrator.usingNoseHooverThermostat(),
        True,
    )
    apo_test.assert_close(
        "CudaLangevinPistonIntegrator.getThermostatPosition",
        integrator.getThermostatPosition(),
        0.0,
        TOLERANCE,
    )

    # The surface tension is off by default, with two surfaces.
    apo_test.assert_equal(
        "CudaLangevinPistonIntegrator.usingConstantSurfaceTension default",
        integrator.usingConstantSurfaceTension(),
        False,
    )
    apo_test.assert_close(
        "CudaLangevinPistonIntegrator.getSurfaceTension default",
        integrator.getSurfaceTension(),
        0.0,
        TOLERANCE,
    )
    apo_test.assert_equal(
        "CudaLangevinPistonIntegrator.getNumSurfaces default",
        integrator.getNumSurfaces(),
        2,
    )
    integrator.useConstantSurfaceTension(True)
    integrator.setSurfaceTension(12.5)
    integrator.setNumSurfaces(1)
    apo_test.assert_equal(
        "CudaLangevinPistonIntegrator.usingConstantSurfaceTension",
        integrator.usingConstantSurfaceTension(),
        True,
    )
    apo_test.assert_close(
        "CudaLangevinPistonIntegrator.getSurfaceTension",
        integrator.getSurfaceTension(),
        12.5,
        TOLERANCE,
    )
    apo_test.assert_equal(
        "CudaLangevinPistonIntegrator.getNumSurfaces",
        integrator.getNumSurfaces(),
        1,
    )

    # No step has computed the extended-system energies.
    for label, value in [
        ("getCrystalTotalEnergy", integrator.getCrystalTotalEnergy()),
        ("getCrystalPotentialEnergy", integrator.getCrystalPotentialEnergy()),
        ("getCrystalTemperature", integrator.getCrystalTemperature()),
    ]:
        apo_test.assert_close(
            f"CudaLangevinPistonIntegrator.{label} before a step",
            value,
            0.0,
            TOLERANCE,
        )

    apo_test.assert_close(
        "CudaLangevinPistonIntegrator.estimatePistonMass",
        integrator.estimatePistonMass(),
        0.02 * (22.9898 + 35.45),
        1.0e-4,
    )
    apo_test.assert_close(
        "CudaLangevinPistonIntegrator.estimateThermostatMass",
        integrator.estimateThermostatMass(),
        0.2 * (22.9898 + 35.45),
        1.0e-4,
    )

    integrator.resetAverages()

    apo_test.assert_close(
        "CudaLangevinPistonIntegrator.getAverageTemperature after reset",
        integrator.getAverageTemperature(),
        0.0,
        TOLERANCE,
    )
    apo_test.expect_apo_error(
        "CudaLangevinPistonIntegrator.getAveragePressureTensor after reset",
        lambda: integrator.getAveragePressureTensor(),
        apo.APO_STATUS_NOT_INITIALIZED,
        "No pressure has been averaged since the averages were last reset",
        "CudaIntegrator.getAveragePressureTensor()",
    )
    apo_test.expect_apo_error(
        "CudaLangevinPistonIntegrator.getAveragePressureScalar after reset",
        lambda: integrator.getAveragePressureScalar(),
        apo.APO_STATUS_NOT_INITIALIZED,
        "No pressure has been averaged since the averages were last reset",
        "CudaIntegrator.getAveragePressureScalar()",
    )

    integrator.close()

    return


def check_validation() -> None:
    print("Checking CudaLangevinPistonIntegrator validation...")

    apo_test.expect_apo_error(
        "constructor rejects zero time step",
        lambda: apo.CudaLangevinPistonIntegrator(0.0),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Time step must be positive; observed 0.000000",
        "CudaLangevinPistonIntegrator construction",
    )

    apo_test.expect_apo_error(
        "constructor rejects infinite time step",
        lambda: apo.CudaLangevinPistonIntegrator(float("inf")),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Time step must be finite; observed",
        "CudaLangevinPistonIntegrator construction",
    )

    integrator = apo.CudaLangevinPistonIntegrator(TIME_STEP)

    apo_test.expect_apo_error(
        "setReferencePressureTensor rejects wrong row length",
        lambda: integrator.setReferencePressureTensor(
            [[1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        ),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "pressure_tensor must contain exactly 9 elements",
        "CudaLangevinPistonIntegrator.setReferencePressureTensor(pressure_tensor)",
    )

    apo_test.expect_apo_error(
        "setReferencePressureTensor rejects wrong flattened length",
        lambda: integrator.setReferencePressureTensor(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        ),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "pressure_tensor must contain exactly 9 elements",
        "CudaLangevinPistonIntegrator.setReferencePressureTensor(pressure_tensor)",
    )

    apo_test.expect_apo_error(
        "setReferencePressureTensor rejects non-finite entries",
        lambda: integrator.setReferencePressureTensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, float("inf"), 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Reference pressure tensor values must be finite; non-finite value at index 4",
        "CudaLangevinPistonIntegrator.setReferencePressureTensor(pressure_tensor)",
    )

    apo_test.expect_apo_error(
        "setReferenceTemperature rejects negative temperature",
        lambda: integrator.setReferenceTemperature(-1.0),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Reference temperature must be non-negative; observed -1.000000",
        "CudaIntegrator.setReferenceTemperature(temperature)",
    )

    apo_test.expect_apo_error(
        "setThermostatMass rejects negative mass",
        lambda: integrator.setThermostatMass(-1.0),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Thermostat mass must be non-negative; observed -1.000000",
        "CudaLangevinPistonIntegrator.setThermostatMass(mass)",
    )

    apo_test.expect_apo_error(
        "setPistonMass rejects missing crystal type",
        lambda: integrator.setPistonMass([1.0]),
        apo.APO_STATUS_NOT_INITIALIZED,
        "Attach a CharmmContext with a crystal type before setting the Langevin piston mass",
        "CudaLangevinPistonIntegrator.setPistonMass(mass)",
    )

    apo_test.expect_apo_error(
        "setPistonFriction rejects missing context",
        lambda: integrator.setPistonFriction(1.0),
        apo.APO_STATUS_NOT_INITIALIZED,
        "Attach a CharmmContext with a crystal type before setting the Langevin piston friction",
        "CudaLangevinPistonIntegrator.setPistonFriction(friction)",
    )

    apo_test.expect_apo_error(
        "getInstantaneousTemperature rejects missing context",
        lambda: integrator.getInstantaneousTemperature(),
        apo.APO_STATUS_NOT_INITIALIZED,
        "CharmmContext must be set before computing instantaneous temperature",
        "CudaIntegrator.getInstantaneousTemperature()",
    )

    apo_test.expect_apo_error(
        "estimatePistonMass rejects missing context",
        lambda: integrator.estimatePistonMass(),
        apo.APO_STATUS_NOT_INITIALIZED,
        "CharmmContext must be set before estimating the Langevin piston mass",
        "CudaLangevinPistonIntegrator.estimatePistonMass()",
    )

    apo_test.expect_exception(
        "setPistonRngSeed rejects negative seed",
        ValueError,
        lambda: integrator.setPistonRngSeed(-1),
    )

    apo_test.expect_apo_error(
        "setSurfaceTension rejects infinite tension",
        lambda: integrator.setSurfaceTension(float("inf")),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Surface tension must be finite; observed inf",
        "CudaLangevinPistonIntegrator.setSurfaceTension(surface_tension)",
    )

    apo_test.expect_apo_error(
        "setNumSurfaces rejects zero",
        lambda: integrator.setNumSurfaces(0),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Number of surfaces must be positive; observed 0",
        "CudaLangevinPistonIntegrator.setNumSurfaces(num_surfaces)",
    )

    apo_test.expect_exception(
        "setNumSurfaces rejects a bool",
        TypeError,
        lambda: integrator.setNumSurfaces(True),
    )

    configured_context = create_context()
    integrator.setCharmmContext(configured_context)

    apo_test.expect_apo_error(
        "setPistonMass rejects wrong length for cubic crystal",
        lambda: integrator.setPistonMass([1.0, 2.0]),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Langevin piston mass must contain 1 element(s); observed 2",
        "CudaLangevinPistonIntegrator.setPistonMass(mass)",
    )

    apo_test.expect_apo_error(
        "setPistonMass rejects negative mass",
        lambda: integrator.setPistonMass([-1.0]),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Langevin piston mass values must be non-negative; observed -1.000000 at index 0",
        "CudaLangevinPistonIntegrator.setPistonMass(mass)",
    )

    apo_test.expect_apo_error(
        "setPistonMass rejects infinite mass",
        lambda: integrator.setPistonMass([float("inf")]),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Langevin piston mass values must be finite; non-finite value at index 0",
        "CudaLangevinPistonIntegrator.setPistonMass(mass)",
    )

    apo_test.expect_apo_error(
        "setPistonFriction rejects negative friction",
        lambda: integrator.setPistonFriction(-1.0),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Langevin piston friction must be non-negative; observed -1.000000",
        "CudaLangevinPistonIntegrator.setPistonFriction(friction)",
    )

    apo_test.expect_apo_error(
        "setPistonFriction rejects infinite friction",
        lambda: integrator.setPistonFriction(float("inf")),
        apo.APO_STATUS_INVALID_ARGUMENT,
        "Langevin piston friction must be finite; observed",
        "CudaLangevinPistonIntegrator.setPistonFriction(friction)",
    )

    missing_crystal_integrator = apo.CudaLangevinPistonIntegrator(TIME_STEP)
    context = create_context(configure_crystal=False)

    apo_test.expect_apo_error(
        "setCharmmContext rejects missing crystal type",
        lambda: missing_crystal_integrator.setCharmmContext(context),
        apo.APO_STATUS_NOT_INITIALIZED,
        "Crystal type must be configured before this operation",
        "CudaIntegrator.setCharmmContext(context)",
    )

    integrator.close()
    missing_crystal_integrator.close()

    return


def check_crystal_phase_change() -> None:
    print("Checking CudaLangevinPistonIntegrator crystal phase changes...")

    context = create_context()
    integrator = apo.CudaLangevinPistonIntegrator(TIME_STEP)

    try:
        apo_test.expect_apo_error(
            "initialize requires an attached context",
            integrator.initialize,
            apo.APO_STATUS_NOT_INITIALIZED,
            "CharmmContext must be set before initialization",
            "CudaIntegrator.initialize()",
        )

        integrator.setRemoveCenterOfMassFrequency(1000)
        integrator.setCharmmContext(context)
        integrator.setPistonMass(LANGEVIN_PISTON_MASS)
        integrator.setPistonFriction(LANGEVIN_PISTON_FRICTION)
        integrator.propagate(1)

        context.setCrystalType(apo.CrystalType.CUBIC)
        apo_test.assert_sequence_close(
            "unchanged selection preserves usable piston masses",
            integrator.getPistonMass(),
            LANGEVIN_PISTON_MASS,
            TOLERANCE,
        )

        context.setCrystalType(apo.CrystalType.ORTHORHOMBIC)
        apo_test.assert_equal(
            "piston crystal getter follows the context",
            integrator.getCrystalType(),
            apo.CrystalType.ORTHORHOMBIC,
        )

        stale: str = (
            "Langevin piston state does not match the context crystal type; reinitialize the integrator"
        )
        orth_masses: list[float] = [5.0, 6.0, 7.0]
        for label, operation, function in [
            (
                "stale piston mass getter",
                integrator.getPistonMass,
                "CudaLangevinPistonIntegrator.getPistonMass()",
            ),
            (
                "stale piston mass setter",
                lambda: integrator.setPistonMass(orth_masses),
                "CudaLangevinPistonIntegrator.setPistonMass(mass)",
            ),
            (
                "stale piston friction setter",
                lambda: integrator.setPistonFriction(6.0),
                "CudaLangevinPistonIntegrator.setPistonFriction(friction)",
            ),
            (
                "stale propagation",
                lambda: integrator.propagate(1),
                "CudaIntegrator.propagate(num_steps)",
            ),
            (
                "stale restart import",
                lambda: integrator.initializeFromRestartFile(
                    "unused_while_piston_state_is_stale.rst"
                ),
                "CudaIntegrator.initializeFromRestartFile(path)",
            ),
        ]:
            apo_test.expect_apo_error(
                label, operation, apo.APO_STATUS_NOT_INITIALIZED, stale, function
            )

        integrator.initialize()
        apo_test.assert_equal(
            "ORTH allocates three piston masses",
            len(integrator.getPistonMass()),
            3,
        )
        integrator.setPistonMass(orth_masses)
        integrator.initialize()
        apo_test.assert_sequence_close(
            "same-type initialize preserves masses",
            integrator.getPistonMass(),
            orth_masses,
            TOLERANCE,
        )
        integrator.propagate(1)
        context.setBoxDimensions((50.0, 51.0, 52.0))
        apo_test.expect_apo_error(
            "unequal ORTH box rejects reverse change to CUBIC",
            lambda: context.setCrystalType(apo.CrystalType.CUBIC),
            apo.APO_STATUS_INVALID_ARGUMENT,
            "Box dimensions (50.000000, 51.000000, 52.000000) are incompatible with the cubic (X == Y == Z) crystal type",
            "CharmmContext.setCrystalType(crystal_type)",
        )
        apo_test.assert_equal(
            "failed change preserves context crystal",
            context.getCrystalType(),
            apo.CrystalType.ORTHORHOMBIC,
        )
        apo_test.assert_sequence_close(
            "failed change leaves piston state usable",
            integrator.getPistonMass(),
            orth_masses,
            TOLERANCE,
        )
    finally:
        integrator.close()
        context.close()

    apo_test.expect_exception(
        "initialize rejects a closed wrapper", RuntimeError, integrator.initialize
    )

    return


def check_short_propagation() -> None:
    print("Checking CudaLangevinPistonIntegrator short propagation...")

    ctx = create_context()
    integrator = create_integrator(ctx)
    integrator.resetAverages()

    initial_coordinates_charges: list[list[float]] = ctx.getCoordinatesCharges()

    integrator.propagate(NUM_STEPS)

    final_coordinates_charges: list[list[float]] = ctx.getCoordinatesCharges()

    # The integrator removes the three net translations.
    apo_test.assert_equal(
        "CudaLangevinPistonIntegrator.getNumDegreesOfFreedom",
        integrator.getNumDegreesOfFreedom(),
        ctx.getNumDegreesOfFreedom() - 3,
    )
    apo_test.assert_equal(
        "CudaLangevinPistonIntegrator.getIntegratorName",
        integrator.getIntegratorName(),
        "CudaLangevinPistonIntegrator",
    )

    # The only completed call makes up the total.
    wall_time: float = integrator.getPropagationWallTime()
    if not wall_time > 0.0:
        raise AssertionError(f"wall time is not positive: {wall_time}")
    apo_test.assert_equal(
        "CudaLangevinPistonIntegrator.getTotalPropagationWallTime",
        integrator.getTotalPropagationWallTime(),
        wall_time,
    )
    apo_test.assert_finite_scalar(
        "CudaLangevinPistonIntegrator.getCrystalTotalEnergy",
        integrator.getCrystalTotalEnergy(),
    )
    apo_test.assert_finite_temperature(
        "CudaLangevinPistonIntegrator.getCrystalTemperature",
        integrator.getCrystalTemperature(),
    )
    apo_test.assert_finite_temperature(
        "CudaLangevinPistonIntegrator.getInstantaneousTemperature",
        integrator.getInstantaneousTemperature(),
    )
    apo_test.assert_finite_temperature(
        "CudaLangevinPistonIntegrator.getAverageTemperature",
        integrator.getAverageTemperature(),
    )

    apo_test.assert_finite_nested_sequence(
        "CudaLangevinPistonIntegrator.getInstantaneousPressureTensor",
        integrator.getInstantaneousPressureTensor(),
    )
    apo_test.assert_finite_scalar(
        "CudaLangevinPistonIntegrator.getInstantaneousPressureScalar",
        integrator.getInstantaneousPressureScalar(),
    )
    apo_test.assert_finite_nested_sequence(
        "CudaLangevinPistonIntegrator.getAveragePressureTensor",
        integrator.getAveragePressureTensor(),
    )
    apo_test.assert_finite_scalar(
        "CudaLangevinPistonIntegrator.getAveragePressureScalar",
        integrator.getAveragePressureScalar(),
    )

    if final_coordinates_charges[0][:3] == initial_coordinates_charges[0][:3]:
        raise AssertionError("short propagation did not move atom 0 coordinates")

    integrator.close()

    return


def check_deterministic_trajectories() -> None:
    print("Checking deterministic Langevin piston trajectories...")

    ctx1 = create_context()
    ctx2 = create_context()

    apo_test.assert_nested_sequence_close(
        "initial coordinates/charges",
        ctx1.getCoordinatesCharges(),
        ctx2.getCoordinatesCharges(),
        DETERMINISTIC_TOLERANCE,
    )

    integrator1 = create_integrator(ctx1)
    integrator2 = create_integrator(ctx2)

    apo_test.assert_close(
        "deterministic initial reference temperature",
        integrator1.getReferenceTemperature(),
        integrator2.getReferenceTemperature(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_nested_sequence_close(
        "deterministic initial reference pressure tensor",
        integrator1.getReferencePressureTensor(),
        integrator2.getReferencePressureTensor(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_sequence_close(
        "deterministic initial Langevin piston mass",
        integrator1.getPistonMass(),
        integrator2.getPistonMass(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_equal(
        "deterministic initial Langevin piston seed",
        integrator1.getPistonRngSeed(),
        integrator2.getPistonRngSeed(),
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
        "deterministic final instantaneous temperature",
        integrator1.getInstantaneousTemperature(),
        integrator2.getInstantaneousTemperature(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_close(
        "deterministic final average temperature",
        integrator1.getAverageTemperature(),
        integrator2.getAverageTemperature(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_nested_sequence_close(
        "determinstic final instantaneous pressure tensor",
        integrator1.getInstantaneousPressureTensor(),
        integrator2.getInstantaneousPressureTensor(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_close(
        "determinstic final instantaneous pressure scalar",
        integrator1.getInstantaneousPressureScalar(),
        integrator2.getInstantaneousPressureScalar(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_nested_sequence_close(
        "determinstic final average pressure tensor",
        integrator1.getAveragePressureTensor(),
        integrator2.getAveragePressureTensor(),
        DETERMINISTIC_TOLERANCE,
    )
    apo_test.assert_close(
        "determinstic final average pressure scalar",
        integrator1.getAveragePressureScalar(),
        integrator2.getAveragePressureScalar(),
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
    check_crystal_phase_change()
    check_short_propagation()
    check_deterministic_trajectories()

    print(
        "\033[32m"
        + "PASS: CudaLangevinPistonIntegrator Python API tests completed."
        + "\033[0m"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(len(sys.argv), sys.argv))
