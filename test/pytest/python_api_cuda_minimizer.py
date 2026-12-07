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
NUM_STEPS: int = 10
TOLERANCE: float = 1.0e-12


def create_context(psf: apo.CharmmPsf) -> apo.CharmmContext:
    prm_path: str = apo_test.require_file(
        apo_test.get_toppar_dir() / "toppar_water_ions.str"
    )
    crd_path: str = apo_test.require_file(apo_test.get_data_dir() / "nacl_pair.cor")

    prm = apo.CharmmParameters(prm_path)
    crd = apo.CharmmCrd(crd_path)

    ctx = apo.CharmmContext(psf, prm)
    ctx.setBoxDimensions(BOX_DIMENSIONS)
    ctx.setCoordinates(crd)

    return ctx


def compute_energy(ctx: apo.CharmmContext) -> float:
    ctx.calculatePotentialEnergy()
    return ctx.getForceManager().getPotentialEnergy()


def check_settings() -> None:
    print("Checking CudaSteepestDescentMinimizer settings...")

    with apo.CudaSteepestDescentMinimizer() as minimizer:
        apo_test.assert_close(
            "CudaMinimizer.getStepSize default", minimizer.getStepSize(), 0.02, 0.0
        )
        apo_test.assert_equal(
            "CudaMinimizer.getPrintFrequency default",
            minimizer.getPrintFrequency(),
            10,
        )
        apo_test.assert_close(
            "CudaMinimizer.getEnergyTolerance default",
            minimizer.getEnergyTolerance(),
            0.0,
            0.0,
        )
        apo_test.assert_close(
            "CudaMinimizer.getGradientTolerance default",
            minimizer.getGradientTolerance(),
            0.0,
            0.0,
        )
        apo_test.assert_close(
            "CudaMinimizer.getStepTolerance default",
            minimizer.getStepTolerance(),
            0.0,
            0.0,
        )
        apo_test.assert_close(
            "CudaMinimizer.getMinimizationWallTime default",
            minimizer.getMinimizationWallTime(),
            0.0,
            0.0,
        )
        apo_test.assert_close(
            "CudaMinimizer.getTotalMinimizationWallTime default",
            minimizer.getTotalMinimizationWallTime(),
            0.0,
            0.0,
        )

        minimizer.setStepSize(0.05)
        minimizer.setPrintFrequency(0)
        minimizer.setEnergyTolerance(1.0e-4)
        minimizer.setGradientTolerance(1.0e-3)
        minimizer.setStepTolerance(1.0e-6)

        apo_test.assert_close(
            "CudaMinimizer.getStepSize", minimizer.getStepSize(), 0.05, TOLERANCE
        )
        apo_test.assert_equal(
            "CudaMinimizer.getPrintFrequency", minimizer.getPrintFrequency(), 0
        )
        apo_test.assert_close(
            "CudaMinimizer.getEnergyTolerance",
            minimizer.getEnergyTolerance(),
            1.0e-4,
            TOLERANCE,
        )
        apo_test.assert_close(
            "CudaMinimizer.getGradientTolerance",
            minimizer.getGradientTolerance(),
            1.0e-3,
            TOLERANCE,
        )
        apo_test.assert_close(
            "CudaMinimizer.getStepTolerance",
            minimizer.getStepTolerance(),
            1.0e-6,
            TOLERANCE,
        )

    return


def check_validation() -> None:
    print("Checking CudaSteepestDescentMinimizer validation...")

    with apo.CudaSteepestDescentMinimizer() as minimizer:
        apo_test.expect_invalid_argument(
            "CudaMinimizer.setStepSize rejects zero",
            lambda: minimizer.setStepSize(0.0),
            "Minimization step size must be finite and positive; observed 0.000000",
            "CudaMinimizer.setStepSize(step_size)",
        )
        apo_test.expect_invalid_argument(
            "CudaMinimizer.setPrintFrequency rejects a negative frequency",
            lambda: minimizer.setPrintFrequency(-1),
            "Minimization print frequency must not be negative; observed -1",
            "CudaMinimizer.setPrintFrequency(print_frequency)",
        )
        apo_test.expect_invalid_argument(
            "CudaMinimizer.setEnergyTolerance rejects infinity",
            lambda: minimizer.setEnergyTolerance(float("inf")),
            "Minimization energy tolerance must be finite and non-negative; observed inf",
            "CudaMinimizer.setEnergyTolerance(tolerance)",
        )
        apo_test.expect_invalid_argument(
            "CudaMinimizer.setGradientTolerance rejects a negative tolerance",
            lambda: minimizer.setGradientTolerance(-1.0),
            "Minimization gradient tolerance must be finite and non-negative; observed -1.000000",
            "CudaMinimizer.setGradientTolerance(tolerance)",
        )
        apo_test.expect_invalid_argument(
            "CudaMinimizer.setStepTolerance rejects a negative tolerance",
            lambda: minimizer.setStepTolerance(-1.0),
            "Minimization step tolerance must be finite and non-negative; observed -1.000000",
            "CudaMinimizer.setStepTolerance(tolerance)",
        )
        apo_test.expect_invalid_argument(
            "CudaMinimizer.setOutputFile rejects an empty path",
            lambda: minimizer.setOutputFile(""),
            "path is empty",
            "CudaMinimizer.setOutputFile(path)",
        )
        apo_test.expect_invalid_argument(
            "CudaMinimizer.minimize rejects zero steps",
            lambda: minimizer.minimize(0),
            "Number of minimization steps must be positive; observed 0",
            "CudaMinimizer.minimize(num_steps)",
        )
        apo_test.expect_apo_error(
            "CudaMinimizer.minimize requires a context",
            lambda: minimizer.minimize(1),
            apo.APO_STATUS_NOT_INITIALIZED,
            "CharmmContext must be set before minimization",
            "CudaMinimizer.minimize(num_steps)",
        )
        apo_test.expect_exception(
            "CudaMinimizer.minimize rejects a bool",
            TypeError,
            lambda: minimizer.minimize(True),
        )
        apo_test.expect_exception(
            "CudaMinimizer.setCharmmContext rejects a non-context",
            TypeError,
            lambda: minimizer.setCharmmContext(None),  # type: ignore[arg-type]
        )

    return


def check_minimization(output_path: Path) -> None:
    print("Checking CudaSteepestDescentMinimizer minimization...")

    psf_path: str = apo_test.require_file(apo_test.get_data_dir() / "nacl_pair.psf")
    psf = apo.CharmmPsf(psf_path)
    ctx = create_context(psf)

    initial_energy: float = compute_energy(ctx)

    with apo.CudaSteepestDescentMinimizer() as minimizer:
        minimizer.setCharmmContext(ctx)
        minimizer.setOutputFile(output_path)

        reason: apo.MinimizationExitReason = minimizer.minimize(NUM_STEPS)
        apo_test.assert_equal(
            "CudaMinimizer.minimize exit reason",
            reason,
            apo.MinimizationExitReason.STEP_LIMIT,
        )

        first_wall_time: float = minimizer.getMinimizationWallTime()
        if not first_wall_time > 0.0:
            raise AssertionError(f"wall time is not positive: {first_wall_time}")
        apo_test.assert_equal(
            "CudaMinimizer.getTotalMinimizationWallTime after one call",
            minimizer.getTotalMinimizationWallTime(),
            first_wall_time,
        )

        final_energy: float = compute_energy(ctx)
        if not final_energy < initial_energy:
            raise AssertionError(
                f"minimization did not lower the energy: {initial_energy} -> {final_energy}"
            )

        output: str = output_path.read_text()
        if " STEEPD> An energy minimization has been requested." not in output:
            raise AssertionError("minimization output lacks the STEEPD request")
        if (
            "STPD MIN: Cycle      ENERgy      Delta-E         GRMS    Step-size"
            not in output
        ):
            raise AssertionError("minimization output lacks the final STPD table")

        # A tolerance that every cycle meets stops the minimization at cycle 1.
        minimizer.setGradientTolerance(1.0e6)
        apo_test.assert_equal(
            "CudaMinimizer.minimize exit reason with a large gradient tolerance",
            minimizer.minimize(NUM_STEPS),
            apo.MinimizationExitReason.GRADIENT_TOLERANCE,
        )
        apo_test.assert_close(
            "CudaMinimizer.getTotalMinimizationWallTime after two calls",
            minimizer.getTotalMinimizationWallTime(),
            first_wall_time + minimizer.getMinimizationWallTime(),
            TOLERANCE,
        )

        minimizer.setOutputFile(None)

    # The fixed sodium keeps its position.
    selector = apo.AtomSelector(psf)
    sodium: apo.AtomSelection = selector.select("bynu 1")
    ctx.setFixedAtoms(sodium)

    initial_sodium: list[float] = ctx.getCoordinatesCharges()[0][:3]

    with apo.CudaSteepestDescentMinimizer() as minimizer:
        minimizer.setCharmmContext(ctx)
        minimizer.setPrintFrequency(0)
        minimizer.setOutputFile(output_path)
        minimizer.minimize(NUM_STEPS)

    apo_test.assert_equal(
        "fixed sodium coordinates",
        ctx.getCoordinatesCharges()[0][:3],
        initial_sodium,
    )

    sodium.close()
    selector.close()
    ctx.close()

    return


def check_abnr(output_path: Path) -> None:
    print("Checking CudaABNRMinimizer minimization...")

    apo_test.assert_equal(
        "MinimizationExitReason.ITERATION_LIMIT",
        int(apo.MinimizationExitReason.ITERATION_LIMIT),
        4,
    )
    apo_test.assert_equal(
        "MinimizationExitReason.STEP_SIZE_UNDERFLOW",
        int(apo.MinimizationExitReason.STEP_SIZE_UNDERFLOW),
        5,
    )

    psf_path: str = apo_test.require_file(apo_test.get_data_dir() / "nacl_pair.psf")
    psf = apo.CharmmPsf(psf_path)
    ctx = create_context(psf)

    initial_energy: float = compute_energy(ctx)

    with apo.CudaABNRMinimizer() as minimizer:
        apo_test.assert_close(
            "CudaABNRMinimizer.getStepSize default", minimizer.getStepSize(), 0.02, 0.0
        )

        # A print frequency above the number of cycles would leave out the
        # request.
        minimizer.setCharmmContext(ctx)
        minimizer.setPrintFrequency(1)
        minimizer.setOutputFile(output_path)

        apo_test.assert_equal(
            "CudaABNRMinimizer.minimize exit reason",
            minimizer.minimize(5),
            apo.MinimizationExitReason.STEP_LIMIT,
        )

        final_energy: float = compute_energy(ctx)
        if not final_energy < initial_energy:
            raise AssertionError(
                f"ABNR minimization did not lower the energy: {initial_energy} -> {final_energy}"
            )

        output: str = output_path.read_text()
        if " ABNER> An energy minimization has been requested." not in output:
            raise AssertionError("ABNR output lacks the ABNER request")
        if (
            "ABNR MIN: Cycle      ENERgy      Delta-E         GRMS    Step-size"
            not in output
        ):
            raise AssertionError("ABNR output lacks the final ABNR table")

        minimizer.setOutputFile(None)

    ctx.close()

    return


def main(argc: int, argv: list[str]) -> int:
    output_path = Path("tmp_python_api_cuda_minimizer.out")
    apo_test.remove_if_exists(output_path)

    try:
        check_settings()
        check_validation()
        check_minimization(output_path)
        check_abnr(output_path)
    finally:
        apo_test.remove_if_exists(output_path)

    print(
        "\033[32m"
        + "PASS: CudaSteepestDescentMinimizer and CudaABNRMinimizer Python API tests completed."
        + "\033[0m"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(len(sys.argv), sys.argv))
