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
    sd_steps: int = 50
    abnr_steps: int = 100
    print_frequency: int = 10
    crd_path: str = "tmp_minimization.crd"

    # Load CHARMM force field
    prm = apo.CharmmParameters("toppar/toppar_water_ions.str")

    # Load PSF and coordinates
    psf = apo.CharmmPsf("test/data/waterbox.psf")
    crd = apo.CharmmCrd("test/data/waterbox.crd")

    # Setup the CharmmContext. A context built from a PSF and parameters turns
    # holonomic constraints on, so the waters stay rigid, as with CHARMM's
    # SHAKE.
    ctx = apo.CharmmContext(psf, prm)
    ctx.setBoxDimensions(box_dims)
    ctx.setCoordinates(crd)

    # Fix the water nearest the box center, like CHARMM's CONS FIX. Fixed atoms
    # never move during the minimization.
    selector = apo.AtomSelector(psf)
    center_water = selector.select("segi WZ1 .and. resi 2338")
    ctx.setFixedAtoms(center_water)

    # Steepest descent from CHARMM's default step of 0.02 A. CHARMM's STEEPD
    # messages, a MINI energy table every print_frequency cycles, and the final
    # STPD table go to standard output.
    sd = apo.CudaSteepestDescentMinimizer()
    sd.setCharmmContext(ctx)
    sd.setPrintFrequency(print_frequency)

    reason: apo.MinimizationExitReason = sd.minimize(sd_steps)
    print(f"Steepest descent stopped: {reason.name}")

    # ABNR continues from the steepest-descent result until the RMS gradient is
    # below 0.1 kcal/mol/A or abnr_steps cycles have passed, with CHARMM's ABNER
    # messages and a final ABNR table.
    abnr = apo.CudaABNRMinimizer()
    abnr.setCharmmContext(ctx)
    abnr.setPrintFrequency(print_frequency)
    abnr.setGradientTolerance(0.1)

    reason = abnr.minimize(abnr_steps)
    print(f"ABNR stopped: {reason.name}")

    # Write the minimized coordinates as a CHARMM extended coordinate card.
    ctx.writeCoordinates(crd_path)

    return 0


if __name__ == "__main__":
    main(len(sys.argv), sys.argv)
