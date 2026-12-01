// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "CudaSteepestDescentMinimizer.h"

#include "EnergyTable.h"
#include "cuda_utils.h"
#include "str_utils.h"

#include <algorithm>
#include <cmath>
#include <iomanip>

CudaSteepestDescentMinimizer::CudaSteepestDescentMinimizer(void)
    : CudaMinimizer(), m_CoordsRef(), m_BestCoords() {}

//
// Moves every atom by -scale times its gradient. The gradient of a fixed atom
// is zero, so it stays in place.
//
__global__ static void SteepestDescentStepKernel(
    double4 *__restrict__ coords, const double *__restrict__ forces,
    const int forceStride, const int numAtoms, const double scale) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    coords[i].x -= scale * forces[0 * forceStride + i];
    coords[i].y -= scale * forces[1 * forceStride + i];
    coords[i].z -= scale * forces[2 * forceStride + i];
  }

  return;
}

MinimizationExitReason CudaSteepestDescentMinimizer::minimizeImpl(
    std::ostream &output, const int numSteps, const int printFrequency) {
  const int numAtoms = m_Context->getNumAtoms();
  const std::size_t numRecords = static_cast<std::size_t>(numAtoms);

  if (m_CoordsRef.size() != numRecords)
    m_CoordsRef.resize(numRecords);
  if (m_BestCoords.size() != numRecords)
    m_BestCoords.resize(numRecords);

  double4 *coords =
      m_Context->getCoordinatesChargesDP().getDeviceArray().data();

  double step = this->getStepSize();
  const double energyTolerance = this->getEnergyTolerance();
  const double gradientTolerance = this->getGradientTolerance();
  const double stepTolerance = this->getStepTolerance();

  // STEEPD writes the request and the settings when NPRINT is not zero.
  if (printFrequency != 0) {
    output << "\n\n STEEPD> An energy minimization has been requested.\n\n"
           << " NSTEP  = " << std::setw(12) << numSteps
           << "   NPRINT = " << std::setw(12) << printFrequency << '\n'
           << " STEP   = " << apo::format_fortran_fixed(step, 12, 7)
           << "   TOLFUN = "
           << apo::format_fortran_fixed(energyTolerance, 12, 7) << '\n'
           << " TOLGRD = "
           << apo::format_fortran_fixed(gradientTolerance, 12, 7)
           << "   TOLSTP = " << apo::format_fortran_fixed(stepTolerance, 12, 7)
           << "\n\n";
  }

  constexpr int numThreads = 128;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  MinimizationExitReason reason = MinimizationExitReason::STEP_LIMIT;
  double previousEnergy = 0.0;
  double bestEnergy = 0.0;
  int cycle = 0;

  for (;; cycle++) {
    // STEEP2 passes the trial point as its own constraint reference.
    if (m_HolonomicConstraint != nullptr) {
      copy_DtoD_async<double4>(coords, m_CoordsRef.getDeviceArray().data(),
                               numRecords, *m_Stream);
    }

    this->evaluate(m_CoordsRef.getDeviceArray().data());

    if (printFrequency != 0 && cycle % printFrequency == 0) {
      this->writeEnergyTable(output, apo::EnergyTableType::MINI, cycle == 0,
                             cycle, step);
    }

    if (cycle == 0) {
      previousEnergy = m_Energy;
      bestEnergy = m_Energy;
      copy_DtoD_async<double4>(coords, m_BestCoords.getDeviceArray().data(),
                               numRecords, *m_Stream);
    }

    step *= 0.5;
    if (m_Energy < previousEnergy)
      step *= 2.4;

    if (m_Energy < bestEnergy) {
      bestEnergy = m_Energy;
      copy_DtoD_async<double4>(coords, m_BestCoords.getDeviceArray().data(),
                               numRecords, *m_Stream);
    }

    // A later test overrides an earlier one, as in STEEP2.
    if (cycle != 0) {
      bool converged = false;

      if (step < stepTolerance) {
        reason = MinimizationExitReason::STEP_TOLERANCE;
        converged = true;
      }

      if (m_GradientRms < gradientTolerance) {
        reason = MinimizationExitReason::GRADIENT_TOLERANCE;
        converged = true;
      }

      if (std::abs(previousEnergy - m_Energy) < energyTolerance) {
        reason = MinimizationExitReason::ENERGY_TOLERANCE;
        converged = true;
      }

      if (cycle >= numSteps) {
        reason = MinimizationExitReason::STEP_LIMIT;
        converged = true;
      }

      if (converged)
        break;
    }

    // STEEP2's RSMALL keeps a zero gradient from dividing by zero.
    const double scale = step / std::max(m_GradientRms, 1.0e-10);

    cudaCheckLaunch(
        SteepestDescentStepKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
            coords, m_Context->getForces()->xyz(), m_Context->getForceStride(),
            numAtoms, scale));

    previousEnergy = m_Energy;
  }

  // STEEPD leaves the coordinates of the lowest energy.
  copy_DtoD_async<double4>(m_BestCoords.getDeviceArray().data(), coords,
                           numRecords, *m_Stream);
  cudaCheck(cudaStreamSynchronize(*m_Stream));

  if (printFrequency != 0) {
    output << "\n STEEPD> Minimization exiting with ";

    if (reason == MinimizationExitReason::STEP_TOLERANCE) {
      output << "step tolerance ("
             << apo::format_fortran_fixed(stepTolerance, 10, 7)
             << ") satisfied.";
    } else if (reason == MinimizationExitReason::GRADIENT_TOLERANCE) {
      output << "gradient tolerance ("
             << apo::format_fortran_fixed(gradientTolerance, 10, 7)
             << ") satisfied.";
    } else if (reason == MinimizationExitReason::ENERGY_TOLERANCE) {
      output << "function tolerance ("
             << apo::format_fortran_fixed(energyTolerance, 10, 7)
             << ") satisfied.";
    } else {
      output << "number of steps limit (" << std::setw(10) << numSteps
             << ") exceeded.";
    }

    output << "\n\n";
  }

  this->writeEnergyTable(output, apo::EnergyTableType::STPD, true, cycle, step);

  return reason;
}
