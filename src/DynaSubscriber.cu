// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author:  James E. Gonzales II
//
// ENDLICENSE

#include "DynaSubscriber.h"

#include "ApoCharmmError.h"
#include "CharmmContext.h"
#include "Crystal.h"
#include "CudaContainer.h"
#include "CudaLangevinPistonIntegrator.h"
#include "CudaLeapFrogIntegrator.h"
#include "CudaNoseHooverIntegrator.h"
#include "CudaVelocityVerletIntegrator.h"
#include "EnergyTable.h"
#include "ForceManager.h"
#include "cuda_utils.h"
#include "gpu_utils.h"
#include "str_utils.h"

#include <cmath>
#include <iostream>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

// Without a file path, the blocks go to standard output.
DynaSubscriber::DynaSubscriber(void) : Subscriber() {
  this->setReportFrequency(10);
}

DynaSubscriber::DynaSubscriber(const int reportFrequency) : Subscriber() {
  this->setReportFrequency(reportFrequency);
}

// CHARMM prints DYNA> lines every NPRINT = 10 steps by default.
DynaSubscriber::DynaSubscriber(const std::filesystem::path &filePath)
    : Subscriber(filePath, 10) {}

DynaSubscriber::DynaSubscriber(const std::filesystem::path &filePath,
                               const int reportFrequency)
    : Subscriber(filePath, reportFrequency) {}

bool DynaSubscriber::needsEnergies(void) const { return true; }

bool DynaSubscriber::needsPressure(void) const { return true; }

void DynaSubscriber::update(void) {
  this->writeBlock();
  return;
}

void DynaSubscriber::onPropagationStart(const unsigned long long int startStep,
                                        const int numSteps) {
  static_cast<void>(startStep);
  static_cast<void>(numSteps);

  // An empty origin marks a new run.
  if (!m_StartStep.has_value())
    this->writeBlock();

  return;
}

template <int blockSize>
__global__ static void
SquaredForcePartialSumsKernel(double *__restrict__ squaredForcePartialSums,
                              const double *__restrict__ forces,
                              const int forceStride, const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  double sum[1] = {0.0};
  for (int i = index; i < numAtoms; i += stride) {
    const double fx = forces[0 * forceStride + i];
    const double fy = forces[1 * forceStride + i];
    const double fz = forces[2 * forceStride + i];
    sum[0] += fx * fx + fy * fy + fz * fz;
  }

  StoreTensorPartialSums<blockSize, 1>(squaredForcePartialSums, sum);

  return;
}

void DynaSubscriber::writeBlock(void) {
  APOCHARMM_REQUIRE(m_CharmmContext != nullptr,
                    ApoCharmmErrorCode::NotInitialized,
                    "DynaSubscriber requires a CharmmContext before update");

  APOCHARMM_REQUIRE(m_Integrator != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "DynaSubscriber requires an integrator before update");

  // Without a file path, the blocks go to standard output.
  const bool toStandardOutput = m_FilePath.empty();
  APOCHARMM_REQUIRE(toStandardOutput || m_FileStream.is_open(),
                    ApoCharmmErrorCode::NotInitialized,
                    "DynaSubscriber output file is not open for writing: " +
                        m_FilePath.string());
  std::ostream &output =
      toStandardOutput ? std::cout : static_cast<std::ostream &>(m_FileStream);

  // These integrators compute the energies and the pressure in each step that
  // ends on a report, so a block never shows stale values.
  const bool velocityVerlet =
      (std::dynamic_pointer_cast<CudaVelocityVerletIntegrator>(m_Integrator) !=
       nullptr);
  APOCHARMM_REQUIRE(
      velocityVerlet || std::dynamic_pointer_cast<CudaLeapFrogIntegrator>(
                            m_Integrator) != nullptr,
      ApoCharmmErrorCode::NotImplemented,
      "DynaSubscriber supports only CudaLeapFrogIntegrator, the integrators "
      "derived from it (CudaLangevinThermostatIntegrator, "
      "CudaNoseHooverIntegrator, and CudaLangevinPistonIntegrator), and "
      "CudaVelocityVerletIntegrator");
  const std::shared_ptr<CudaLangevinPistonIntegrator> piston =
      std::dynamic_pointer_cast<CudaLangevinPistonIntegrator>(m_Integrator);
  const std::shared_ptr<CudaNoseHooverIntegrator> noseHoover =
      std::dynamic_pointer_cast<CudaNoseHooverIntegrator>(m_Integrator);

  CudaContainer<double> &potentialEnergy =
      m_CharmmContext->getPotentialEnergy();
  const std::shared_ptr<ForceManager> forceManager =
      m_CharmmContext->getForceManager();
  APOCHARMM_REQUIRE(!forceManager->isComposite(),
                    ApoCharmmErrorCode::NotImplemented,
                    "DynaSubscriber does not support composite ForceManagers");

  // With the piston, a block also has the crystal parameters.
  std::string_view crystal;
  if (piston != nullptr) {
    switch (m_CharmmContext->getCrystalType()) {
    case CRYSTAL::CUBIC:
      crystal = "CUBI";
      break;
    case CRYSTAL::TETRAGONAL:
      crystal = "TETR";
      break;
    case CRYSTAL::ORTHORHOMBIC:
      crystal = "ORTH";
      break;
    default:
      APOCHARMM_THROW(ApoCharmmErrorCode::NotInitialized,
                      "DynaSubscriber requires a CUBIC, TETRAGONAL, or "
                      "ORTHORHOMBIC crystal type for the Langevin piston");
    }
  }

  const unsigned long long int completedSteps = m_Integrator->getTotNumSteps();
  const bool startsRun = !m_StartStep.has_value();

  // When propagate() starts a run, the integrator has computed the state the
  // run starts from. A manual update() reports the latest values the integrator
  // holds.
  potentialEnergy.transferToHost(cudaStreamLegacy);

  // The internal virial of the step's pressure, holonomic constraints included.
  const CudaContainer<double> &virial = m_Integrator->getInternalVirial();

  // The root mean square of the force components.
  const int numAtoms = m_CharmmContext->getNumAtoms();
  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;
  CudaContainer<double> squaredForcePartialSums(numBlocks);
  CudaContainer<double> squaredForceSum(1);
  cudaCheckLaunch(SquaredForcePartialSumsKernel<numThreads>
                  <<<numBlocks, numThreads>>>(
                      squaredForcePartialSums.getDeviceArray().data(),
                      m_CharmmContext->getForces()->xyz(),
                      m_CharmmContext->getForceStride(), numAtoms));
  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 1><<<1, numThreads>>>(
          squaredForceSum.getDeviceArray().data(),
          squaredForcePartialSums.getDeviceArray().data(), numBlocks));
  squaredForceSum.transferToHost(cudaStreamLegacy);

  // The kinetic energy of the estimator that the integrator reports.
  const CudaContainer<double> &kineticEnergies =
      m_Integrator->getKineticEnergyEstimators();

  apo::EnergyProperties properties;
  properties.kineticEnergy =
      kineticEnergies[m_Integrator->usingLegacyTemperature() ? 1 : 0];
  properties.potentialEnergy = potentialEnergy[0];
  properties.totalEnergy =
      properties.potentialEnergy + properties.kineticEnergy;
  properties.temperature = m_Integrator->getInstantaneousTemperature();
  // CHARMM divides by three times the number of free atoms for velocity Verlet
  // and by the degrees of freedom for the leapfrog integrators. Fixed atoms
  // have no force in either case.
  const double numComponents =
      velocityVerlet
          ? 3.0 * static_cast<double>(numAtoms -
                                      m_CharmmContext->getNumFixedAtoms())
          : static_cast<double>(m_Integrator->getNumDegreesOfFreedom());
  properties.gradientRms = (numComponents > 0.0)
                               ? std::sqrt(squaredForceSum[0] / numComponents)
                               : 0.0;
  properties.hfcTotalEnergy =
      m_Integrator->getHighFrequencyCorrectedTotalEnergy();
  properties.hfcKineticEnergy =
      m_Integrator->getHighFrequencyCorrectedKineticEnergy();
  properties.hfcCorrection = m_Integrator->getHighFrequencyCorrection();
  properties.internalVirial = (virial[0] + virial[4] + virial[8]) / 3.0;
  properties.virialKineticEnergy =
      -1.5 * (properties.internalVirial + properties.externalVirial);
  properties.volume = m_CharmmContext->getVolume();
  properties.internalPressure =
      m_Integrator->getInstantaneousPressureScalar()[0];

  const CudaContainer<double> &pressureTensor =
      m_Integrator->getInstantaneousPressureTensor();
  if (piston != nullptr) {
    properties.surfaceTension = m_Integrator->getInstantaneousSurfaceTension();
    properties.crystalTotalEnergy = piston->getCrystalTotalEnergy();
    properties.crystalPotentialEnergy = piston->getCrystalPotentialEnergy();
    properties.crystalTemperature = piston->getCrystalTemperature();
  } else if (noseHoover != nullptr) {
    properties.crystalTotalEnergy = noseHoover->getCrystalTotalEnergy();
    properties.crystalPotentialEnergy = noseHoover->getCrystalPotentialEnergy();
  }

  const unsigned long long int runStart = m_StartStep.value_or(completedSteps);
  const double time =
      m_Integrator->getTimeStep() * static_cast<double>(completedSteps);

  apo::WriteEnergyTable(output, apo::EnergyTableType::DYNA, startsRun,
                        completedSteps - runStart, time, properties,
                        forceManager->getEnergyComponents());

  // PRNXTLD (source/image/crystal.F90) writes these lines. apoCHARMM boxes are
  // orthogonal, and it has no lattice gradient, whose norm prints as zero.
  if (piston != nullptr) {
    const std::vector<double> &box = m_CharmmContext->getBoxDimensions();
    output << " Crystal Parameters : Crystal Type = " << crystal << '\n'
           << "      DYNA A     = " << apo::format_fortran_fixed(box[0], 10, 5)
           << " B    = " << apo::format_fortran_fixed(box[1], 10, 5)
           << " C     = " << apo::format_fortran_fixed(box[2], 10, 5) << '\n'
           << "      DYNA Alpha = " << apo::format_fortran_fixed(90.0, 10, 5)
           << " Beta = " << apo::format_fortran_fixed(90.0, 10, 5)
           << " Gamma = " << apo::format_fortran_fixed(90.0, 10, 5) << '\n'
           << "      DYNA PIXX =  "
           << apo::format_fortran_fixed(pressureTensor[0], 10, 2)
           << " PIYY = " << apo::format_fortran_fixed(pressureTensor[4], 10, 2)
           << " PIZZ = " << apo::format_fortran_fixed(pressureTensor[8], 10, 2)
           << '\n'
           << "      DYNA PIXY =  "
           << apo::format_fortran_fixed(pressureTensor[1], 10, 2)
           << " PIXZ = " << apo::format_fortran_fixed(pressureTensor[2], 10, 2)
           << " PIYZ = " << apo::format_fortran_fixed(pressureTensor[5], 10, 2)
           << '\n'
           << "      DYNA Gradient Norm = "
           << apo::format_fortran_fixed(0.0, 10, 5) << "\n\n";
  }

  output.flush();
  APOCHARMM_REQUIRE(output.good(), ApoCharmmErrorCode::Runtime,
                    "Failed to write DYNA output: " +
                        (toStandardOutput ? std::string("standard output")
                                          : m_FilePath.string()));

  m_StartStep = runStart;

  return;
}
