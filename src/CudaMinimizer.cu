// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "CudaMinimizer.h"

#include "ApoCharmmError.h"
#include "ForceManager.h"
#include "Timer.h"
#include "TimerProfile.h"
#include "cuda_utils.h"
#include "gpu_utils.h"

#include <cmath>
#include <iostream>
#include <string>

namespace {

// Threads per block and atoms per thread of the gradient sum.
constexpr int GRADIENT_BLOCK_SIZE = 256;
constexpr int GRADIENT_ATOMS_PER_THREAD = 4;

} // namespace

// Defaults: a step of 0.02 angstroms, a table every 10 cycles, and no
// tolerances.
CudaMinimizer::CudaMinimizer(void)
    : m_Context(nullptr), m_HolonomicConstraint(nullptr), m_Stream(nullptr),
      m_NumVariables(0), m_Energy(0.0), m_GradientRms(0.0), m_StepSize(0.02),
      m_PrintFrequency(10), m_EnergyTolerance(0.0), m_GradientTolerance(0.0),
      m_StepTolerance(0.0), m_OutputFilePath(), m_OutputFileStream(),
      m_GradientPartialSums(), m_GradientSquaredNorm(1),
      m_PreviousTableEnergy(0.0), m_EnergyChange(0.0),
      m_MinimizationWallTime(0.0), m_TotalMinimizationWallTime(0.0) {
  m_Stream = std::make_shared<cudaStream_t>();
  cudaCheck(cudaStreamCreate(m_Stream.get()));
}

CudaMinimizer::~CudaMinimizer(void) noexcept {
  if (m_Stream != nullptr) {
    destroy_cuda_stream_noexcept(m_Stream.get());
    m_Stream.reset();
  }
}

void CudaMinimizer::setCharmmContext(std::shared_ptr<CharmmContext> ctx) {
  const TimerProfile::Scope scope(TimerProfile::Row::MinimizerSetup);

  APOCHARMM_REQUIRE(ctx != nullptr, ApoCharmmErrorCode::InvalidArgument,
                    "CharmmContext must not be null");

  APOCHARMM_REQUIRE(
      m_Context == nullptr, ApoCharmmErrorCode::InvalidArgument,
      "A CharmmContext object was already set for this CudaMinimizer.");

  m_Context = ctx;

  return;
}

void CudaMinimizer::setStepSize(const double stepSize) {
  APOCHARMM_REQUIRE(
      std::isfinite(stepSize) && stepSize > 0.0,
      ApoCharmmErrorCode::InvalidArgument,
      "Minimization step size must be finite and positive; observed " +
          std::to_string(stepSize));

  m_StepSize = stepSize;

  return;
}

void CudaMinimizer::setPrintFrequency(const int printFrequency) {
  APOCHARMM_REQUIRE(
      printFrequency >= 0, ApoCharmmErrorCode::InvalidArgument,
      "Minimization print frequency must not be negative; observed " +
          std::to_string(printFrequency));

  m_PrintFrequency = printFrequency;

  return;
}

void CudaMinimizer::setEnergyTolerance(const double tolerance) {
  APOCHARMM_REQUIRE(std::isfinite(tolerance) && tolerance >= 0.0,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Minimization energy tolerance must be finite and "
                    "non-negative; observed " +
                        std::to_string(tolerance));

  m_EnergyTolerance = tolerance;

  return;
}

void CudaMinimizer::setGradientTolerance(const double tolerance) {
  APOCHARMM_REQUIRE(std::isfinite(tolerance) && tolerance >= 0.0,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Minimization gradient tolerance must be finite and "
                    "non-negative; observed " +
                        std::to_string(tolerance));

  m_GradientTolerance = tolerance;

  return;
}

void CudaMinimizer::setStepTolerance(const double tolerance) {
  APOCHARMM_REQUIRE(
      std::isfinite(tolerance) && tolerance >= 0.0,
      ApoCharmmErrorCode::InvalidArgument,
      "Minimization step tolerance must be finite and non-negative; observed " +
          std::to_string(tolerance));

  m_StepTolerance = tolerance;

  return;
}

void CudaMinimizer::setOutputFile(const std::filesystem::path &filePath) {
  if (m_OutputFileStream.is_open())
    m_OutputFileStream.close();

  m_OutputFileStream.clear();
  m_OutputFilePath.clear();

  // Without a file path, the output goes to standard output.
  if (filePath.empty())
    return;

  m_OutputFileStream.open(filePath, std::ios::out);

  APOCHARMM_REQUIRE(m_OutputFileStream.is_open() && m_OutputFileStream.good(),
                    ApoCharmmErrorCode::Runtime,
                    "Failed to open minimization output file for writing: " +
                        filePath.string());

  m_OutputFilePath = filePath;

  return;
}

std::shared_ptr<CharmmContext> CudaMinimizer::getCharmmContext(void) const {
  return m_Context;
}

double CudaMinimizer::getStepSize(void) const { return m_StepSize; }

int CudaMinimizer::getPrintFrequency(void) const { return m_PrintFrequency; }

double CudaMinimizer::getEnergyTolerance(void) const {
  return m_EnergyTolerance;
}

double CudaMinimizer::getGradientTolerance(void) const {
  return m_GradientTolerance;
}

double CudaMinimizer::getStepTolerance(void) const { return m_StepTolerance; }

const std::filesystem::path &CudaMinimizer::getOutputFile(void) const {
  return m_OutputFilePath;
}

double CudaMinimizer::getMinimizationWallTime(void) const {
  return m_MinimizationWallTime;
}

double CudaMinimizer::getTotalMinimizationWallTime(void) const {
  return m_TotalMinimizationWallTime;
}

MinimizationExitReason CudaMinimizer::minimize(const int numSteps) {
  APOCHARMM_REQUIRE(numSteps > 0, ApoCharmmErrorCode::InvalidArgument,
                    "Number of minimization steps must be positive; observed " +
                        std::to_string(numSteps));

  APOCHARMM_REQUIRE(m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "CharmmContext must be set before minimization");

  const std::shared_ptr<ForceManager> forceManager =
      m_Context->getForceManager();
  APOCHARMM_REQUIRE(forceManager != nullptr && forceManager->isInitialized(),
                    ApoCharmmErrorCode::NotInitialized,
                    "Minimization requires an initialized ForceManager");

  APOCHARMM_REQUIRE(!forceManager->isComposite(),
                    ApoCharmmErrorCode::NotImplemented,
                    "Minimization does not support composite ForceManagers");

  m_NumVariables =
      3 * (m_Context->getNumAtoms() - m_Context->getNumFixedAtoms());
  APOCHARMM_REQUIRE(m_NumVariables > 0, ApoCharmmErrorCode::InvalidArgument,
                    "Minimization requires at least one free atom");

  Timer minimizationTimer;
  minimizationTimer.start();

  // The constraint lists follow the context's current constraint setting and
  // fixed atoms. Minimization constrains without mass weighting and never asks
  // for the velocity correction, the only use of the time step.
  if (m_Context->usingHolonomicConstraints()) {
    if (m_HolonomicConstraint == nullptr) {
      m_HolonomicConstraint = std::make_shared<CudaHolonomicConstraint>();
      m_HolonomicConstraint->setCharmmContext(m_Context);
      m_HolonomicConstraint->setStream(m_Stream);
    }
    m_HolonomicConstraint->setup(0.0, false);
  } else
    m_HolonomicConstraint.reset();

  // Image centering runs once, before the first evaluation; the evaluations
  // then rebuild the list without it (see the class documentation).
  m_Context->resetNeighborList();

  // A print frequency greater than the number of cycles leaves only the final
  // table.
  const int printFrequency =
      (m_PrintFrequency > numSteps) ? 0 : m_PrintFrequency;

  // Without a file path, the output goes to standard output.
  const bool toStandardOutput = m_OutputFilePath.empty();
  std::ostream &output = toStandardOutput
                             ? std::cout
                             : static_cast<std::ostream &>(m_OutputFileStream);

  // The minimization moves the coordinates, so an integrator attached to the
  // context starts its next run from the final ones.
  m_Context->markCoordinatesVelocitiesChanged();

  const MinimizationExitReason reason =
      this->minimizeImpl(output, numSteps, printFrequency);

  // The next evaluation starts from the final coordinates.
  this->updateSinglePrecisionCoordinates();
  forceManager->resetNeighborList(
      m_Context->getCoordinatesChargesSP().getDeviceArray().data());

  output.flush();
  APOCHARMM_REQUIRE(output.good(), ApoCharmmErrorCode::Runtime,
                    "Failed to write minimization output: " +
                        (toStandardOutput ? std::string("standard output")
                                          : m_OutputFilePath.string()));

  // The final rebuild ended with a stream synchronization, so the device work
  // is done. Only a call that reaches this point counts in the timer profile.
  minimizationTimer.stop();
  m_MinimizationWallTime = minimizationTimer.getElapsedTime();
  m_TotalMinimizationWallTime += m_MinimizationWallTime;
  TimerProfile::addTime(TimerProfile::Row::Minimization,
                        m_MinimizationWallTime);

  return reason;
}

//
// Each block sums the squared force components of a contiguous range of atoms
// in a fixed order and writes one partial sum.
//
template <int blockSize, int atomsPerThread>
__global__ static void GradientSquaredNormPartialSumsKernel(
    double *__restrict__ partialSums, const double *__restrict__ forces,
    const int forceStride, const int numAtoms) {
  constexpr int ATOMS_PER_BLOCK = blockSize * atomsPerThread;

  const int blockStart = blockIdx.x * ATOMS_PER_BLOCK;

  double sum[1] = {0.0};

#pragma unroll
  for (int i = 0; i < atomsPerThread; i++) {
    const int idx = i * blockSize + threadIdx.x + blockStart;

    if (idx < numAtoms) {
      const double fx = forces[0 * forceStride + idx];
      const double fy = forces[1 * forceStride + idx];
      const double fz = forces[2 * forceStride + idx];

      sum[0] += fx * fx + fy * fy + fz * fz;
    }
  }

  __shared__ BlockReduceSumStorage<double, blockSize, 1> cache;

  BlockReduceSum<double, blockSize, 1>(sum, cache);

  if (threadIdx.x == 0)
    partialSums[blockIdx.x] = sum[0];

  return;
}

//
// One block adds the partial sums in a fixed order.
//
template <int blockSize>
__global__ static void
FinalizeGradientSquaredNormKernel(double *__restrict__ squaredNorm,
                                  const double *__restrict__ partialSums,
                                  const int numPartialSums) {
  double sum[1] = {0.0};

  for (int i = threadIdx.x; i < numPartialSums; i += blockSize)
    sum[0] += partialSums[i];

  __shared__ BlockReduceSumStorage<double, blockSize, 1> cache;

  BlockReduceSum<double, blockSize, 1>(sum, cache);

  if (threadIdx.x == 0)
    squaredNorm[0] = sum[0];

  return;
}

void CudaMinimizer::evaluate(const double4 *coordsRef) {
  if (m_HolonomicConstraint != nullptr)
    m_HolonomicConstraint->handleUnweightedHolonomicConstraints(coordsRef);

  this->updateSinglePrecisionCoordinates();

  // The list is rebuilt before every evaluation, without image centering, so
  // every evaluation uses a current list.
  m_Context->getForceManager()->resetNeighborList(
      m_Context->getCoordinatesChargesSP().getDeviceArray().data());

  m_Context->calculateForces(false, true, false);

  if (m_HolonomicConstraint != nullptr)
    m_HolonomicConstraint->removeForceAlongHolonomicConstraints();

  CudaContainer<double> &potentialEnergy = m_Context->getPotentialEnergy();
  potentialEnergy.transferToHost(cudaStreamLegacy);
  m_Energy = potentialEnergy[0];

  // The forces on fixed atoms are zero, so the sum over all atoms is the sum
  // over the free ones.
  const int numAtoms = m_Context->getNumAtoms();
  constexpr int ATOMS_PER_BLOCK =
      GRADIENT_BLOCK_SIZE * GRADIENT_ATOMS_PER_THREAD;
  const int numBlocks = (numAtoms + ATOMS_PER_BLOCK - 1) / ATOMS_PER_BLOCK;

  if (m_GradientPartialSums.size() != static_cast<std::size_t>(numBlocks))
    m_GradientPartialSums.resize(numBlocks);

  cudaCheckLaunch(
      GradientSquaredNormPartialSumsKernel<GRADIENT_BLOCK_SIZE,
                                           GRADIENT_ATOMS_PER_THREAD>
      <<<numBlocks, GRADIENT_BLOCK_SIZE, 0, *m_Stream>>>(
          m_GradientPartialSums.getDeviceArray().data(),
          m_Context->getForces()->xyz(), m_Context->getForceStride(),
          numAtoms));

  cudaCheckLaunch(
      FinalizeGradientSquaredNormKernel<GRADIENT_BLOCK_SIZE>
      <<<1, GRADIENT_BLOCK_SIZE, 0, *m_Stream>>>(
          m_GradientSquaredNorm.getDeviceArray().data(),
          m_GradientPartialSums.getDeviceArray().data(), numBlocks));

  m_GradientSquaredNorm.transferToHost(*m_Stream);

  m_GradientRms =
      std::sqrt(m_GradientSquaredNorm[0] / static_cast<double>(m_NumVariables));

  return;
}

void CudaMinimizer::writeEnergyTable(std::ostream &output,
                                     const apo::EnergyTableType type,
                                     const bool header, const int cycle,
                                     const double stepSize) {
  // Delta-E keeps its previous value when the energy equals that of the
  // previous table, and is zero while that energy is zero.
  if (m_PreviousTableEnergy != m_Energy)
    m_EnergyChange = m_PreviousTableEnergy - m_Energy;
  if (m_PreviousTableEnergy == 0.0)
    m_EnergyChange = 0.0;
  m_PreviousTableEnergy = m_Energy;

  apo::EnergyProperties properties;
  properties.potentialEnergy = m_Energy;
  properties.energyChange = m_EnergyChange;
  properties.gradientRms = m_GradientRms;
  properties.stepSize = stepSize;

  apo::WriteEnergyTable(
      output, type, header, static_cast<unsigned long long int>(cycle), 0.0,
      properties, m_Context->getForceManager()->getEnergyComponents());

  return;
}

__global__ static void
UpdateSinglePrecisionCoordinatesKernel(float4 *__restrict__ xyzq,
                                       const double4 *__restrict__ coords,
                                       const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    xyzq[i].x = static_cast<float>(coords[i].x);
    xyzq[i].y = static_cast<float>(coords[i].y);
    xyzq[i].z = static_cast<float>(coords[i].z);
  }

  return;
}

void CudaMinimizer::updateSinglePrecisionCoordinates(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 128;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(UpdateSinglePrecisionCoordinatesKernel<<<
                      numBlocks, numThreads, 0, *m_Stream>>>(
      m_Context->getCoordinatesChargesSP().getDeviceArray().data(),
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(), numAtoms));

  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}
