// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "CudaPressureCalculator.h"

#include "ApoCharmmError.h"
#include "Constants.h"
#include "cuda_utils.h"
#include "gpu_utils.h"

#include <memory>
#include <string>

CudaPressureCalculator::CudaPressureCalculator(void)
    : m_HolonomicConstraintVirial(), m_KineticPressureTensor(),
      m_InternalVirial(), m_PressureTensor(), m_PressureScalar(),
      m_AveragePressureTensor(), m_AveragePressureScalar(),
      m_PressureReductionPartialSums(), m_NumAtoms(0), m_HasPressure(false),
      m_AverageWindowSize(0), m_Stream(nullptr) {
  m_HolonomicConstraintVirial.resize(9);
  m_KineticPressureTensor.resize(9);
  m_InternalVirial.resize(9);
  m_PressureTensor.resize(9);
  m_PressureScalar.resize(1);
  m_AveragePressureTensor.resize(9);
  m_AveragePressureScalar.resize(1);

  m_HolonomicConstraintVirial.setToValue(0.0);
  m_KineticPressureTensor.setToValue(0.0);
  m_InternalVirial.setToValue(0.0);
  m_PressureTensor.setToValue(0.0);
  m_PressureScalar.setToValue(0.0);
  m_AveragePressureTensor.setToValue(0.0);
  m_AveragePressureScalar.setToValue(0.0);
}

void CudaPressureCalculator::setStream(std::shared_ptr<cudaStream_t> stream) {
  m_Stream = stream;
  return;
}

void CudaPressureCalculator::setNumAtoms(const int numAtoms) {
  APOCHARMM_REQUIRE(numAtoms >= 0, ApoCharmmErrorCode::InvalidArgument,
                    "Number of atoms must be non-negative; observed " +
                        std::to_string(numAtoms));

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  m_PressureReductionPartialSums.resize(9 * numBlocks);
  m_NumAtoms = numAtoms;

  return;
}

void CudaPressureCalculator::clearPressure(void) {
  m_HasPressure = false;
  return;
}

void CudaPressureCalculator::resetAverages(void) {
  m_AverageWindowSize = 0;
  m_AveragePressureTensor.setToValue(0.0);
  m_AveragePressureScalar.setToValue(0.0);
  return;
}

bool CudaPressureCalculator::hasPressure(void) const { return m_HasPressure; }

int CudaPressureCalculator::getAverageWindowSize(void) const {
  return m_AverageWindowSize;
}

const CudaContainer<double> &
CudaPressureCalculator::getHolonomicConstraintVirial(void) const {
  return m_HolonomicConstraintVirial;
}

const CudaContainer<double> &
CudaPressureCalculator::getKineticPressureTensor(void) const {
  return m_KineticPressureTensor;
}

const CudaContainer<double> &
CudaPressureCalculator::getInternalVirial(void) const {
  return m_InternalVirial;
}

const CudaContainer<double> &
CudaPressureCalculator::getPressureTensor(void) const {
  return m_PressureTensor;
}

const CudaContainer<double> &
CudaPressureCalculator::getPressureScalar(void) const {
  return m_PressureScalar;
}

const CudaContainer<double> &
CudaPressureCalculator::getAveragePressureTensor(void) const {
  return m_AveragePressureTensor;
}

const CudaContainer<double> &
CudaPressureCalculator::getAveragePressureScalar(void) const {
  return m_AveragePressureScalar;
}

template <int blockSize>
__global__ static void HolonomicConstraintVirialPartialSumsKernel(
    double *__restrict__ holonomicConstraintVirialPartialSums,
    const double4 *__restrict__ coordsRef,
    const double4 *__restrict__ coordsCharges,
    const double4 *__restrict__ coordsDelta,
    const double4 *__restrict__ velMass, const int numAtoms,
    const double forceFactor) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  double virial[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int i = index; i < numAtoms; i += stride) {
    const double fact = 1.0 / (forceFactor * velMass[i].w);
    const double4 r = coordsRef[i];
    const double fx = fact * (coordsCharges[i].x - r.x - coordsDelta[i].x);
    const double fy = fact * (coordsCharges[i].y - r.y - coordsDelta[i].y);
    const double fz = fact * (coordsCharges[i].z - r.z - coordsDelta[i].z);

    virial[0] += r.x * fx;
    virial[1] += r.x * fy;
    virial[2] += r.x * fz;
    virial[3] += r.y * fx;
    virial[4] += r.y * fy;
    virial[5] += r.y * fz;
    virial[6] += r.z * fx;
    virial[7] += r.z * fy;
    virial[8] += r.z * fz;
  }

  StoreTensorPartialSums<blockSize, 9>(holonomicConstraintVirialPartialSums,
                                       virial);

  return;
}

void CudaPressureCalculator::computeHolonomicConstraintVirial(
    const CudaContainer<double4> &coordsRef,
    const CudaContainer<double4> &coordsCharges,
    const CudaContainer<double4> &coordsDelta,
    const CudaContainer<double4> &velMass, const double forceFactor) {
  constexpr int numThreads = 256;
  const int numBlocks = (m_NumAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(
      HolonomicConstraintVirialPartialSumsKernel<numThreads>
      <<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_PressureReductionPartialSums.getDeviceArray().data(),
          coordsRef.getDeviceArray().data(),
          coordsCharges.getDeviceArray().data(),
          coordsDelta.getDeviceArray().data(), velMass.getDeviceArray().data(),
          m_NumAtoms, forceFactor));

  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 9>
      <<<1, numThreads, 0, *m_Stream>>>(
          m_HolonomicConstraintVirial.getDeviceArray().data(),
          m_PressureReductionPartialSums.getDeviceArray().data(), numBlocks));

  return;
}

template <int blockSize>
__global__ static void HolonomicConstraintResidualVirialPartialSumsKernel(
    double *__restrict__ holonomicConstraintVirialPartialSums,
    const double4 *__restrict__ coordsCharges,
    const double4 *__restrict__ coordsDelta,
    const double4 *__restrict__ coordsDeltaOld,
    const double4 *__restrict__ velMass, const double *__restrict__ forces,
    const int forceStride, const int numAtoms, const double displacementFactor,
    const double forceFactor) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  double virial[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int i = index; i < numAtoms; i += stride) {
    const double invMassFactor = forceFactor * velMass[i].w;
    const double fact = 1.0 / invMassFactor;

    // The displacement an unconstrained step takes from the earlier one.
    const double ux = displacementFactor * coordsDeltaOld[i].x -
                      invMassFactor * forces[0 * forceStride + i];
    const double uy = displacementFactor * coordsDeltaOld[i].y -
                      invMassFactor * forces[1 * forceStride + i];
    const double uz = displacementFactor * coordsDeltaOld[i].z -
                      invMassFactor * forces[2 * forceStride + i];

    const double fx = fact * (coordsDelta[i].x - ux);
    const double fy = fact * (coordsDelta[i].y - uy);
    const double fz = fact * (coordsDelta[i].z - uz);
    const double4 r = coordsCharges[i];

    virial[0] += r.x * fx;
    virial[1] += r.x * fy;
    virial[2] += r.x * fz;
    virial[3] += r.y * fx;
    virial[4] += r.y * fy;
    virial[5] += r.y * fz;
    virial[6] += r.z * fx;
    virial[7] += r.z * fy;
    virial[8] += r.z * fz;
  }

  StoreTensorPartialSums<blockSize, 9>(holonomicConstraintVirialPartialSums,
                                       virial);

  return;
}

void CudaPressureCalculator::computeHolonomicConstraintResidualVirial(
    const CudaContainer<double4> &coordsCharges,
    const CudaContainer<double4> &coordsDelta,
    const CudaContainer<double4> &coordsDeltaOld,
    const CudaContainer<double4> &velMass, const double *forces,
    const int forceStride, const double displacementFactor,
    const double forceFactor) {
  constexpr int numThreads = 256;
  const int numBlocks = (m_NumAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(HolonomicConstraintResidualVirialPartialSumsKernel<numThreads>
                  <<<numBlocks, numThreads, 0, *m_Stream>>>(
                      m_PressureReductionPartialSums.getDeviceArray().data(),
                      coordsCharges.getDeviceArray().data(),
                      coordsDelta.getDeviceArray().data(),
                      coordsDeltaOld.getDeviceArray().data(),
                      velMass.getDeviceArray().data(), forces, forceStride,
                      m_NumAtoms, displacementFactor, forceFactor));

  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 9>
      <<<1, numThreads, 0, *m_Stream>>>(
          m_HolonomicConstraintVirial.getDeviceArray().data(),
          m_PressureReductionPartialSums.getDeviceArray().data(), numBlocks));

  return;
}

template <int blockSize>
__global__ static void KineticPressurePartialSumsKernel(
    double *__restrict__ kineticPressureTensorPartialSums,
    const double4 *__restrict__ coordsDelta,
    const double4 *__restrict__ coordsDeltaOld,
    const double4 *__restrict__ velMass, const int numAtoms,
    const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double timeStep2 = timeStep * timeStep;

  double kinetic[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int i = index; i < numAtoms; i += stride) {
    const double fact = 0.5 / (timeStep2 * velMass[i].w);
    const double4 u = coordsDelta[i];
    const double4 v = coordsDeltaOld[i];

    kinetic[0] += fact * (u.x * u.x + v.x * v.x);
    kinetic[1] += fact * (u.x * u.y + v.x * v.y);
    kinetic[2] += fact * (u.x * u.z + v.x * v.z);
    kinetic[3] += fact * (u.y * u.x + v.y * v.x);
    kinetic[4] += fact * (u.y * u.y + v.y * v.y);
    kinetic[5] += fact * (u.y * u.z + v.y * v.z);
    kinetic[6] += fact * (u.z * u.x + v.z * v.x);
    kinetic[7] += fact * (u.z * u.y + v.z * v.y);
    kinetic[8] += fact * (u.z * u.z + v.z * v.z);
  }

  StoreTensorPartialSums<blockSize, 9>(kineticPressureTensorPartialSums,
                                       kinetic);

  return;
}

void CudaPressureCalculator::computeKineticPressureTensor(
    const CudaContainer<double4> &coordsDelta,
    const CudaContainer<double4> &coordsDeltaOld,
    const CudaContainer<double4> &velMass, const double timeStep) {
  constexpr int numThreads = 256;
  const int numBlocks = (m_NumAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(KineticPressurePartialSumsKernel<numThreads>
                  <<<numBlocks, numThreads, 0, *m_Stream>>>(
                      m_PressureReductionPartialSums.getDeviceArray().data(),
                      coordsDelta.getDeviceArray().data(),
                      coordsDeltaOld.getDeviceArray().data(),
                      velMass.getDeviceArray().data(), m_NumAtoms, timeStep));

  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 9>
      <<<1, numThreads, 0, *m_Stream>>>(
          m_KineticPressureTensor.getDeviceArray().data(),
          m_PressureReductionPartialSums.getDeviceArray().data(), numBlocks));

  return;
}

__global__ static void ComputePressureKernel(
    double *__restrict__ pressureTensor, double *__restrict__ pressureScalar,
    double *__restrict__ internalVirial, const double *__restrict__ forceVirial,
    const double *__restrict__ holonomicConstraintVirial,
    const double *__restrict__ kineticPressureTensor,
    const bool includeHolonomicConstraintVirial, const double volumeFactor) {
  if (threadIdx.x < 9) {
    const double virial =
        forceVirial[threadIdx.x] + (includeHolonomicConstraintVirial
                                        ? holonomicConstraintVirial[threadIdx.x]
                                        : 0.0);
    internalVirial[threadIdx.x] = virial;
    pressureTensor[threadIdx.x] =
        volumeFactor * (kineticPressureTensor[threadIdx.x] + virial);
  }

  if (threadIdx.x == 0) {
    // Thread 0 recomputes the diagonal instead of reading the entries that
    // threads 4 and 8 store: without a barrier those stores need not be visible
    // to it.
    double trace = 0.0;
#pragma unroll
    for (int i = 0; i < 9; i += 4) {
      const double virial = forceVirial[i] + (includeHolonomicConstraintVirial
                                                  ? holonomicConstraintVirial[i]
                                                  : 0.0);
      trace += volumeFactor * (kineticPressureTensor[i] + virial);
    }
    *pressureScalar = trace / 3.0;
  }

  return;
}

void CudaPressureCalculator::computePressure(
    const CudaContainer<double> &forceVirial, const double volume,
    const bool includeHolonomicConstraintVirial) {
  cudaCheckLaunch(ComputePressureKernel<<<1, 32, 0, *m_Stream>>>(
      m_PressureTensor.getDeviceArray().data(),
      m_PressureScalar.getDeviceArray().data(),
      m_InternalVirial.getDeviceArray().data(),
      forceVirial.getDeviceArray().data(),
      m_HolonomicConstraintVirial.getDeviceArray().data(),
      m_KineticPressureTensor.getDeviceArray().data(),
      includeHolonomicConstraintVirial, charmm::constants::patmos / volume));

  m_HasPressure = true;

  return;
}

__global__ static void
UpdateAveragePressureKernel(double *__restrict__ averagePressureTensor,
                            double *__restrict__ averagePressureScalar,
                            const double *__restrict__ pressureTensor,
                            const double *__restrict__ pressureScalar,
                            const int numSamples) {
  const double s = static_cast<double>(numSamples + 1);

  if (threadIdx.x < 9) {
    averagePressureTensor[threadIdx.x] +=
        (pressureTensor[threadIdx.x] - averagePressureTensor[threadIdx.x]) / s;
  }

  if (threadIdx.x == 0)
    *averagePressureScalar += (*pressureScalar - *averagePressureScalar) / s;

  return;
}

void CudaPressureCalculator::updateAverages(void) {
  cudaCheckLaunch(UpdateAveragePressureKernel<<<1, 32, 0, *m_Stream>>>(
      m_AveragePressureTensor.getDeviceArray().data(),
      m_AveragePressureScalar.getDeviceArray().data(),
      m_PressureTensor.getDeviceArray().data(),
      m_PressureScalar.getDeviceArray().data(), m_AverageWindowSize));

  m_AverageWindowSize++;

  return;
}
