// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "CudaLangevinPistonBarostat.h"

#include "ApoCharmmError.h"
#include "Constants.h"
#include "CurandStateString.h"
#include "cuda_utils.h"
#include "gpu_utils.h"

#include <cmath>
#include <cstddef>
#include <memory>
#include <random>
#include <string>
#include <vector>

CudaLangevinPistonBarostat::CudaLangevinPistonBarostat(void)
    : m_KineticPressurePartialSums(), m_ReferencePressureTensor(),
      m_PressureDifferenceTensor(), m_KineticPressureTensorPredicted(),
      m_PressureDifferenceTensorStatic(), m_DegreesOfFreedom(-1), m_Mass(),
      m_InverseMass(), m_Position(), m_PositionHalfStep(), m_Velocity(),
      m_Delta(), m_DeltaOld(), m_DeltaPredicted(), m_PressureDifference(),
      m_Friction(0.0), m_DisplacementFactor(0.0), m_ForceFactor(0.0),
      m_RandomForceWidths(), m_CrystalFactor(), m_CrystalFactorHalfStep(),
      m_BoxDimensions(), m_BoxDimensionsPredicted(), m_RngSeed(0),
      m_RngSequencePos(0), m_RngStates(nullptr),
      m_UsingConstantSurfaceTension(false), m_SurfaceTension(0.0),
      m_NumSurfaces(2), m_NumAtoms(0), m_Stream(nullptr) {
  m_ReferencePressureTensor.resize(9);
  m_PressureDifferenceTensor.resize(9);
  m_KineticPressureTensorPredicted.resize(9);
  m_PressureDifferenceTensorStatic.resize(9);
  m_CrystalFactor.resize(3);
  m_CrystalFactorHalfStep.resize(3);
  m_BoxDimensions.resize(3);
  m_BoxDimensionsPredicted.resize(3);

  m_ReferencePressureTensor.set({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
  m_PressureDifferenceTensor.setToValue(0.0);
  m_KineticPressureTensorPredicted.setToValue(0.0);
  m_PressureDifferenceTensorStatic.setToValue(0.0);
  m_CrystalFactor.setToValue(0.0);
  m_CrystalFactorHalfStep.setToValue(0.0);
  m_BoxDimensions.setToValue(0.0);
  m_BoxDimensionsPredicted.setToValue(0.0);

  std::random_device rd{};
  m_RngSeed = rd();
}

CudaLangevinPistonBarostat::~CudaLangevinPistonBarostat(void) noexcept {
  ::deallocate_noexcept(&m_RngStates);
}

void CudaLangevinPistonBarostat::setStream(
    std::shared_ptr<cudaStream_t> stream) {
  m_Stream = stream;
  return;
}

void CudaLangevinPistonBarostat::setNumAtoms(const int numAtoms) {
  APOCHARMM_REQUIRE(numAtoms >= 0, ApoCharmmErrorCode::InvalidArgument,
                    "Number of atoms must be non-negative; observed " +
                        std::to_string(numAtoms));

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  m_KineticPressurePartialSums.resize(9 * numBlocks);
  m_NumAtoms = numAtoms;

  return;
}

void CudaLangevinPistonBarostat::setDegreesOfFreedom(
    const int degreesOfFreedom) {
  APOCHARMM_REQUIRE(degreesOfFreedom == -1 ||
                        (degreesOfFreedom >= 1 && degreesOfFreedom <= 3),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Langevin piston degrees of freedom must be 1, 2, or 3, or "
                    "-1 for no layout; observed " +
                        std::to_string(degreesOfFreedom));

  m_DegreesOfFreedom = degreesOfFreedom;
  if (m_DegreesOfFreedom != -1)
    this->resizeArrays();

  return;
}

void CudaLangevinPistonBarostat::setMass(const std::vector<double> &mass) {
  APOCHARMM_REQUIRE(static_cast<int>(mass.size()) == m_DegreesOfFreedom,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Langevin piston mass must contain " +
                        std::to_string(m_DegreesOfFreedom) +
                        " element(s); observed " + std::to_string(mass.size()));

  for (std::size_t i = 0; i < mass.size(); i++) {
    APOCHARMM_REQUIRE(std::isfinite(mass[i]),
                      ApoCharmmErrorCode::InvalidArgument,
                      "Langevin piston mass values must be finite; non-finite "
                      "value at index " +
                          std::to_string(i));

    APOCHARMM_REQUIRE(
        mass[i] >= 0.0, ApoCharmmErrorCode::InvalidArgument,
        "Langevin piston mass values must be non-negative; observed " +
            std::to_string(mass[i]) + " at index " + std::to_string(i));
  }

  // A degree of freedom moves as many Cartesian axes as its crystal shares:
  // three for a cubic cell, x and y, then z, for a tetragonal cell, and one
  // each for an orthorhombic cell.
  for (int i = 0; i < m_DegreesOfFreedom; i++) {
    const double numAxes =
        (m_DegreesOfFreedom == 1)
            ? 3.0
            : ((m_DegreesOfFreedom == 2 && i == 0) ? 2.0 : 1.0);
    m_Mass[i] = mass[i];
    m_InverseMass[i] = (mass[i] == 0.0) ? 0.0 : (1.0 / (numAxes * mass[i]));
  }
  m_Mass.transferToDevice();
  m_InverseMass.transferToDevice();

  return;
}

void CudaLangevinPistonBarostat::setFriction(const double friction,
                                             const double referenceTemperature,
                                             const double timeStep) {
  APOCHARMM_REQUIRE(std::isfinite(friction),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Langevin piston friction must be finite; observed " +
                        std::to_string(friction));

  APOCHARMM_REQUIRE(friction >= 0.0, ApoCharmmErrorCode::InvalidArgument,
                    "Langevin piston friction must be non-negative; observed " +
                        std::to_string(friction));

  const double kbt = charmm::constants::kBoltz * referenceTemperature;
  const double pgam = charmm::constants::timfac * timeStep * friction;

  m_Friction = friction;
  m_DisplacementFactor = (1.0 - 0.5 * pgam) / (1.0 + 0.5 * pgam);
  m_ForceFactor = timeStep * timeStep / (1.0 + 0.5 * pgam);
  for (int i = 0; i < m_DegreesOfFreedom; i++) {
    m_RandomForceWidths[i] =
        std::sqrt(2.0 * m_InverseMass[i] * pgam * kbt) / timeStep;
  }
  m_RandomForceWidths.transferToDevice();

  return;
}

void CudaLangevinPistonBarostat::setReferencePressureTensor(
    const std::vector<double> &referencePressureTensor) {
  APOCHARMM_REQUIRE(
      referencePressureTensor.size() == 9, ApoCharmmErrorCode::InvalidArgument,
      "Reference pressure tensor must contain exactly 9 elements; observed " +
          std::to_string(referencePressureTensor.size()));

  for (int i = 0; i < 9; i++) {
    APOCHARMM_REQUIRE(std::isfinite(referencePressureTensor[i]),
                      ApoCharmmErrorCode::InvalidArgument,
                      "Reference pressure tensor values must be finite; "
                      "non-finite value at index " +
                          std::to_string(i));
  }

  m_ReferencePressureTensor = referencePressureTensor;

  return;
}

void CudaLangevinPistonBarostat::useConstantSurfaceTension(
    const bool usingConstantSurfaceTension) {
  m_UsingConstantSurfaceTension = usingConstantSurfaceTension;
  return;
}

void CudaLangevinPistonBarostat::setSurfaceTension(
    const double surfaceTension) {
  APOCHARMM_REQUIRE(std::isfinite(surfaceTension),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Surface tension must be finite; observed " +
                        std::to_string(surfaceTension));

  m_SurfaceTension = surfaceTension;

  return;
}

void CudaLangevinPistonBarostat::setNumSurfaces(const int numSurfaces) {
  APOCHARMM_REQUIRE(numSurfaces > 0, ApoCharmmErrorCode::InvalidArgument,
                    "Number of surfaces must be positive; observed " +
                        std::to_string(numSurfaces));

  m_NumSurfaces = numSurfaces;

  return;
}

void CudaLangevinPistonBarostat::setRngSeed(const std::uint64_t rngSeed) {
  m_RngSeed = rngSeed;
  return;
}

void CudaLangevinPistonBarostat::setRngSequencePos(
    const unsigned long long int rngSequencePos) {
  m_RngSequencePos = rngSequencePos;
  return;
}

void CudaLangevinPistonBarostat::setRngStateData(
    const unsigned long long int position,
    const std::vector<curandStatePhilox4_32_10_t> &states) {
  m_RngSequencePos = position;
  this->allocateRngStates(m_DegreesOfFreedom);

  cudaCheck(cudaMemcpy(static_cast<void *>(m_RngStates),
                       static_cast<const void *>(states.data()),
                       states.size() * sizeof(curandStatePhilox4_32_10_t),
                       cudaMemcpyHostToDevice));

  return;
}

void CudaLangevinPistonBarostat::setBoxDimensions(
    const std::vector<double> &boxDimensions) {
  APOCHARMM_REQUIRE(boxDimensions.size() == 3,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Box dimensions must contain exactly 3 values; observed " +
                        std::to_string(boxDimensions.size()));

  for (int i = 0; i < 3; i++)
    m_BoxDimensions[i] = boxDimensions[i];
  m_BoxDimensions.transferToDeviceAsync(*m_Stream);

  return;
}

void CudaLangevinPistonBarostat::setDelta(const std::vector<double> &delta) {
  APOCHARMM_REQUIRE(static_cast<int>(delta.size()) == m_DegreesOfFreedom,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Langevin piston displacement must contain " +
                        std::to_string(m_DegreesOfFreedom) +
                        " element(s); observed " +
                        std::to_string(delta.size()));

  for (int i = 0; i < m_DegreesOfFreedom; i++)
    m_Delta[i] = delta[i];
  m_Delta.transferToDevice();

  return;
}

int CudaLangevinPistonBarostat::getDegreesOfFreedom(void) const {
  return m_DegreesOfFreedom;
}

const CudaContainer<double> &CudaLangevinPistonBarostat::getMass(void) const {
  return m_Mass;
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getInverseMass(void) const {
  return m_InverseMass;
}

double CudaLangevinPistonBarostat::getFriction(void) const {
  return m_Friction;
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getReferencePressureTensor(void) const {
  return m_ReferencePressureTensor;
}

bool CudaLangevinPistonBarostat::usingConstantSurfaceTension(void) const {
  return m_UsingConstantSurfaceTension;
}

double CudaLangevinPistonBarostat::getSurfaceTension(void) const {
  return m_SurfaceTension;
}

int CudaLangevinPistonBarostat::getNumSurfaces(void) const {
  return m_NumSurfaces;
}

std::uint64_t CudaLangevinPistonBarostat::getRngSeed(void) const {
  return m_RngSeed;
}

unsigned long long int
CudaLangevinPistonBarostat::getRngSequencePos(void) const {
  return m_RngSequencePos;
}

std::string CudaLangevinPistonBarostat::getRngStates(void) const {
  APOCHARMM_REQUIRE(m_RngStates != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "RNG states are not initialized");

  std::vector<curandStatePhilox4_32_10_t> rngStates(m_DegreesOfFreedom);

  cudaCheck(cudaStreamSynchronize(*m_Stream));
  cudaCheck(cudaMemcpy(static_cast<void *>(rngStates.data()),
                       static_cast<const void *>(m_RngStates),
                       rngStates.size() * sizeof(curandStatePhilox4_32_10_t),
                       cudaMemcpyDeviceToHost));

  return apo::curand_states_to_string(m_RngSequencePos, rngStates);
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getPosition(void) const {
  return m_Position;
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getPositionHalfStep(void) const {
  return m_PositionHalfStep;
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getVelocity(void) const {
  return m_Velocity;
}

const CudaContainer<double> &CudaLangevinPistonBarostat::getDelta(void) const {
  return m_Delta;
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getDeltaOld(void) const {
  return m_DeltaOld;
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getDeltaPredicted(void) const {
  return m_DeltaPredicted;
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getPressureDifference(void) const {
  return m_PressureDifference;
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getCrystalFactor(void) const {
  return m_CrystalFactor;
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getCrystalFactorHalfStep(void) const {
  return m_CrystalFactorHalfStep;
}

const CudaContainer<double> &
CudaLangevinPistonBarostat::getBoxDimensions(void) const {
  return m_BoxDimensions;
}

double CudaLangevinPistonBarostat::estimateMass(const double totalMass) {
  return 0.02 * totalMass;
}

__global__ static void
InitializeRngKernel(curandStatePhilox4_32_10_t *__restrict__ states,
                    const int n, const unsigned long long int seed,
                    const unsigned long long int offset,
                    const unsigned long long int nskip) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < n; i += stride) {
    curand_init(seed, i, offset, states + i);
    skipahead(2 * nskip, states + i);
  }

  return;
}

void CudaLangevinPistonBarostat::initializeRng(void) {
  if (m_DegreesOfFreedom == -1)
    return;

  this->allocateRngStates(m_DegreesOfFreedom);
  constexpr int numThreads = 256;
  const int numBlocks = (m_DegreesOfFreedom + numThreads - 1) / numThreads;
  cudaCheckLaunch(InitializeRngKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_RngStates, m_DegreesOfFreedom, m_RngSeed, 0, m_RngSequencePos));

  return;
}

__global__ static void UpdatePressureDifferenceTensorKernel(
    double *__restrict__ pressureDifferenceTensor,
    double *__restrict__ referencePressureTensor,
    const double *__restrict__ pressureTensor,
    const bool usingConstantSurfaceTension, const double surfaceTension,
    const double surfaceTensionFactor) {
  if (threadIdx.x < 9) {
    double referencePressure = referencePressureTensor[threadIdx.x];

    // With constant surface tension, the lateral reference pressures follow the
    // normal one before they enter the difference.
    if (usingConstantSurfaceTension && (threadIdx.x == 0 || threadIdx.x == 4)) {
      referencePressure =
          referencePressureTensor[8] - surfaceTension * surfaceTensionFactor;
      referencePressureTensor[threadIdx.x] = referencePressure;
    }

    pressureDifferenceTensor[threadIdx.x] =
        pressureTensor[threadIdx.x] - referencePressure;
  }

  return;
}

/**
 * @brief Computes per-block partial sums of the kinetic pressure of the
 * predicted displacements.
 *
 * Every predictor-corrector pass recomputes this contribution of the next
 * half-step displacements; the contribution of the earlier half step and the
 * virial stay fixed during the passes.
 *
 * @tparam blockSize Compile-time number of threads in each CUDA block.
 * @param[out] kineticPressurePartialSums Device array containing at
 * least `9 * gridDim.x` elements.
 * @param[in] velMass Device array of `numAtoms` `[vx, vy, vz, inverse_mass]`
 * records.
 * @param[in] coordsDelta Device array of `numAtoms` next-half-step
 * displacement records.
 * @param[in] numAtoms Positive atom count.
 * @param[in] volumeFactor Pressure conversion and volume factor.
 * @param[in] timeStep Positive time step in AKMA time.
 */
template <int blockSize>
__global__ static void ComputePredictedKineticPressurePartialSumsKernel(
    double *__restrict__ kineticPressurePartialSums,
    const double4 *__restrict__ velMass,
    const double4 *__restrict__ coordsDelta, const int numAtoms,
    const double volumeFactor, const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double timeStep2 = timeStep * timeStep;

  double prs[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int i = index; i < numAtoms; i += stride) {
    const double fact = 0.5 * volumeFactor / (timeStep2 * velMass[i].w);
    prs[0] += fact * coordsDelta[i].x * coordsDelta[i].x;
    prs[1] += fact * coordsDelta[i].x * coordsDelta[i].y;
    prs[2] += fact * coordsDelta[i].x * coordsDelta[i].z;
    prs[3] += fact * coordsDelta[i].y * coordsDelta[i].x;
    prs[4] += fact * coordsDelta[i].y * coordsDelta[i].y;
    prs[5] += fact * coordsDelta[i].y * coordsDelta[i].z;
    prs[6] += fact * coordsDelta[i].z * coordsDelta[i].x;
    prs[7] += fact * coordsDelta[i].z * coordsDelta[i].y;
    prs[8] += fact * coordsDelta[i].z * coordsDelta[i].z;
  }

  StoreTensorPartialSums<blockSize, 9>(kineticPressurePartialSums, prs);

  return;
}

__global__ static void ComputeStaticPressureDifferenceKernel(
    double *__restrict__ pressureDifferenceTensorStatic,
    const double *__restrict__ pressureDifferenceTensor,
    const double *__restrict__ kineticPressureTensorPredicted) {
  if (threadIdx.x < 9) {
    pressureDifferenceTensorStatic[threadIdx.x] =
        pressureDifferenceTensor[threadIdx.x] -
        kineticPressureTensorPredicted[threadIdx.x];
  }
  return;
}

void CudaLangevinPistonBarostat::computePressureDifference(
    const CudaContainer<double> &pressureTensor,
    const CudaContainer<double4> &velMass,
    const CudaContainer<double4> &coordsDelta, const double volume,
    const double timeStep) {
  constexpr int numThreads = 256;
  const int numBlocks = (m_NumAtoms + numThreads - 1) / numThreads;
  const double surfaceTensionFactor =
      charmm::constants::surfaceTensionFactor / m_BoxDimensions[2];

  cudaCheckLaunch(UpdatePressureDifferenceTensorKernel<<<1, 32, 0, *m_Stream>>>(
      m_PressureDifferenceTensor.getDeviceArray().data(),
      m_ReferencePressureTensor.getDeviceArray().data(),
      pressureTensor.getDeviceArray().data(), m_UsingConstantSurfaceTension,
      static_cast<double>(m_NumSurfaces) * m_SurfaceTension,
      surfaceTensionFactor));

  cudaCheckLaunch(
      ComputePredictedKineticPressurePartialSumsKernel<numThreads>
      <<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_KineticPressurePartialSums.getDeviceArray().data(),
          velMass.getDeviceArray().data(), coordsDelta.getDeviceArray().data(),
          m_NumAtoms, 0.5 * charmm::constants::patmos / volume, timeStep));

  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 9>
      <<<1, numThreads, 0, *m_Stream>>>(
          m_KineticPressureTensorPredicted.getDeviceArray().data(),
          m_KineticPressurePartialSums.getDeviceArray().data(), numBlocks));

  cudaCheckLaunch(
      ComputeStaticPressureDifferenceKernel<<<1, 32, 0, *m_Stream>>>(
          m_PressureDifferenceTensorStatic.getDeviceArray().data(),
          m_PressureDifferenceTensor.getDeviceArray().data(),
          m_KineticPressureTensorPredicted.getDeviceArray().data()));

  return;
}

__global__ static void UpdateLangevinPistonKernel(
    double *__restrict__ position, double *__restrict__ positionHalfStep,
    double *__restrict__ deltaPredicted, double *__restrict__ deltaOld,
    double *__restrict__ velocity, double *__restrict__ pressureDifference,
    double *__restrict__ crystalFactor,
    double *__restrict__ crystalFactorHalfStep,
    double *__restrict__ boxDimensionsPredicted,
    curandStatePhilox4_32_10_t *__restrict__ rngStates,
    const double *__restrict__ inverseMass,
    const double *__restrict__ pressureDifferenceTensor,
    const double *__restrict__ randomForceWidths, const int degreesOfFreedom,
    const double displacementFactor, const double forceFactor,
    const double volumeFactor, const CRYSTAL crystalType,
    const double timeStep) {
  if (threadIdx.x == 0) {
    switch (crystalType) {
    case CRYSTAL::CUBIC:
      pressureDifference[0] =
          (pressureDifferenceTensor[0] + pressureDifferenceTensor[4] +
           pressureDifferenceTensor[8]) /
          boxDimensionsPredicted[0];
      break;

    case CRYSTAL::TETRAGONAL:
      pressureDifference[0] =
          (pressureDifferenceTensor[0] + pressureDifferenceTensor[4]) /
          boxDimensionsPredicted[0];
      pressureDifference[1] =
          pressureDifferenceTensor[8] / boxDimensionsPredicted[2];
      break;

    case CRYSTAL::ORTHORHOMBIC:
      pressureDifference[0] =
          pressureDifferenceTensor[0] / boxDimensionsPredicted[0];
      pressureDifference[1] =
          pressureDifferenceTensor[4] / boxDimensionsPredicted[1];
      pressureDifference[2] =
          pressureDifferenceTensor[8] / boxDimensionsPredicted[2];
      break;

    default:
      break;
    }

    for (int i = 0; i < degreesOfFreedom; i++) {
      curandStatePhilox4_32_10_t rngState = rngStates[i];

      deltaOld[i] = deltaPredicted[i];

      deltaPredicted[i] =
          displacementFactor * deltaPredicted[i] +
          inverseMass[i] * pressureDifference[i] * volumeFactor +
          forceFactor * randomForceWidths[i] * curand_normal_double(&rngState);

      velocity[i] = 0.5 * (deltaPredicted[i] + deltaOld[i]) / timeStep;

      rngStates[i] = rngState;
    }

    switch (crystalType) {
    case CRYSTAL::CUBIC:
      position[0] = (boxDimensionsPredicted[0] + boxDimensionsPredicted[1] +
                     boxDimensionsPredicted[2]) /
                    3.0;
      break;

    case CRYSTAL::TETRAGONAL:
      position[0] =
          (boxDimensionsPredicted[0] + boxDimensionsPredicted[1]) / 2.0;
      position[1] = boxDimensionsPredicted[2];
      break;

    case CRYSTAL::ORTHORHOMBIC:
      position[0] = boxDimensionsPredicted[0];
      position[1] = boxDimensionsPredicted[1];
      position[2] = boxDimensionsPredicted[2];
      break;

    default:
      break;
    }

    for (int i = 0; i < degreesOfFreedom; i++) {
      position[i] += deltaPredicted[i];

      positionHalfStep[i] = position[i] - 0.5 * deltaPredicted[i];
    }

    switch (crystalType) {
    case CRYSTAL::CUBIC:
      crystalFactor[0] = timeStep * velocity[0] / boxDimensionsPredicted[0];
      crystalFactor[1] = crystalFactor[0];
      crystalFactor[2] = crystalFactor[0];

      crystalFactorHalfStep[0] = deltaPredicted[0] / positionHalfStep[0];
      crystalFactorHalfStep[1] = crystalFactorHalfStep[0];
      crystalFactorHalfStep[2] = crystalFactorHalfStep[0];

      boxDimensionsPredicted[0] = position[0];
      boxDimensionsPredicted[1] = position[0];
      boxDimensionsPredicted[2] = position[0];
      break;

    case CRYSTAL::TETRAGONAL:
      crystalFactor[0] = timeStep * velocity[0] / boxDimensionsPredicted[0];
      crystalFactor[1] = crystalFactor[0];
      crystalFactor[2] = timeStep * velocity[1] / boxDimensionsPredicted[2];

      crystalFactorHalfStep[0] = deltaPredicted[0] / positionHalfStep[0];
      crystalFactorHalfStep[1] = crystalFactorHalfStep[0];
      crystalFactorHalfStep[2] = deltaPredicted[1] / positionHalfStep[1];

      boxDimensionsPredicted[0] = position[0];
      boxDimensionsPredicted[1] = position[0];
      boxDimensionsPredicted[2] = position[1];
      break;

    case CRYSTAL::ORTHORHOMBIC:
      crystalFactor[0] = timeStep * velocity[0] / boxDimensionsPredicted[0];
      crystalFactor[1] = timeStep * velocity[1] / boxDimensionsPredicted[1];
      crystalFactor[2] = timeStep * velocity[2] / boxDimensionsPredicted[2];

      crystalFactorHalfStep[0] = deltaPredicted[0] / positionHalfStep[0];
      crystalFactorHalfStep[1] = deltaPredicted[1] / positionHalfStep[1];
      crystalFactorHalfStep[2] = deltaPredicted[2] / positionHalfStep[2];

      boxDimensionsPredicted[0] = position[0];
      boxDimensionsPredicted[1] = position[1];
      boxDimensionsPredicted[2] = position[2];
      break;

    default:
      break;
    }
  }

  return;
}

void CudaLangevinPistonBarostat::updateBarostat(const double volume,
                                                const CRYSTAL crystalType,
                                                const double timeStep) {
  copy_DtoD_async<double>(m_BoxDimensions.getDeviceArray().data(),
                          m_BoxDimensionsPredicted.getDeviceArray().data(), 3,
                          *m_Stream);

  copy_DtoD_async<double>(m_Delta.getDeviceArray().data(),
                          m_DeltaPredicted.getDeviceArray().data(),
                          m_DegreesOfFreedom, *m_Stream);

  cudaCheckLaunch(UpdateLangevinPistonKernel<<<1, 32, 0, *m_Stream>>>(
      m_Position.getDeviceArray().data(),
      m_PositionHalfStep.getDeviceArray().data(),
      m_DeltaPredicted.getDeviceArray().data(),
      m_DeltaOld.getDeviceArray().data(), m_Velocity.getDeviceArray().data(),
      m_PressureDifference.getDeviceArray().data(),
      m_CrystalFactor.getDeviceArray().data(),
      m_CrystalFactorHalfStep.getDeviceArray().data(),
      m_BoxDimensionsPredicted.getDeviceArray().data(), m_RngStates,
      m_InverseMass.getDeviceArray().data(),
      m_PressureDifferenceTensor.getDeviceArray().data(),
      m_RandomForceWidths.getDeviceArray().data(), m_DegreesOfFreedom,
      m_DisplacementFactor, m_ForceFactor,
      volume * m_ForceFactor * charmm::constants::atmosp, crystalType,
      timeStep));

  m_RngSequencePos++; // curand_normal_double iterates 1 step

  return;
}

__global__ static void UpdatePressureDifferenceKernel(
    double *__restrict__ pressureDifferenceTensor,
    const double *__restrict__ pressureDifferenceTensorStatic,
    const double *__restrict__ kineticPressureTensorPredicted) {
  if (threadIdx.x < 9) {
    pressureDifferenceTensor[threadIdx.x] =
        pressureDifferenceTensorStatic[threadIdx.x] +
        kineticPressureTensorPredicted[threadIdx.x];
  }
  return;
}

void CudaLangevinPistonBarostat::updatePressureDifference(
    const CudaContainer<double4> &velMass,
    const CudaContainer<double4> &coordsDeltaPredicted, const double volume,
    const double timeStep) {
  constexpr int numThreads = 256;
  const int numBlocks = (m_NumAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(ComputePredictedKineticPressurePartialSumsKernel<numThreads>
                  <<<numBlocks, numThreads, 0, *m_Stream>>>(
                      m_KineticPressurePartialSums.getDeviceArray().data(),
                      velMass.getDeviceArray().data(),
                      coordsDeltaPredicted.getDeviceArray().data(), m_NumAtoms,
                      0.5 * charmm::constants::patmos / volume, timeStep));

  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 9>
      <<<1, numThreads, 0, *m_Stream>>>(
          m_KineticPressureTensorPredicted.getDeviceArray().data(),
          m_KineticPressurePartialSums.getDeviceArray().data(), numBlocks));

  cudaCheckLaunch(UpdatePressureDifferenceKernel<<<1, 32, 0, *m_Stream>>>(
      m_PressureDifferenceTensor.getDeviceArray().data(),
      m_PressureDifferenceTensorStatic.getDeviceArray().data(),
      m_KineticPressureTensorPredicted.getDeviceArray().data()));

  return;
}

void CudaLangevinPistonBarostat::acceptPrediction(void) {
  copy_DtoD_async<double>(m_BoxDimensionsPredicted.getDeviceArray().data(),
                          m_BoxDimensions.getDeviceArray().data(), 3,
                          *m_Stream);

  copy_DtoD_async<double>(m_DeltaPredicted.getDeviceArray().data(),
                          m_Delta.getDeviceArray().data(), m_DegreesOfFreedom,
                          *m_Stream);

  return;
}

void CudaLangevinPistonBarostat::resizeArrays(void) {
  // Allocate memory for Langevin piston variables
  m_Mass.resize(m_DegreesOfFreedom);
  m_InverseMass.resize(m_DegreesOfFreedom);
  m_Position.resize(m_DegreesOfFreedom);
  m_PositionHalfStep.resize(m_DegreesOfFreedom);
  m_Velocity.resize(m_DegreesOfFreedom);
  m_Delta.resize(m_DegreesOfFreedom);
  m_DeltaOld.resize(m_DegreesOfFreedom);
  m_DeltaPredicted.resize(m_DegreesOfFreedom);
  m_PressureDifference.resize(m_DegreesOfFreedom);
  m_RandomForceWidths.resize(m_DegreesOfFreedom);

  // Zero masses leave the box at its starting size
  m_Mass.setToValue(0.0);
  m_InverseMass.setToValue(0.0);
  m_Position.setToValue(0.0);
  m_PositionHalfStep.setToValue(0.0);
  m_Velocity.setToValue(0.0);
  m_Delta.setToValue(0.0);
  m_DeltaOld.setToValue(0.0);
  m_DeltaPredicted.setToValue(0.0);
  m_PressureDifference.setToValue(0.0);
  m_RandomForceWidths.setToValue(0.0);

  return;
}

void CudaLangevinPistonBarostat::allocateRngStates(const int n) {
  if (m_RngStates != nullptr) // Deallocate to be safe
    this->freeRngStates();
  // Allocate memory for RNG
  cudaCheck(cudaMalloc(reinterpret_cast<void **>(&m_RngStates),
                       n * sizeof(curandStatePhilox4_32_10_t)));
  return;
}

void CudaLangevinPistonBarostat::freeRngStates(void) {
  ::deallocate(&m_RngStates);
  return;
}
