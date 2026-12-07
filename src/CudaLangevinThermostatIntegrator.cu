// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II, Samarjeet Prasad
//
// ENDLICENSE

#include "CudaLangevinThermostatIntegrator.h"

#include "ApoCharmmError.h"
#include "Constants.h"
#include "CurandStateString.h"
#include "RestartIO.h"
#include "cuda_utils.h"

#include <cmath>
#include <cstddef>
#include <random>

CudaLangevinThermostatIntegrator::CudaLangevinThermostatIntegrator(
    const double timeStep)
    : CudaLeapFrogIntegrator(timeStep), m_ThermostatFriction(0.0),
      m_ThermostatGamma(0.0), m_RngSeed(0), m_RngSequencePos(0),
      m_RngStates(nullptr) {
  std::random_device rd{};
  m_RngSeed = rd();
}

CudaLangevinThermostatIntegrator::~CudaLangevinThermostatIntegrator(
    void) noexcept {
  ::deallocate_noexcept(&m_RngStates);
}

void CudaLangevinThermostatIntegrator::setThermostatFriction(
    const double thermostatFriction) {
  APOCHARMM_REQUIRE(std::isfinite(thermostatFriction),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Thermostat friction must be finite; observed " +
                        std::to_string(thermostatFriction));

  APOCHARMM_REQUIRE(thermostatFriction >= 0.0,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Thermostat friction must be non-negative; observed " +
                        std::to_string(thermostatFriction));

  m_ThermostatFriction = thermostatFriction;
  m_ThermostatGamma =
      m_TimeStep * charmm::constants::timfac * thermostatFriction;

  // JEG260409: If the friction changes before running a new simulation (i.e.
  // not from a restart file or continuing a previous one) AND the CHARMM
  // context has previous been set, initialize the derived state again so
  // m_CoordsDelta and m_CoordsDeltaOld can have correct values.
  if (m_Context != nullptr && m_TotNumSteps == 0)
    this->initialize();

  return;
}

void CudaLangevinThermostatIntegrator::setThermostatRngSeed(
    const std::uint64_t seed) {
  m_RngSeed = seed;
  this->initializeRng();
  return;
}

void CudaLangevinThermostatIntegrator::setRngSequencePos(
    const unsigned long long int rngSequencePos) {
  m_RngSequencePos = rngSequencePos;
  this->initializeRng();
  return;
}

void CudaLangevinThermostatIntegrator::setRngStates(
    const std::string &rngStateString) {
  APOCHARMM_REQUIRE(m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "CharmmContext must be set before RNG states");

  unsigned long long int pos = 0;
  std::vector<curandStatePhilox4_32_10_t> states;
  apo::curand_states_from_string(pos, states, rngStateString);

  const int numAtoms = m_Context->getNumAtoms();
  APOCHARMM_REQUIRE(states.size() == static_cast<std::size_t>(numAtoms),
                    ApoCharmmErrorCode::InvalidArgument,
                    "RNG state count must match number of atoms; expected " +
                        std::to_string(numAtoms) + ", observed " +
                        std::to_string(states.size()));

  this->setRngStateData(pos, states);

  return;
}

const char *CudaLangevinThermostatIntegrator::getIntegratorName(void) const {
  return "CudaLangevinThermostatIntegrator";
}

double CudaLangevinThermostatIntegrator::getThermostatFriction(void) const {
  return m_ThermostatFriction;
}

std::uint64_t
CudaLangevinThermostatIntegrator::getThermostatRngSeed(void) const {
  return m_RngSeed;
}

unsigned long long int
CudaLangevinThermostatIntegrator::getRngSequencePos(void) const {
  return m_RngSequencePos;
}

std::string CudaLangevinThermostatIntegrator::getRngStates(void) const {
  APOCHARMM_REQUIRE(m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "CharmmContext must be set before retrieving RNG states");

  APOCHARMM_REQUIRE(m_RngStates != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "RNG states are not initialized");

  const int numAtoms = m_Context->getNumAtoms();
  std::vector<curandStatePhilox4_32_10_t> rngStates(numAtoms);

  cudaCheck(cudaStreamSynchronize(*m_Stream));
  cudaCheck(cudaMemcpy(static_cast<void *>(rngStates.data()),
                       static_cast<const void *>(m_RngStates),
                       rngStates.size() * sizeof(curandStatePhilox4_32_10_t),
                       cudaMemcpyDeviceToHost));

  return apo::curand_states_to_string(m_RngSequencePos, rngStates);
}

void CudaLangevinThermostatIntegrator::initializeImpl(void) {
  this->initializeRng();
  CudaLeapFrogIntegrator::initializeImpl();
  return;
}

bool CudaLangevinThermostatIntegrator::usesLangevinDynamics(void) const {
  return true;
}

double CudaLangevinThermostatIntegrator::getDisplacementFactor(void) const {
  const double halfGamma = 0.5 * m_ThermostatGamma;
  return ((1.0 - halfGamma) / (1.0 + halfGamma));
}

double CudaLangevinThermostatIntegrator::getForceFactor(void) const {
  return (m_TimeStep * m_TimeStep / (1.0 + 0.5 * m_ThermostatGamma));
}

double CudaLangevinThermostatIntegrator::getVelocityFactor(void) const {
  return (0.5 * std::sqrt(1.0 + 0.5 * m_ThermostatGamma) / m_TimeStep);
}

std::string CudaLangevinThermostatIntegrator::getRestartKind(void) const {
  return "LANGEVIN_THERMOSTAT";
}

__global__ static void PositionUpdateKernel(
    double4 *__restrict__ coordsCharges, double4 *__restrict__ coordsDelta,
    curandStatePhilox4_32_10_t *__restrict__ rngStates,
    const double4 *__restrict__ coordsDeltaOld,
    const double4 *__restrict__ velMass, const int *__restrict__ fixedAtomFlags,
    const double *__restrict__ forces, const int forceStride,
    const int numAtoms, const double gamma, const double kbt,
    const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double timeStep2 = timeStep * timeStep;
  const double halfGamma = 0.5 * gamma;
  const double denomGamma = 1.0 / (1.0 + halfGamma);
  const double alpha = (1.0 - halfGamma) * denomGamma;

  for (int i = index; i < numAtoms; i += stride) {
    curandStatePhilox4_32_10_t state = rngStates[i];
    const double rdf = sqrt(2.0 * gamma * kbt / velMass[i].w) / timeStep;
    const float4 rn = curand_normal4(&state);
    const double fact = timeStep2 * velMass[i].w * denomGamma;
    const double fx =
        forces[0 * forceStride + i] + rdf * static_cast<double>(rn.x);
    const double fy =
        forces[1 * forceStride + i] + rdf * static_cast<double>(rn.y);
    const double fz =
        forces[2 * forceStride + i] + rdf * static_cast<double>(rn.z);

    if (fixedAtomFlags[i] != 0) {
      // A fixed atom still draws its random numbers but does not move.
      coordsDelta[i].x = 0.0;
      coordsDelta[i].y = 0.0;
      coordsDelta[i].z = 0.0;
    } else {
      coordsDelta[i].x = alpha * coordsDeltaOld[i].x - fact * fx;
      coordsDelta[i].y = alpha * coordsDeltaOld[i].y - fact * fy;
      coordsDelta[i].z = alpha * coordsDeltaOld[i].z - fact * fz;
    }

    coordsCharges[i].x += coordsDelta[i].x;
    coordsCharges[i].y += coordsDelta[i].y;
    coordsCharges[i].z += coordsDelta[i].z;

    rngStates[i] = state;
  }

  return;
}

void CudaLangevinThermostatIntegrator::updatePositions(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;
  const double kbt = charmm::constants::kBoltz * m_ReferenceTemperature;

  cudaCheckLaunch(PositionUpdateKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_CoordsDelta.getDeviceArray().data(), m_RngStates,
      m_CoordsDeltaOld.getDeviceArray().data(),
      m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
      m_Context->getFixedAtomFlags().getDeviceArray().data(),
      m_Context->getForces()->xyz(), m_Context->getForceStride(), numAtoms,
      m_ThermostatGamma, kbt, m_TimeStep));

  m_RngSequencePos += 4; // curand_normal4 iterates 4 steps

  return;
}

__global__ static void
StartUpRandomForceKernel(curandStatePhilox4_32_10_t *__restrict__ rngStates,
                         double *__restrict__ forces, const int forceStride,
                         const double4 *__restrict__ velMass,
                         const int *__restrict__ fixedAtomFlags,
                         const int numAtoms, const double gamma,
                         const double kbt, const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    curandStatePhilox4_32_10_t state = rngStates[i];
    const float4 rn = curand_normal4(&state);

    // A fixed atom still draws its random numbers but feels no force.
    if (fixedAtomFlags[i] == 0) {
      const double rdf = sqrt(2.0 * gamma * kbt / velMass[i].w) / timeStep;
      forces[0 * forceStride + i] += rdf * static_cast<double>(rn.x);
      forces[1 * forceStride + i] += rdf * static_cast<double>(rn.y);
      forces[2 * forceStride + i] += rdf * static_cast<double>(rn.z);
    }

    rngStates[i] = state;
  }

  return;
}

void CudaLangevinThermostatIntegrator::addStartUpRandomForces(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;
  const double kbt = charmm::constants::kBoltz * m_ReferenceTemperature;

  cudaCheckLaunch(
      StartUpRandomForceKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_RngStates, m_Context->getForces()->xyz(),
          m_Context->getForceStride(),
          m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
          m_Context->getFixedAtomFlags().getDeviceArray().data(), numAtoms,
          m_ThermostatGamma, kbt, m_TimeStep));

  m_RngSequencePos += 4; // curand_normal4 iterates 4 steps

  return;
}

void CudaLangevinThermostatIntegrator::restoreRestartRng(
    const apo::RestartSnapshot &snapshot) {
  if (!snapshot.hasNativeRng) {
    // CHARMM uses another generator. Keep the configured apoCHARMM seed and
    // start a new sequence instead of interpreting CHARMM's state.
    m_RngSequencePos = 0;
    this->initializeRng();
    return;
  }

  unsigned long long int position = 0;
  std::vector<curandStatePhilox4_32_10_t> states;
  apo::curand_states_from_string(position, states, snapshot.rngState);
  APOCHARMM_REQUIRE(states.size() ==
                        static_cast<std::size_t>(m_Context->getNumAtoms()),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Restart RNG state count must match the atom count");

  m_RngSeed = snapshot.rngSeed;
  this->setRngStateData(position, states);

  return;
}

void CudaLangevinThermostatIntegrator::setRngStateData(
    const unsigned long long int position,
    const std::vector<curandStatePhilox4_32_10_t> &states) {
  m_RngSequencePos = position;
  this->allocateRngStates(static_cast<int>(states.size()));

  cudaCheck(cudaMemcpy(static_cast<void *>(m_RngStates),
                       static_cast<const void *>(states.data()),
                       states.size() * sizeof(curandStatePhilox4_32_10_t),
                       cudaMemcpyHostToDevice));

  return;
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
    skipahead(nskip, states + i);
  }

  return;
}

void CudaLangevinThermostatIntegrator::initializeRng(void) {
  if (m_Context == nullptr)
    return;

  const int numAtoms = m_Context->getNumAtoms();
  this->allocateRngStates(numAtoms);

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(InitializeRngKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_RngStates, numAtoms, m_RngSeed, 0, m_RngSequencePos));

  return;
}

void CudaLangevinThermostatIntegrator::allocateRngStates(const int n) {
  if (m_RngStates != nullptr) // Deallocate to be safe
    this->freeRngStates();

  // Allocate memory for RNG
  cudaCheck(cudaMalloc(reinterpret_cast<void **>(&m_RngStates),
                       n * sizeof(curandStatePhilox4_32_10_t)));

  return;
}

void CudaLangevinThermostatIntegrator::freeRngStates(void) {
  ::deallocate(&m_RngStates);
  return;
}
