// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II, Samarjeet Prasad
//
// ENDLICENSE

#pragma once

#include "CudaLeapFrogIntegrator.h"

#include <cstdint>
#include <curand_kernel.h>
#include <filesystem>
#include <string>
#include <vector>

/**
 * @brief Propagates constant-temperature dynamics with Langevin noise.
 *
 * The integrator is the leapfrog integrator with friction. With the
 * dimensionless friction `g = friction * dt`, a step uses the factors
 * `alpha = (1 - g/2) / (1 + g/2)`, `beta = dt^2 / (1 + g/2)`, and
 * `gamma = sqrt(1 + g/2) / (2 dt)`, and each atom feels a random force whose
 * components are Gaussian with standard deviation `sqrt(2 m g kT) / dt`. The
 * integrator keeps one Philox random-number state per context atom; a fixed
 * atom draws its random numbers but does not move. The start-up adds one
 * draw of the random forces to the forces it builds the displacements from.
 *
 * The random and friction forces act on every atom independently, so the
 * integrator removes no global motion, counts all of it in the degrees of
 * freedom, and needs no center-of-mass interval.
 *
 * @warning Treat the class as non-copyable. It owns a raw device RNG-state
 * allocation in addition to the base CUDA stream.
 * @see cuda_integrators
 */
class CudaLangevinThermostatIntegrator : public CudaLeapFrogIntegrator {
public:
  /**
   * @brief Constructs an unattached Langevin thermostat integrator.
   *
   * @param[in] timeStep Finite positive time step in picoseconds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `timeStep` is non-finite or not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if stream or
   * statistics allocation fails.
   * @throws std::bad_alloc If host or stream-owner allocation fails.
   * @throws std::system_error If the platform random source used for the
   * initial seed fails.
   *
   * @post Friction is zero, a seed has been sampled, and the sequence position
   * is zero.
   */
  CudaLangevinThermostatIntegrator(const double timeStep);

  /**
   * @brief Destroys the thermostat and its RNG-state allocation.
   *
   * CUDA cleanup failures are discarded and no exception escapes.
   */
  ~CudaLangevinThermostatIntegrator(void) noexcept override;

public:
  /**
   * @brief Sets the thermostat friction coefficient.
   *
   * @param[in] thermostatFriction Finite non-negative friction in inverse
   * picoseconds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `thermostatFriction` is non-finite or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if changing the
   * value triggers reinitialization and CUDA work fails.
   * @throws std::bad_alloc If triggered reinitialization cannot allocate work
   * storage.
   *
   * @post The dimensionless per-step coefficient is recomputed from the public
   * time step.
   * @note When a context is attached and no propagation steps have yet been
   * completed, this method immediately reinitializes the integrator, because
   * the start-up displacements depend on the friction.
   */
  void setThermostatFriction(const double thermostatFriction);

  /**
   * @brief Sets the thermostat RNG seed.
   *
   * @param[in] seed Dimensionless 64-bit seed.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if an attached
   * context requires RNG allocation or initialization and CUDA work fails.
   *
   * @post The existing sequence position is preserved. With an attached
   * context, one state per atom is regenerated from the new seed and that
   * position.
   */
  void setThermostatRngSeed(const std::uint64_t seed);

  /**
   * @brief Sets the thermostat RNG sequence position.
   *
   * @param[in] rngSequencePos Dimensionless Philox sequence position.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if an attached
   * context requires RNG allocation or initialization and CUDA work fails.
   *
   * @post The current seed is preserved. With an attached context, one state
   * per atom is regenerated and advanced to `rngSequencePos`.
   */
  void setRngSequencePos(const unsigned long long int rngSequencePos);

  /**
   * @brief Restores serialized per-atom RNG states.
   *
   * @param[in] rngStateString Borrowed opaque string produced by
   * `getRngStates()`.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * context is attached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the decoded state count does not equal the context atom count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the
   * string cannot be decoded.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if device
   * allocation or host-to-device transfer fails.
   *
   * @post Both the encoded position and every decoded state have been copied
   * into the integrator.
   */
  void setRngStates(const std::string &rngStateString);

public:
  /**
   * @brief Returns the name of the integrator's class.
   *
   * @return `"CudaLangevinThermostatIntegrator"`.
   */
  const char *getIntegratorName(void) const override;

  /**
   * @brief Returns the thermostat friction coefficient.
   *
   * @return The configured value in inverse picoseconds.
   */
  double getThermostatFriction(void) const;

  /**
   * @brief Returns the thermostat RNG seed.
   *
   * @return The dimensionless 64-bit seed.
   */
  std::uint64_t getThermostatRngSeed(void) const;

  /**
   * @brief Returns the recorded thermostat RNG sequence position.
   *
   * @return The dimensionless Philox position. Successful propagation advances
   * this value by four per step.
   */
  unsigned long long int getRngSequencePos(void) const;

  /**
   * @brief Copies the current per-atom RNG states to a serialized string.
   *
   * @return A newly allocated opaque string containing the recorded sequence
   * position and one Philox state per context atom.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * context is attached or RNG state has not been initialized.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if stream
   * synchronization or device-to-host transfer fails.
   * @throws std::bad_alloc If the host state vector or result string cannot be
   * allocated.
   *
   * @note The method synchronizes the primary integrator stream before copying.
   */
  std::string getRngStates(void) const;

protected:
  /** @brief Initializes the RNG states, then the leapfrog start-up. */
  void initializeImpl(void) override;

  /**
   * @brief Reports that the integrator runs Langevin dynamics.
   *
   * @return `true`.
   */
  bool usesLangevinDynamics(void) const override;

  /**
   * @brief Returns `(1 - g/2) / (1 + g/2)`.
   *
   * @return The factor of the previous displacement in a step.
   */
  double getDisplacementFactor(void) const override;

  /**
   * @brief Returns `dt^2 / (1 + g/2)`.
   *
   * @return The force factor in AKMA time squared.
   */
  double getForceFactor(void) const override;

  /**
   * @brief Returns `sqrt(1 + g/2) / (2 dt)`.
   *
   * @return The velocity factor in inverse AKMA time.
   */
  double getVelocityFactor(void) const override;

  /**
   * @brief Returns the integrator name recorded in apoCHARMM restart files.
   *
   * @return `LANGEVIN_THERMOSTAT`.
   */
  std::string getRestartKind(void) const override;

  /** @brief Applies the leapfrog update with friction and random forces. */
  void updatePositions(void) override;

  /**
   * @brief Adds one draw of the random forces to the forces.
   *
   * Fixed atoms draw their random numbers but get no force. The sequence
   * position advances by 4.
   */
  void addStartUpRandomForces(void) override;

  /**
   * @brief Restores the RNG states of an apoCHARMM restart file, or starts a
   * new sequence with the configured seed for a CHARMM file.
   *
   * @param[in] snapshot Parsed restart file.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the restored state count does not equal the atom count.
   */
  void restoreRestartRng(const apo::RestartSnapshot &snapshot) override;

protected:
  /**
   * @brief Copies decoded RNG state to device storage.
   *
   * @param[in] position Dimensionless sequence position to store.
   * @param[in] states Borrowed contiguous host states copied during the call.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if allocation
   * or host-to-device transfer fails.
   */
  void setRngStateData(const unsigned long long int position,
                       const std::vector<curandStatePhilox4_32_10_t> &states);

  /**
   * @brief Allocates and initializes one RNG state per attached-context atom.
   *
   * The method does nothing before context attachment.
   */
  void initializeRng(void);

  /**
   * @brief Allocates raw device storage for `n` RNG states.
   *
   * @param[in] n Number of per-atom states.
   */
  void allocateRngStates(const int n);

  /**
   * @brief Releases raw RNG-state storage through the checked native helper.
   */
  void freeRngStates(void);

protected:
  /** @brief Stores the public friction coefficient in inverse picoseconds. */
  double m_ThermostatFriction;

  /** @brief Stores the dimensionless friction over one time step, `g`. */
  double m_ThermostatGamma;

  /** @brief Stores the dimensionless 64-bit Philox seed. */
  std::uint64_t m_RngSeed;

  /** @brief Stores the recorded dimensionless Philox sequence position. */
  unsigned long long int m_RngSequencePos;

  /**
   * @brief Owns one raw device Philox state per context atom.
   *
   * The pointer is null before RNG initialization and is released by the
   * non-throwing destructor.
   */
  curandStatePhilox4_32_10_t *m_RngStates;
};
