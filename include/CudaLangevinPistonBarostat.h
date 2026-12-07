// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#pragma once

#include "Crystal.h"
#include "CudaContainer.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <memory>
#include <string>
#include <vector>
#include <vector_types.h>

/**
 * @brief Holds the state and kernels of a Langevin piston barostat.
 *
 * The piston has one degree of freedom for a cubic cell, two for a tetragonal
 * cell (the shared x/y edge and the z edge), and three for an orthorhombic
 * cell. Each predictor-corrector pass of a step moves them with a Langevin
 * update driven by the difference between the pressure and the reference
 * pressure, with a random force from one Philox state per degree of freedom,
 * and gives the crystal factors with which the integrator scales the
 * coordinates and corrects the displacements.
 *
 * Each piston mass is given per Cartesian axis, and the mass of a degree of
 * freedom is the sum over the axes it moves: three times the value for a
 * cubic cell, twice the x/y value and once the z value for a tetragonal
 * cell, and each value once for an orthorhombic cell. The masses are zero by
 * default, which leaves the box at its starting size.
 *
 * Kernels and copies are ordered on the stream set by `setStream()`.
 *
 * @warning Treat the class as non-copyable. It owns a raw device RNG-state
 * allocation.
 * @see cuda_integrators
 */
class CudaLangevinPistonBarostat {
public:
  /**
   * @brief Constructs a barostat without degrees of freedom.
   *
   * The reference pressure is the 3-by-3 identity tensor in atmospheres, the
   * friction is zero, constant surface tension is off with a target of zero
   * over two surfaces, and the RNG seed comes from the platform random source.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the state
   * cannot be allocated or initialized.
   * @throws std::system_error If the platform random source fails.
   */
  CudaLangevinPistonBarostat(void);

  /**
   * @brief Destroys the barostat and its RNG-state allocation.
   *
   * CUDA cleanup failures are discarded and no exception escapes.
   */
  ~CudaLangevinPistonBarostat(void) noexcept;

public:
  /**
   * @brief Sets the stream that orders the barostat's work.
   *
   * @param[in] stream Shared owner of the stream; the barostat retains it.
   */
  void setStream(std::shared_ptr<cudaStream_t> stream);

  /**
   * @brief Sizes the reduction workspace for a number of atoms.
   *
   * @param[in] numAtoms Non-negative number of atoms of the next
   * calculations.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `numAtoms` is negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * workspace cannot be allocated.
   */
  void setNumAtoms(const int numAtoms);

  /**
   * @brief Sets the number of piston degrees of freedom.
   *
   * One, two, or three publishes the count and then sizes and resets every
   * crystal-sized array to zero, including the masses. `-1` marks the layout as
   * unset and leaves the arrays as they are. The RNG states keep their
   * allocation; call `initializeRng()` or `setRngStateData()` before the next
   * piston update.
   *
   * @param[in] degreesOfFreedom One, two, or three for a cubic, tetragonal, or
   * orthorhombic cell, or `-1`.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `degreesOfFreedom` is not one, two, three, or `-1`.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the arrays
   * cannot be allocated or initialized.
   */
  void setDegreesOfFreedom(const int degreesOfFreedom);

  /**
   * @brief Sets the piston masses.
   *
   * Each value is a mass per Cartesian axis. The mass of a degree of freedom is
   * three times its value for a cubic cell, twice the first value and once the
   * second for a tetragonal cell, and its value for an orthorhombic cell. A
   * zero mass stores an inverse mass of zero, which removes the pressure and
   * random forces from that degree of freedom; a displacement it already has
   * then only decays by the displacement factor. The random-force widths
   * depend on the masses; call `setFriction()` afterwards to update them.
   *
   * @param[in] mass Borrowed values copied in degree-of-freedom order: one
   * finite non-negative mass per Cartesian axis of each degree of freedom, in
   * atomic mass units.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the length is wrong or a value is non-finite or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the masses
   * or inverse masses cannot be transferred.
   */
  void setMass(const std::vector<double> &mass);

  /**
   * @brief Sets the piston friction and the update factors that follow from
   * it.
   *
   * With `g` the friction times the time step in picoseconds, the update uses
   * the displacement factor `(1 - g/2) / (1 + g/2)`, the force factor
   * `dt^2 / (1 + g/2)`, and, for each degree of freedom, the random-force
   * width `sqrt(2 g k_B T / M) / dt`, where `M` is the mass of the degree of
   * freedom.
   *
   * @param[in] friction Finite non-negative friction in inverse picoseconds.
   * @param[in] referenceTemperature Temperature of the random force in
   * kelvin.
   * @param[in] timeStep Positive time step in AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `friction` is non-finite or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * random-force widths cannot be transferred.
   */
  void setFriction(const double friction, const double referenceTemperature,
                   const double timeStep);

  /**
   * @brief Sets the reference pressure tensor.
   *
   * @param[in] referencePressureTensor Borrowed vector of exactly nine finite
   * row-major values in atmospheres. Values are copied.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the vector does not contain exactly nine values or a value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the tensor
   * cannot be transferred.
   */
  void setReferencePressureTensor(
      const std::vector<double> &referencePressureTensor);

  /**
   * @brief Selects whether the lateral reference pressures follow the normal
   * one.
   *
   * @param[in] usingConstantSurfaceTension `true` makes every
   * `computePressureDifference()` call first set the `xx` and `yy` reference
   * pressures to the `zz` reference pressure minus the target surface tension
   * over the box height, converted to atmospheres, before it forms the
   * pressure difference.
   */
  void useConstantSurfaceTension(const bool usingConstantSurfaceTension);

  /**
   * @brief Sets the surface tension of one interface.
   *
   * The target of the constant-surface-tension branch is this value times
   * the number of surfaces.
   *
   * @param[in] surfaceTension Finite surface tension in dyne per centimeter.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `surfaceTension` is non-finite.
   */
  void setSurfaceTension(const double surfaceTension);

  /**
   * @brief Sets the number of interfaces in the cell.
   *
   * @param[in] numSurfaces Positive number of surfaces; a membrane in a
   * periodic cell has two.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `numSurfaces` is not positive.
   */
  void setNumSurfaces(const int numSurfaces);

  /**
   * @brief Sets the seed that `initializeRng()` uses.
   *
   * @param[in] rngSeed Dimensionless 64-bit seed.
   */
  void setRngSeed(const std::uint64_t rngSeed);

  /**
   * @brief Sets the sequence position that `initializeRng()` starts from.
   *
   * @param[in] rngSequencePos Dimensionless Philox sequence position.
   */
  void setRngSequencePos(const unsigned long long int rngSequencePos);

  /**
   * @brief Copies decoded piston RNG state to device storage.
   *
   * @param[in] position Dimensionless sequence position.
   * @param[in] states Borrowed states copied during the call.
   *
   * @pre `states` holds one state per degree of freedom.
   */
  void setRngStateData(const unsigned long long int position,
                       const std::vector<curandStatePhilox4_32_10_t> &states);

  /**
   * @brief Sets the box dimensions that a step starts from.
   *
   * The device copy is enqueued on the barostat's stream.
   *
   * @param[in] boxDimensions Borrowed vector of the three box lengths in
   * angstroms.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the vector does not contain exactly three values.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * cannot be enqueued.
   */
  void setBoxDimensions(const std::vector<double> &boxDimensions);

  /**
   * @brief Sets the current piston displacements.
   *
   * @param[in] delta Borrowed vector of one displacement per degree of freedom,
   * in angstroms.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the length is not the number of degrees of freedom.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the values
   * cannot be transferred.
   */
  void setDelta(const std::vector<double> &delta);

public:
  /**
   * @brief Returns the number of piston degrees of freedom.
   *
   * @return One, two, or three, or `-1` while no layout is set.
   */
  int getDegreesOfFreedom(void) const;

  /**
   * @brief Returns the piston masses.
   *
   * @return One mass per Cartesian axis of each degree of freedom, as set,
   * without a device-to-host transfer.
   */
  const CudaContainer<double> &getMass(void) const;

  /**
   * @brief Returns the inverse masses of the degrees of freedom.
   *
   * @return One value per degree of freedom in inverse atomic mass units,
   * zero for a zero mass, without a device-to-host transfer.
   */
  const CudaContainer<double> &getInverseMass(void) const;

  /**
   * @brief Returns the piston friction.
   *
   * @return The friction in inverse picoseconds.
   */
  double getFriction(void) const;

  /**
   * @brief Returns the reference pressure tensor.
   *
   * @return Nine row-major values in atmospheres, without a device-to-host
   * transfer.
   */
  const CudaContainer<double> &getReferencePressureTensor(void) const;

  /**
   * @brief Reports whether the constant-surface-tension branch is on.
   *
   * @return `true` when the lateral reference pressures follow the normal
   * one.
   */
  bool usingConstantSurfaceTension(void) const;

  /**
   * @brief Returns the surface tension of one interface.
   *
   * @return The value in dyne per centimeter.
   */
  double getSurfaceTension(void) const;

  /**
   * @brief Returns the number of interfaces in the cell.
   *
   * @return A positive count.
   */
  int getNumSurfaces(void) const;

  /**
   * @brief Returns the RNG seed.
   *
   * @return The dimensionless 64-bit seed.
   */
  std::uint64_t getRngSeed(void) const;

  /**
   * @brief Returns the RNG sequence position.
   *
   * @return A dimensionless position that every piston update advances by
   * one.
   */
  unsigned long long int getRngSequencePos(void) const;

  /**
   * @brief Copies the RNG states to an opaque string.
   *
   * The copy synchronizes the barostat's stream.
   *
   * @return A newly allocated string with the sequence position and one
   * Philox state per degree of freedom.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the RNG states are absent.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * synchronization or the copy fails.
   * @throws std::bad_alloc If host state or result allocation fails.
   */
  std::string getRngStates(void) const;

  /**
   * @brief Returns the on-step piston positions.
   *
   * @return One position per degree of freedom in angstroms, without a
   * device-to-host transfer.
   */
  const CudaContainer<double> &getPosition(void) const;

  /**
   * @brief Returns the half-step piston positions.
   *
   * @return One position per degree of freedom in angstroms, without a
   * device-to-host transfer.
   */
  const CudaContainer<double> &getPositionHalfStep(void) const;

  /**
   * @brief Returns the on-step piston velocities.
   *
   * @return One velocity per degree of freedom in angstroms per AKMA time,
   * without a device-to-host transfer.
   */
  const CudaContainer<double> &getVelocity(void) const;

  /**
   * @brief Returns the piston displacements of the latest step.
   *
   * @return One displacement per degree of freedom in angstroms, without a
   * device-to-host transfer.
   */
  const CudaContainer<double> &getDelta(void) const;

  /**
   * @brief Returns the piston displacements of the step before.
   *
   * @return One displacement per degree of freedom in angstroms, without a
   * device-to-host transfer.
   */
  const CudaContainer<double> &getDeltaOld(void) const;

  /**
   * @brief Returns the piston displacements of the latest pass.
   *
   * @return One displacement per degree of freedom in angstroms, without a
   * device-to-host transfer.
   */
  const CudaContainer<double> &getDeltaPredicted(void) const;

  /**
   * @brief Returns the pressure differences that drive the piston.
   *
   * @return One value per degree of freedom in atmospheres per angstrom,
   * without a device-to-host transfer.
   */
  const CudaContainer<double> &getPressureDifference(void) const;

  /**
   * @brief Returns the on-step crystal factors.
   *
   * @return Three dimensionless values, one per axis: the time step times the
   * piston velocity divided by the box length. No device-to-host transfer.
   */
  const CudaContainer<double> &getCrystalFactor(void) const;

  /**
   * @brief Returns the half-step crystal factors.
   *
   * @return Three dimensionless values, one per axis: the piston displacement
   * divided by the half-step piston position. No device-to-host transfer.
   */
  const CudaContainer<double> &getCrystalFactorHalfStep(void) const;

  /**
   * @brief Returns the box dimensions.
   *
   * @return Three lengths in angstroms, without a device-to-host transfer:
   * the box a step starts from, until `acceptPrediction()` replaces it with
   * the box of the step's last pass.
   */
  const CudaContainer<double> &getBoxDimensions(void) const;

  /**
   * @brief Returns a commonly used piston mass per Cartesian axis.
   *
   * @param[in] totalMass Total atomic mass in atomic mass units.
   *
   * @return `0.02 * totalMass`.
   */
  static double estimateMass(const double totalMass);

public:
  /** @brief Initializes one Philox state per piston degree of freedom. */
  void initializeRng(void);

  /**
   * @brief Computes the pressure difference that drives the piston in a step.
   *
   * The difference is the pressure tensor minus the reference pressure
   * tensor. The contribution of `coordsDelta` to its kinetic part is what every
   * pass recomputes from its corrected displacements, in
   * `updatePressureDifference()`; the rest stays fixed for the step. With
   * constant surface tension, the lateral reference pressures are then updated
   * for the next step.
   *
   * @param[in] pressureTensor Pressure of the step, nine row-major values in
   * atmospheres.
   * @param[in] velMass Records whose `w` component is the inverse mass.
   * @param[in] coordsDelta Half-step displacements after the step's
   * positions, before any correction.
   * @param[in] volume Positive box volume in cubic angstroms.
   * @param[in] timeStep Positive time step in AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a launch
   * fails.
   */
  void computePressureDifference(const CudaContainer<double> &pressureTensor,
                                 const CudaContainer<double4> &velMass,
                                 const CudaContainer<double4> &coordsDelta,
                                 const double volume, const double timeStep);

  /**
   * @brief Moves the piston in one predictor-corrector pass.
   *
   * Every pass starts from the box and the piston displacements of the start
   * of the step and draws a new Gaussian per degree of freedom. It stores the
   * pressure differences per degree of freedom, the displacements of the step
   * before, the predicted displacements, the positions, the velocities, the
   * crystal factors, and the predicted box, and advances the RNG sequence
   * position by one.
   *
   * @param[in] volume Positive box volume in cubic angstroms.
   * @param[in] crystalType Cubic, tetragonal, or orthorhombic symmetry of the
   * cell.
   * @param[in] timeStep Positive time step in AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a copy or
   * the launch fails.
   */
  void updateBarostat(const double volume, const CRYSTAL crystalType,
                      const double timeStep);

  /**
   * @brief Recomputes the pressure difference from the corrected
   * displacements of a pass.
   *
   * @param[in] velMass Records whose `w` component is the inverse mass.
   * @param[in] coordsDeltaPredicted Corrected half-step displacements of the
   * pass.
   * @param[in] volume Positive box volume in cubic angstroms.
   * @param[in] timeStep Positive time step in AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a launch
   * fails.
   */
  void
  updatePressureDifference(const CudaContainer<double4> &velMass,
                           const CudaContainer<double4> &coordsDeltaPredicted,
                           const double volume, const double timeStep);

  /**
   * @brief Makes the box and the piston displacements of the last pass the
   * current ones.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a copy
   * cannot be enqueued.
   */
  void acceptPrediction(void);

private:
  /**
   * @brief Allocates and resets every crystal-sized piston container.
   *
   * @pre The piston degree-of-freedom count is one, two, or three.
   */
  void resizeArrays(void);

  /**
   * @brief Allocates raw device storage for `n` piston RNG states.
   *
   * @param[in] n Number of states.
   */
  void allocateRngStates(const int n);

  /** @brief Releases raw piston RNG-state storage. */
  void freeRngStates(void);

private:
  /**
   * @brief Stores component-major per-block sums of the predicted kinetic
   * tensor.
   *
   * Component `c` of block `b` is at `c * numBlocks + b`.
   */
  CudaContainer<double> m_KineticPressurePartialSums;

  /** @brief Stores the nine-element reference pressure tensor in atm. */
  CudaContainer<double> m_ReferencePressureTensor;

  /** @brief Stores pressure minus reference pressure in atm. */
  CudaContainer<double> m_PressureDifferenceTensor;

  /**
   * @brief Stores the contribution of the predicted displacements to the
   * kinetic pressure, in atm.
   */
  CudaContainer<double> m_KineticPressureTensorPredicted;

  /**
   * @brief Stores the part of the pressure difference that stays fixed
   * during the predictor-corrector passes, in atm.
   */
  CudaContainer<double> m_PressureDifferenceTensorStatic;

  /**
   * @brief Stores the active crystal degree-of-freedom count, or -1 while no
   * layout is set.
   */
  int m_DegreesOfFreedom;

  /** @brief Stores the piston masses per Cartesian axis, as set. */
  CudaContainer<double> m_Mass;

  /**
   * @brief Stores the inverse masses of the degrees of freedom, with zero
   * preserved as zero.
   */
  CudaContainer<double> m_InverseMass;

  /** @brief Stores on-step piston positions in angstroms. */
  CudaContainer<double> m_Position;

  /** @brief Stores half-step piston positions in angstroms. */
  CudaContainer<double> m_PositionHalfStep;

  /** @brief Stores on-step piston velocities in angstroms per AKMA time. */
  CudaContainer<double> m_Velocity;

  /** @brief Stores current piston position increments in angstroms. */
  CudaContainer<double> m_Delta;

  /** @brief Stores previous piston position increments in angstroms. */
  CudaContainer<double> m_DeltaOld;

  /** @brief Stores predicted piston position increments in angstroms. */
  CudaContainer<double> m_DeltaPredicted;

  /** @brief Stores piston pressure differences in atmospheres per angstrom. */
  CudaContainer<double> m_PressureDifference;

  /** @brief Stores public piston friction in inverse picoseconds. */
  double m_Friction;

  /** @brief Stores the dimensionless BBK damping coefficient. */
  double m_DisplacementFactor;

  /** @brief Stores the time-step-derived BBK force factor. */
  double m_ForceFactor;

  /** @brief Stores crystal-sized stochastic forcing amplitudes. */
  CudaContainer<double> m_RandomForceWidths;

  /** @brief Stores three on-step crystal scaling factors. */
  CudaContainer<double> m_CrystalFactor;

  /** @brief Stores three half-step crystal scaling factors. */
  CudaContainer<double> m_CrystalFactorHalfStep;

  /** @brief Stores the box lengths at the start of a step, in angstroms. */
  CudaContainer<double> m_BoxDimensions;

  /** @brief Stores the box lengths that a corrector pass predicts. */
  CudaContainer<double> m_BoxDimensionsPredicted;

  /** @brief Stores the dimensionless 64-bit Philox seed. */
  std::uint64_t m_RngSeed;

  /** @brief Stores the recorded dimensionless Philox sequence position. */
  unsigned long long int m_RngSequencePos;

  /** @brief Owns one raw device RNG state per crystal degree of freedom. */
  curandStatePhilox4_32_10_t *m_RngStates;

  /** @brief Selects the constant-surface-tension pressure branch. */
  bool m_UsingConstantSurfaceTension;

  /** @brief Stores the surface tension of one interface in dyne/cm. */
  double m_SurfaceTension;

  /** @brief Stores the number of interfaces in the cell. */
  int m_NumSurfaces;

  /** @brief Stores the number of atoms the workspace is sized for. */
  int m_NumAtoms;

  /** @brief Retains the stream that orders the barostat's work. */
  std::shared_ptr<cudaStream_t> m_Stream;
};
