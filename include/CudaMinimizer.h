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

#include "CharmmContext.h"
#include "CudaContainer.h"
#include "CudaHolonomicConstraint.h"
#include "EnergyTable.h"
#include "MinimizationExitReason.h"

#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <ostream>

/**
 * @brief Provides what the energy minimizers share.
 *
 * A minimizer moves the coordinates of a @ref CharmmContext downhill on its
 * potential energy. `minimize()` first images the coordinates and rebuilds
 * the neighbor list, and every energy evaluation then takes these steps:
 *
 * 1. With holonomic constraints, the coordinates go back onto the constraints
 *    with SHAKE iterations in which every free atom has the same weight.
 * 2. The neighbor list is rebuilt without imaging, so that no atom jumps to a
 *    periodic image between two points that the minimizer compares.
 * 3. The energy and the forces are evaluated, and the forces on fixed atoms
 *    are zeroed.
 * 4. With holonomic constraints, the force components along the constraints
 *    are removed.
 *
 * Fixed atoms (see CharmmContext::setFixedAtoms()) never move. Unlike the
 * integrators, the minimizers accept a partly fixed water and a SHAKE group
 * with both fixed and free hydrogens, since their SHAKE iterations weight each
 * atom on its own. The RMS gradient is taken over the three components of
 * every free atom. After the minimization, the neighbor list is rebuilt for
 * the final coordinates.
 *
 * At cycle 0 and then every `getPrintFrequency()` cycles, a minimization
 * writes a `MINI` energy table (see `apo::WriteEnergyTable`), and it ends
 * with the final table of its method. The tables and messages go to
 * `std::cout` unless `setOutputFile()` named a file. The `Delta-E` column is
 * the energy of the previous table that this minimizer wrote minus the
 * current energy; it is zero while that energy is zero and keeps its value
 * when the energy equals it. These two rules reproduce CHARMM's tables.
 *
 * The class is abstract; construct a concrete minimizer such as
 * @ref CudaSteepestDescentMinimizer or @ref CudaABNRMinimizer.
 *
 * Minimization is not thread-safe. Serialize all operations involving one
 * minimizer or its context.
 *
 * @see cuda_minimizers
 */
class CudaMinimizer {
public:
  /**
   * @brief Constructs an unattached minimizer with the default settings.
   *
   * The step size is 0.02 angstroms, the print frequency is 10 cycles, and the
   * three tolerances are zero, so that steepest descent stops only at the
   * cycle count. These are CHARMM's defaults. Output goes to `std::cout`.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the CUDA
   * stream cannot be created.
   */
  CudaMinimizer(void);

  /**
   * @brief Destroys the minimizer, its output file stream, and its CUDA
   * stream.
   */
  virtual ~CudaMinimizer(void) noexcept;

public:
  /**
   * @brief Attaches the context to minimize.
   *
   * @param[in] ctx Non-null shared context owner, retained on success.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `ctx` is null or a context is already attached.
   */
  void setCharmmContext(std::shared_ptr<CharmmContext> ctx);

  /**
   * @brief Sets the initial step size.
   *
   * @param[in] stepSize Finite positive step size in angstroms.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `stepSize` is not finite or not positive.
   */
  void setStepSize(const double stepSize);

  /**
   * @brief Sets the number of cycles between `MINI` tables.
   *
   * Zero leaves out the `MINI` tables and the request and exit messages; the
   * final table is always written. A frequency greater than the number of
   * cycles of a `minimize()` call acts as zero for that call, which is
   * CHARMM's rule.
   *
   * @param[in] printFrequency Non-negative number of cycles.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `printFrequency` is negative.
   */
  void setPrintFrequency(const int printFrequency);

  /**
   * @brief Sets the energy tolerance.
   *
   * A minimization stops when the energy change of a cycle is within the
   * tolerance; each method documents its exact test. With zero, steepest
   * descent never stops on this test, and ABNR stops only when the energy is
   * unchanged.
   *
   * @param[in] tolerance Finite non-negative energy in kilocalories per mole.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `tolerance` is not finite or is negative.
   */
  void setEnergyTolerance(const double tolerance);

  /**
   * @brief Sets the gradient tolerance.
   *
   * A minimization stops when the RMS gradient is within the tolerance; each
   * method documents its exact test. With zero, steepest descent never stops
   * on this test, and ABNR stops only on a zero gradient.
   *
   * @param[in] tolerance Finite non-negative RMS gradient in kilocalories per
   * mole per angstrom.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `tolerance` is not finite or is negative.
   */
  void setGradientTolerance(const double tolerance);

  /**
   * @brief Sets the step tolerance.
   *
   * A minimization stops when its step is within the tolerance: steepest
   * descent tests its step size, and ABNR the length of its last step. With
   * zero, the test never stops a minimization.
   *
   * @param[in] tolerance Finite non-negative step size in angstroms.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `tolerance` is not finite or is negative.
   */
  void setStepTolerance(const double tolerance);

  /**
   * @brief Selects where the energy tables and messages go.
   *
   * A nonempty path creates or truncates the file now, and every later
   * minimization appends to it until the next call. An empty path selects
   * `std::cout`.
   *
   * @param[in] filePath Text output path, or an empty path for `std::cout`.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the file
   * cannot be opened for writing. The output is then `std::cout`.
   */
  void setOutputFile(const std::filesystem::path &filePath);

public:
  /**
   * @brief Returns the attached context.
   *
   * @return A copied shared owner, or an empty pointer before attachment.
   */
  std::shared_ptr<CharmmContext> getCharmmContext(void) const;

  /**
   * @brief Returns the initial step size.
   *
   * @return The step size in angstroms.
   */
  double getStepSize(void) const;

  /**
   * @brief Returns the number of cycles between `MINI` tables.
   *
   * @return The print frequency; zero writes no `MINI` table.
   */
  int getPrintFrequency(void) const;

  /**
   * @brief Returns the energy tolerance.
   *
   * @return The tolerance in kilocalories per mole.
   */
  double getEnergyTolerance(void) const;

  /**
   * @brief Returns the gradient tolerance.
   *
   * @return The tolerance in kilocalories per mole per angstrom.
   */
  double getGradientTolerance(void) const;

  /**
   * @brief Returns the step tolerance.
   *
   * @return The tolerance in angstroms.
   */
  double getStepTolerance(void) const;

  /**
   * @brief Returns the output file path.
   *
   * @return The path given to `setOutputFile()`, or an empty path for
   * `std::cout`.
   */
  const std::filesystem::path &getOutputFile(void) const;

  /**
   * @brief Returns the wall-clock time of the last completed `minimize()`.
   *
   * @return Seconds that the last completed call took after its argument and
   * readiness checks, or zero before the first completed call.
   */
  double getMinimizationWallTime(void) const;

  /**
   * @brief Returns the wall-clock time of every completed `minimize()`.
   *
   * @return The sum of `getMinimizationWallTime()` over the completed calls,
   * in seconds; a call that fails adds nothing.
   */
  double getTotalMinimizationWallTime(void) const;

public:
  /**
   * @brief Minimizes the energy of the attached context.
   *
   * The holonomic-constraint lists follow the context's constraint setting
   * and fixed atoms at the time of the call. An integrator attached to the same
   * context starts its next run from the final coordinates.
   *
   * @param[in] numSteps Positive maximum number of cycles.
   * @return Why the minimization stopped.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `numSteps` is not positive or every atom is fixed.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no context is attached or its force manager is missing or not
   * initialized.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` if
   * the force manager is composite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if SHAKE
   * does not converge, ABNR cannot diagonalize its second-derivative matrix,
   * or the output cannot be written.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a CUDA
   * operation fails.
   *
   * @post On success, `getMinimizationWallTime()` reports the call's
   * duration, and the timer profile counts the call.
   * @warning A minimization is not transactional. After a failure, the
   * context can hold the coordinates of a trial point.
   */
  MinimizationExitReason minimize(const int numSteps);

protected:
  /**
   * @brief Runs one minimization with the concrete method.
   *
   * The implementation leaves its final coordinates in the double-precision
   * context coordinates; `minimize()` then updates their single-precision
   * copy and the neighbor list.
   *
   * @param[out] output Stream for the tables and messages.
   * @param[in] numSteps Positive maximum number of cycles.
   * @param[in] printFrequency Cycles between `MINI` tables in this call, or
   * zero for none.
   * @return Why the minimization stopped.
   */
  virtual MinimizationExitReason minimizeImpl(std::ostream &output,
                                              const int numSteps,
                                              const int printFrequency) = 0;

  /**
   * @brief Evaluates the energy and the projected gradient.
   *
   * The call constrains the double-precision context coordinates, updates
   * their single-precision copy, rebuilds the neighbor list, computes the
   * energy and the forces, and removes the force components along the
   * constraints. The energy goes to `m_Energy` and the RMS gradient to
   * `m_GradientRms`; the projected gradient stays in the context's force
   * array.
   *
   * @param[in] coordsRef Device coordinates that supply the constraint
   * directions. Without holonomic constraints they are not read.
   */
  void evaluate(const double4 *coordsRef);

  /**
   * @brief Writes an energy table of the last evaluation.
   *
   * The `Delta-E` column follows the rules in the class documentation.
   *
   * @param[out] output Stream for the table.
   * @param[in] type `MINI`, or the final table of the method.
   * @param[in] header Whether to write the header lines first.
   * @param[in] cycle Value of the cycle column.
   * @param[in] stepSize Value of the step-size column, in angstroms.
   */
  void writeEnergyTable(std::ostream &output, const apo::EnergyTableType type,
                        const bool header, const int cycle,
                        const double stepSize);

protected:
  /**
   * @brief Retains the attached context; empty before attachment.
   */
  std::shared_ptr<CharmmContext> m_Context;

  /**
   * @brief Owns the constraint helper while the context uses holonomic
   * constraints; empty otherwise.
   */
  std::shared_ptr<CudaHolonomicConstraint> m_HolonomicConstraint;

  /**
   * @brief Owns the CUDA stream of the minimizer's kernels.
   */
  std::shared_ptr<cudaStream_t> m_Stream;

  /** @brief Stores the number of variables, three per free atom. */
  int m_NumVariables;

  /**
   * @brief Stores the energy of the last evaluation in kilocalories per mole.
   */
  double m_Energy;

  /**
   * @brief Stores the RMS gradient of the last evaluation in kilocalories per
   * mole per angstrom.
   */
  double m_GradientRms;

private:
  /**
   * @brief Copies the double-precision context coordinates to their
   * single-precision copy.
   */
  void updateSinglePrecisionCoordinates(void);

private:
  /** @brief Stores the initial step size in angstroms. */
  double m_StepSize;

  /** @brief Stores the number of cycles between `MINI` tables. */
  int m_PrintFrequency;

  /** @brief Stores the energy tolerance in kilocalories per mole. */
  double m_EnergyTolerance;

  /**
   * @brief Stores the gradient tolerance in kilocalories per mole per
   * angstrom.
   */
  double m_GradientTolerance;

  /** @brief Stores the step tolerance in angstroms. */
  double m_StepTolerance;

  /** @brief Stores the output file path; empty for `std::cout`. */
  std::filesystem::path m_OutputFilePath;

  /** @brief Owns the output file stream while a path is set. */
  std::ofstream m_OutputFileStream;

  /** @brief Stores one sum of squared gradient components per block. */
  CudaContainer<double> m_GradientPartialSums;

  /** @brief Stores the squared norm of the projected gradient. */
  CudaContainer<double> m_GradientSquaredNorm;

  /** @brief Stores the energy of the previous table (EOLD). */
  double m_PreviousTableEnergy;

  /** @brief Stores the last `Delta-E` value (EDIF). */
  double m_EnergyChange;

  /**
   * @brief Stores the wall-clock seconds of the last completed `minimize()`.
   */
  double m_MinimizationWallTime;

  /** @brief Stores the wall-clock seconds of every completed `minimize()`. */
  double m_TotalMinimizationWallTime;
};
