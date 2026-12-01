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
 * @brief Provides what the ports of CHARMM's energy minimizers share.
 *
 * A minimizer moves the coordinates of a @ref CharmmContext downhill on its
 * potential energy. Like CHARMM's `MINI` command (`source/minmiz/minmiz.F90`),
 * `minimize()` first images the coordinates and rebuilds the neighbor list,
 * and every energy evaluation then follows CHARMM's `EGRAD1`
 * (`source/minmiz/egrad1.F90`):
 *
 * 1. With holonomic constraints, the coordinates go back onto the constraints
 *    with SHAKE iterations in which every free atom has the same weight.
 * 2. The neighbor list is rebuilt without imaging, since CHARMM turns image
 *    centering off while it minimizes.
 * 3. The energy and the forces are evaluated, and the forces on fixed atoms
 *    are zeroed.
 * 4. With holonomic constraints, the force components along the constraints
 *    are removed.
 *
 * Fixed atoms (see CharmmContext::setFixedAtoms()) never move. Unlike the
 * integrators, the minimizers accept a partly fixed water and a SHAKE group
 * with both fixed and free hydrogens, since their SHAKE iterations weight each
 * atom on its own, as CHARMM's do. The RMS gradient, CHARMM's `GRMS`, is taken
 * over the three components of every free atom. After the minimization, the
 * neighbor list is rebuilt for the final coordinates.
 *
 * At cycle 0 and then every `getPrintFrequency()` cycles, a minimization
 * writes a `MINI` energy table (see `apo::WriteEnergyTable`), and it ends
 * with the final table of its method. The tables and messages go to
 * `std::cout` unless `setOutputFile()` named a file. The `Delta-E` column
 * follows CHARMM's `PRINTE` (`source/energy/printe.F90`): the energy of the
 * previous table that this minimizer wrote minus the current energy, zero
 * while that energy is zero, and unchanged when the energy equals it.
 *
 * The class is abstract; construct a concrete minimizer such as
 * @ref CudaSteepestDescentMinimizer.
 *
 * Minimization is not thread-safe. Serialize all operations involving one
 * minimizer or its context.
 *
 * @see cuda_minimizers
 */
class CudaMinimizer {
public:
  /**
   * @brief Constructs an unattached minimizer with CHARMM's defaults.
   *
   * The step size is 0.02 angstroms, CHARMM's default `STEP`; the print
   * frequency is 10 cycles, CHARMM's default `NPRINT`; and the three
   * tolerances are zero, so that only the cycle count ends a minimization.
   * Output goes to `std::cout`.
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
   * @brief Sets the initial step size, CHARMM's `STEP`.
   *
   * @param[in] stepSize Finite positive step size in angstroms.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `stepSize` is not finite or not positive.
   */
  void setStepSize(const double stepSize);

  /**
   * @brief Sets the number of cycles between `MINI` tables, CHARMM's `NPRINT`.
   *
   * Zero leaves out the `MINI` tables and the request and exit messages; the
   * final table is always written. As in CHARMM, a frequency greater than the
   * number of cycles of a `minimize()` call acts as zero for that call.
   *
   * @param[in] printFrequency Non-negative number of cycles.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `printFrequency` is negative.
   */
  void setPrintFrequency(const int printFrequency);

  /**
   * @brief Sets the energy tolerance, CHARMM's `TOLENR`.
   *
   * A minimization stops when the energy changes by less than the tolerance
   * from one cycle to the next. Zero turns the test off.
   *
   * @param[in] tolerance Finite non-negative energy in kilocalories per mole.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `tolerance` is not finite or is negative.
   */
  void setEnergyTolerance(const double tolerance);

  /**
   * @brief Sets the gradient tolerance, CHARMM's `TOLGRD`.
   *
   * A minimization stops when the RMS gradient falls below the tolerance. Zero
   * turns the test off.
   *
   * @param[in] tolerance Finite non-negative RMS gradient in kilocalories per
   * mole per angstrom.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `tolerance` is not finite or is negative.
   */
  void setGradientTolerance(const double tolerance);

  /**
   * @brief Sets the step tolerance, CHARMM's `TOLSTP`.
   *
   * A minimization stops when the step size falls below the tolerance. Zero
   * turns the test off.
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
   * `std::cout`, where CHARMM prints its output.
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

public:
  /**
   * @brief Minimizes the energy of the attached context.
   *
   * The holonomic-constraint lists follow the context's constraint setting
   * and fixed atoms at the time of the call.
   *
   * @param[in] numSteps Positive maximum number of cycles, CHARMM's `NSTEP`.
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
   * @brief Evaluates the energy and the projected gradient, as CHARMM's
   * `EGRAD1`.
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
   * The `Delta-E` column follows CHARMM's `PRINTE`, as the class
   * documentation describes.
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

  /**
   * @brief Stores the number of variables, three per free atom (CHARMM's
   * `NVAR`).
   */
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

  /** @brief Stores the energy of the previous table, CHARMM's `EOLD`. */
  double m_PreviousTableEnergy;

  /** @brief Stores the last `Delta-E` value, CHARMM's `EDIF`. */
  double m_EnergyChange;
};
