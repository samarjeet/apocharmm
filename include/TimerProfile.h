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

#include "Timer.h"

#include <cstddef>

/**
 * @brief Collects the timer profile and the dynamics throughput, and prints
 * the end-of-run report.
 *
 * The profile has these rows, each in seconds; a group row's time includes the
 * time of its rows:
 *
 * - Total time: from the moment the library was loaded to the report.
 *   - Setup: the sum of its four rows.
 *     - Input files: reading PSF, parameter, coordinate, velocity, and
 *       restart files.
 *     - Context setup: constructing, configuring, and initializing contexts
 *       and force managers.
 *     - Integrator setup: attaching a context to an integrator,
 *       `initialize()`, and restart loading.
 *     - Minimizer setup: attaching a context to a minimizer.
 *   - Dynamics total: the completed `propagate()` calls.
 *     - Output: the subscriber callbacks of those calls.
 *   - Minimization total: the completed `minimize()` calls.
 *
 * One table in `src/TimerProfile.cpp`, `ROWS`, lists every row with its label
 * and its group row, in the order of the report. To add a row, add it to `Row`
 * and to `ROWS`, then time it with a `Scope` in a set-up call or with
 * `addTime()` when a call completes.
 *
 * A call that fails partway counts nothing. A set-up call inside a call of
 * another row pauses the outer call, so restart parsing during restart loading
 * counts as Input files, not Integrator setup. A call directly inside a call
 * of its group row counts toward both, and a call inside a call of the same
 * row counts once.
 *
 * The report has three sections, separated by a dashed line; the second is
 * left out when no integrator took steps. The timer profile comes first, in the
 * layout of CHARMM's timer profile: each group's rows before the group, each
 * row with its time and, in the `Other:` column, the part of its time that its
 * rows do not cover, or zero when its rows have no time, and a dashed line
 * after each group. A row without measured time is left out. One line per
 * integrator that took steps follows, in the format
 * `<name> <n>: N steps, X.XXX ns simulated, Y.Y ns/day`, then a
 * `Dynamics total:` line with the sums. The name is the integrator's
 * `getIntegratorName()`, and `<n>` numbers the integrators of a class in the
 * order of their first completed `propagate()` call. The last section is
 * CHARMM's job accounting: the elapsed time and the processor time since the
 * library was loaded, in the format of `Timer::formatDuration()`.
 *
 * Python enables the report when it loads the library; a C++ program enables
 * it with `setReportEnabled(true)`. The first enabling registers a
 * `std::atexit()` handler, which prints the report at exit while it is
 * enabled; no static destructor prints. `printReport()` prints the report at
 * any time without changing the setting.
 *
 * The integrators read the clocks at the start and end of each `propagate()`
 * call and around its subscriber callbacks, where the host already waits for
 * the GPU; the profile adds no CUDA call and prints nothing before the
 * report.
 *
 * The class has only static members. Each copy of the library in a process
 * can keep its own profile; the test executables, for example, link the
 * library both directly and through `libapocharmm_c.so`.
 *
 * The static members may be called from any thread. Each thread nests its
 * own scopes, and a lock serializes the updates and the reading of the
 * profile for each report. Calls on different threads count independently, so
 * concurrent calls can add up to more than the elapsed time. The report at
 * exit does not wait for the lock: if another thread holds it at that moment,
 * the report is left out.
 *
 * @see timer
 */
class TimerProfile {
public:
  /**
   * @brief Names the rows of the profile.
   *
   * `Setup`, `Dynamics`, and `Minimization` are group rows; every other row
   * belongs to one of them.
   */
  enum class Row {
    /** The set-up calls; the sum of its rows. */
    Setup,
    /** Reading PSF, parameter, coordinate, velocity, and restart files. */
    InputFiles,
    /** Setting up contexts and force managers. */
    ContextSetup,
    /** Integrator attachment, `initialize()`, and restart loading. */
    IntegratorSetup,
    /** Minimizer attachment. */
    MinimizerSetup,
    /** The completed `propagate()` calls. */
    Dynamics,
    /** The subscriber callbacks of the completed `propagate()` calls. */
    Output,
    /** The completed `minimize()` calls. */
    Minimization
  };

  /**
   * @brief Times one call for a row of the profile.
   *
   * Construct a scope as a local object at the top of a set-up call. Its
   * destructor adds the call's time to the row unless an exception is leaving
   * the scope, so a call that fails partway counts nothing.
   *
   * Each scope remembers the scope it is nested in on its thread. When it
   * ends, the outer scope leaves its time out, unless the outer row is its
   * group row and the call succeeded; the group's time then includes it. A
   * scope inside a scope of the same row therefore counts once.
   *
   * A scope must end on the thread that began it, as a local object does. It
   * reads the clocks when it begins and ends and makes no CUDA call. Use
   * scopes only in set-up calls; `propagate()` and `minimize()` report through
   * `addTime()`, so that only completed calls count.
   */
  class Scope {
  public:
    /**
     * @brief Begins timing a call for a row.
     *
     * @param[in] row Row that the call's time counts toward.
     *
     * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument`
     * if the profile has no such row.
     */
    explicit Scope(const Row row);

    /**
     * @brief Ends the call and adds its time to the row if it succeeded.
     */
    ~Scope(void) noexcept;

    /** @brief Scopes are not copied. */
    Scope(const Scope &) = delete;

    /** @brief Scopes are not assigned. */
    Scope &operator=(const Scope &) = delete;

  private:
    /**
     * @brief Stores the line of the profile's row table that describes the
     * row.
     */
    std::size_t m_RowIndex;

    /**
     * @brief Points to the scope that this one is nested in on its thread, or
     * is null.
     */
    Scope *m_Outer;

    /**
     * @brief Measures the call.
     */
    Timer m_Timer;

    /**
     * @brief Stores the seconds of the nested scopes that this scope leaves
     * out.
     *
     * Nested scopes add to it while this scope is open, and a scope is usually
     * a `const` local, so the member is `mutable`.
     */
    mutable double m_PausedTime;

    /**
     * @brief Stores the number of uncaught exceptions when the scope began.
     */
    int m_UncaughtExceptions;
  };

public:
  /** @brief The class has only static members. */
  TimerProfile(void) = delete;

public:
  /**
   * @brief Turns the report at program exit on or off.
   *
   * The first call that turns it on registers the exit handler.
   *
   * @param[in] enabled Whether the report prints at exit.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the exit
   * handler cannot be registered. The setting is then unchanged.
   */
  static void setReportEnabled(const bool enabled);

  /**
   * @brief Adds the time of a completed call to a row.
   *
   * `propagate()` adds its wall time to `Row::Dynamics` and the time of its
   * subscriber callbacks to `Row::Output`, and `minimize()` adds its wall time
   * to `Row::Minimization`, each only when the call completes.
   *
   * @param[in] row Row that the time counts toward.
   * @param[in] seconds Non-negative elapsed seconds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `seconds` is negative or NaN, or if the profile has no such row. The
   * profile is then unchanged.
   */
  static void addTime(const Row row, const double seconds);

  /**
   * @brief Adds a completed `propagate()` call to the integrator's throughput
   * line.
   *
   * @param[in,out] integratorIndex The integrator's record in the profile; a
   * negative value asks for a new record, whose index is written back.
   * @param[in] integratorName The integrator's `getIntegratorName()`, which
   * the profile copies.
   * @param[in] numSteps Positive number of steps of the call.
   * @param[in] simulatedTime Non-negative simulated time of the call in
   * picoseconds.
   * @param[in] wallTime Non-negative elapsed seconds of the call.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `integratorName` is null, `numSteps` is not positive, a time is negative
   * or NaN, or `integratorIndex` names no record. The profile is then
   * unchanged.
   */
  static void addPropagation(int &integratorIndex, const char *integratorName,
                             const int numSteps, const double simulatedTime,
                             const double wallTime);

public:
  /**
   * @brief Reports whether the report prints at program exit.
   *
   * @return `false` until `setReportEnabled(true)`; Python turns it on when
   * it loads the library.
   */
  static bool isReportEnabled(void);

public:
  /**
   * @brief Writes the report to standard output.
   *
   * The report describes the time since the library was loaded. The stream
   * is flushed, and the report at exit stays as set.
   */
  static void printReport(void);
};
