// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "TimerProfile.h"

#include "ApoCharmmError.h"
#include "Timer.h"
#include "str_utils.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

/**
 * @brief Describes one row of the profile.
 */
struct RowInfo {
  /** The row. */
  TimerProfile::Row row;
  /** The row's label in the report. */
  const char *label;
  /** The row's group, whose time includes it; a group names itself. */
  TimerProfile::Row group;
};

// The rows in the order of the report. A group's rows come right before it, and
// a group names itself as its group. A label has at most 20 characters. To add
// a row, add it to TimerProfile::Row and here.
constexpr RowInfo ROWS[] = {
    {TimerProfile::Row::InputFiles, "Input files", TimerProfile::Row::Setup},
    {TimerProfile::Row::ContextSetup, "Context setup",
     TimerProfile::Row::Setup},
    {TimerProfile::Row::IntegratorSetup, "Integrator setup",
     TimerProfile::Row::Setup},
    {TimerProfile::Row::MinimizerSetup, "Minimizer setup",
     TimerProfile::Row::Setup},
    {TimerProfile::Row::Setup, "Setup", TimerProfile::Row::Setup},
    {TimerProfile::Row::Output, "Output", TimerProfile::Row::Dynamics},
    {TimerProfile::Row::Dynamics, "Dynamics total",
     TimerProfile::Row::Dynamics},
    {TimerProfile::Row::Minimization, "Minimization total",
     TimerProfile::Row::Minimization}};

constexpr std::size_t NUM_ROWS = std::size(ROWS);

// A row with at most this many seconds never ran, or ran too briefly to
// measure, and is left out of the report.
constexpr double NEGLIGIBLE_TIME = 1.0e-7;

// The line after each group of the profile and between the sections of the
// report.
constexpr const char *SEPARATOR =
    " --------------------------------------------------------------\n";

/**
 * @brief Holds one integrator's line of the throughput section.
 */
struct IntegratorRecord {
  /** The integrator's getIntegratorName(). */
  std::string name;
  /** Steps of the completed propagate() calls. */
  unsigned long long int numSteps;
  /** Simulated picoseconds of those calls. */
  double simulatedTime;
  /** Elapsed seconds of those calls. */
  double wallTime;
};

/**
 * @brief Holds the profile of this copy of the library.
 */
struct ProfileState {
  /** Starts the total timer. */
  ProfileState(void) { totalTimer.start(); }

  /** Serializes the threads that update or read the members below. */
  std::mutex mutex;
  /** Measures the time since the library was loaded. */
  Timer totalTimer;
  /** Seconds of each row, in the order of ROWS. */
  std::array<double, NUM_ROWS> rowTimes = {};
  /** One record per integrator that completed a propagate() call. */
  std::vector<IntegratorRecord> integrators;
  /** Whether the report prints at exit. */
  bool reportEnabled = false;
  /** Whether the exit handler is registered. */
  bool exitHandlerRegistered = false;
};

/**
 * @brief Returns the profile, creating it on the first call.
 */
ProfileState &GetProfileState(void) {
  static ProfileState state;
  return state;
}

// Creating the profile while the library loads starts the total timer then.
[[maybe_unused]] const ProfileState &PROFILE_AT_LOAD = GetProfileState();

// The innermost open scope of each thread. Scopes are local objects, so each
// thread ends its scopes in the reverse order of their start.
thread_local TimerProfile::Scope *g_InnermostScope = nullptr;

/**
 * @brief Returns the line of ROWS that describes a row.
 *
 * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
 * ROWS has no line for the row.
 */
std::size_t GetRowIndex(const TimerProfile::Row row) {
  for (std::size_t i = 0; i < NUM_ROWS; i++) {
    if (ROWS[i].row == row)
      return i;
  }
  APOCHARMM_THROW(ApoCharmmErrorCode::InvalidArgument,
                  "Timer profile has no row " +
                      std::to_string(static_cast<int>(row)));
}

/**
 * @brief Writes one row of the profile in the layout of CHARMM's timer
 * profile.
 *
 * A row shows its rows' time when that exceeds its own time, and `Other:`
 * shows the part of its own time that its rows do not cover, or zero when its
 * rows have no time.
 */
void WriteRow(std::ostream &output, const int indent, const char *label,
              const double time, const double childTime) {
  const double otherTime =
      (childTime > 0.0 && childTime < time) ? time - childTime : 0.0;

  output << std::string(indent, ' ') << std::left << std::setw(20) << label
         << std::right << ' '
         << apo::format_fortran_fixed(std::max(time, childTime), 15, 2)
         << " Other: " << apo::format_fortran_fixed(otherTime, 15, 2) << '\n';

  return;
}

/**
 * @brief Writes one line of the throughput section.
 */
void WriteThroughputLine(std::ostream &output, const std::string &label,
                         const unsigned long long int numSteps,
                         const double simulatedTime, const double wallTime) {
  const double simulatedNanoseconds = 1.0e-3 * simulatedTime;
  // A day has 86400 seconds.
  const double nanosecondsPerDay =
      (wallTime > 0.0) ? 86400.0 * simulatedNanoseconds / wallTime : 0.0;

  std::ostringstream line;
  line << ' ' << label << ": " << numSteps << " steps, " << std::fixed
       << std::setprecision(3) << simulatedNanoseconds << " ns simulated, "
       << std::setprecision(1) << nanosecondsPerDay << " ns/day\n";

  output << line.str();

  return;
}

/**
 * @brief Returns the report of the profile, whose lock the caller holds.
 */
std::string FormatReport(const ProfileState &state) {
  const double totalTime = state.totalTimer.getElapsedTime();
  const double cpuTime = state.totalTimer.getCpuTime();

  // A group's time includes the time of its rows.
  std::array<double, NUM_ROWS> childTimes = {};
  for (std::size_t i = 0; i < NUM_ROWS; i++) {
    if (ROWS[i].group != ROWS[i].row)
      childTimes[GetRowIndex(ROWS[i].group)] += state.rowTimes[i];
  }

  std::ostringstream report;
  report << "$$$$$$  New timer profile $$$$$\n";

  // The rows print in the order of ROWS, and a dashed line follows each group.
  // The groups are the rows of Total time.
  double groupTime = 0.0;
  for (std::size_t i = 0; i < NUM_ROWS; i++) {
    const bool isGroup = (ROWS[i].group == ROWS[i].row);
    const double shownTime = std::max(state.rowTimes[i], childTimes[i]);

    if (isGroup)
      groupTime += shownTime;

    if (shownTime <= NEGLIGIBLE_TIME)
      continue;

    WriteRow(report, isGroup ? 3 : 6, ROWS[i].label, state.rowTimes[i],
             childTimes[i]);

    if (isGroup)
      report << SEPARATOR;
  }

  WriteRow(report, 1, "Total time", totalTime, groupTime);
  report << SEPARATOR;

  // One line per integrator, then the total.
  if (!state.integrators.empty()) {
    unsigned long long int totalSteps = 0;
    double totalSimulatedTime = 0.0;
    double totalWallTime = 0.0;

    for (std::size_t i = 0; i < state.integrators.size(); i++) {
      const IntegratorRecord &record = state.integrators[i];

      // The integrators of a class are numbered in the order of their first
      // completed calls.
      int number = 1;
      for (std::size_t j = 0; j < i; j++) {
        if (state.integrators[j].name == record.name)
          number++;
      }

      WriteThroughputLine(report, record.name + " " + std::to_string(number),
                          record.numSteps, record.simulatedTime,
                          record.wallTime);

      totalSteps += record.numSteps;
      totalSimulatedTime += record.simulatedTime;
      totalWallTime += record.wallTime;
    }

    WriteThroughputLine(report, "Dynamics total", totalSteps,
                        totalSimulatedTime, totalWallTime);
    report << SEPARATOR;
  }

  report << "                    $$$$$ JOB ACCOUNTING INFORMATION $$$$$\n"
         << "                     ELAPSED TIME: "
         << Timer::formatDuration(totalTime) << '\n'
         << "                         CPU TIME: "
         << Timer::formatDuration(cpuTime) << '\n';

  return report.str();
}

/**
 * @brief Prints the report at program exit while it is enabled.
 *
 * An exception must not leave an exit handler, so a report that fails is not
 * printed. The handler does not wait for the profile's lock, because a lock
 * that is never released, such as one that `fork()` copied while another
 * thread held it, would hang the exit; a busy lock leaves the report out.
 */
void PrintReportAtExit(void) {
  try {
    ProfileState &state = GetProfileState();
    std::string report;

    {
      const std::unique_lock<std::mutex> lock(state.mutex, std::try_to_lock);
      if (!lock.owns_lock() || !state.reportEnabled)
        return;

      report = FormatReport(state);
    }

    std::cout << report << std::flush;
  } catch (...) {
    // Nothing can report the failure at exit.
  }

  return;
}

} // namespace

TimerProfile::Scope::Scope(const TimerProfile::Row row)
    : m_RowIndex(GetRowIndex(row)), m_Outer(g_InnermostScope), m_Timer(),
      m_PausedTime(0.0), m_UncaughtExceptions(std::uncaught_exceptions()) {
  g_InnermostScope = this;
  m_Timer.start();
}

TimerProfile::Scope::~Scope(void) noexcept {
  const double elapsedTime = m_Timer.getElapsedTime();
  g_InnermostScope = m_Outer;

  // A call that fails partway counts nothing.
  const bool succeeded = (std::uncaught_exceptions() == m_UncaughtExceptions);
  if (succeeded) {
    ProfileState &state = GetProfileState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    state.rowTimes[m_RowIndex] += elapsedTime - m_PausedTime;
  }

  // The outer call leaves this call's time out, unless its row is this row's
  // group and this call succeeded. The group's time then includes it. A group
  // names itself as its group, so a group row inside the same group row is left
  // out like any other row inside itself.
  if (m_Outer != nullptr) {
    const TimerProfile::Row outerRow = ROWS[m_Outer->m_RowIndex].row;
    const bool outerIsGroup = (outerRow != ROWS[m_RowIndex].row &&
                               outerRow == ROWS[m_RowIndex].group);
    if (!succeeded || !outerIsGroup)
      m_Outer->m_PausedTime += elapsedTime;
  }
}

void TimerProfile::setReportEnabled(const bool enabled) {
  ProfileState &state = GetProfileState();
  const std::lock_guard<std::mutex> lock(state.mutex);

  // The handler is registered once and checks the setting at exit. The profile
  // was created before the registration, so it is destroyed only after the
  // handler has run. No static destructor prints the report.
  if (enabled && !state.exitHandlerRegistered) {
    APOCHARMM_REQUIRE(std::atexit(PrintReportAtExit) == 0,
                      ApoCharmmErrorCode::Runtime,
                      "Could not register the timer report for program exit");
    state.exitHandlerRegistered = true;
  }

  state.reportEnabled = enabled;

  return;
}

void TimerProfile::addTime(const TimerProfile::Row row, const double seconds) {
  // A comparison with NaN is false, so this check also rejects NaN.
  APOCHARMM_REQUIRE(seconds >= 0.0, ApoCharmmErrorCode::InvalidArgument,
                    "Time must be non-negative; observed " +
                        std::to_string(seconds));

  const std::size_t rowIndex = GetRowIndex(row);

  ProfileState &state = GetProfileState();
  const std::lock_guard<std::mutex> lock(state.mutex);

  state.rowTimes[rowIndex] += seconds;

  return;
}

void TimerProfile::addPropagation(int &integratorIndex,
                                  const char *integratorName,
                                  const int numSteps,
                                  const double simulatedTime,
                                  const double wallTime) {
  APOCHARMM_REQUIRE(integratorName != nullptr,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Integrator name must not be null");

  APOCHARMM_REQUIRE(numSteps > 0, ApoCharmmErrorCode::InvalidArgument,
                    "Number of steps must be positive; observed " +
                        std::to_string(numSteps));

  // A comparison with NaN is false, so these checks also reject NaN.
  APOCHARMM_REQUIRE(simulatedTime >= 0.0, ApoCharmmErrorCode::InvalidArgument,
                    "Simulated time must be non-negative; observed " +
                        std::to_string(simulatedTime));

  APOCHARMM_REQUIRE(wallTime >= 0.0, ApoCharmmErrorCode::InvalidArgument,
                    "Wall time must be non-negative; observed " +
                        std::to_string(wallTime));

  ProfileState &state = GetProfileState();
  const std::lock_guard<std::mutex> lock(state.mutex);

  APOCHARMM_REQUIRE(integratorIndex <
                        static_cast<int>(state.integrators.size()),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Timer profile has no integrator record " +
                        std::to_string(integratorIndex));

  // An integrator gets its record when it completes its first call.
  if (integratorIndex < 0) {
    state.integrators.push_back(IntegratorRecord{integratorName, 0, 0.0, 0.0});
    integratorIndex = static_cast<int>(state.integrators.size()) - 1;
  }

  IntegratorRecord &record = state.integrators[integratorIndex];
  record.numSteps += static_cast<unsigned long long int>(numSteps);
  record.simulatedTime += simulatedTime;
  record.wallTime += wallTime;

  return;
}

bool TimerProfile::isReportEnabled(void) {
  ProfileState &state = GetProfileState();
  const std::lock_guard<std::mutex> lock(state.mutex);
  return state.reportEnabled;
}

void TimerProfile::printReport(void) {
  ProfileState &state = GetProfileState();
  std::string report;

  {
    const std::lock_guard<std::mutex> lock(state.mutex);
    report = FormatReport(state);
  }

  std::cout << report << std::flush;

  return;
}
