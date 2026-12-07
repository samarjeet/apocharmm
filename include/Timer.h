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

#include <chrono>
#include <ctime>
#include <string>

/**
 * @brief Measures elapsed time and processor time over start-stop intervals.
 *
 * A timer adds up the elapsed (wall-clock) time, from
 * `std::chrono::steady_clock`, and the processor time, from `std::clock()`, of
 * every interval between `start()` and `stop()`. While an interval runs, the
 * getters include it. A `start()` while the timer runs keeps the first start
 * time, and a `stop()` while it is stopped adds nothing.
 *
 * The processor time counts every thread of the process. While the host waits
 * for the GPU, the CUDA runtime usually spins, so the processor time of GPU
 * work is close to its elapsed time.
 *
 * A timer reads the clocks only inside its methods and makes no CUDA call, so
 * it does not wait for the GPU: time GPU work up to a point where the host
 * already waits for it. A timer is not thread-safe; do not call one timer's
 * methods from several threads at once.
 *
 * @see timer
 */
class Timer {
public:
  /** @brief Constructs a stopped timer with no accumulated time. */
  Timer(void);

public:
  /**
   * @brief Starts an interval.
   *
   * A call while the timer runs is ignored, so the running interval keeps its
   * first start time.
   */
  void start(void);

  /**
   * @brief Ends the running interval and adds it to the accumulated times.
   *
   * A call while the timer is stopped is ignored.
   */
  void stop(void);

  /**
   * @brief Stops the timer and zeroes the accumulated times.
   *
   * @post `isRunning()` is `false`, and both accumulated times are zero.
   */
  void reset(void);

public:
  /**
   * @brief Reports whether an interval is running.
   *
   * @return `true` from `start()` until the next `stop()` or `reset()`.
   */
  bool isRunning(void) const;

  /**
   * @brief Returns the accumulated elapsed time.
   *
   * @return Seconds of wall-clock time over the completed intervals, plus the
   * running interval while the timer runs.
   */
  double getElapsedTime(void) const;

  /**
   * @brief Returns the accumulated processor time.
   *
   * @return Seconds of processor time over the completed intervals, plus the
   * running interval while the timer runs. An interval adds nothing when
   * `std::clock()` cannot report the processor time or its count wraps
   * around.
   */
  double getCpuTime(void) const;

public:
  /**
   * @brief Writes the accumulated times to standard output.
   *
   * The line reads
   * ` TIMER> <label>: ELAPSED TIME= <duration>  CPU TIME= <duration>`, or
   * ` TIMER> ELAPSED TIME= <duration>  CPU TIME= <duration>` for an empty
   * label, with both durations in the format of `formatDuration()`. The
   * stream is flushed.
   *
   * @param[in] label Text that names the timed work; empty for none.
   */
  void print(const std::string &label = "") const;

  /**
   * @brief Formats a duration in hours, minutes, and seconds.
   *
   * A duration of at least an hour reads `<h> HOURS <m> MINUTES <s> SECONDS`,
   * one of at least a minute `<m> MINUTES <s> SECONDS`, one of at least a
   * second `<s> SECONDS`, and a shorter one `<ms> MILLISECONDS`, with two
   * decimals in the seconds and the milliseconds. One hour and one minute are
   * singular, as in `1 HOUR 0 MINUTES 0.00 SECONDS`. The units follow the
   * value rounded to the printed decimals, so 59.999 seconds read
   * `1 MINUTE 0.00 SECONDS`.
   *
   * @param[in] seconds Finite non-negative duration in seconds.
   * @return The formatted duration, for example `2 MINUTES 5.30 SECONDS` or
   * `850.25 MILLISECONDS`.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `seconds` is non-finite or negative.
   */
  static std::string formatDuration(const double seconds);

private:
  /** @brief Records whether an interval is running. */
  bool m_Running;

  /** @brief Stores the wall-clock time at which the running interval began. */
  std::chrono::steady_clock::time_point m_StartTime;

  /** @brief Stores the processor time at which the running interval began. */
  std::clock_t m_StartCpuTime;

  /** @brief Stores the elapsed seconds of the completed intervals. */
  double m_ElapsedTime;

  /** @brief Stores the processor seconds of the completed intervals. */
  double m_CpuTime;
};
