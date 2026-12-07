// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "Timer.h"

#include "ApoCharmmError.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

Timer::Timer(void)
    : m_Running(false), m_StartTime(), m_StartCpuTime(0), m_ElapsedTime(0.0),
      m_CpuTime(0.0) {}

void Timer::start(void) {
  // A second start() keeps the first start time.
  if (m_Running)
    return;

  m_StartTime = std::chrono::steady_clock::now();
  m_StartCpuTime = std::clock();
  m_Running = true;

  return;
}

void Timer::stop(void) {
  // A second stop() adds nothing.
  if (!m_Running)
    return;

  m_ElapsedTime = this->getElapsedTime();
  m_CpuTime = this->getCpuTime();
  m_Running = false;

  return;
}

void Timer::reset(void) {
  m_Running = false;
  m_ElapsedTime = 0.0;
  m_CpuTime = 0.0;
  return;
}

bool Timer::isRunning(void) const { return m_Running; }

double Timer::getElapsedTime(void) const {
  if (!m_Running)
    return m_ElapsedTime;

  const std::chrono::duration<double> interval =
      std::chrono::steady_clock::now() - m_StartTime;

  return (m_ElapsedTime + interval.count());
}

double Timer::getCpuTime(void) const {
  if (!m_Running)
    return m_CpuTime;

  // std::clock() returns -1 when it cannot report the processor time, and a
  // narrow clock_t wraps around. Such an interval adds nothing.
  const std::clock_t now = std::clock();
  const std::clock_t unavailable = static_cast<std::clock_t>(-1);
  if (now == unavailable || m_StartCpuTime == unavailable ||
      now < m_StartCpuTime) {
    return m_CpuTime;
  }

  return (m_CpuTime + static_cast<double>(now - m_StartCpuTime) /
                          static_cast<double>(CLOCKS_PER_SEC));
}

void Timer::print(const std::string &label) const {
  const std::string prefix = label.empty() ? "" : label + ": ";

  std::cout << " TIMER> " << prefix
            << "ELAPSED TIME= " << Timer::formatDuration(this->getElapsedTime())
            << "  CPU TIME= " << Timer::formatDuration(this->getCpuTime())
            << std::endl;

  return;
}

std::string Timer::formatDuration(const double seconds) {
  APOCHARMM_REQUIRE(std::isfinite(seconds) && seconds >= 0.0,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Duration must be finite and non-negative; observed " +
                        std::to_string(seconds));

  std::ostringstream duration;
  duration << std::fixed << std::setprecision(2);

  // The units follow the rounded value, so 0.999999 seconds read 1.00 SECONDS.
  const long long int hundredthsOfMillisecond = std::llround(seconds * 1.0e5);
  if (hundredthsOfMillisecond < 100000LL) {
    duration << static_cast<double>(hundredthsOfMillisecond) / 100.0
             << " MILLISECONDS";
    return duration.str();
  }

  const long long int hundredthsOfSecond = std::llround(seconds * 100.0);
  const long long int hours = hundredthsOfSecond / 360000LL;
  const long long int minutes = (hundredthsOfSecond / 6000LL) % 60LL;
  const double secondsInMinute =
      static_cast<double>(hundredthsOfSecond % 6000LL) / 100.0;

  if (hours > 0)
    duration << hours << ((hours == 1) ? " HOUR " : " HOURS ");
  if (hours > 0 || minutes > 0)
    duration << minutes << ((minutes == 1) ? " MINUTE " : " MINUTES ");
  duration << secondsInMinute << " SECONDS";

  return duration.str();
}
