// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author:  Samarjeet Prasad
//
// ENDLICENSE

#pragma once

#include "Subscriber.h"
#include <fstream>

/**
 * @brief Reports atomic positions
 */
class XYZSubscriber : public Subscriber {
public:
  /**
   * @brief Basic constructor, writes output to fileName and uses the default
   * report frequency of one frame every 10 steps, the interval of the DCD
   * output.
   */
  XYZSubscriber(const std::string &fileName);
  /**
   * @brief XYZSubscriber constructor, takes output file name and report
   * frequency as parameters
   * @param[in] fileName Name (and possibly path) of the output file
   * @param[in] reportFrequency Number of steps between two reports
   */
  XYZSubscriber(const std::string &fileName, const int reportFrequency);
  ~XYZSubscriber(void) noexcept override = default;

public:
  void update(void) override;

private:
  int m_NumFramesWritten;
};
