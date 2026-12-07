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

#include "ForceManager.h"
#include <fstream>

/** @brief Linked to several ForceManager objects. When reporting, asks each FM
 * to compute energy and reports it along with the actual CharmmContext FM. */

/** @brief Reports the enegy of every single ForceManager child */
class CompositeSubscriber : public Subscriber {
public:
  CompositeSubscriber(const std::string &fileName);
  CompositeSubscriber(const std::string &fileName, const int reportFrequency);
  ~CompositeSubscriber(void) noexcept override = default;

public:
  /**
   * @brief Reports that an update prints the energies of the step it follows.
   *
   * @return `true`.
   */
  bool needsEnergies(void) const override;

public:
  void update(void) override;

private:
  int m_NumFramesWritten;
};
