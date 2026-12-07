// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author:  Samarjeet Prasad, Felix Aviat
//
// ENDLICENSE

#include "FEPSubscriber.h"

#include "BEDSForceManager.h"
#include "CharmmContext.h"
#include "FEPEIForceManager.h"
#include <fstream>
#include <iostream>

FEPSubscriber::FEPSubscriber(const std::string &fileName)
    : Subscriber(fileName) {
  m_NumFramesWritten = 0;
}

FEPSubscriber::FEPSubscriber(const std::string &fileName,
                             const int reportFrequency)
    : Subscriber(fileName, reportFrequency) {
  m_NumFramesWritten = 0;
}

bool FEPSubscriber::needsEnergies(void) const { return true; }

void FEPSubscriber::update(void) {
  auto fm = m_CharmmContext->getForceManager();
  auto bridgeEDSForceManager = std::dynamic_pointer_cast<FEPEIForceManager>(fm);

  if (fm->isComposite()) {
    auto children = fm->getChildren();

    auto lambdaPotentialEnergies =
        bridgeEDSForceManager->getLambdaPotentialEnergies();
    for (std::size_t i = 0; i < lambdaPotentialEnergies.size(); i++)
      m_FileStream << lambdaPotentialEnergies[i] << "\t";
    m_FileStream << std::endl;

    m_NumFramesWritten++;
  } else {
    std::cout << "WARNING -- You should not be using a FEPSubscriber with a "
                 "non-composite ForceManager.\n";
  }

  return;
}
