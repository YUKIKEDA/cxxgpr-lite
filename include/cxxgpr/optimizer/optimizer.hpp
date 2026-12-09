// SPDX-License-Identifier: Apache-2.0
/// @file optimizer.hpp
/// @brief Umbrella header aggregating public cxxgpr derivative-free hyperparameter optimizer headers.
/// @details Includes log-space bounds transforms, objective interface, Fixed, FastSimulatedAnnealing,
/// and NelderMead solvers.
#pragma once

/// @defgroup cxxgpr_optimizer Hyperparameter Optimizers
/// @brief Log-space bounds transforms, objective interface, and derivative-free optimization solvers.
/// @{
#include "cxxgpr/optimizer/bounds.hpp"
#include "cxxgpr/optimizer/fixed.hpp"
#include "cxxgpr/optimizer/fsa.hpp"
#include "cxxgpr/optimizer/nelder_mead.hpp"
#include "cxxgpr/optimizer/objective.hpp"
/// @}
