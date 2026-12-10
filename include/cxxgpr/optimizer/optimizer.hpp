// SPDX-License-Identifier: Apache-2.0
/// @file optimizer.hpp
/// @brief 公開 cxxgpr 微分不要ハイパーパラメータ最適化器ヘッダを集約するアンブレラヘッダ。
/// @details 対数空間境界変換、目的関数インタフェース、Fixed、FastSimulatedAnnealing、
/// および NelderMead ソルバをインクルードする。
#pragma once

/// @defgroup cxxgpr_optimizer ハイパーパラメータ最適化器
/// @brief 対数空間境界変換、目的関数インタフェース、および微分不要最適化ソルバ。
/// @{
#include "cxxgpr/optimizer/bounds.hpp"
#include "cxxgpr/optimizer/fixed.hpp"
#include "cxxgpr/optimizer/fsa.hpp"
#include "cxxgpr/optimizer/nelder_mead.hpp"
#include "cxxgpr/optimizer/objective.hpp"
/// @}
