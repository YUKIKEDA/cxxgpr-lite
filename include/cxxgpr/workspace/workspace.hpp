// SPDX-License-Identifier: Apache-2.0
/// @file workspace.hpp
/// @brief すべての公開 Exact GPR ワークスペースヘッダを集約するアンブレラヘッダ。
/// @details バッファコンテナ（buffers.hpp）、事後推論および LOO 予測器（inference.hpp）、
/// リーフごとの増分グラムキャッシュ（leaf_cache.hpp）、および周辺尤度／微分評価器
/// （mll.hpp）をインクルードする。
#pragma once

#include "cxxgpr/workspace/buffers.hpp"
#include "cxxgpr/workspace/inference.hpp"
#include "cxxgpr/workspace/leaf_cache.hpp"
#include "cxxgpr/workspace/mll.hpp"
