// SPDX-License-Identifier: Apache-2.0
/// @file kernel.hpp
/// @brief カーネルサブシステムのすべての公開ヘッダを集約するアンブレラヘッダ。
/// @details 組み込みカーネルリーフ型、式ツリー仕様、コンパイル済み
/// 実行レイヤ評価器、距離キャッシュ、外部提供距離スロット、および指数関数評価
/// ヘルパをインクルードする。
#pragma once

/// @defgroup cxxgpr_kernel カーネル式と評価器
/// @brief 組み込みカーネル、式合成、距離キャッシュ、および外部提供距離スロット。
/// @{
#include "cxxgpr/kernel/compiled.hpp"
#include "cxxgpr/kernel/distance.hpp"
#include "cxxgpr/kernel/distance_cache.hpp"
#include "cxxgpr/kernel/exp.hpp"
#include "cxxgpr/kernel/leaves.hpp"
#include "cxxgpr/kernel/spec.hpp"
/// @}
