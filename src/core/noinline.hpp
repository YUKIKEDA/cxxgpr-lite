// SPDX-License-Identifier: Apache-2.0
/// @file noinline.hpp
/// @brief 関数本体を呼び出し元のスタックフレーム外に保つためのポータブル属性。
/// @details 再帰的な木走査 (カーネル仕様ウォーカーや config.json のエンコーダ/デコーダ) では、
/// 葉の処理・オブジェクト構築・エラー構築といった非再帰ステップをすべて CXXGPR_NOINLINE 指定の関数で実行する。
/// これにより、当該ステップのローカル変数や一時オブジェクトは呼び出し側再帰の各ネスト階層ごとではなく、
/// 最深フレームの上に 1 度だけスタックを占有するようになる。

#pragma once

#if defined(_MSC_VER)
/// @brief コンパイラに対し、直後の関数を呼び出し元へインライン展開することを禁止する。
#    define CXXGPR_NOINLINE __declspec(noinline)
#else
/// @brief コンパイラに対し、直後の関数を呼び出し元へインライン展開することを禁止する。
#    define CXXGPR_NOINLINE __attribute__((noinline))
#endif
