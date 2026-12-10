# cxxgpr-lite

English README: [README.md](README.md)

`cxxgpr-lite` は、[YUKIKEDA/cxxgpr](https://github.com/YUKIKEDA/cxxgpr)（`e8f2af1`）をベースに、実務での保守性と見通しを優先して不要機能を削減した C++23 Exact Gaussian Process Regression（厳密ガウス過程回帰）ライブラリです。

座標ベース GPR（`Gpr`）、距離行列ベース GPR（`DistanceGpr`）、入出力変換（`transform`）、JSON + Safetensors 永続化（`persist`）をそのまま維持しつつ、勾配系オプティマイザ・MKL 以外の線形代数バックエンド・Dense 格納・複数精度分岐・カスタムカーネル・Jitter 再試行・共分散/サンプリング経路を削除しています。

## サブセット仕様（残した機能 / 削除した機能）

| 領域 | `cxxgpr-lite` で維持 | 上流 `cxxgpr` から削除 |
| --- | --- | --- |
| **オプティマイザ** | `Fixed`, `NelderMead`, `FastSimulatedAnnealing`（勾配不要） | `Lbfgs`, `TrustRegion`, `Differentiable`, `TwiceDifferentiable`, `EvalCache`, 解析勾配・ヘシアン |
| **線形代数基盤** | Intel oneMKL 専用（`dpftrf`/`spftrf`, `dtfsm`/`stfsm`, `dpftri`/`spftri`, `syrk`, `gemm`） | BuiltIn SIMD マイクロカーネル、OpenBLAS、Eigen Cholesky/BLAS フォールバック |
| **精度ポリシー** | 固定の混合精度（`float` コレスキー + `double` 反復改良） 専用（float RFP Cholesky + double カーネル再評価/反復改良/予測 + float 失敗時 double RFP フォールバック） | `DoublePrecision`, `SinglePrecision`, `MixedPrecision<PromoteStorage>` |
| **行列レイアウト** | RFP（Rectangular Full Packed）下三角専用 | Dense 正方 Gram/Cholesky（`dense.*`, `cholesky.*`） |
| **指数関数** | `FastApprox` 専用（高速近似 exp） | `KernelExp::Accurate`, `KernelExp` 切替 |
| **距離行列ストア** | 所有パック下三角ストア（`CheckedDistanceStore`）専用 | ゼロコピー借用（`borrowed`）経路 |
| **予測・評価** | 予測平均 + 対角分散（`Observation` / `Latent`）+ 閉形式 LOO-CV | 全共分散行列（`predict_covariance`）、事後サンプリング（`sample`） |
| **カーネル** | 全組込みカーネル（Constant, White, RBF, Matern, Periodic, Linear, RQ, 各 ARD, 距離カーネル）と `+`/`*` 合成 | `CustomKernel`, `CustomKernelFactory` |
| **Jitter** | 直接 Cholesky 分解 + 失敗時の double RFP 自動フォールバック | `JitterPolicy`, `JitterSchedule`, 適応 Jitter 再試行ループ |
| **対象環境** | Windows MSVC + Intel oneMKL（主対象）、Linux Clang + Intel oneMKL（検証・CI 用） | MKL 以外の BLAS/プラットフォーム分岐 |

### コード規模の比較（`scc` 実測）

| 対象 | 上流 `cxxgpr` | `cxxgpr-lite` | 削減率 |
| --- | --- | --- | --- |
| ライブラリ本体（`include/` + `src/`） | 110 files / 67,828 SLOC | 93 files / 38,433 SLOC | **-43.3%**（-29,395 SLOC） |
| テスト（`tests/`） | 43 files / 24,610 SLOC | 39 files / 7,035 SLOC | **-71.4%**（-17,575 SLOC） |

## 必要環境

- **コンパイラ**: C++23 対応（Windows: MSVC 2022 以降、Linux: Clang 18+ / `libc++`）
- **ビルドツール**: CMake 3.25+、Ninja
- **線形代数**: Intel oneMKL（必須: `find_package(MKL CONFIG REQUIRED)`）
- **依存ライブラリ**: Eigen3（ヘッダのみ）、`nlohmann_json`（>= 3.12）、OpenMP、GoogleTest（テストビルド時）

## ビルドとテスト

### Windows（MSVC + vcpkg + Intel oneMKL）

Visual Studio の **x64 Native Tools Command Prompt** で `VCPKG_ROOT` を設定した状態で実行します（`vcpkg.json` により `intel-mkl`・`eigen3`・`nlohmann-json` が自動取得されます。別途インストールした Intel oneAPI / `MKLROOT` もフォールバックとして利用可能です）。

```powershell
cmake --preset windows-msvc
cmake --build --preset windows-release
ctest --preset windows-release
```

### Linux（Clang + Intel oneMKL）

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCXXGPR_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## クイックスタート

```cpp
#include "cxxgpr/gpr/gpr.hpp"
#include "cxxgpr/persist/persist.hpp"

#include <vector>

int main() {
    const std::vector<double> x{0.0, 0.5, 1.0, 1.5, 2.0};
    const std::vector<double> y{0.0, 0.48, 0.84, 1.00, 0.91};
    const cxxgpr::MatrixRef<double> x_ref(x.data(), x.size(), 1U, x.size());

    const auto kernel = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
        * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(1.0).value());

    auto fitted = cxxgpr::Gpr(kernel)
        .with_optimizer(cxxgpr::optimizer::NelderMead{}.with_restarts(2U, 42ULL).with_max_iterations(200U))
        .with_input_transform(cxxgpr::transform::StandardizeInput{})
        .with_target_transform(cxxgpr::transform::StandardizeTarget{})
        .with_noise_variance(0.05).value()
        .fit(x_ref, y).value();

    const std::vector<double> xq{0.25, 1.25};
    auto pred = fitted.predict(cxxgpr::MatrixRef<double>(xq.data(), xq.size(), 1U, xq.size())).value();
    auto loo  = fitted.loo_predict().value();

    (void)cxxgpr::persist::save(fitted, "model_checkpoint");
    auto loaded = cxxgpr::persist::LoadedGpr::load("model_checkpoint").value();
}
```

## ドキュメント

- [Sphinx ドキュメント（日本語）](docs/ja/index.md)
- [Sphinx ドキュメント（英語）](docs/en/index.md)
- [実行可能なサンプルコード](docs/examples/)
- [変更履歴](CHANGELOG.md)

## ライセンス

Apache-2.0（詳細は [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照）。
