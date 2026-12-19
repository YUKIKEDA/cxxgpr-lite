// SPDX-License-Identifier: Apache-2.0
// ハウツー: 学習済みモデルを保存・再読み込みし、読み込んだモデルから予測し、読み込みエラーを処理する。
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cxxgpr/core/rng.hpp>
#include <cxxgpr/core/views.hpp>
#include <cxxgpr/gpr/gpr.hpp>
#include <cxxgpr/kernel/kernel.hpp>
#include <cxxgpr/persist/persist.hpp>
#include <cxxgpr/transform/transform.hpp>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

namespace
{
    double sample_normal(cxxgpr::SeededRng& rng) noexcept
    {
        const double u1 = rng.open_unit();
        const double u2 = rng.open_unit();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
    }
}  // namespace

namespace
{
    namespace fs = std::filesystem;

    // どの終了経路でもこのサンプルの一時ディレクトリを削除する。
    struct ScratchDir
    {
        fs::path path;

        explicit ScratchDir(std::string name) : path(fs::temp_directory_path() / std::move(name))
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }

        ~ScratchDir()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    bool same_bits(const std::vector<double>& a, const std::vector<double>& b)
    {
        if (a.size() != b.size())
        {
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            if (std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i]))
            {
                return false;
            }
        }
        return true;
    }
}  // namespace

int main()
{
    // ---- モデルを学習する ------------------------------------------------------------------------------------
    constexpr std::size_t n = 24;
    std::vector<double> x(n);
    std::vector<double> y(n);
    cxxgpr::Xoshiro256PlusPlus rng(5);
    for (std::size_t i = 0; i < n; ++i)
    {
        x[i] = static_cast<double>(i) / static_cast<double>(n - 1);
        y[i] = 10.0 + 3.0 * std::sin(5.0 * x[i]) + 0.1 * sample_normal(rng);
    }
    const std::array<double, 1> length_scale{0.3};
    const auto kernel = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
        * cxxgpr::KernelSpec(cxxgpr::RbfArdKernel::create(length_scale).value());
    auto trainer = cxxgpr::Gpr<cxxgpr::optimizer::NelderMead>(kernel).with_noise_variance(1e-3);
    if (!trainer)
    {
        return 1;
    }
    auto fitted = trainer->with_input_transform(cxxgpr::transform::StandardizeInput{})
                      .with_target_transform(cxxgpr::transform::StandardizeTarget{})
                      .fit(x, n, 1U, y);
    if (!fitted)
    {
        std::cerr << fitted.error().message() << '\n';
        return 1;
    }
    const std::vector<double> query{0.05, 0.37, 0.5, 0.93};
    auto reference = fitted->predict(query, query.size(), 1U);
    if (!reference)
    {
        return 1;
    }

    // ---- 保存する --------------------------------------------------------------------------------------------
    // [save]
    const ScratchDir with_factor_dir("cxxgpr_example_with_factor");
    const ScratchDir light_dir("cxxgpr_example_light");

    // x、y、コレスキー因子 L、alpha を保存する: 読み込み時に O(n^3) の再分解を省略できる。
    if (auto r = cxxgpr::persist::save_with_factor(*fitted, with_factor_dir.path); !r)
    {
        std::cerr << r.error().message() << '\n';
        return 1;
    }
    // x と y のみ保存する: 読み込み時に保存されたハイパーパラメータからカーネル行列を再分解する。
    if (auto r = cxxgpr::persist::save(*fitted, light_dir.path); !r)
    {
        std::cerr << r.error().message() << '\n';
        return 1;
    }
    for (const char* name : {"config.json", "model.safetensors"})
    {
        std::cout << name << ": " << fs::file_size(with_factor_dir.path / name) << " bytes\n";
    }
    // [end]

    // ---- 読み込む --------------------------------------------------------------------------------------------
    // [load]
    auto loaded = cxxgpr::persist::LoadedGpr::load(with_factor_dir.path);
    if (!loaded)
    {
        std::cerr << loaded.error().message() << '\n';
        return 1;
    }
    std::cout << "n = " << loaded->n() << ", d = " << loaded->d() << ", has_factor = " << std::boolalpha
              << loaded->has_factor() << ", mmap factor = " << loaded->has_factor() << '\n';

    auto restored = loaded->predict(query, query.size(), 1U);  // 倍精度、元の目的変数スケール
    if (!restored)
    {
        std::cerr << restored.error().message() << '\n';
        return 1;
    }
    // [end]

    const bool bitwise_factor =
        same_bits(restored->mean, reference->mean) && same_bits(restored->variance, reference->variance);
    std::cout << "save_with_factor round trip is bit-identical: " << bitwise_factor << '\n';

    auto light = cxxgpr::persist::LoadedGpr::load(light_dir.path);
    if (!light)
    {
        std::cerr << light.error().message() << '\n';
        return 1;
    }
    auto light_pred = light->predict(query, query.size(), 1U);
    if (!light_pred)
    {
        return 1;
    }
    double light_diff = 0.0;
    for (std::size_t i = 0; i < query.size(); ++i)
    {
        light_diff = std::max(light_diff, std::abs(light_pred->mean[i] - reference->mean[i]));
    }
    std::cout << "save() (refactorized on load): has_factor = " << light->has_factor()
              << ", max |mean difference| = " << light_diff << '\n';

    // ---- 読み込んだモデルが提供するすべての機能 --------------------------------------------------------------
    // [loaded-api]
    const cxxgpr::MatrixRef<double> xs(query.data(), query.size(), 1U, query.size());
    auto loo = loaded->loo_predict();
    cxxgpr::Prediction<double> reused;
    auto into = loaded->predict_into(xs, reused);
    if (!loo || !into)
    {
        return 1;
    }
    std::cout << "predicted points = " << reused.mean.size() << ", loo points = " << loo->mean.size() << '\n';
    // [end]

    // ---- 読み込んだモデルを型付きの FittedGpr に戻す ---------------------------------------------------------
    // [into-fitted]
    auto typed = loaded->into_fitted<cxxgpr::optimizer::NelderMead>();
    if (!typed)
    {
        std::cerr << typed.error().message() << '\n';
        return 1;
    }
    auto typed_pred = typed->predict(query, query.size(), 1U);
    // [end]
    if (!typed_pred)
    {
        return 1;
    }
    const bool bitwise_typed = same_bits(typed_pred->mean, reference->mean);
    std::cout << "into_fitted prediction is bit-identical: " << bitwise_typed << '\n';

    // ---- エラー処理 ------------------------------------------------------------------------------------------
    // [errors]
    auto missing = cxxgpr::persist::LoadedGpr::load(fs::temp_directory_path() / "cxxgpr_example_no_such_model");
    if (!missing)
    {
        const auto kind = missing.error().persist_error_kind();
        std::cout << "missing directory -> PersistErrorKind::Io: " << (kind && *kind == cxxgpr::PersistErrorKind::Io)
                  << '\n';
    }
    // [end]

    const bool ok = bitwise_factor && bitwise_typed && light_diff < 1e-4 && loaded->has_factor() && !missing;
    return ok ? 0 : 1;
}
