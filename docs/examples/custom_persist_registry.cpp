// SPDX-License-Identifier: Apache-2.0
// ハウツー: PersistRegistry を介してカスタム入力変換を使うモデルを永続化する。
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cxxgpr/core/rng.hpp>
#include <cxxgpr/gpr/gpr.hpp>
#include <cxxgpr/kernel/kernel.hpp>
#include <cxxgpr/persist/persist.hpp>
#include <cxxgpr/transform/transform.hpp>
#include <expected>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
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
    using cxxgpr::GprError;

    // "1.25" や "3" のような単一の JSON 数値からなる状態文字列を解析する。
    template <typename Number> std::expected<Number, GprError> parse_state(std::string_view state)
    {
        Number value{};
        const auto [end, ec] = std::from_chars(state.data(), state.data() + state.size(), value);
        if (ec != std::errc{} || end != state.data() + state.size())
        {
            return std::unexpected(GprError::invalid_config("custom state is not a number"));
        }
        return value;
    }

    // ------------------------------------------------------------------------------------------------------------
    // カスタム入力変換ペア: z = log(x)。学習済み側は列数のみを保持する。
    // ------------------------------------------------------------------------------------------------------------
    // [transform]
    class FittedLog final : public cxxgpr::transform::FittedInputTransform
    {
    public:
        explicit FittedLog(std::size_t n_cols) : n_cols_(n_cols) {}

        std::expected<void, GprError> apply(std::span<double> x, std::size_t n_rows, std::size_t n_cols) const override
        {
            return map(x, n_rows, n_cols, true, [](double v) { return std::log(v); });
        }

        std::expected<void, GprError> inverse_apply(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols
        ) const override
        {
            return map(x, n_rows, n_cols, false, [](double v) { return std::exp(v); });
        }

        std::unique_ptr<cxxgpr::transform::FittedInputTransform> clone() const override
        {
            return std::make_unique<FittedLog>(*this);
        }

        std::string_view persist_id() const override { return "example.log.fitted"; }

        std::expected<std::string, GprError> persist_state_json() const override { return std::to_string(n_cols_); }

    private:
        template <typename F>
        std::expected<void, GprError> map(
            std::span<double> x, std::size_t n_rows, std::size_t n_cols, bool positive_only, F f
        ) const
        {
            if (x.empty() || n_rows == 0 || n_cols == 0)
            {
                return std::unexpected(GprError::empty_input());
            }
            if (n_cols != n_cols_)
            {
                return std::unexpected(GprError::dimension_mismatch(n_cols, n_cols_));
            }
            if (x.size() != n_rows * n_cols)
            {
                return std::unexpected(GprError::length_mismatch("x.size() must equal n_rows * n_cols"));
            }
            for (double& v : x)
            {
                if (!std::isfinite(v) || (positive_only && v <= 0.0))
                {
                    return std::unexpected(GprError::non_finite_input());
                }
                v = f(v);
            }
            return {};
        }

        std::size_t n_cols_;
    };

    class UnfittedLog final : public cxxgpr::transform::UnfittedInputTransform
    {
    public:
        std::expected<std::unique_ptr<cxxgpr::transform::FittedInputTransform>, GprError> fit(
            std::span<const double> x, std::size_t n_rows, std::size_t n_cols
        ) const override
        {
            if (x.empty() || n_rows == 0 || n_cols == 0 || x.size() != n_rows * n_cols)
            {
                return std::unexpected(GprError::length_mismatch("x must be a non-empty n_rows x n_cols matrix"));
            }
            return std::make_unique<FittedLog>(n_cols);
        }

        std::unique_ptr<cxxgpr::transform::UnfittedInputTransform> clone() const override
        {
            return std::make_unique<UnfittedLog>(*this);
        }

        std::string_view persist_id() const override { return "example.log.unfitted"; }

        std::expected<std::string, GprError> persist_state_json() const override { return "0"; }
    };

    // [end]

    // [registry]
    // 1 つのレジストリにすべてのカスタム変換の再構築方法を記述する。モデルに含まれるものをすべて登録する。
    cxxgpr::persist::PersistRegistry make_registry()
    {
        cxxgpr::persist::PersistRegistry registry;

        (void)registry.register_unfitted_input(
            "example.log.unfitted",
            [](std::string_view) -> std::expected<std::unique_ptr<cxxgpr::transform::UnfittedInputTransform>, GprError>
        { return std::make_unique<UnfittedLog>(); }
        );
        (void)registry.register_fitted_input(
            "example.log.fitted",
            [](
                std::string_view state
            ) -> std::expected<std::unique_ptr<cxxgpr::transform::FittedInputTransform>, GprError>
        {
            auto n_cols = parse_state<std::size_t>(state);
            if (!n_cols)
            {
                return std::unexpected(std::move(n_cols).error());
            }
            return std::make_unique<FittedLog>(*n_cols);
        }
        );
        return registry;
    }

    // [end]

    struct ScratchDir
    {
        std::filesystem::path path = std::filesystem::temp_directory_path() / "cxxgpr_example_custom_registry";

        ScratchDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }

        ~ScratchDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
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
    // 対数グリッド上の正の入力。信号は log(x) に関して滑らかである。
    constexpr std::size_t n = 24;
    std::vector<double> x(n);
    std::vector<double> y(n);
    cxxgpr::Xoshiro256PlusPlus rng(3);
    for (std::size_t i = 0; i < n; ++i)
    {
        x[i] = std::pow(10.0, 3.0 * static_cast<double>(i) / static_cast<double>(n - 1));
        y[i] = 2.0 + std::sin(1.2 * std::log(x[i])) + 0.02 * sample_normal(rng);
    }

    // [fit]
    const auto kernel = cxxgpr::KernelSpec(cxxgpr::ConstantKernel::create(1.0).value())
        * cxxgpr::KernelSpec(cxxgpr::RbfKernel::create(0.5).value());

    cxxgpr::transform::Pipeline features;
    features.then(UnfittedLog{}).then(cxxgpr::transform::StandardizeInput{});

    auto trainer = cxxgpr::Gpr<cxxgpr::optimizer::NelderMead>(kernel).with_noise_variance(1e-3);
    if (!trainer)
    {
        return 1;
    }
    auto model = trainer->with_input_transform(features)
                     .with_target_transform(cxxgpr::transform::StandardizeTarget{})
                     .fit(x, n, 1U, y);
    if (!model)
    {
        std::cerr << model.error().message() << '\n';
        return 1;
    }
    // [end]

    const ScratchDir scratch;

    // [save-load]
    const auto registry = make_registry();

    // 保存時に、すべてのカスタム変換が有効な persist_id を持ち状態を記述できることを検証する。
    if (auto r = cxxgpr::persist::save_with_factor(*model, scratch.path, registry); !r)
    {
        std::cerr << "save failed: " << r.error().message() << '\n';
        return 1;
    }

    // レジストリなしで読み込むと、このプロセスが知らない ID がファイルに含まれるため失敗する。
    auto without = cxxgpr::persist::LoadedGpr::load(scratch.path);
    const bool unregistered = !without && without.error().persist_error_kind()
        && *without.error().persist_error_kind() == cxxgpr::PersistErrorKind::UnregisteredId;
    std::cout << "load without registry fails with UnregisteredId: " << std::boolalpha << unregistered << '\n';

    // レジストリを指定して読み込むと、カスタム変換が再構築される。
    auto loaded = cxxgpr::persist::LoadedGpr::load(scratch.path, registry);
    if (!loaded)
    {
        std::cerr << loaded.error().message() << '\n';
        return 1;
    }
    // [end]

    const std::vector<double> query{2.0, 20.0, 200.0};
    auto before = model->predict(query, query.size(), 1U);
    auto after = loaded->predict(query, query.size(), 1U);
    if (!before || !after)
    {
        return 1;
    }
    const bool identical = same_bits(before->mean, after->mean) && same_bits(before->variance, after->variance);
    std::cout << "predictions after load are bit-identical: " << identical << '\n';

    // [registration-errors]
    auto reserved = make_registry().register_unfitted_input(
        "cxxgpr.mine",
        [](std::string_view) -> std::expected<std::unique_ptr<cxxgpr::transform::UnfittedInputTransform>, GprError>
    { return std::unexpected(GprError::empty_input()); }
    );
    auto duplicate = make_registry().register_unfitted_input(
        "example.log.unfitted",
        [](std::string_view) -> std::expected<std::unique_ptr<cxxgpr::transform::UnfittedInputTransform>, GprError>
    { return std::unexpected(GprError::empty_input()); }
    );
    std::cout << "reserved prefix rejected: " << !reserved << ", duplicate rejected: " << !duplicate << '\n';
    // [end]

    return (unregistered && identical && !reserved && !duplicate) ? 0 : 1;
}
