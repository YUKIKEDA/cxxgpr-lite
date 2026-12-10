// SPDX-License-Identifier: Apache-2.0
// ハウツー: 自前で計算した二乗距離（ここでは円周上の弧長）からカーネルを評価し、
// 座標カーネルと混在させ、座標カーネル向けに DistanceCache を再利用する。
#include <cxxgpr/kernel/kernel.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace
{

    template <typename T> T unwrap(std::expected<T, cxxgpr::GprError> result)
    {
        if (!result)
        {
            std::cerr << "error: " << result.error().message() << '\n';
            std::exit(1);
        }
        return std::move(*result);
    }

    // ムーブせずに expected の値を借用する（CheckedDistanceStore はライブラリが構築してその場に保持する）。
    template <typename T> const T& borrow(const std::expected<T, cxxgpr::GprError>& result)
    {
        if (!result)
        {
            std::cerr << "error: " << result.error().message() << '\n';
            std::exit(1);
        }
        return *result;
    }

    void check(const std::expected<void, cxxgpr::GprError>& result)
    {
        if (!result)
        {
            std::cerr << "error: " << result.error().message() << '\n';
            std::exit(1);
        }
    }

    bool all_ok = true;

    void expect(bool condition, std::string_view what)
    {
        all_ok = all_ok && condition;
        if (!condition)
        {
            std::cout << "CHECK FAILED: " << what << '\n';
        }
    }

    // 単位円上の 2 つの角度間の測地距離。
    double arc(double a, double b)
    {
        const double delta = std::abs(a - b);
        return std::min(delta, 2.0 * std::numbers::pi - delta);
    }

    // [distance-table]
    // 2 組の角度間の二乗弧長の列優先テーブル（行: a、列: b）。
    std::vector<double> squared_arc_table(const std::vector<double>& a, const std::vector<double>& b)
    {
        std::vector<double> d2(a.size() * b.size());
        for (std::size_t j = 0; j < b.size(); ++j)
        {
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                d2[i + j * a.size()] = arc(a[i], b[j]) * arc(a[i], b[j]);
            }
        }
        return d2;
    }
    // [end]

}  // namespace

int main()
{
    using namespace cxxgpr;

    const std::vector<double> angles{0.0, 0.5, 1.5, 3.0, 5.5};
    const std::size_t n = angles.size();
    const std::vector<double> d2 = squared_arc_table(angles, angles);

    // [kernel]
    // k(a, b) = 2 * exp(-arc(a, b) / 1.0) + 0.1 * delta: 円周上の指数（Matern 1/2）カーネル。
    const ScalarDistance arc_slot;  // 新しいスロット。その同一性によってテーブルがカーネルに紐付けられる
    const DistanceKernel<DistanceOnly> kernel =
        DistanceKernel<DistanceOnly>(unwrap(ConstantKernel::create(2.0))) *
            arc_slot.matern(unwrap(MaternKernel::create(1.0, MaternNu::OneHalf))) +
        DistanceKernel<DistanceOnly>(unwrap(WhiteKernel::create(0.1)));
    // [end]
    std::cout << "num_params = " << kernel.num_params() << ", scalar slots = " << kernel.num_scalar_slots()
              << ", ARD slots = " << kernel.num_ard_slots() << '\n';
    expect(kernel.num_params() == 3 && kernel.num_scalar_slots() == 1 && kernel.num_ard_slots() == 0, "slot counts");
    const std::vector<SlotDescriptor> slots = kernel.slots();
    expect(slots.size() == 1 && slots[0].id == arc_slot.slot() && !slots[0].ard_dims.has_value() && slots[0].at == 0,
           "slot descriptor");

    // [prepare]
    const CompiledDistanceKernel<double> compiled = kernel.compile<double>();
    DistanceSource source;
    source.bind_scalar(arc_slot.slot(), MatrixRef<double>(d2.data(), n, n));
    const auto prepared = compiled.prepare_square(source);
    const CheckedDistanceStore<double>& store = borrow(prepared);
    // [end]
    std::cout << "store: " << store.rows() << " x " << store.cols() << ", square = " << std::boolalpha
              << store.is_square() << ", requires_points = " << compiled.requires_points() << '\n';
    expect(store.rows() == n && store.cols() == n && store.is_square() && !compiled.requires_points(), "store shape");

    // [gram]
    std::vector<double> gram_buf(rfp_size(n), 0.0);
    std::vector<double> scratch_buf(rfp_size(n), 0.0);
    const RfpMut<double> gram(gram_buf.data(), n);
    const RfpMut<double> scratch(scratch_buf.data(), n);
    NestedBuffers<double> nested = compiled.make_nested_buffers(n, n);
    check(compiled.apply(store, std::nullopt, gram, scratch, nested));
    // [end]
    const RfpRef<double> gram_ref = gram.as_ref();
    std::cout << "K(0,0) = " << gram_ref(0, 0) << "  K(1,0) = " << gram_ref(1, 0) << "  K(3,0) = " << gram_ref(3, 0)
              << "  K(4,0) = " << gram_ref(4, 0) << '\n';
    // 手計算値: 角度 0.0/0.5 は距離 0.5、0.0/3.0 は距離 3.0、0.0/5.5 は距離 2 pi - 5.5。
    expect(std::abs(gram_ref(0, 0) - 2.1) < 1e-6, "diagonal");
    expect(std::abs(gram_ref(1, 0) - 2.0 * std::exp(-0.5)) < 1e-5, "arc 0.5");
    expect(std::abs(gram_ref(3, 0) - 2.0 * std::exp(-3.0)) < 1e-5, "arc 3.0 (the short way round is 3.0, not 3.28)");
    expect(std::abs(gram_ref(4, 0) - 2.0 * std::exp(-(2.0 * std::numbers::pi - 5.5))) < 1e-5, "wrap-around");

    // [cross]
    // クエリ角度 2 点と学習角度の間の交差共分散。
    const std::vector<double> queries{1.0, 4.0};
    const std::vector<double> d2_cross = squared_arc_table(queries, angles);
    DistanceSource cross_source;
    cross_source.bind_scalar(arc_slot.slot(), MatrixRef<double>(d2_cross.data(), 2, n));
    const auto prepared_cross = compiled.prepare_cross(cross_source);
    const CheckedDistanceStore<double>& cross_store = borrow(prepared_cross);
    std::vector<double> cross(2 * n);
    std::vector<double> cross_scratch(2 * n);
    check(compiled.apply_cross(cross_store, std::nullopt, std::nullopt, MatrixMut<double>(cross.data(), 2, n),
                               MatrixMut<double>(cross_scratch.data(), 2, n)));
    // [end]
    std::cout << "k(1.0, 0.0) = " << cross[0] << " (hand " << 2.0 * std::exp(-1.0) << ")\n";
    expect(std::abs(cross[0] - 2.0 * std::exp(-1.0)) < 1e-5, "cross-covariance without white noise");

    // テーブルなしでの事前分散: 定常葉は距離 0 で評価される。
    std::vector<double> diag(n);
    check(compiled.fill_diag(n, std::nullopt, diag));
    expect(std::abs(diag[2] - 2.1) < 1e-14, "fill_diag");

    // [tidy]
    // 丸めノイズを含むテーブル: 非ゼロの対角成分とわずかに非対称なペア。
    std::vector<double> noisy = d2;
    noisy[0] = 1e-12;
    noisy[1] += 1e-12;
    DistanceSource strict;
    strict.bind_scalar(arc_slot.slot(), MatrixRef<double>(noisy.data(), n, n));
    const auto rejected = compiled.prepare_square(strict);
    std::cout << "strict: " << (rejected ? "accepted" : std::string(rejected.error().message())) << '\n';
    DistanceSource lenient;
    lenient.bind_scalar(arc_slot.slot(), MatrixRef<double>(noisy.data(), n, n)).tidy(1e-9);
    const auto repaired = compiled.prepare_square(lenient);
    std::cout << "tidy(1e-9): " << (repaired ? "accepted" : std::string(repaired.error().message()))
              << ", tidy_tolerance = " << *lenient.tidy_tolerance() << '\n';
    // [end]
    expect(!rejected && rejected.error().code() == GprErrorCode::InvalidDistance, "strict validation");
    expect(repaired.has_value() && !strict.tidy_tolerance().has_value(), "tidy repair");

    // テーブルの欠落はスロットエラーとして報告される。
    const DistanceSource empty;
    const auto missing = compiled.prepare_square(empty);
    expect(!missing && missing.error().code() == GprErrorCode::DistanceSlot, "missing slot");

    // [ard]
    // ARD: 特徴量ごとに 1 つの二乗差テーブル。2 特徴量、3 点。
    const std::array<double, 3> t{0.0, 1.0, 3.0};
    const std::array<double, 3> s{0.0, 2.0, 1.0};
    std::array<double, 9> d2_t{};
    std::array<double, 9> d2_s{};
    for (std::size_t j = 0; j < 3; ++j)
    {
        for (std::size_t i = 0; i < 3; ++i)
        {
            d2_t[i + 3 * j] = (t[i] - t[j]) * (t[i] - t[j]);
            d2_s[i + 3 * j] = (s[i] - s[j]) * (s[i] - s[j]);
        }
    }
    const ArdDistance ard_slot = unwrap(ArdDistance::create(2));
    const auto ard_kernel =
        unwrap(ard_slot.rbf_ard(unwrap(RbfArdKernel::create(std::array<double, 2>{1.0, 2.0}))));
    const auto ard_compiled = ard_kernel.compile<double>();
    const std::array<MatrixRef<double>, 2> tables{MatrixRef<double>(d2_t.data(), 3, 3),
                                                  MatrixRef<double>(d2_s.data(), 3, 3)};
    DistanceSource ard_source;
    ard_source.bind_ard(ard_slot.slot(), tables);
    const auto prepared_ard = ard_compiled.prepare_square(ard_source);
    const CheckedDistanceStore<double>& ard_store = borrow(prepared_ard);
    std::vector<double> ard_gram_buf(rfp_size(3), 0.0);
    std::vector<double> ard_scratch_buf(rfp_size(3), 0.0);
    const RfpMut<double> ard_gram(ard_gram_buf.data(), 3);
    check(ard_compiled.apply(ard_store, std::nullopt, ard_gram, RfpMut<double>(ard_scratch_buf.data(), 3)));
    // [end]
    std::cout << "ARD K(1,0) = " << ard_gram.as_ref()(1, 0) << " (hand " << std::exp(-1.0) << "), dims = "
              << ard_slot.dims() << '\n';
    expect(std::abs(ard_gram.as_ref()(1, 0) - std::exp(-1.0)) < 1e-5 && ard_slot.dims() == 2,
           "ARD from per-feature tables");
    const auto wrong = ard_slot.matern_ard(unwrap(MaternArdKernel::create(std::array<double, 3>{1.0, 1.0, 1.0}, MaternNu::FiveHalves)));
    expect(!wrong && wrong.error().code() == GprErrorCode::DimensionMismatch, "ARD leaf must match the slot");
    expect(!ArdDistance::create(0) && ArdDistance::create(0).error().code() == GprErrorCode::EmptyInput, "dims > 0");
    // 2 種類のスロット型におけるその他の葉ファクトリ。
    const auto rbf_k = arc_slot.rbf(unwrap(RbfKernel::create(1.0)));
    const auto per_k = arc_slot.periodic(unwrap(PeriodicKernel::create(1.0, 6.0)));
    const auto rq_k = arc_slot.rational_quadratic(unwrap(RationalQuadraticKernel::create(1.0, 1.0)));
    const auto rq_ard_k = ard_slot.rational_quadratic_ard(unwrap(RationalQuadraticArdKernel::create(std::array<double, 2>{1.0, 1.0}, 1.0)));
    expect(rbf_k.num_params() == 1 && per_k.num_params() == 2 && rq_k.num_params() == 2 && rq_ard_k.has_value(),
           "slot leaf factories");

    // [with-points]
    // 外部供給の弧長距離と、数値共変量（ここでは各点のインデックス）上の座標カーネルを混在させる。
    const std::vector<double> index{0.0, 1.0, 2.0, 3.0, 4.0};
    const DistanceKernel<WithPoints> mixed =
        arc_slot.matern(unwrap(MaternKernel::create(1.0, MaternNu::OneHalf))) +
        KernelSpec(unwrap(LinearKernel::create(0.5)));
    const auto mixed_compiled = mixed.compile<double>();
    std::vector<double> mixed_gram_buf(rfp_size(n), 0.0);
    const RfpMut<double> mixed_gram(mixed_gram_buf.data(), n);
    check(mixed_compiled.apply(store, MatrixRef<double>(index.data(), n, 1), mixed_gram, scratch));
    // [end]
    // k(0, 1) = exp(-0.5) + 0.5 * (0 * 1)、k(1, 2) = exp(-1.0) + 0.5 * (1 * 2)。
    std::cout << "mixed requires_points = " << mixed_compiled.requires_points() << ", K(2,1) = "
              << mixed_gram.as_ref()(2, 1) << '\n';
    expect(mixed_compiled.requires_points() && std::abs(mixed_gram.as_ref()(1, 0) - std::exp(-0.5)) < 1e-5 &&
               std::abs(mixed_gram.as_ref()(2, 1) - (std::exp(-1.0) + 0.5 * 2.0)) < 1e-5,
           "supplied distance plus coordinate kernel");
    const auto promoted = kernel.with_points();
    expect(promoted.num_params() == kernel.num_params(), "with_points keeps the parameters");

    // 同じツリーを外部供給テーブルなしで座標評価しようとすると拒否される。
    const auto no_points = mixed_compiled.apply(store, std::nullopt, mixed_gram, scratch);
    expect(!no_points && no_points.error().code() == GprErrorCode::UnsupportedKernelOperation, "points required");

    // [cache]
    // DistanceCache: 座標の二乗距離および次元ごとの二乗差を一度だけ事前計算する。
    const std::array<double, 6> x_data{0.0, 1.0, 3.0, 0.0, 2.0, 1.0};  // 上記と同じ t と s、3 行 x 2 列
    const MatrixRef<double> x(x_data.data(), 3, 2);
    DistanceCache<double> cache = unwrap(DistanceCache<double>::build(x, true, true));
    std::cout << "cache: points = " << cache.num_points() << ", dims = " << cache.num_dims()
              << ", has_dist = " << cache.has_dist() << ", has_ard = " << cache.has_ard()
              << ", packed size = " << cache.ard_packed().size() << '\n';
    const auto cached_kernel = KernelSpec(unwrap(RbfArdKernel::create(std::array<double, 2>{1.0, 2.0}))).compile<double>();
    std::vector<double> cached_gram_buf(rfp_size(3), 0.0);
    const RfpMut<double> cached_gram(cached_gram_buf.data(), 3);
    check(cached_kernel.apply_cached(x, cache, cached_gram, RfpMut<double>(ard_scratch_buf.data(), 3)));
    // [end]
    expect(cache.has_dist() && cache.has_ard() && cache.ard_packed().size() == 2 * 3 * 4 / 2, "cache sizes");
    expect(std::abs(cache.dist_view()(1, 0) - (1.0 + 4.0)) < 1e-15, "cached squared distance");
    // パック配置: 次元ブロック 1（特徴量 s）、列 0、行 1 -> オフセット 6 + 0 + 1 に (s1 - s0)^2 = 4。
    expect(std::abs(cache.ard_packed()[6 + 1] - 4.0) < 1e-15, "packed ARD layout");
    expect(std::abs(cached_gram.as_ref()(1, 0) - ard_gram.as_ref()(1, 0)) < 1e-12,
           "cached evaluation equals distance-table evaluation");
    // 両方のフラグを false にして ensure() を呼ぶと、バッファが再びクリアされる。
    check(cache.ensure(x, false, false));
    expect(!cache.has_dist() && !cache.has_ard(), "cleared");
    cache.reset();
    expect(cache.num_points() == 0 && cache.num_dims() == 0 && cache.dist_view().is_empty(), "reset");

    return all_ok ? 0 : 1;
}
