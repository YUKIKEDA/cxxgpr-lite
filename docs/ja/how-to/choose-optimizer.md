# 最適化器を選んで設定する

`Gpr` のトレーナーは、負の対数周辺尤度を最小化して、カーネルのハイパーパラメータとノイズ分散を決める。このガイドでは、5 種類の組込み最適化器から 1 つを選び、設定し、結果を読み、複数回の初期化（リスタート）を再現可能にする手順を示す。自分の目的関数に最適化器を直接使う方法と、自作の最適化器を差し込む方法も扱う。最適化器が 5 種類ある理由と、それぞれの仕組みは {doc}`../explanation/optimizers` を参照。

このページのプログラムは `optimizers.cpp`（最初の表以外のすべて）と `transforms.cpp` である。ここで使うクラスは `cxxgpr/optimizer/optimizer.hpp` を include すればすべて使える。

## 何を最適化しているかを知る

最適化器が最小化するのは、ベクトル $\theta$ の 1 つのスカラー関数である。$\theta$ は、すべてのハイパーパラメータの**自然対数**を並べたものだ。並び順は、`KernelSpec::get_params` の順にカーネルのパラメータ、最後にノイズ分散である。関数は、変換後のデータで評価した負の対数周辺尤度（NLML）である。各パラメータには、ユーザー単位の開区間がある。既定は `(1e-5, 1e5)` で、最適化器はこの区間の内側だけを動く。

実際には次の 3 点が重要になる。

- **出発点はあなたのカーネルである。** `RbfKernel::create(1.0)` や `with_noise_variance(1e-2)` に渡した値から探索が始まる。妥当なスケールから遠い出発点では、悪い局所解に落ちることがある（後述の警告を参照）。
- **範囲が到達できる領域を決める。** カーネルの `create` に `Interval` を渡せば、間違いとわかっている領域に長さスケールが入り込むのを防げる。
- **小さいほど良い。** `FittedGpr::neg_log_marginal_likelihood()` が返すのは、*負の*対数周辺尤度の最終値である。`OptimizerResult::value` も同じ向きだ。

## 最適化器を選ぶ

cxxgpr-lite は 3 種類の自前実装の勾配不要オプティマイザを提供する（名前空間 `cxxgpr::optimizer`）。

| 最適化器 | 手法 | 向いている用途 | 1 ステップあたりの計算量 |
|---|---|---|---|
| `NelderMead` | 無制約 $z$ 空間での滑降単体法 | 既定。パラメータ数が少〜中規模の局所最適化 | NLML 評価 1〜2 回 |
| `FastSimulatedAnnealing` | $\theta$ 空間での Cauchy 座標提案と Ingber 冷却 | 多峰性の曲面、和カーネル、大域探索 | NLML 評価 1 回（`uses_change_indices` による差分評価） |
| `Fixed` | 探索なし。初期点で 1 回だけ評価 | ハイパーパラメータが既知のとき | NLML 評価 1 回 |

まずは `NelderMead`（初期値により結果が変わる場合は `with_restarts` でリスタートを追加）から始め、多峰性や粗い曲面の大域探索には `FastSimulatedAnnealing` を使う。

## 同じ問題で比べる

1 次元の合成回帰問題（信号分散・長さスケール・観測ノイズの 3 パラメータ）では、`NelderMead` が局所最小値へ収束し、`FastSimulatedAnnealing` はパラメータ範囲全体を大域的に探索し、`Fixed` は初期点をそのまま評価する。多峰性の目的関数では `with_restarts(count, seed)` で決定的なリスタートを追加し、`log_marginal_likelihood()` を比較するとよい。

## 最適化器を設定する

最適化器はどれも小さな値型である。`with_*` メソッドは変更を加えたコピーを返し、元のオブジェクトは変わらない。いずれも失敗しない。検証は `optimize`（したがって `fit`）の中で行われ、不正な設定は `GprErrorCode::InvalidConfig` になる。

### `NelderMead`

| 設定 | メソッド | アクセサ | 既定値 | 有効な値 |
|---|---|---|---|---|
| 1 回の出発あたりの反復数 | `with_max_iterations` | `max_iterations` | 100 | 任意 |
| 収束判定の許容値（関数値の広がりと単体の大きさ） | `with_tolerance` | `tolerance` | $\sqrt{\varepsilon}$ | 有限、$\ge 0$ |
| リスタート | `with_restarts` | `restarts` | なし | — |

### `FastSimulatedAnnealing`

| 設定 | メソッド | アクセサ | 既定値 | 有効な値 |
|---|---|---|---|---|
| 1 回の出発あたりの反復数（冷却の長さでもある） | `with_max_iterations` | `max_iterations` | 100 | 任意 |
| 初期温度 $T_0$ | `with_initial_temperature` | `initial_temperature` | 1.0 | 有限、$> 0$ |
| 冷却率 $c$ | `with_cooling_rate` | `cooling_rate` | 3.0 | 有限、$\ge 0$ |
| 乱数シード | `with_seed` | `seed` | 0 | 任意 |
| 範囲外の提案の扱い | `with_boundary_policy` | `boundary_policy` | `BoundaryPolicy::Clamp` | `Clamp` か `Reflect` |
| リスタート | `with_restarts` | `restarts` | なし | — |

`BoundaryPolicy::Clamp` は、範囲外の提案を区間の内側で最も近い点に置く。`BoundaryPolicy::Reflect` は、境界で折り返す。反復数は冷却スケジュールの長さでもあるので、反復を増やすと、末尾が長くなるだけでなく、冷却が全体にゆっくりになる。`FastSimulatedAnnealing` だけは独自の `with_seed` を持ち、リスタートでは実行番号がこのシードに足される。

### `Fixed`

`Fixed` に設定項目はない。ハイパーパラメータがわかっているときは、最適化器の型として `Gpr<optimizer::Fixed>` を使う。あるいは、任意のトレーナーで `Gpr::factor` を呼べば、最適化せずに現在のハイパーパラメータで分解できる。

### 許容値と反復の予算

反復の上限は、1 回の出発ごとに適用される。許容値を満たす前に上限で止まると、`OptimizerResult::converged` は `false` になるが、見つかった最良の点は返され（`converged` は常に返したパラメータについての判定である）、`fit` も成功する。`GprErrorCode::OptimizationNotConverged` では失敗しない。気になるときは `FittedGpr::optimizer_result()` を確認する。

```cpp
const auto& r = model->optimizer_result();   // OptimizerResult
// r.params: best log-space parameters, r.value: NLML there,
// r.iterations: iterations of the best run, r.converged: stopping test met
```

## リスタートを再現可能にする

局所最適化器は、出発点によって別の局所解に着くことがある。`with_restarts(count, seed)` は、初期点と、範囲内から（対数空間で）一様に引いた `count` 個の追加の点から最適化器を走らせ、最良の結果を返す。追加の点は、シードを与えた `Xoshiro256PlusPlus` 乱数生成器から作るので、同じ `(count, seed)` なら必ず同じ列になる。

```{literalinclude} /../examples/optimizers.cpp
:language: cpp
:start-after: // [restarts]
:end-before: // [end]
:dedent: 4
```

```{code-block} text
restarts with the same seed give bit-identical results: yes
```

`RestartConfig` は、この組（`count` と `seed`）を保持する単純な構造体である。`restarts()` がそれを返し、`operator==` も持つ。リスタートの費用は `count + 1` 倍になるので、`count` は小さくする。シードを変えれば、再現可能な別の追加点の集合が得られる。

## 自分の目的関数に最適化器を使う

最適化器はガウス過程に縛られない。`Objective` インターフェースを実装した任意の関数を最小化できる。

| インターフェース | 必須メソッド | 使える最適化器 |
|---|---|---|
| `Objective` | `dim()`、`value(params)`（任意で `value_at_changes`、`notify_candidate_accepted`、`fill_intervals`） | `NelderMead`、`FastSimulatedAnnealing`、`Fixed` |

`value_at_changes` の既定実装は `value` を呼ぶ。`FastSimulatedAnnealing` の 1 座標更新を活かしたいときだけオーバーライドする。

### `optimize` が返すエラー

| コード | 原因 |
|---|---|
| `GprErrorCode::InvalidConfig` | 許容値が負または有限でない、`history_size == 0`、半径が不正、温度が正でない、冷却率が負 |
| `GprErrorCode::EmptyInput` | `obj.dim() == 0`、または `initial_params` が空 |
| `GprErrorCode::LengthMismatch` | `initial_params.size() != obj.dim()` |
| `GprErrorCode::NonFiniteInput` | 出発点、値、勾配、ヘッセ行列が有限でない |
| `GprErrorCode::InvalidInterval` | 区間が `0 < lo < hi` を満たさない、または出発点が区間の外にある |

自作の `value` や導関数が返したエラーは、そのまま伝わる。

## 境界を直接扱う

`LogBounds` は、最適化器が共有する座標変換である。開区間を対数空間に直し、区間に拘束された対数パラメータ $\theta$ と、最適化器が動く非拘束ベクトル $z$ を相互に写す。

```{literalinclude} /../examples/optimizers.cpp
:language: cpp
:start-after: // [log-bounds]
:end-before: // [end]
:dedent: 4
```

```{code-block} text
z = (0.6985, -0.6985, -0.0000); round trip error = 0.0000
```

区間の中点は $z = 0$ に写る。上の出力の最後の成分が 0 なのはそのためである（出発点 $\log 1 = 0$ は、$(\log 0.01, \log 100)$ の中点にある）。`LogBounds` は `LogBounds::from_objective(obj)` か `LogBounds::from_intervals(intervals)` で作る。失敗すると `GprErrorCode::EmptyInput` か `GprErrorCode::InvalidInterval` になる。メンバーは次のとおりである。

| メンバー | 役割 |
|---|---|
| `dim` | パラメータの数 |
| `lo_log`、`hi_log` | 対数空間の下限と上限 |
| `validate_log_params` | $\theta$ が有限で、境界の厳密に内側にあることを確かめる |
| `to_unconstrained` | $\theta \to z$（$\theta$ が境界の外なら失敗する） |
| `to_constrained` | $z \to \theta$（失敗しない。結果は必ず厳密に内側に収まる） |
| `to_constrained_with_jacobian` | $d\theta/dz$ も返す |
| `to_constrained_with_derivatives` | $d^2\theta/dz^2$ も返す |
| `chain_gradient`、`chain_hessian` | 勾配やヘッセ行列を $\theta$ から $z$ へ変換する |
| `sample_log_uniform` | 境界の厳密に内側から、決定的な乱数点を引く |

## 最適化器を自作する

`Gpr<O>` は、次を備えたコピー可能な任意の型 `O` を受け付ける。

- `static constexpr bool uses_change_indices`（モデルは `cxxgpr/workspace/leaf_cache.hpp` の `cxxgpr::optimizer_uses_change_indices_v<O>` 経由で読む。このメンバーを持たない型では `false` になる）。`true` にするのは、変更した座標の添字を付けて `value_at_changes` を呼ぶ最適化器だけである。そうするとモデルは、キャッシュしたカーネル行列を再利用できる。
- `std::expected<OptimizerResult, GprError> optimize(Objective& obj, std::span<const double> initial_params) const`

モデルは、組込みの最適化器と同じ目的関数を渡す。次の例は、最良点を揺らして改善だけを採る最適化器で、`LogBounds`、`Xoshiro256PlusPlus`、`OptimizerResult` を使っている。

```{literalinclude} /../examples/optimizers.cpp
:language: cpp
:start-after: // [custom-optimizer]
:end-before: // [end]
:dedent: 4
```

先の比較表では、NLML が $-14.49$ になり、勾配を使う最適化器の $-14.56$ に近い値に達している。組込みの最適化器と同じように `Gpr<RandomSearch>(kernel, RandomSearch{})` で使う。

:::{note}
モデルは自作の最適化器に値評価専用の `Objective`（`value` と `value_at_changes`）を渡す。
:::

自分の停止判定を満たす前に止まったが使える点は得られた、と知らせるには、組込みの最適化器と同じく、最良の点を `converged = false` で返す。このとき `fit` は成功する。`fit` を失敗させたいときは、`std::unexpected(GprError::optimization_not_converged(iterations))`（または他の `GprError`）を返す。`fit` はそのエラーを変えずに返す。{doc}`handle-errors` を参照。

最適化器が提案する点は、`LogBounds::validate_log_params` で確かめるか、`sample_log_uniform` で引き、開区間の厳密に内側に保つ。外側の点は、目的関数が `GprErrorCode::InvalidInterval` などのエラーで拒否する。

## API 一覧

| シンボル | 役割 |
|---|---|
| `NelderMead` | 単体探索。`with_max_iterations`、`with_tolerance`、`with_restarts`、アクセサ、`optimize`、`operator==` |
| `FastSimulatedAnnealing` | 焼きなまし。`with_max_iterations`、`with_initial_temperature`、`with_cooling_rate`、`with_seed`、`with_boundary_policy`、`with_restarts`、アクセサ、`optimize`、`operator==` |
| `BoundaryPolicy` | 焼きなましの範囲外の提案を扱う `Clamp` と `Reflect` |
| `Fixed` | 1 回だけ評価する。`optimize`、`operator==` |
モデルは自作の最適化器に値評価専用の `Objective`（`value` と `value_at_changes`）を渡す。
| `OptimizerResult` | `params`、`value`、`iterations`、`converged`、`operator==` |
| `RestartConfig` | `count`、`seed`、`operator==` |
| `cxxgpr::OptimizerTraits`、`cxxgpr::optimizer_uses_change_indices_v` | 最適化器の型の `uses_change_indices`。このメンバーを持たない型では `false`。宣言は `cxxgpr/workspace/leaf_cache.hpp` にあり、`optimizer` 名前空間や `cxxgpr/optimizer/optimizer.hpp` には含まれない |
| `LogBounds` | 対数空間の境界と $\theta \leftrightarrow z$ の変換（メンバーは上の表） |

生成リファレンスは [optimizer API リファレンス](../reference/api/optimizer.md) にある。
