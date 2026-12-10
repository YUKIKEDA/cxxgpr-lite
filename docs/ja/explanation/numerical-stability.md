# 数値的安定性

ガウス過程回帰は、数学的には正定値でも数値的にはぎりぎり正定値であるような行列に対する線形代数演算の連鎖である。このページでは、cxxgpr-lite が計算の信頼性をどう保つかを説明する。観測ノイズと自動倍精度フォールバック付きの直接 RFP コレスキー分解、混合精度の反復改良（`MixedPrecision<ReevaluateKernel>`）が保証することと保証しないこと、非有限値の拒否、補償付き総和の使いどころを扱う。手順は {doc}`../how-to/optimize-performance` と {doc}`../how-to/use-low-level-building-blocks`、エラーコードは {doc}`../reference/error-codes` を参照。

## 共分散行列が分解しにくい理由

学習入力 $X$、カーネル $k$、観測ノイズ分散 $\sigma_n^2$ に対して、系の行列は次のとおり。

$$
A = K + \sigma_n^2 I, \qquad K_{ij} = k(x_i, x_j).
$$

有効なカーネルなら、グラム行列 $K$ は半正定値である。二乗指数カーネルのような滑らかなカーネルでは、固有値が急速に減衰する。そのため、点が近接している場合や長さスケールが大きい場合、$K$ は特異に近い。単位丸め誤差を $u$ とすると、$u\,\lVert K\rVert$ 程度の丸め誤差で、ごく小さな固有値が負に転じることがある。このときコレスキー分解 $A = LL^\top$ は、非正のピボットに出会って失敗する。ノイズ項は助けになる。$A$ のすべての固有値は $\sigma_n^2$ 以上なので、条件数は次のように抑えられる。

$$
\kappa(A) \le \frac{\lambda_{\max}(K) + \sigma_n^2}{\sigma_n^2}.
$$

ノイズ分散が小さい、長さスケールが大きい、入力が重複している、単精度で分解する、半正定値でないカスタムカーネルを使う。いずれも分解を失敗に近づける。

## 観測ノイズと直接 RFP 分解

**観測ノイズ** $\sigma_n^2$ はモデルの一部である。`GaussianLikelihood` に属し、最適化器が学習するハイパーパラメータ（パラメータベクトルの末尾 $\theta_{\text{noise}} = \log\sigma_n^2$）であり、区間（既定は $(10^{-5}, 10^{5})$）で有界化され、周辺尤度および `VarianceKind::Observation` の予測分散に現れる。

cxxgpr-lite は $\sigma_n^2$ の上に適応的なジッター再試行ループを持たない。代わりに、Intel oneMKL を用いて $A = K + \sigma_n^2 I$ を下三角 RFP（Rectangular Full Packed）形式で直接コレスキー分解する（まず `float` で `spftrf` を実行し、単精度の分解または反復改良が失敗した場合に自動的に `double` の `dpftrf` へフォールバックする）。

```{mermaid}
flowchart TD
  A["float RFP で A を分解 (spftrf)"] -->|成功| R["double で反復改良<br/>(ReevaluateKernel)"]
  A -->|"CholeskyFailed"| D["自動フォールバック:<br/>double RFP で A を分解 (dpftrf)"]
  R -->|収束| Done["float RFP 因子 + double 重みを保持"]
  R -->|"停滞 / 最大回数到達"| D
  D -->|成功| DoneD["double RFP 因子 + double 重みを保持"]
  D -->|"CholeskyFailed"| F["CholeskyFailed を返す<br/>(行列サイズ、段階)"]
```

### コレスキー分解の失敗が教えること

`CholeskyFailed` は行列サイズ（`matrix_size()`）と段階（`cholesky_stage()`）を伝える。`float` RFP 分解が失敗した場合、`MixedPrecision<ReevaluateKernel>` は同一の系を自動的に `double` RFP で再分解する（`RefinementStatus::FloatFactorFailed`）。呼び出し元に `CholeskyFailed` が返るのは、`double` RFP 分解でも非正のピボットに遭遇したときだけである。三角解きは別のコードを使い、`NonPositiveDefiniteMatrix` は*与えられた*因子に非正の対角要素があることを意味する。

失敗時、`Gpr::fit` と `Gpr::factor` はトレーナーを変更しない。

## 混合精度の反復改良

`MixedPrecision` は、行列とそのコレスキー因子を `float` で保持し（メモリも時間も約半分になる）、その後、重み $\alpha$ の精度低下を、`double` の安価な反復で修復する。これは古典的な反復改良である。

解く系を $B = K + (\sigma_n^2 + j)I$、（変換後の）目的変数を $b$、`float` のコレスキー因子を $\tilde L$ とする。$\tilde L \tilde L^\top \approx B$ である。初期の反復解 $w_0$ は、`float` の解を `double` に広げたものである。各ステップで、残差を倍精度で計算し、安価な因子で補正量を求める。

$$
r_k = b - B\,w_k, \qquad \tilde L \tilde L^\top d_k = r_k \ (\text{float で計算}), \qquad w_{k+1} = w_k + d_k.
$$

誤差は 1 ステップごとに、約 $\kappa(B)\,u_{32}$ 倍に縮む。$u_{32} \approx 6 \times 10^{-8}$ は `float` の単位丸め誤差である。したがって、条件のあまり悪くない問題では素早く収束し、$\kappa(B)\,u_{32} \gtrsim 1$ では収束しない。

### 停止、停滞、フォールバック

$\varepsilon_{64} = 2^{-52}$、$n$ を学習点数とするとき、スケーリング済み残差が許容値

$$
\frac{\lVert r_k\rVert_\infty}{\lVert B\rVert_\infty \lVert w_k\rVert_\infty + \lVert b\rVert_\infty} < 10\, n\, \varepsilon_{64}
$$

を下回ると反復改良は成功停止する。次のいずれかが起きたときは反復改良を打ち切り、倍精度 RFP コレスキー分解で系を解き直す。

- 残差ノルムが 2 ステップ連続で直前の 0.9 倍を下回らない、または非有限になった（`Stagnated`）、
- 10 回の補正で収束しなかった（`MaxCorrectionsReached`）、
- 最初の `float` RFP コレスキー分解自体が失敗した（`FloatFactorFailed`）。

フォールバックはエラーのない経路であり、`GprError` は返されない。`FittedGpr::refinement_summary()` には結果（`Converged` またはフォールバック理由）、補正回数、最終残差が記録される。

### ブロック単位のカーネル再評価（`ReevaluateKernel`）

`MixedPrecision<ReevaluateKernel>` は、各ステップの残差 $r_k = b - A\,w_k$ をカーネルの倍精度再評価により列ブロック単位で計算する（フォールバックが起きない限り、完全な `double` グラム行列は確保しない）。真の倍精度カーネルに対する残差で判定するため、収束解は厳格な倍精度許容値 $10\,n\,\varepsilon_{64}$ を満たす。

### 残差が小さいことと誤差が小さいことは別である

反復改良が制御するのは残差である。$B$ が悪条件なら、解の誤差はずっと大きくなりうる。

$$
\frac{\lVert w - B^{-1}b\rVert}{\lVert B^{-1}b\rVert} \lesssim \kappa(B)\,\frac{\lVert r\rVert}{\lVert B\rVert\,\lVert w\rVert}.
$$

{doc}`../how-to/optimize-performance` の例では、収束した `ReevaluateKernel` の残差は $10^{-13}$ の水準にある。それでも重みは、倍精度の重みと $2 \times 10^{-6}$ 違う。そこでは $\kappa(B)$ が $10^{7}$ 程度だからである。これは欠陥ではなく、問題の条件数である。予測は、重みより感度が低い。

### 反復改良が改善しないもの

反復改良が改善するのは $\alpha$ だけである。学習のグラム行列とその因子は `float` のままで、交差共分散 $K_*$ も、予測分散を与える三角求解 $L^{-1}K_*$ も `float` である。そのため、予測平均の改善は、重みの改善よりずっと小さい。学習中の周辺尤度とその勾配も、`float` の因子を使う。

## 非有限値は伝播させず、拒否する

グラム行列に `NaN` や無限大が 1 つあれば、その後のすべての数値が黙って汚染される。cxxgpr は、境界で検査する。

| 場所 | 検査する内容 | エラー |
|---|---|---|
| 学習・クエリの入力、目的変数 | すべての要素が有限 | `NonFiniteInput` |
| ハイパーパラメータ、境界、ノイズ | 有限で、許容区間の内側 | `InvalidHyperparameter`、`InvalidNoiseVariance`、`InvalidInterval` |
| 目的関数、予測、反復改良、逆スケーリング | 周辺尤度の値、0 で切り上げる前の潜在予測分散、反復改良で再評価したカーネル要素、逆スケーリング後の予測モーメントが有限 | `NonFiniteKernelValue` |
| 供給された二乗距離 | 有限、非負、対称、対角が 0 | `InvalidDistance` |
| 因子分解の入力 | 下三角が有限。ピボットが有限で正 | `NonFiniteInput`、`CholeskyFailed` |
| 三角求解 | 因子が有限で対角が正、右辺が有限 | `NonFiniteInput`、`NonPositiveDefiniteMatrix` |
| 縮約 | 内積とフロベニウス積は入力を検査する | `NonFiniteInput` |

非正規化数は有効な有限値であり、通常どおり処理される。ライブラリは、浮動小数点の制御レジスタを変更しない。ライブラリは fast-math なしでコンパイルされる（MSVC は `/fp:precise`、それ以外は `-fno-fast-math`）。fast-math ではコンパイラが `NaN` と無限大は起きないと仮定でき、これらの検査を最適化で消しかねないからである。

## 補償付き総和

大きさの違う多数の数を足すと、下位の桁が失われる。cxxgpr は、多数の項を集める和で順序を固定する必要がある 2 か所で、Neumaier の補償付き総和を使う。

1. `linalg::log_det_from_l` と `half_log_det_from_l` は、すべてのピボットについて $2\log L_{ii}$ を足す。
2. `linalg::parallel_lower_reduce_cols` は、並列に計算した勾配とヘッセ行列の列ごとの寄与を足し上げる。

現在の和を $s$、補償項を $c$、新しい項を $x$ とすると、次のように更新する。

$$
t = s + x, \qquad c \leftarrow c + \begin{cases} (s - t) + x & \lvert s\rvert \ge \lvert x\rvert \\ (x - t) + s & \text{それ以外,} \end{cases} \qquad s \leftarrow t,
$$

結果は $s + c$ である。項 $c$ が各加算の丸め誤差を厳密に集めるので、最終的な誤差は項数にほとんど依存しない。

そのほかの縮約は、固定した昇順での、素直な `double` の累積である。`linalg::dot`、`linalg::frobenius_lower`、`linalg::matvec_columns`、逆行列の対角、反復改良の残差計算での保存行列との積がこれにあたる。入力が `float` でも `double` で累積するので、誤差の大部分はすでに除かれており、順序を固定することで決定的になる。ただし補償はしない。

## ライブラリが出す手がかり

数値的に問題のない学習だったかどうかを、推測する必要はない。学習済みモデルは、`factor_jitter()`（0 なら通常の分解が成功した）、混合精度の `refinement_summary()`（状態、補正回数、最終残差）、最適化器の結果、負の対数周辺尤度を報告する。エラーは、ステージ、行列の大きさ、最後に試したジッターを示す。これらの数値がなぜ再現できるかは {doc}`determinism-and-performance` で説明している。両者を合わせれば、数値の問題とモデリングの問題を区別できる。
