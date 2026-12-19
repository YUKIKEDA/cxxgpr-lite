# 第三者ライセンス通知

cxxgpr 自身のソースのライセンスは、ルートの `LICENSE` にある Apache-2.0 である。第三者のソース・ヘッダには、それぞれのライセンスが適用される。

| 依存 | 固定版 | ライセンス | 用途 |
|---|---|---|---|
| Intel oneMKL | 導入環境準拠 | Intel Simplified Software License | BLAS / LAPACKE 実装。公開ヘッダに露出しない |
| nlohmann/json | 3.12.0 | MIT | 永続化 `config.json` と safetensors ヘッダの解析。公開ヘッダに露出しない |
| GoogleTest | 1.18.0 | BSD-3-Clause | `tests` feature、試験専用。製品ライブラリへリンクしない |
| Google Benchmark | 1.9.5 | Apache-2.0 | `benchmarks` feature、計測専用。製品ライブラリへリンクしない |
| OpenMP | ツールチェーン同梱 | ツールチェーン準拠 | 距離行列・カーネル行列構築の並列化。公開ヘッダに露出しない |

上の表はライセンス全文や著作権表示の代わりではない。各依存パッケージの著作権表示およびライセンス全文は、vcpkg 導入先の `share/<package>/copyright` および Intel oneMKL 配布物に同梱されたライセンス文書に従う。また、`cmake --install` 実行時には本ファイルと `LICENSE` が `share/cxxgpr/` に配置される。

依存の取得・版の正本は `vcpkg.json` および [ADR 0001](docs/internal/adr/0001-exact-gpr-cpp23-scope.md) / [ADR 0002](docs/internal/adr/0002-msvc-ninja-vcpkg-toolchain.md) / [ADR 0004](docs/internal/adr/0004-external-blas-and-fmath.md) である。`include/cxxgpr/` に第三者ヘッダを露出させない。
