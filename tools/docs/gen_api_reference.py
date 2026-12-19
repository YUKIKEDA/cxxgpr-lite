# SPDX-License-Identifier: Apache-2.0
"""Generate the Breathe-backed Japanese API reference pages (one page per module).

Every public header under include/cxxgpr/ gets exactly one ``doxygenfile`` directive, so the
reference is complete by construction. ``tools/qa/doc_api_coverage.py`` verifies that.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = ROOT / "include" / "cxxgpr"

MODULES: dict[str, str] = {
    "core": "エラー型、行列ビュー、区間型、尤度、検査付き算術、乱数、ビルド情報。",
    "precision": (
        "固定混合精度の反復改良エンジン（`float` RFP コレスキー + `double` カーネル再評価）。"
    ),
    "linalg": "決定的な並列補助（Intel oneMKL による RFP Cholesky・BLAS 計算は内部実装）。",
    "transform": "入力・目的変数の変換、パイプライン、列ごとの合成。",
    "kernel": "組込みカーネル、合成、供給二乗距離、高速指数関数評価。",
    "workspace": "事前確保 RFP バッファ、葉キャッシュ、周辺尤度と推論の計算核。",
    "optimizer": (
        "勾配不要の `Objective` インターフェース、対数空間境界、"
        "3 種の最適化器（`NelderMead`・`FastSimulatedAnnealing`・`Fixed`）。"
    ),
    "gpr": "`Gpr` / `FittedGpr` および供給距離版の `DistanceGpr` / `FittedDistanceGpr`。",
    "persist": "モデルの保存と読込（`config.json` + `model.safetensors`）。",
}

# Umbrella headers (``kernel.hpp`` etc.) carry no declarations of their own.
UMBRELLA = frozenset({"kernel.hpp", "optimizer.hpp", "transform.hpp", "workspace.hpp"})

INTRO_JA = (
    "# API リファレンス\n\n"
    "`include/cxxgpr/` の公開ヘッダにある Doxygen コメントから生成しています。"
    "公開宣言はすべてここに載ります。目的別の使い方は"
    "[ハウツーガイド](../../how-to/index.md)を参照してください。"
)
UMBRELLA_LABEL_JA = "まとめて取り込むヘッダ: "


def render(module: str) -> str:
    """Render one Japanese module reference page."""
    lead = MODULES[module]
    names = sorted(p.name for p in (INCLUDE / module).glob("*.hpp"))
    headers = [n for n in names if n not in UMBRELLA]
    umbrella = [n for n in names if n in UMBRELLA]
    out = [f"# `cxxgpr/{module}`", "", lead, ""]
    if umbrella:
        listed = ", ".join(f"`cxxgpr/{module}/{n}`" for n in umbrella)
        out += [f"{UMBRELLA_LABEL_JA}{listed}.", ""]
    for name in headers:
        out += [
            f"## `cxxgpr/{module}/{name}`",
            "",
            f"```{{doxygenfile}} {name}",
            ":project: cxxgpr",
            "```",
            "",
        ]
    return "\n".join(out)


def main() -> None:
    """Write the Japanese module pages and index."""
    target = ROOT / "docs" / "ja" / "reference" / "api"
    target.mkdir(parents=True, exist_ok=True)
    for module in MODULES:
        (target / f"{module}.md").write_text(render(module), encoding="utf-8", newline="\n")
    toc = "\n".join(MODULES)
    index = INTRO_JA + "\n```{toctree}\n:maxdepth: 1\n\n" + toc + "\n```\n"
    (target / "index.md").write_text(index, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
