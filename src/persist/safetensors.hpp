// SPDX-License-Identifier: Apache-2.0
/// @file safetensors.hpp
/// @brief 内部メモリマップド Safetensors リーダーおよびアライメント済みバイナリライター。
/// @details OS バックエンドによる読み取り専用ファイルマッピング（Windows では CreateFileMappingW、POSIX では mmap）、
/// 8 バイトアライメントと境界検査を伴う Safetensors ヘッダパース、ゼロコピー F64/F32 テンソルビュー、
/// およびアライメント済み Safetensors ファイルシリアライズを提供する。

#pragma once

#include "cxxgpr/core/error.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

/// @brief Exact GPR のシリアライズおよび読み込み用の内部永続化ヘルパー。
namespace cxxgpr::persist::detail
{

    /// @brief model.safetensors でサポートされる浮動小数点テンソル要素型。
    /// @details リトルエンディアンの IEEE 754 binary64 (F64) および binary32 (F32) に限定される。
    enum class TensorDtype : std::uint8_t
    {
        /// @brief 64 ビット IEEE 754 浮動小数点テンソル（"F64"）。
        F64,
        /// @brief 32 ビット IEEE 754 浮動小数点テンソル（"F32"）。
        F32,
    };

    /// @brief write_safetensors_file() に渡す非所有のテンソルスライス記述子。
    /// @details テンソル名、スカラー dtype、シェイプ次元、および生のリトルエンディアンバイト列を記述する。
    struct TensorWriteView
    {
        /// @brief Safetensors JSON ヘッダに格納されるテンソルキー名。
        std::string_view name;
        /// @brief 要素スカラー型（F64 または F32）。
        TensorDtype dtype{TensorDtype::F64};
        /// @brief テンソルの各次元サイズ。
        std::vector<std::size_t> shape;
        /// @brief shape と dtype に一致する連続した生のリトルエンディアンテンソルバイト列。
        std::span<const std::byte> bytes;
    };

    /// @brief マップされた Safetensors ファイル内の単一テンソルに対するパース済みメタデータレコード。
    /// @details 検証済みの dtype、shape、data_base_offset_ からの相対バイトオフセット、およびバイト長を保持する。
    struct TensorRecord
    {
        /// @brief 検証済みの要素スカラー型。
        TensorDtype dtype{TensorDtype::F64};
        /// @brief 検証済みの各次元サイズ。
        std::vector<std::size_t> shape;
        /// @brief Safetensors データセクション先頭からの相対バイトオフセット。
        std::size_t byte_offset{0};
        /// @brief shape の要素積と dtype サイズに対して検証された正確なバイト長。
        std::size_t byte_length{0};
    };

    /// @brief 読み取り専用メモリマップドファイル領域を所有する RAII ラッパー。
    /// @details Windows では CreateFileW/CreateFileMappingW/MapViewOfFile、POSIX では open/mmap を使用する。
    class MappedFile
    {
    public:
        /// @brief 空の未マップ MappedFile を構築する。
        MappedFile() noexcept = default;

        /// @brief OS マッピングハンドルは排他所有のためコピーコンストラクタは削除。
        MappedFile(const MappedFile&) = delete;

        /// @brief OS マッピングハンドルは排他所有のためコピー代入演算子は削除。
        /// @return この MappedFile への参照。
        MappedFile& operator=(const MappedFile&) = delete;

        /// @brief OS マッピング所有権を移譲して MappedFile をムーブ構築する。
        /// @param[in] other ハンドルが null／無効状態へリセットされる移動元の MappedFile。
        MappedFile(MappedFile&& other) noexcept;

        /// @brief 現在保持しているマッピングを閉じた後に MappedFile をムーブ代入する。
        /// @param[in] other ハンドルが null／無効状態へリセットされる移動元の MappedFile。
        /// @return この MappedFile への参照。
        MappedFile& operator=(MappedFile&& other) noexcept;

        /// @brief ファイルビューをアンマップし、下層の OS ファイルおよびマッピングハンドルをすべて閉じる。
        ~MappedFile();

        /// @brief path を開き、ファイル全体を読み取り専用で仮想メモリへマップする。
        /// @details Safetensors ヘッダプレフィックスが収まるよう、ファイルサイズは 8 バイト以上を要求する。
        /// @param[in] path Safetensors バイナリファイルのファイルシステムパス。
        /// @return 読み取り専用マッピングを所有する MappedFile。I/O またはサイズエラー時は PersistFailed エラー。
        /// @retval GprErrorCode::PersistFailed ファイルのオープン、stat、またはメモリマップに失敗した場合。
        [[nodiscard]] static std::expected<MappedFile, GprError> open_read(const std::filesystem::path& path);

        /// @brief 読み取り専用マップ領域の先頭バイトへのポインタを返す。
        /// @return マップされたバイト列へのポインタ。未マップ時は nullptr。
        [[nodiscard]] const std::byte* data() const noexcept { return data_; }

        /// @brief マップされた総バイト数を返す。
        /// @return ファイルサイズ（バイト）。未マップ時は 0。
        [[nodiscard]] std::size_t size() const noexcept { return size_; }

    private:
        /// @brief 有効なメモリマッピングを解放し、OS ファイル記述子またはハンドルを閉じる。
        void close() noexcept;

        /// @brief 読み取り専用マップメモリビューのベースポインタ。
        const std::byte* data_{nullptr};
        /// @brief マップされた総ファイルサイズ（バイト）。
        std::size_t size_{0};
#ifdef _WIN32
        /// @brief 共有読み取りアクセスで開かれたネイティブ Win32 ファイル HANDLE。
        void* file_handle_{nullptr};
        /// @brief ネイティブ Win32 読み取り専用ファイルマッピング HANDLE。
        void* mapping_handle_{nullptr};
#else
        /// @brief 読み取り専用で開かれた POSIX ファイル記述子。
        int fd_{-1};
#endif
    };

    /// @brief アライメント済みかつ有限なテンソルビューを提供する検証済み読み取り専用 Safetensors アーカイブ。
    /// @details 呼び出し側が LoadedGpr の生存期間中にゼロコピー F64 スパンを安全に保持できるよう、
    /// std::shared_ptr 経由で MappedFile を生存させ続ける。
    class MappedSafetensors
    {
    public:
        /// @brief ファクトリ初期化用の空の MappedSafetensors コンテナを構築する。
        MappedSafetensors() = default;

        /// @brief Safetensors ファイルのヘッダとテンソルインデックステーブルをマップおよび検証する。
        /// @details 8 バイトヘッダサイズプレフィックス、data_base_offset_ の 8 バイトアライメント、JSON 深度上限、
        /// テンソルシェイプ（オーバーフロー検査付き）、およびファイル内の非重複境界を検査する。
        /// @param[in] path model.safetensors のファイルシステムパス。
        /// @return 検証済み MappedSafetensors アーカイブへの共有ハンドル。失敗時は GprError。
        /// @retval GprErrorCode::PersistFailed ファイルマッピング、JSON パース、アライメント、または境界検査に失敗した場合。
        /// @retval GprErrorCode::SizeOverflow テンソルシェイプの要素積が std::size_t をオーバーフローした場合。
        [[nodiscard]] static std::expected<std::shared_ptr<const MappedSafetensors>, GprError> open(
            const std::filesystem::path& path
        );

        /// @brief `__metadata__["cxxgpr.save_id"]` に検証済みのペアリング識別子が存在すれば返す。
        /// @return ヘッダメタデータに格納された省略可能な 32 文字の小文字 16 進識別子。
        [[nodiscard]] const std::optional<std::string>& save_id() const noexcept { return save_id_; }

        /// @brief パース済みのヘッダインデックスに name という名前のテンソルが存在すれば true を返す。
        /// @param[in] name 検索するテンソルキー名。
        /// @return records_ に name が存在する場合は true。
        [[nodiscard]] bool contains(std::string_view name) const;

        /// @brief パース済みのヘッダインデックスにテンソル @p name が存在する場合、その宣言済み dtype を返す。
        /// @param[in] name 検索するテンソルキー名。
        /// @return 見つかった場合は格納済みの TensorDtype、存在しない場合は std::nullopt。
        [[nodiscard]] std::optional<TensorDtype> dtype_of(std::string_view name) const;

        /// @brief シェイプ・アライメント・有限性を検証したうえで、マップ済みファイルへのゼロコピー F64 スパンを返す。
        /// @details テンソルの存在、TensorDtype::F64、完全なシェイプ一致、8 バイトポインタアライメント、
        /// および格納されたすべての double 要素の有限性を検証する。
        /// @param[in] name 取得するテンソルキー名。
        /// @param[in] expected_shape 期待されるテンソルの各次元サイズ。
        /// @return メモリマッピングに直接裏付けられた double 値の読み取り専用スパン、または GprError。
        /// @retval GprErrorCode::PersistFailed テンソルが欠落、不一致、アライメント違反、または非有限値を含む場合。
        [[nodiscard]] std::expected<std::span<const double>, GprError> read_f64(
            std::string_view name, std::span<const std::size_t> expected_shape
        ) const;

        /// @brief シェイプ・アライメント・有限性を検証したうえで、マップ済みファイルへのゼロコピー F32 スパンを返す。
        /// @details テンソルの存在、TensorDtype::F32、完全なシェイプ一致、4 バイトポインタアライメント、
        /// および格納されたすべての float 要素の有限性を検証する。
        /// @param[in] name 取得するテンソルキー名。
        /// @param[in] expected_shape 期待されるテンソルの各次元サイズ。
        /// @return メモリマッピングに直接裏付けられた float 値の読み取り専用スパン、または GprError。
        /// @retval GprErrorCode::PersistFailed テンソルが欠落、不一致、アライメント違反、または非有限値を含む場合。
        [[nodiscard]] std::expected<std::span<const float>, GprError> read_f32(
            std::string_view name, std::span<const std::size_t> expected_shape
        ) const;

    private:
        /// @brief すべてのテンソルスパンを有効に保ち続ける下層の読み取り専用メモリマップドファイル。
        MappedFile file_;
        /// @brief テンソルのバイナリペイロードが開始するバイトオフセット（8 + パディング済みヘッダ長）。
        std::size_t data_base_offset_{0};
        /// @brief テンソル名から検証済み TensorRecord メタデータへのマップ。
        std::unordered_map<std::string, TensorRecord> records_;
        /// @brief `__metadata__["cxxgpr.save_id"]` からパースされた省略可能なペアリング識別子。
        std::optional<std::string> save_id_;
    };

    /// @brief 8 バイトアライメントされた JSON ヘッダと 8 バイトアライメントされたテンソルペイロードで Safetensors ファイルを書き出す。
    /// @details ゼロコピー mmap アクセスに適するよう、格納されるすべてのテンソルが 8 バイト境界から開始されるように
    /// JSON ヘッダを ASCII スペースでパディングし、テンソル間の隙間をゼロバイトで埋める。
    /// @param[in] path 出力先パス（通常はアトミックリネーム前の一時ステージングファイル）。
    /// @param[in] tensors シリアライズ対象のテンソル記述子と生バイトスパンの列。
    /// @param[in] save_id `__metadata__["cxxgpr.save_id"]` に書き込む省略可能なペアリング識別子。
    /// @return 成功時は空の expected、ストリーム書き込み失敗時は PersistFailed(Io)。
    /// @retval GprErrorCode::PersistFailed Safetensors ファイルのオープンまたは書き込みに失敗した場合。
    [[nodiscard]] std::expected<void, GprError> write_safetensors_file(
        const std::filesystem::path& path,
        std::span<const TensorWriteView> tensors,
        std::optional<std::string_view> save_id = std::nullopt
    );

}  // namespace cxxgpr::persist::detail
