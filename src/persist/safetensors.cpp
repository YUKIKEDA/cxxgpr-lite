// SPDX-License-Identifier: Apache-2.0
/// @file safetensors.cpp
/// @brief 読み取り専用メモリマップド Safetensors リーダーおよびアライメント済みバイナリライターの実装。
/// @details プラットフォーム固有のファイルマッピング（Win32 CreateFileMappingW / POSIX mmap）、
/// 厳格なヘッダアライメントと境界検証、有限 F64/F32 テンソルビュー、および 8 バイトアライメント済み
/// Safetensors ファイル出力を実装する。

#include "safetensors.hpp"

#include "cxxgpr/core/checked.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

#include "json_depth.hpp"
#include "persist/save_id.hpp"

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace cxxgpr::persist::detail
{
    namespace
    {

        static_assert(
            std::endian::native == std::endian::little, "safetensors persistence requires little-endian byte order"
        );

        /// @brief v を最も近い 8 バイト境界へ切り上げる。
        /// @param[in] v 入力のバイトサイズまたはオフセット。
        /// @return v 以上の最小の 8 の倍数。
        [[nodiscard]] constexpr std::size_t align_up_8(std::size_t v) noexcept
        {
            return (v + 7U) & ~std::size_t{7U};
        }

        /// @brief TensorDtype の 1 要素あたりのバイト幅を返す。
        /// @param[in] dt テンソルスカラー型タグ。
        /// @return F64 なら 8、F32 なら 4。
        [[nodiscard]] constexpr std::size_t dtype_size(TensorDtype dt) noexcept
        {
            return (dt == TensorDtype::F64) ? sizeof(double) : sizeof(float);
        }

        /// @brief TensorDtype を正規の Safetensors JSON dtype 文字列へ変換する。
        /// @param[in] dt テンソルスカラー型タグ。
        /// @return "F64" または "F32" の文字列ビュー。
        [[nodiscard]] std::string_view dtype_name(TensorDtype dt) noexcept
        {
            return (dt == TensorDtype::F64) ? "F64" : "F32";
        }

    }  // namespace

    /// @brief 移動元のハンドルとポインタをクリアしながら MappedFile をムーブ構築する。
    /// @param[in] other ハンドルが移譲・リセットされる移動元の MappedFile。
    MappedFile::MappedFile(MappedFile&& other) noexcept :
        data_(std::exchange(other.data_, nullptr)),
        size_(std::exchange(other.size_, 0U))
#ifdef _WIN32
        ,
        file_handle_(std::exchange(other.file_handle_, nullptr)),
        mapping_handle_(std::exchange(other.mapping_handle_, nullptr))
#else
        ,
        fd_(std::exchange(other.fd_, -1))
#endif
    {
    }

    /// @brief 既存のマッピングを解放した後に MappedFile をムーブ代入する。
    /// @param[in] other ハンドルが移譲・リセットされる移動元の MappedFile。
    /// @return この MappedFile への参照。
    MappedFile& MappedFile::operator=(MappedFile&& other) noexcept
    {
        if (this != &other)
        {
            // other から所有権を受け取る前に、現在マップ中のビューと OS ハンドルを解放する。
            close();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0U);
#ifdef _WIN32
            file_handle_ = std::exchange(other.file_handle_, nullptr);
            mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
#else
            fd_ = std::exchange(other.fd_, -1);
#endif
        }
        return *this;
    }

    /// @brief 読み取り専用メモリビューをアンマップし、下層の OS ハンドルを閉じる。
    MappedFile::~MappedFile()
    {
        close();
    }

    /// @brief 有効な OS メモリマッピングを解放し、ファイルハンドルまたは記述子を閉じる。
    void MappedFile::close() noexcept
    {
        // まずビューをアンマップし、続いて取得とは逆順でマッピングハンドルとファイルハンドルを閉じる。
#ifdef _WIN32
        if (data_ != nullptr)
        {
            UnmapViewOfFile(data_);
            data_ = nullptr;
        }
        if (mapping_handle_ != nullptr)
        {
            CloseHandle(static_cast<HANDLE>(mapping_handle_));
            mapping_handle_ = nullptr;
        }
        if (file_handle_ != nullptr)
        {
            CloseHandle(static_cast<HANDLE>(file_handle_));
            file_handle_ = nullptr;
        }
#else
        if (data_ != nullptr && size_ > 0U)
        {
            munmap(const_cast<std::byte*>(data_), size_);
            data_ = nullptr;
        }
        if (fd_ >= 0)
        {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        size_ = 0U;
    }

    /// @brief path を読み取り専用で開き、ファイル全体をプロセスメモリへマップする。
    /// @details Windows では Win32 CreateFileW / CreateFileMappingW / MapViewOfFile、Unix 系では POSIX
    /// open / fstat / mmap(PROT_READ, MAP_PRIVATE) を使用する。8 バイト未満のファイルは拒否する。
    /// @param[in] path model.safetensors のファイルシステムパス。
    /// @return 読み取り専用メモリマッピングを所有する MappedFile。失敗時は PersistFailed(Io/Tensor)。
    /// @retval GprErrorCode::PersistFailed オープン、stat、サイズ検査、またはマッピングに失敗した場合。
    std::expected<MappedFile, GprError> MappedFile::open_read(const std::filesystem::path& path)
    {
        MappedFile out;
#ifdef _WIN32
        // Windows で共有読み取り専用ファイルハンドルを開き、PAGE_READONLY ファイルマッピングを確立する。
        const std::wstring wpath = path.wstring();
        HANDLE fh = CreateFileW(
            wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr
        );
        if (fh == INVALID_HANDLE_VALUE)
        {
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Io, "failed to open safetensors file"));
        }
        LARGE_INTEGER file_size{};
        if (GetFileSizeEx(fh, &file_size) == 0 || file_size.QuadPart < 8)
        {
            CloseHandle(fh);
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Tensor, "safetensors file is too small"));
        }
        HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0U, 0U, nullptr);
        if (mh == nullptr)
        {
            CloseHandle(fh);
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Io, "CreateFileMappingW failed"));
        }
        const void* view = MapViewOfFile(mh, FILE_MAP_READ, 0U, 0U, 0U);
        if (view == nullptr)
        {
            CloseHandle(mh);
            CloseHandle(fh);
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Io, "MapViewOfFile failed"));
        }
        out.file_handle_ = fh;
        out.mapping_handle_ = mh;
        out.data_ = static_cast<const std::byte*>(view);
        out.size_ = static_cast<std::size_t>(file_size.QuadPart);
#else
        // POSIX プラットフォームで読み取り専用記述子を開き、ファイルを読み取り専用プライベートマップする。
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0)
        {
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Io, "failed to open safetensors file"));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 8)
        {
            ::close(fd);
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Tensor, "safetensors file is too small"));
        }
        const auto fsize = static_cast<std::size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED)
        {
            ::close(fd);
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Io, "mmap failed"));
        }
        out.fd_ = fd;
        out.data_ = static_cast<const std::byte*>(mapped);
        out.size_ = fsize;
#endif
        return out;
    }

    /// @brief Safetensors ファイルをマップおよび検証し、すべての F64/F32 テンソルレコードを索引化する。
    /// @details 8 バイトヘッダサイズプレフィックス、data_base の 8 バイトアライメント、MAX_JSON_NESTING_DEPTH による
    /// JSON ネスト深度、オーバーフロー検査付きシェイプ積、および data_offsets の境界・アライメントを検証する。
    /// @param[in] path model.safetensors のファイルシステムパス。
    /// @return MappedSafetensors への共有ハンドル。I/O・ヘッダ・境界エラー時は GprError。
    /// @retval GprErrorCode::PersistFailed ヘッダサイズ、アライメント、JSON、dtype、またはオフセットが不正な場合。
    /// @retval GprErrorCode::SizeOverflow テンソルシェイプの要素積またはバイトサイズが std::size_t をオーバーフローした場合。
    std::expected<std::shared_ptr<const MappedSafetensors>, GprError> MappedSafetensors::open(
        const std::filesystem::path& path
    )
    {
        auto file = MappedFile::open_read(path);
        if (!file.has_value())
        {
            return std::unexpected(std::move(file).error());
        }
        if (file->size() < 8U)
        {
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Tensor, "safetensors header truncated"));
        }

        // リトルエンディアンの uint64 ヘッダバイト長を読み込み、データセクションの 8 バイトアライメントを検証する。
        std::uint64_t header_len_u64 = 0U;
        std::memcpy(&header_len_u64, file->data(), sizeof(std::uint64_t));
        if (header_len_u64 > file->size() - 8U)
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "safetensors header length exceeds file size")
            );
        }
        const auto header_len = static_cast<std::size_t>(header_len_u64);
        const std::size_t data_base = 8U + header_len;
        if ((data_base % 8U) != 0U)
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "safetensors data section is not 8-byte aligned")
            );
        }

        // nlohmann::json::parse を呼び出す前に過剰にネストされたヘッダ JSON を防ぐ。
        const std::string_view header_sv(reinterpret_cast<const char*>(file->data() + 8U), header_len);
        if (auto depth_ok = check_json_max_depth(header_sv, MAX_JSON_NESTING_DEPTH, PersistErrorKind::Tensor);
            !depth_ok.has_value())
        {
            return std::unexpected(std::move(depth_ok).error());
        }
        nlohmann::json header_json;
        try
        {
            header_json = nlohmann::json::parse(header_sv);
        }
        catch (const nlohmann::json::exception&)
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "invalid JSON in safetensors header")
            );
        }
        if (!header_json.is_object())
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "safetensors header must be a JSON object")
            );
        }

        const std::size_t data_section_bytes = file->size() - data_base;
        std::unordered_map<std::string, TensorRecord> records;
        std::optional<std::string> parsed_save_id;

        // すべてのテンソル記述子エントリについて dtype、オーバーフロー安全なシェイプ、アライメント、およびバイト境界を検証する。
        for (const auto& [name, meta] : header_json.items())
        {
            if (name == "__metadata__")
            {
                if (!meta.is_object())
                {
                    return std::unexpected(
                        GprError::persist_failed(PersistErrorKind::Tensor, "safetensors __metadata__ must be an object")
                    );
                }
                for (const auto& [mk, mv] : meta.items())
                {
                    if (!mv.is_string())
                    {
                        return std::unexpected(
                            GprError::persist_failed(
                                PersistErrorKind::Tensor, "safetensors __metadata__ entries must all be strings"
                            )
                        );
                    }
                    if (mk == "cxxgpr.save_id")
                    {
                        const auto& sid = mv.get_ref<const std::string&>();
                        if (!is_valid_save_id(sid))
                        {
                            return std::unexpected(
                                GprError::persist_failed(
                                    PersistErrorKind::Tensor,
                                    "cxxgpr.save_id in model.safetensors must be 32 lowercase hexadecimal digits"
                                )
                            );
                        }
                        parsed_save_id = sid;
                    }
                }
                continue;
            }
            if (!meta.is_object() || !meta.contains("dtype") || !meta.contains("shape")
                || !meta.contains("data_offsets"))
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Tensor, "missing required tensor metadata fields")
                );
            }
            if (!meta["dtype"].is_string() || !meta["shape"].is_array() || !meta["data_offsets"].is_array()
                || meta["data_offsets"].size() != 2U)
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Tensor, "invalid tensor metadata types")
                );
            }

            TensorRecord rec;
            const std::string dt_str = meta["dtype"].get<std::string>();
            if (dt_str == "F64")
            {
                rec.dtype = TensorDtype::F64;
            }
            else if (dt_str == "F32")
            {
                rec.dtype = TensorDtype::F32;
            }
            else
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Tensor, "unsupported safetensors dtype")
                );
            }

            std::size_t elem_count = 1U;
            for (const auto& dim_val : meta["shape"])
            {
                if (!dim_val.is_number_unsigned())
                {
                    return std::unexpected(
                        GprError::persist_failed(
                            PersistErrorKind::Tensor, "tensor shape entries must be unsigned integers"
                        )
                    );
                }
                const auto dim_sz = dim_val.get<std::size_t>();
                auto prod = checked_mul(elem_count, dim_sz);
                if (!prod.has_value())
                {
                    return std::unexpected(std::move(prod).error());
                }
                elem_count = *prod;
                rec.shape.push_back(dim_sz);
            }

            const auto& off = meta["data_offsets"];
            if (!off[0].is_number_unsigned() || !off[1].is_number_unsigned())
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Tensor, "data_offsets must be unsigned integers")
                );
            }
            const auto off_begin = off[0].get<std::size_t>();
            const auto off_end = off[1].get<std::size_t>();
            if (off_end < off_begin || off_end > data_section_bytes)
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Tensor, "tensor data_offsets out of bounds")
                );
            }
            // mmap によるゼロコピー F64 読み取りを有効にするため、すべてのテンソル開始オフセットに 8 バイトアライメントを強制する。
            if (((data_base + off_begin) % 8U) != 0U)
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Tensor, "tensor data is not 8-byte aligned")
                );
            }
            auto expected_bytes = checked_mul(elem_count, dtype_size(rec.dtype));
            if (!expected_bytes.has_value() || (off_end - off_begin) != *expected_bytes)
            {
                return std::unexpected(
                    GprError::persist_failed(
                        PersistErrorKind::Tensor, "tensor byte length does not match shape and dtype"
                    )
                );
            }
            rec.byte_offset = off_begin;
            rec.byte_length = off_end - off_begin;
            records.emplace(name, std::move(rec));
        }

        auto result = std::make_shared<MappedSafetensors>();
        result->file_ = std::move(*file);
        result->data_base_offset_ = data_base;
        result->records_ = std::move(records);
        result->save_id_ = std::move(parsed_save_id);
        return result;
    }

    /// @brief Safetensors ヘッダインデックスに name という名前のテンソルが存在するかを判定する。
    /// @param[in] name 問い合わせるテンソルキー名。
    /// @return records_ に name が存在する場合は true。
    bool MappedSafetensors::contains(std::string_view name) const
    {
        return records_.contains(std::string(name));
    }

    /// @brief Safetensors インデックスにテンソル @p name が存在する場合、その宣言済み dtype を返す。
    /// @param[in] name 問い合わせるテンソルキー名。
    /// @return 宣言済みの TensorDtype、存在しない場合は std::nullopt。
    std::optional<TensorDtype> MappedSafetensors::dtype_of(std::string_view name) const
    {
        const auto it = records_.find(std::string(name));
        if (it == records_.end())
        {
            return std::nullopt;
        }
        return it->second.dtype;
    }

    /// @brief マップ済みメモリを直接参照する検証済みのゼロコピー F64 スパンを返す。
    /// @details テンソルの存在、dtype F64、シェイプ一致、8 バイトアライメント、および全要素の有限性を検査する。
    /// @param[in] name 検索するテンソルキー名。
    /// @param[in] expected_shape 期待されるテンソルの各次元サイズ。
    /// @return mmap ビューに裏付けられた double 値の読み取り専用スパン、または PersistFailed(Tensor)。
    /// @retval GprErrorCode::PersistFailed テンソルが欠落、不一致、アライメント違反、または NaN/Inf を含む場合。
    std::expected<std::span<const double>, GprError> MappedSafetensors::read_f64(
        std::string_view name, std::span<const std::size_t> expected_shape
    ) const
    {
        const auto it = records_.find(std::string(name));
        if (it == records_.end())
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "missing tensor in model.safetensors")
            );
        }
        const TensorRecord& rec = it->second;
        if (rec.dtype != TensorDtype::F64)
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "tensor dtype mismatch (expected F64)")
            );
        }
        if (!std::ranges::equal(rec.shape, expected_shape))
        {
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Tensor, "tensor shape mismatch"));
        }
        // 型付き std::span<const double> ビューを作成する前に実行時ポインタアライメントを検証する。
        const std::byte* ptr = file_.data() + data_base_offset_ + rec.byte_offset;
        if ((reinterpret_cast<std::uintptr_t>(ptr) % alignof(double)) != 0U)
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "F64 tensor pointer is not 8-byte aligned")
            );
        }
        const auto count = rec.byte_length / sizeof(double);
        const std::span<const double> view(reinterpret_cast<const double*>(ptr), count);
        // ゼロコピービューを推論ルーチンへ公開する前に NaN または +/-Inf スカラーを拒否する。
        for (const double v : view)
        {
            if (!std::isfinite(v))
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Tensor, "non-finite value in F64 tensor")
                );
            }
        }
        return view;
    }

    /// @brief マップ済みメモリを直接参照する検証済みのゼロコピー F32 スパンを返す。
    /// @details テンソルの存在、dtype F32、シェイプ一致、4 バイトアライメント、および全要素の有限性を検査する。
    /// @param[in] name 検索するテンソルキー名。
    /// @param[in] expected_shape 期待されるテンソルの各次元サイズ。
    /// @return mmap ビューに裏付けられた float 値の読み取り専用スパン、または PersistFailed(Tensor)。
    /// @retval GprErrorCode::PersistFailed テンソルが欠落、不一致、アライメント違反、または NaN/Inf を含む場合。
    std::expected<std::span<const float>, GprError> MappedSafetensors::read_f32(
        std::string_view name, std::span<const std::size_t> expected_shape
    ) const
    {
        const auto it = records_.find(std::string(name));
        if (it == records_.end())
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "missing tensor in model.safetensors")
            );
        }
        const TensorRecord& rec = it->second;
        if (rec.dtype != TensorDtype::F32)
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "tensor dtype mismatch (expected F32)")
            );
        }
        if (!std::ranges::equal(rec.shape, expected_shape))
        {
            return std::unexpected(GprError::persist_failed(PersistErrorKind::Tensor, "tensor shape mismatch"));
        }
        // 型付き std::span<const float> ビューを作成する前に実行時ポインタアライメントを検証する。
        const std::byte* ptr = file_.data() + data_base_offset_ + rec.byte_offset;
        if ((reinterpret_cast<std::uintptr_t>(ptr) % alignof(float)) != 0U)
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Tensor, "F32 tensor pointer is not aligned")
            );
        }
        const auto count = rec.byte_length / sizeof(float);
        const std::span<const float> view(reinterpret_cast<const float*>(ptr), count);
        for (const float v : view)
        {
            if (!std::isfinite(v))
            {
                return std::unexpected(
                    GprError::persist_failed(PersistErrorKind::Tensor, "non-finite value in F32 tensor")
                );
            }
        }
        return view;
    }

    /// @brief テンソル列を 8 バイトアライメントされた Safetensors バイナリファイルへシリアライズする。
    /// @details 8 バイトアライメントされたデータオフセットを計算し、data_base が 8 の倍数になるよう JSON ヘッダを
    /// スペースでパディングして、uint64 ヘッダ長プレフィックスとヘッダ JSON を書き込み、各テンソルペイロードを
    /// ゼロバイトのアライメントパディングに続けて書き込む。
    /// @param[in] path 出力先のバイナリファイルパス。
    /// @param[in] tensors 書き込むテンソル記述子とリトルエンディアンバイトスパン。
    /// @param[in] save_id `__metadata__["cxxgpr.save_id"]` に書き込む省略可能なペアリング識別子。
    /// @return 成功時は空の expected、ストリームのオープンまたは書き込み失敗時は PersistFailed(Io)。
    /// @retval GprErrorCode::PersistFailed path のオープン、書き込み、またはフラッシュに失敗した場合。
    std::expected<void, GprError> write_safetensors_file(
        const std::filesystem::path& path,
        std::span<const TensorWriteView> tensors,
        std::optional<std::string_view> save_id
    )
    {
        // すべてのテンソルに対して 8 バイトアライメント済みオフセットを計画し、JSON ヘッダマップを構築する。
        nlohmann::json header = nlohmann::json::object();
        if (save_id.has_value())
        {
            header["__metadata__"] = nlohmann::json{
                {"cxxgpr.save_id", std::string(*save_id)}
            };
        }
        std::size_t cursor = 0U;
        std::vector<std::pair<std::size_t, std::size_t>> offsets;
        offsets.reserve(tensors.size());

        for (const auto& t : tensors)
        {
            const std::size_t begin = align_up_8(cursor);
            const std::size_t end = begin + t.bytes.size();
            offsets.emplace_back(begin, end);
            cursor = end;

            nlohmann::json meta;
            meta["dtype"] = dtype_name(t.dtype);
            meta["shape"] = t.shape;
            meta["data_offsets"] = nlohmann::json::array({begin, end});
            header[std::string(t.name)] = std::move(meta);
        }

        // (8 + header_len) を 8 バイトアライメントに保つため、JSON ヘッダ文字列をスペースでパディングする。
        std::string header_str = header.dump();
        const std::size_t padded_header_len = align_up_8(header_str.size());
        header_str.append(padded_header_len - header_str.size(), ' ');
        const auto header_len_u64 = static_cast<std::uint64_t>(header_str.size());

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs)
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Io, "failed to open temporary safetensors file for writing")
            );
        }
        ofs.write(reinterpret_cast<const char*>(&header_len_u64), sizeof(header_len_u64));
        ofs.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));

        // 各エントリについてアライメント用のゼロパディングに続けて生のテンソルバイト列を出力する。
        std::size_t written = 0U;
        static constexpr std::array<char, 8> k_zero_pad{};
        for (std::size_t idx = 0; idx < tensors.size(); ++idx)
        {
            const std::size_t pad = offsets[idx].first - written;
            if (pad > 0U)
            {
                ofs.write(k_zero_pad.data(), static_cast<std::streamsize>(pad));
                written += pad;
            }
            const auto& bytes = tensors[idx].bytes;
            if (!bytes.empty())
            {
                ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                written += bytes.size();
            }
        }
        ofs.flush();
        if (!ofs)
        {
            return std::unexpected(
                GprError::persist_failed(PersistErrorKind::Io, "failed while writing safetensors file")
            );
        }
        return {};
    }

}  // namespace cxxgpr::persist::detail
