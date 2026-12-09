// SPDX-License-Identifier: Apache-2.0
/// @file compiled.hpp
/// @brief Execution-layer compiled kernel evaluator and pre-allocated intermediate buffers.
/// @details Declares NestedBuffers<T> for zero-allocation tree evaluation and CompiledKernel<T>,
/// which associatively flattens KernelSpec trees, caches ARD lengthscales, supports Accurate and
/// FastApprox exponential backends, consumes DistanceCache<T>, and computes single-pass weighted
/// gradients for marginal likelihood optimization.
#pragma once

#include "cxxgpr/core/error.hpp"
#include "cxxgpr/core/interval.hpp"
#include "cxxgpr/core/views.hpp"
#include "cxxgpr/kernel/distance_cache.hpp"
#include "cxxgpr/kernel/exp.hpp"
#include "cxxgpr/kernel/spec.hpp"
#include "cxxgpr/precision/policy.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

/// @brief Root namespace of the cxxgpr Gaussian Process Regression library.
namespace cxxgpr
{

    /// @brief Pre-allocated nested intermediate matrix buffers for zero-allocation tree evaluation.
    /// @details Allocates one contiguous column-major block holding depth matrices of shape rows x cols
    /// so recursive sum/product evaluations obtain non-aliasing scratch matrices via level().
    /// @tparam T Kernel evaluation scalar type (double or float).
    template <KernelScalarConcept T> class NestedBuffers
    {
    public:
        /// @brief Constructs empty nested buffers with zero capacity.
        /// @details Depth, rows, and cols are initialized to 0 until resize() is called.
        NestedBuffers() noexcept = default;

        /// @brief Constructs depth contiguous column-major buffers of shape rows x cols.
        /// @details Allocates depth * rows * cols elements upfront in a single contiguous vector.
        /// @param[in] depth Number of nested intermediate matrix levels.
        /// @param[in] rows Row capacity of each level matrix.
        /// @param[in] cols Column capacity of each level matrix.
        NestedBuffers(std::size_t depth, std::size_t rows, std::size_t cols);

        /// @brief Resizes buffers to hold depth matrices of shape rows x cols.
        /// @details Grows or reuses existing contiguous storage without shrinking allocation if capacity suffices.
        /// @param[in] depth Required number of nested buffer levels.
        /// @param[in] rows Required row capacity per level matrix.
        /// @param[in] cols Required column capacity per level matrix.
        void resize(std::size_t depth, std::size_t rows, std::size_t cols);

        /// @brief Returns the number of nested buffer levels.
        /// @details Indicates the maximum recursion depth index + 1 available via level().
        /// @return Allocated buffer level count.
        [[nodiscard]] std::size_t depth() const noexcept { return depth_; }

        /// @brief Returns the row capacity of each buffer.
        /// @details Every matrix view returned by level() must satisfy rows <= this capacity.
        /// @return Maximum row count per buffer level.
        [[nodiscard]] std::size_t rows() const noexcept { return rows_; }

        /// @brief Returns the column capacity of each buffer.
        /// @details Every matrix view returned by level() must satisfy cols <= this capacity.
        /// @return Maximum column count per buffer level.
        [[nodiscard]] std::size_t cols() const noexcept { return cols_; }

        /// @brief Returns a mutable view into buffer level index with shape rows x cols.
        /// @details Produces a tightly packed column-major MatrixMut<T> over storage slice index.
        /// @param[in] index Zero-based buffer level index in [0, depth()).
        /// @param[in] rows Logical row count for the returned matrix view.
        /// @param[in] cols Logical column count for the returned matrix view.
        /// @return Mutable column-major view of shape rows x cols backed by level index.
        [[nodiscard]] MatrixMut<T> level(std::size_t index, std::size_t rows, std::size_t cols);

        /// @brief Reconfigures normal lower RFP buffer dimensions and grows backing storage monotonically if needed.
        /// @details Stores `depth` buffers of `rfp_size(order)` scalars for normal lower RFP evaluation and
        /// contractions, retaining capacity across smaller subproblems.
        /// @param[in] depth Number of RFP buffer levels.
        /// @param[in] order Matrix order `n` per RFP buffer level.
        void resize_rfp(std::size_t depth, std::size_t order);

        /// @brief Returns the configured number of RFP buffer levels.
        /// @details Indicates the maximum recursion depth index + 1 available via rfp_level().
        /// @return Active RFP buffer level capacity.
        [[nodiscard]] std::size_t rfp_depth() const noexcept { return rfp_depth_; }

        /// @brief Returns the per-level scalar stride `rfp_size(order)` of RFP storage.
        /// @details Equals `order * (order + 1) / 2` from the most recent resize_rfp() call.
        /// @return Per-level RFP element stride.
        [[nodiscard]] std::size_t rfp_stride() const noexcept { return rfp_stride_; }

        /// @brief Returns a mutable normal lower RFP view into RFP buffer level `index`.
        /// @details Indexes into contiguous RFP backing storage at `index * rfp_stride()` with order `order`.
        /// @param[in] index Zero-based RFP buffer level index (`< rfp_depth()`).
        /// @param[in] order Matrix order of the returned view (`rfp_size(order) <= rfp_stride()`).
        /// @return Mutable normal lower RFP view backed by level `index`.
        [[nodiscard]] RfpMut<T> rfp_level(std::size_t index, std::size_t order);

    private:
        /// @brief Number of pre-allocated matrix levels.
        std::size_t depth_ = 0;
        /// @brief Row stride and capacity of each buffer level.
        std::size_t rows_ = 0;
        /// @brief Column capacity of each buffer level.
        std::size_t cols_ = 0;
        /// @brief Contiguous backing storage of length depth_ * rows_ * cols_.
        std::vector<T> storage_;
        /// @brief Number of configured RFP buffer levels.
        std::size_t rfp_depth_ = 0;
        /// @brief Scalar stride `rfp_size(order)` between adjacent RFP buffer levels.
        std::size_t rfp_stride_ = 0;
        /// @brief Contiguous RFP backing storage of length `rfp_depth_ * rfp_stride_`.
        std::vector<T> rfp_storage_;
    };

    /// @brief Flattened execution-layer kernel tree dispatching statically over built-in leaves.
    /// @details Compiles a double-precision KernelSpec into an associatively flattened sum/product
    /// execution tree specialized on scalar type T, providing zero-allocation hot-path Gram,
    /// cross-covariance, derivative, Hessian, and weighted-gradient operations.
    /// @tparam T Kernel evaluation scalar type (double or float).
    template <KernelScalarConcept T> class CompiledKernel
    {
    public:
        /// @brief Compiles a KernelSpec into a flattened CompiledKernel<T>.
        /// @details Flattens nested sums and products associatively, caches ARD lengthscales, and
        /// precomputes parameter-to-leaf bindings and required nested buffer depth.
        /// @param[in] spec Source declaration-layer kernel expression tree.
        /// @return Compiled execution-layer kernel ready for Gram and derivative evaluation.
        [[nodiscard]] static CompiledKernel<T> from_spec(const KernelSpec& spec);

        /// @brief Copy-constructs a compiled kernel with independent mutable leaf state.
        /// @details Deep-copies the internal execution tree and cloned CustomKernel leaves.
        /// @param[in] other CompiledKernel instance to copy.
        CompiledKernel(const CompiledKernel& other);

        /// @brief Copy-assigns a compiled kernel with independent mutable leaf state.
        /// @details Deep-copies the internal execution tree when self-assignment does not occur.
        /// @param[in] other CompiledKernel instance to copy.
        /// @return Reference to this CompiledKernel.
        CompiledKernel& operator=(const CompiledKernel& other);

        /// @brief Move-constructs a compiled kernel.
        /// @details Transfers ownership of the internal compiled implementation pointer.
        /// @param[in] other CompiledKernel instance to move from.
        CompiledKernel(CompiledKernel&& other) noexcept;

        /// @brief Move-assigns a compiled kernel.
        /// @details Transfers ownership of the internal compiled implementation pointer.
        /// @param[in] other CompiledKernel instance to move from.
        /// @return Reference to this CompiledKernel.
        CompiledKernel& operator=(CompiledKernel&& other) noexcept;

        /// @brief Destroys the compiled kernel and releases its internal implementation.
        /// @details Frees the Pimpl implementation out of line where Impl is complete.
        ~CompiledKernel();

        /// @brief Returns the total number of log-space hyperparameters.
        /// @details Matches the size of parameter_bindings() and expected spans for get_params/set_params.
        /// @return Total number of hyperparameters across all leaves.
        [[nodiscard]] std::size_t num_params() const noexcept;

        /// @brief Returns the number of leaf nodes in depth-first left-to-right order.
        /// @details Equals the required length of leaf_grams passed to combine_from_leaf_grams().
        /// @return Number of leaves in the flattened tree.
        [[nodiscard]] std::size_t num_leaves() const noexcept;

        /// @brief Returns the input coordinate mode required by the compiled tree.
        /// @details Indicates whether squared distances, point coordinates, or both are supported.
        /// @return Aggregate CoordMode of the compiled kernel tree.
        [[nodiscard]] CoordMode coord_mode() const noexcept;

        /// @brief Returns the number of nested intermediate buffers required for tree evaluation.
        /// @details Matches the depth parameter passed to NestedBuffers<T> via make_nested_buffers().
        /// @return Required NestedBuffers depth.
        [[nodiscard]] std::size_t nested_depth() const noexcept;

        /// @brief Returns true if any leaf in the compiled tree reads squared-distance caches.
        /// @details Guides DistanceCache construction for isotropic distance and CustomKernel leaves.
        /// @return True when isotropic or custom distance leaves are present.
        [[nodiscard]] bool reads_distances() const noexcept;

        /// @brief Returns true if any leaf in the compiled tree reads packed ARD squared-difference caches.
        /// @details Guides DistanceCache construction for RbfArdKernel, MaternArdKernel, and
        /// RationalQuadraticArdKernel leaves.
        /// @return True when ARD leaves are present.
        [[nodiscard]] bool needs_ard_sq_diff() const noexcept;

        /// @brief Returns the number of ARD kernel leaves in the compiled tree.
        /// @return Count of RbfArdKernel, MaternArdKernel, and RationalQuadraticArdKernel leaves.
        [[nodiscard]] std::size_t ard_leaf_count() const noexcept;

        /// @brief Returns per-leaf ARD lengthscale counts in depth-first leaf order.
        /// @details Entry i equals the feature dimension count when leaf i is an ARD leaf, or 0 otherwise.
        /// @return Span of length num_leaves() giving ARD dimension counts per leaf.
        [[nodiscard]] std::span<const std::size_t> ard_dims_per_leaf() const noexcept;



        /// @brief Allocates NestedBuffers sized for this kernel and an output matrix of shape rows x cols.
        /// @details Allocates nested_depth() intermediate matrices of dimensions rows x cols.
        /// @param[in] rows Target matrix row count.
        /// @param[in] cols Target matrix column count.
        /// @return Pre-sized NestedBuffers<T> ready for zero-allocation kernel calls.
        [[nodiscard]] NestedBuffers<T> make_nested_buffers(std::size_t rows, std::size_t cols) const;


        /// @brief Allocates a reusable `NestedBuffers<T>` pool sized for normal lower RFP evaluation of order `order`.
        /// @details Sizes RFP storage to `nested_depth()` levels of `rfp_size(order)` scalars and reserves minimal
        /// dense scratch only when `has_custom_leaf()` is true.
        /// @param[in] order Matrix order `n`.
        /// @return Pre-sized `NestedBuffers<T>` instance for RFP calls.
        [[nodiscard]] NestedBuffers<T> make_rfp_nested_buffers(std::size_t order) const;

        /// @brief Writes flattened log-space hyperparameters into out.
        /// @details Traverses leaves in depth-first left-to-right order.
        /// @param[out] out Destination span of length num_params().
        /// @return Empty expected on success or GprError on span length mismatch.
        /// @retval GprErrorCode::LengthMismatch When out.size() != num_params().
        [[nodiscard]] std::expected<void, GprError> get_params(std::span<double> out) const;

        /// @brief Atomically updates all leaf parameters from log-space params.
        /// @details Validates every leaf slice into a staging copy and refreshes cached ARD lengthscales
        /// before committing; failed updates leave parameters unchanged.
        /// @param[in] params Input span of unconstrained log-space parameters of length num_params().
        /// @return Empty expected on success or GprError on count mismatch, non-finite input, or bound error.
        /// @retval GprErrorCode::LengthMismatch When params.size() != num_params().
        /// @retval GprErrorCode::NonFiniteInput When any parameter is NaN or infinite.
        /// @retval GprErrorCode::InvalidInterval When any exponentiated value exits its leaf interval.
        [[nodiscard]] std::expected<void, GprError> set_params(std::span<const double> params);

        /// @brief Writes flattened open intervals into out.
        /// @details Populates intervals in depth-first left-to-right parameter order.
        /// @param[out] out Destination span of length num_params().
        /// @return Empty expected on success or GprError on span length mismatch.
        /// @retval GprErrorCode::LengthMismatch When out.size() != num_params().
        [[nodiscard]] std::expected<void, GprError> bounds_into(std::span<Interval> out) const;

        /// @brief Returns flattened parameter-to-leaf bindings.
        /// @details Ordered identically to get_params() and set_params().
        /// @return Const reference to the vector of ParameterBinding descriptors.
        [[nodiscard]] const std::vector<ParameterBinding>& parameter_bindings() const noexcept;





        /// @brief Evaluates the cross-covariance matrix from rectangular squared distances using caller buffers.
        /// @details Requires coord_mode() to support distance matrices (CoordMode::Dist or Either).
        /// @param[in] dist Column-major n1 x n2 rectangular squared-distance matrix.
        /// @param[out] out Column-major n1 x n2 destination cross-covariance matrix.
        /// @param[in,out] scratch Non-aliasing n1 x n2 scratch matrix buffer.
        /// @param[in,out] nested Pre-allocated NestedBuffers with depth >= nested_depth() and shape >= n1 x n2.
        /// @return Empty expected on success or GprError on invalid inputs, buffers, or mode.
        /// @retval GprErrorCode::WorkspaceTooSmall When scratch or nested buffers are undersized.
        /// @retval GprErrorCode::InvalidConfig When scratch aliases out.
        /// @retval GprErrorCode::UnsupportedKernelOperation When the tree requires point coordinates.
        /// @retval GprErrorCode::EmptyInput When dist is empty.
        /// @retval GprErrorCode::LengthMismatch When out shape differs from dist.
        /// @retval GprErrorCode::NonFiniteInput When any entry of dist is non-finite.
        [[nodiscard]] std::expected<void, GprError> apply_cross(
            MatrixRef<T> dist, MatrixMut<T> out, MatrixMut<T> scratch, NestedBuffers<T>& nested
        ) const;

        /// @brief Evaluates the cross-covariance matrix from rectangular squared distances.
        /// @details Convenience overload allocating temporary NestedBuffers via make_nested_buffers().
        /// @param[in] dist Column-major n1 x n2 rectangular squared-distance matrix.
        /// @param[out] out Column-major n1 x n2 destination cross-covariance matrix.
        /// @param[in,out] scratch Non-aliasing n1 x n2 scratch matrix buffer.
        /// @return Empty expected on success or GprError on invalid inputs, buffers, or mode.
        /// @retval GprErrorCode::WorkspaceTooSmall When scratch is undersized.
        /// @retval GprErrorCode::InvalidConfig When scratch aliases out.
        /// @retval GprErrorCode::UnsupportedKernelOperation When the tree requires point coordinates.
        /// @retval GprErrorCode::EmptyInput When dist is empty.
        /// @retval GprErrorCode::LengthMismatch When out shape differs from dist.
        /// @retval GprErrorCode::NonFiniteInput When any entry of dist is non-finite.
        [[nodiscard]] std::expected<void, GprError> apply_cross(
            MatrixRef<T> dist, MatrixMut<T> out, MatrixMut<T> scratch
        ) const;

        /// @brief Evaluates the cross-covariance matrix from point coordinates x1 and x2 using caller buffers.
        /// @details Computes k(x1_i, x2_j) across all pairs for any built-in or CustomKernel tree.
        /// @param[in] x1 First input coordinate matrix of shape n1 x d in column-major order.
        /// @param[in] x2 Second input coordinate matrix of shape n2 x d in column-major order.
        /// @param[out] out Column-major n1 x n2 destination cross-covariance matrix.
        /// @param[in,out] scratch Non-aliasing n1 x n2 scratch matrix buffer.
        /// @param[in,out] nested Pre-allocated NestedBuffers with depth >= nested_depth() and shape >= n1 x n2.
        /// @return Empty expected on success or GprError on invalid inputs, dimensions, or buffers.
        /// @retval GprErrorCode::WorkspaceTooSmall When scratch or nested buffers are undersized.
        /// @retval GprErrorCode::InvalidConfig When scratch aliases out.
        /// @retval GprErrorCode::EmptyInput When x1 or x2 is empty.
        /// @retval GprErrorCode::LengthMismatch When out shape is not n1 x n2.
        /// @retval GprErrorCode::DimensionMismatch When x1.cols() != x2.cols() or disagrees with ARD dims.
        /// @retval GprErrorCode::NonFiniteInput When any entry of x1 or x2 is non-finite.
        [[nodiscard]] std::expected<void, GprError> apply_cross_points(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, MatrixMut<T> scratch, NestedBuffers<T>& nested
        ) const;

        /// @brief Evaluates the cross-covariance matrix from point coordinates x1 and x2.
        /// @details Convenience overload allocating temporary NestedBuffers via make_nested_buffers().
        /// @param[in] x1 First input coordinate matrix of shape n1 x d in column-major order.
        /// @param[in] x2 Second input coordinate matrix of shape n2 x d in column-major order.
        /// @param[out] out Column-major n1 x n2 destination cross-covariance matrix.
        /// @param[in,out] scratch Non-aliasing n1 x n2 scratch matrix buffer.
        /// @return Empty expected on success or GprError on invalid inputs, dimensions, or buffers.
        /// @retval GprErrorCode::WorkspaceTooSmall When scratch is undersized.
        /// @retval GprErrorCode::InvalidConfig When scratch aliases out.
        /// @retval GprErrorCode::EmptyInput When x1 or x2 is empty.
        /// @retval GprErrorCode::LengthMismatch When out shape is not n1 x n2.
        /// @retval GprErrorCode::DimensionMismatch When x1.cols() != x2.cols() or disagrees with ARD dims.
        /// @retval GprErrorCode::NonFiniteInput When any entry of x1 or x2 is non-finite.
        [[nodiscard]] std::expected<void, GprError> apply_cross_points(
            MatrixRef<T> x1, MatrixRef<T> x2, MatrixMut<T> out, MatrixMut<T> scratch
        ) const;

        /// @brief Fills the diagonal k(x_i, x_i) for points x using caller-provided scratch (zero alloc).
        /// @details Requires scratch length at least (nested_depth() + 1) * x.rows() for zero-allocation execution.
        /// @param[in] x Column-major n x d input coordinate matrix.
        /// @param[out] out Destination span of length n receiving k(x_i, x_i).
        /// @param[in,out] scratch Caller-supplied scratch span of length >= (nested_depth() + 1) * x.rows().
        /// @return Empty expected on success or GprError on invalid inputs, dimensions, or undersized scratch.
        /// @retval GprErrorCode::EmptyInput When x is empty.
        /// @retval GprErrorCode::LengthMismatch When out.size() != x.rows() or scratch is too small.
        /// @retval GprErrorCode::DimensionMismatch When x.cols() disagrees with an ARD leaf.
        /// @retval GprErrorCode::NonFiniteInput When any entry of x is non-finite.
        [[nodiscard]] std::expected<void, GprError> fill_diag(
            MatrixRef<T> x, std::span<T> out, std::span<T> scratch
        ) const;

        /// @brief Fills the diagonal k(x_i, x_i) for points x.
        /// @details Convenience overload allocating a temporary scratch vector before delegating to fill_diag().
        /// @param[in] x Column-major n x d input coordinate matrix.
        /// @param[out] out Destination span of length n receiving k(x_i, x_i).
        /// @return Empty expected on success or GprError on invalid inputs or dimensions.
        /// @retval GprErrorCode::EmptyInput When x is empty.
        /// @retval GprErrorCode::LengthMismatch When out.size() != x.rows().
        /// @retval GprErrorCode::DimensionMismatch When x.cols() disagrees with an ARD leaf.
        /// @retval GprErrorCode::NonFiniteInput When any entry of x is non-finite.
        [[nodiscard]] std::expected<void, GprError> fill_diag(MatrixRef<T> x, std::span<T> out) const;















        /// @brief Returns the leaf index in [0, num_leaves()) owning flattened parameter param_idx.
        /// @details Looks up bindings[param_idx].leaf_id after checking bounds.
        /// @param[in] param_idx Zero-based flattened hyperparameter index.
        /// @return Owning leaf index or GprError if param_idx is out of range.
        /// @retval GprErrorCode::IndexOutOfRange When param_idx >= num_params().
        [[nodiscard]] std::expected<std::size_t, GprError> leaf_index_for_param(std::size_t param_idx) const;













        /// @brief Evaluates the symmetric Gram matrix from squared distances directly into normal lower RFP storage.
        /// @details Uses caller-supplied RFP scratch and pre-allocated RFP nested buffers without full-matrix padding.
        /// @param[in] dist Column-major n x n squared-distance matrix.
        /// @param[out] out Normal lower RFP destination Gram matrix of order `n`.
        /// @param[in,out] scratch Non-aliasing RFP scratch view of order `n`.
        /// @param[in,out] nested Pre-allocated NestedBuffers sized via `resize_rfp(nested_depth(), n)`.
        /// @return Empty expected on success or GprError on invalid buffers, shapes, or kernel mode.
        [[nodiscard]] std::expected<void, GprError> apply(
            MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const;

        /// @brief Evaluates the symmetric Gram matrix from squared distances into RFP storage using temporary buffers.
        /// @details Convenience overload allocating temporary NestedBuffers via `make_rfp_nested_buffers()`.
        /// @param[in] dist Column-major n x n squared-distance matrix.
        /// @param[out] out Normal lower RFP destination Gram matrix of order `n`.
        /// @param[in,out] scratch Non-aliasing RFP scratch view of order `n`.
        /// @return Empty expected on success or GprError on invalid buffers, shapes, or kernel mode.
        [[nodiscard]] std::expected<void, GprError> apply(MatrixRef<T> dist, RfpMut<T> out, RfpMut<T> scratch) const;

        /// @brief Evaluates the square training Gram matrix from point coordinates directly into RFP storage.
        /// @details Validates inputs and evaluates the compiled kernel AST into normal lower RFP output.
        /// @param[in] x Column-major n x d training coordinate matrix.
        /// @param[out] out Normal lower RFP destination Gram matrix of order `n`.
        /// @param[in,out] scratch Non-aliasing RFP scratch view of order `n`.
        /// @param[in,out] nested Pre-allocated NestedBuffers sized via `resize_rfp(nested_depth(), n)`.
        /// @return Empty expected on success or GprError on invalid inputs or buffers.
        [[nodiscard]] std::expected<void, GprError> apply_points(
            MatrixRef<T> x, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const;

        /// @brief Evaluates the square training Gram matrix from points into RFP storage using temporary buffers.
        /// @details Convenience overload allocating temporary NestedBuffers via `make_rfp_nested_buffers()`.
        /// @param[in] x Column-major n x d training coordinate matrix.
        /// @param[out] out Normal lower RFP destination Gram matrix of order `n`.
        /// @param[in,out] scratch Non-aliasing RFP scratch view of order `n`.
        /// @return Empty expected on success or GprError on invalid inputs or buffers.
        [[nodiscard]] std::expected<void, GprError> apply_points(
            MatrixRef<T> x, RfpMut<T> out, RfpMut<T> scratch
        ) const;

        /// @brief Evaluates the training Gram matrix directly into RFP storage using precomputed `DistanceCache<T>`.
        /// @details Uses cached squared distances and packed ARD differences whenever populated in `cache`.
        /// @param[in] x Column-major n x d training coordinate matrix.
        /// @param[in] cache Precomputed DistanceCache matching `x` in shape and dimension.
        /// @param[out] out Normal lower RFP destination Gram matrix of order `n`.
        /// @param[in,out] scratch Non-aliasing RFP scratch view of order `n`.
        /// @param[in,out] nested Pre-allocated NestedBuffers sized via `resize_rfp(nested_depth(), n)`.
        /// @return Empty expected on success or GprError on invalid inputs, cache mismatch, or buffers.
        [[nodiscard]] std::expected<void, GprError> apply_cached(
            MatrixRef<T> x, const DistanceCache<T>& cache, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const;

        /// @brief Evaluates the cached training Gram matrix directly into RFP storage using temporary buffers.
        /// @details Convenience overload allocating temporary NestedBuffers via `make_rfp_nested_buffers()`.
        /// @param[in] x Column-major n x d training coordinate matrix.
        /// @param[in] cache Precomputed DistanceCache matching `x` in shape and dimension.
        /// @param[out] out Normal lower RFP destination Gram matrix of order `n`.
        /// @param[in,out] scratch Non-aliasing RFP scratch view of order `n`.
        /// @return Empty expected on success or GprError on invalid inputs, cache mismatch, or buffers.
        [[nodiscard]] std::expected<void, GprError> apply_cached(
            MatrixRef<T> x, const DistanceCache<T>& cache, RfpMut<T> out, RfpMut<T> scratch
        ) const;



        /// @brief Evaluates one compiled leaf incrementally directly into normal lower RFP storage.
        /// @details Maintains RFP-ordered ARD $s^2$ cache state when `cache` or uncached ARD incremental evaluation is
        /// active.
        /// @param[in] leaf_idx Zero-based leaf index in `[0, num_leaves())`.
        /// @param[in] x Column-major n x d training coordinate matrix.
        /// @param[in] cache Optional precomputed DistanceCache pointer, or `nullptr`.
        /// @param[out] out Normal lower RFP destination Gram matrix of order `n`.
        /// @param[in,out] nested Pre-allocated nested buffer pool.
        /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered $s^2$ buffer of length `rfp_size(n)`.
        /// @param[in,out] prev_ls Caller-owned lengthscale snapshot buffer.
        /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
        /// @param[in,out] inc_steps Consecutive incremental updates applied since last rebuild.
        /// @param[in] commit_s2 True to mutate `ard_s2_cache` / `prev_ls`; false for non-destructive trials.
        /// @return Empty expected on success or GprError on invalid index, inputs, or cache mismatch.
        [[nodiscard]] std::expected<void, GprError> apply_leaf_incremental(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            RfpMut<T> out,
            NestedBuffers<T>& nested,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps,
            bool commit_s2 = true
        ) const;

        /// @brief Commits accepted lengthscales of `leaf_idx` to an RFP-ordered `ard_s2_cache` baseline.
        /// @details No-op for non-ARD leaves.
        /// @param[in] leaf_idx Zero-based leaf index in `[0, num_leaves())`.
        /// @param[in] x Column-major n x d training coordinate matrix.
        /// @param[in] cache Optional precomputed DistanceCache pointer, or `nullptr`.
        /// @param[in,out] ard_s2_cache Caller-owned RFP-ordered $s^2$ buffer of length `rfp_size(n)`.
        /// @param[in,out] prev_ls Caller-owned lengthscale snapshot buffer.
        /// @param[in,out] s2_valid True while `ard_s2_cache` matches `prev_ls`.
        /// @param[in,out] inc_steps Consecutive incremental updates applied since last rebuild.
        /// @return Empty expected on success or GprError on invalid index, inputs, or cache mismatch.
        [[nodiscard]] std::expected<void, GprError> commit_leaf_ard_s2_rfp(
            std::size_t leaf_idx,
            MatrixRef<T> x,
            const DistanceCache<T>* cache,
            std::span<T> ard_s2_cache,
            std::span<double> prev_ls,
            bool& s2_valid,
            std::size_t& inc_steps
        ) const;

        /// @brief Combines precomputed per-leaf RFP Gram matrices into a composite normal lower RFP matrix.
        /// @details Walks the flattened AST and combines `leaf_grams[0..num_leaves()-1]` into `out`.
        /// @param[in] leaf_grams Span of precomputed RFP Gram views ordered by leaf index.
        /// @param[out] out Normal lower RFP destination composite Gram matrix of order `n`.
        /// @param[in,out] scratch Non-aliasing RFP scratch view of order `n`.
        /// @param[in,out] nested Pre-allocated RFP nested buffer pool.
        /// @return Empty expected on success or GprError on shape mismatch, aliasing, or undersized buffers.
        [[nodiscard]] std::expected<void, GprError> combine_from_leaf_grams(
            std::span<const RfpRef<T>> leaf_grams, RfpMut<T> out, RfpMut<T> scratch, NestedBuffers<T>& nested
        ) const;


    private:
        /// @brief Pimpl state storing flattened sum/product execution nodes, leaves, and bindings.
        struct Impl;

        /// @brief Private constructor taking ownership of a compiled Impl state.
        /// @details Invoked by CompiledKernel<T>::from_spec().
        /// @param[in] impl Heap-allocated compiled execution implementation.
        explicit CompiledKernel(std::unique_ptr<Impl> impl) noexcept;

        /// @brief Owning pointer to the compiled kernel implementation.
        std::unique_ptr<Impl> impl_;
    };

    extern template class NestedBuffers<double>;
    extern template class NestedBuffers<float>;
    extern template class CompiledKernel<double>;
    extern template class CompiledKernel<float>;

}  // namespace cxxgpr
