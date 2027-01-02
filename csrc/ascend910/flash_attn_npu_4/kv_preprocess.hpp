// Copyright (c) 2027, Minghua Shen.

#ifndef FLASH_ATTN_NPU_910_KV_PREPROCESS_HPP
#define FLASH_ATTN_NPU_910_KV_PREPROCESS_HPP

#ifdef __CCE__
#include "kernel_operator.h"
#include "tilingdata.h"
#else
#include <ATen/ATen.h>
#include <algorithm>
#include "acl/acl_rt.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#endif
#include "kernel_common.hpp"

namespace KVPreprocess {
constexpr uint32_t NZ_DIM_ALIGNMENT = 16;
constexpr uint32_t TILE_TOKENS = 64;

// A dense NZ block holds whole preprocessing tiles and spans at least one KV stack.
constexpr uint32_t NZ_BLOCK_TOKENS = 1024;

// Use the number of tokens stored in this NZ block as its pitch.
__aicore__ inline uint32_t NZBlockPitch(uint32_t blockStart, uint32_t totalTokens)
{
    const uint32_t left = totalTokens - blockStart;
    return left < NZ_BLOCK_TOKENS ? left : NZ_BLOCK_TOKENS;
}

__aicore__ inline int64_t PaddedHeadDim(int64_t dim)
{
    return (dim + NZ_DIM_ALIGNMENT - 1) / NZ_DIM_ALIGNMENT * NZ_DIM_ALIGNMENT;
}

// Align each NZ head base to 512 bytes while keeping the token stream contiguous.
constexpr uint64_t NZ_HEAD_ALIGNMENT = 512 / sizeof(uint16_t); // FP16/BF16 elements

__aicore__ inline uint64_t NZHeadStride(uint64_t tokens, uint64_t paddedHeadDim)
{
    return KernelCommon::AlignUp<uint64_t>(tokens * paddedHeadDim, NZ_HEAD_ALIGNMENT);
}

#ifndef __CCE__
// Count visible KV rows across complete Q tiles. Each TND sequence has its own causal diagonal.
inline int64_t VisibleRows(int64_t q, int64_t k, bool causal)
{
    constexpr int64_t qRows = KernelCommon::Q_TILE_CEIL;
    const int64_t tiles = q / qRows;
    if (!causal) {
        return tiles * k;
    }
    const int64_t last = k - q % qRows;
    if (last <= 0) {
        return 0;
    }
    const int64_t nonempty = (last + qRows - 1) / qRows;
    const int64_t count = tiles < nonempty ? tiles : nonempty;
    return count * (last - (count - 1) * (qRows / 2));
}

// Check whether KV tile reuse meets the required threshold.
// visible * group + k / 2 >= minimum * k
inline bool ReuseAtLeast(int64_t visible, int64_t k, int64_t group, int64_t minimum)
{
    return k > 0 && visible >= (minimum * k - k / 2 + group - 1) / group;
}

// Estimated KV scans per Q head = (lower bound + upper bound) / 2.
inline double EstimateTndScans(int64_t totalQ, int64_t totalK, int64_t batch, int64_t q, int64_t k, bool causal)
{
    if (q <= 0 || k <= 0 || totalQ <= 0 || totalK <= 0) {
        return 0;
    }
    constexpr int64_t tile = KernelCommon::Q_TILE_CEIL;
    const int64_t minQ = std::max<int64_t>(0, totalQ - (batch - 1) * q);
    const int64_t minK = std::max<int64_t>(0, totalK - (batch - 1) * k);
    double lower = minQ / tile;
    double upper = q / tile;
    if (causal) {
        // Estimate causal visibility at the lower and upper bounds on complete Q tiles.
        const int64_t worstQ = std::min(q, minQ / tile * tile + tile - 1);
        const int64_t bestQ = std::max(minQ, q / tile * tile);
        lower = minK ? static_cast<double>(VisibleRows(worstQ, minK, true)) / minK : 0;
        upper = static_cast<double>(VisibleRows(bestQ, k, true)) / k;
    }
    // Cap the scan estimate using the minimum number of KV tokens paired with nonempty Q sequences.
    const int64_t minActiveK = totalK - (batch - (totalQ + q - 1) / q) * k;
    if (minActiveK > 0) {
        upper = std::min(upper, static_cast<double>((totalQ / tile) * k) / minActiveK);
    }
    return (lower + upper) / 2;
}

// Minimum number of visible scans of one KV head. Zero keeps the original ND layout.
inline uint32_t MinScans(int64_t dim, int64_t heads, int64_t k, bool sMajorMha)
{
    if (dim % NZ_DIM_ALIGNMENT != 0) {
        return sMajorMha ? 4 : 2;
    }
    if (heads == 1 && (dim == 128 || dim == 256)) {
        // Check the per-batch K+V size before enabling single-head preprocessing.
        return 4 * k * dim >= (128LL << 20) ? 256 : 0;
    }
    if (dim == 256) {
        // Check the source token stride and KV length for D256 S-major preprocessing.
        const int64_t tokenStrideBytes = heads * dim * sizeof(uint16_t);
        return sMajorMha && tokenStrideBytes % (16 * 1024) == 0 && k <= 65536 ? 64 : 0;
    }
    return sMajorMha && dim != 128 ? 8 : 16;
}

// Check whether one NZ buffer fits in a cached block or in free HBM within the process limit.
// The allocation can still fail if another request consumes that memory.
inline bool CanAllocateBuffer(int device, size_t bytes)
{
    namespace allocator = c10_npu::NPUCachingAllocator;
    try {
        size_t cached = 0, largest = 0;
        allocator::cacheInfo(device, &cached, &largest);
        if (largest > bytes) {
            return true;
        }
        size_t free = 0, total = 0;
        if (aclrtGetMemInfo(ACL_HBM_MEM, &free, &total) != ACL_SUCCESS || bytes >= free) {
            return false;
        }
        const size_t limit = static_cast<size_t>(allocator::getMemoryFraction(device) * total);
        const size_t reserved = allocator::getDeviceStats(device).reserved_bytes[0].current;
        return reserved < limit && bytes < limit - reserved;
    } catch (const c10::Error&) {
        // Skip preprocessing if the allocator cannot report available memory.
        return false;
    }
}

// Allocate the NZ buffers separately. Use the original K and V if either allocation fails.
inline void AllocateBuffers(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, int64_t batch,
                            int64_t maxKvSeqlen, int64_t q, int64_t qHeads, bool causal, at::Tensor* kBuffer,
                            at::Tensor* vBuffer, int64_t totalTndQ = 0)
{
    // Use the packed Q token count for TND or the sum of used Q lengths supplied by cache tiling.
    const bool packedTnd = query.defined() && query.dim() == 3;
    if (packedTnd) {
        totalTndQ = query.size(0);
    }
    const int64_t heads = key.size(-2), dim = key.size(-1);

    // Limit NZ preprocessing to head dimensions up to 256.
    if (dim > 256) {
        return;
    }

    // Select the minimum KV reuse count based on head dimension and traversal order.
    const bool sMajorMha = query.defined() && query.dim() == 4 && !causal && qHeads == heads && heads > 1;
    uint32_t minScans = MinScans(dim, heads, maxKvSeqlen, sMajorMha);
    if (minScans == 0) {
        return;
    }

    const int64_t paddedHeadDim = PaddedHeadDim(dim);
    // Count KV tokens per head using the packed total or a fixed span per batch.
    const uint64_t preprocessKvSeqlen = packedTnd ? key.size(0) : static_cast<uint64_t>(batch) * maxKvSeqlen;
    const uint64_t headStride = NZHeadStride(preprocessKvSeqlen, paddedHeadDim);
    if (heads == 0 || headStride == 0) {
        return;
    }

    // Restrict lower scan thresholds to dense inference within the KV buffer budget.
    if (minScans < 16) {
        const bool dense = query.defined() && !query.requires_grad() && !key.requires_grad() && !value.requires_grad();
        if (!dense || headStride > (1280ULL << 20) / (2ULL * heads * key.element_size())) {
            minScans = 16;
        }
    }
    const int64_t groupSize = qHeads / heads;
    if (groupSize == 0) {
        return;
    }
    // Check reuse per KV head after accounting for all Q heads in its group.
    bool enoughReuse;
    if (totalTndQ > 0) {
        const double scans = EstimateTndScans(totalTndQ, preprocessKvSeqlen, batch, q, maxKvSeqlen, causal);
        enoughReuse = scans * groupSize + 0.5 >= minScans;
    } else {
        enoughReuse = ReuseAtLeast(VisibleRows(q, maxKvSeqlen, causal), maxKvSeqlen, groupSize, minScans);
    }
    if (!enoughReuse) {
        return;
    }

    // Query memory only when K and V together exceed 4 GiB.
    const bool large = headStride > (4ULL << 30) / (2ULL * heads * key.element_size());
    uint64_t bufferBytes = 0;
    if (large) {
        // Check that rounded token counts and task indices fit the device counters.
        const uint64_t tilesPerHead = (preprocessKvSeqlen + TILE_TOKENS - 1) / TILE_TOKENS;
        if (tilesPerHead > UINT32_MAX / TILE_TOKENS || tilesPerHead > INT32_MAX / 2 / heads) {
            return;
        }
        bufferBytes = heads * headStride * key.element_size();
        if (!CanAllocateBuffer(key.get_device(), bufferBytes)) {
            return;
        }
    }
    try {
        const int64_t shape[] = {heads, static_cast<int64_t>(headStride)};
        *kBuffer = at::empty(shape, key.options());
        // Recheck available memory for V after allocating K.
        if (large && !CanAllocateBuffer(value.get_device(), bufferBytes)) {
            kBuffer->reset();
            return;
        }
        *vBuffer = at::empty(shape, value.options());
    } catch (const c10::OutOfMemoryError&) {
        kBuffer->reset();
        vBuffer->reset();
    }
}
#else
// Split a logical NZ tile at physical page boundaries and gaps between cache batches.
struct SourceLayout {
    uint32_t maxSeqlen;
    uint64_t batchStride;
    uint32_t tokenStride;
    uint64_t headStride;
    uint32_t pageSize;
    uint64_t tableStride;
    uint64_t keyPageStride;
    uint64_t valuePageStride;
    AscendC::GlobalTensor<int32_t> table;
    AscendC::GlobalTensor<int32_t> lengths;

    // Advance past one contiguous span. An unused paged tail advances the cursor but copies zero tokens.
    __aicore__ inline uint32_t NextSourceSpan(uint32_t& nextToken, uint32_t end, uint32_t head, bool isV, uint64_t& src)
    {
        const uint32_t token = nextToken;
        uint32_t count = end - token;
        src = head * headStride;
        if (!pageSize && (!batchStride || batchStride == maxSeqlen)) {
            src += static_cast<uint64_t>(token) * tokenStride;
            nextToken += count;
            return count;
        }
        const uint32_t batch = token / maxSeqlen;
        const uint32_t row = token % maxSeqlen;
        count = AscendC::Std::min(count, maxSeqlen - row);
        if (!pageSize) {
            src += (batch * batchStride + row) * tokenStride;
            nextToken += count;
            return count;
        }
        const uint32_t used = static_cast<uint32_t>(lengths.GetValue(batch));
        if (row >= used) {
            nextToken += count;
            return 0;
        }
        const uint32_t inPage = row % pageSize;
        count = AscendC::Std::min(count, AscendC::Std::min(used - row, pageSize - inPage));
        const uint32_t page = static_cast<uint32_t>(table.GetValue(batch * tableStride + row / pageSize));
        src += page * (isV ? valuePageStride : keyPageStride) + static_cast<uint64_t>(inPage) * tokenStride;
        nextToken += count;
        return count;
    }
};

// Each task converts up to 64 tokens for one K or V head. Paged input is gathered in logical token order.
template <class Resource>
__aicore__ __attribute__((noinline)) void
ExecuteBeforeAttention(Resource& resource, const KernelCommon::FAIKernelParams& params, uint32_t paddedHeadDim,
                       uint32_t totalTokens, uint64_t headStride)
{
    using namespace AscendC;
    const auto tiling = reinterpret_cast<__gm__ FAInferStaticTilingData*>(params.tiling);
    const uint32_t heads = tiling->kvHeads;
    const uint32_t headDim = tiling->embeddingSize;
    SourceLayout source{};
    source.maxSeqlen = tiling->maxKvSeqlen;
    source.batchStride = params.kvSeqlenAllocated;
    source.tokenStride = heads * headDim;
    source.headStride = headDim;
    if (params.blockTables != nullptr) {
        const auto runtime = reinterpret_cast<__gm__ FAInferRuntimeData*>(params.runtime);
        source.pageSize = runtime->blockSize;
        source.tableStride = params.blockTableStride;
        source.tokenStride = static_cast<uint32_t>(runtime->keyTokenStride);
        source.headStride = runtime->keyHeadStride;
        source.keyPageStride = runtime->keyPageStride;
        source.valuePageStride = runtime->valuePageStride;
        source.table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.blockTables));
        source.lengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.actualKvseqlen));
    }

    static_assert(KernelCommon::L1_MAX_N_NUM % TILE_TOKENS == 0 && KernelCommon::MAX_KV_STACK_LEN % TILE_TOKENS == 0);
    const uint32_t tilesPerHead = (totalTokens + TILE_TOKENS - 1) / TILE_TOKENS;
    const uint32_t totalTasks = tilesPerHead * heads * 2U;

    const uint32_t blockDim = GetBlockNum();
    // Assign tiles to AICs only when the source stride fits the 16-bit Nd2NzParams::srcDValue field.
    const uint32_t cubeWorkers = source.tokenStride <= UINT16_MAX ? blockDim : 0U;
    const uint32_t totalWorkers = cubeWorkers + 2U * blockDim;

    const uint32_t tileBytes = TILE_TOKENS * paddedHeadDim * sizeof(uint16_t);
    const uint16_t headDimGroups = static_cast<uint16_t>(paddedHeadDim / NZ_DIM_ALIGNMENT);

    GlobalTensor<uint16_t> srcK, srcV, dstK, dstV;
    srcK.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(params.k));
    srcV.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(params.v));
    dstK.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(params.kPreprocessDevice));
    dstV.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(params.vPreprocessDevice));

#if defined(__DAV_C220_CUBE__)
    const uint32_t worker = cubeWorkers ? GetBlockIdx() : totalTasks;
    Nd2NzParams load{};
    load.ndNum = 1;
    load.dValue = headDim;
    load.srcDValue = source.tokenStride;
    load.dstNzC0Stride = TILE_TOKENS;
    load.dstNzNStride = 1;

    // Mark both slots available for the first load. Subsequent loads wait for the previous GM write.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t slot = 0;
    for (uint32_t task = worker; task < totalTasks; task += totalWorkers) {
        const bool isV = (task & 1U) != 0;
        const uint32_t head = (task / 2U) % heads;
        // Traverse backwards so the first tiles are written last.
        const uint32_t start = (tilesPerHead - 1U - task / 2U / heads) * TILE_TOKENS;
        const uint32_t end = AscendC::Std::min(start + TILE_TOKENS, totalTokens);
        uint32_t nextToken = start;
        while (nextToken < end) {
            const uint32_t token = nextToken;
            uint64_t src;
            const uint32_t validTokens = source.NextSourceSpan(nextToken, end, head, isV, src);
            if (validTokens == 0) {
                continue;
            }
            load.nValue = validTokens;

            const uint32_t blockStart = token / NZ_BLOCK_TOKENS * NZ_BLOCK_TOKENS;
            const uint32_t blockPitch = NZBlockPitch(blockStart, totalTokens);
            const uint64_t dst = head * headStride + static_cast<uint64_t>(blockStart) * paddedHeadDim +
                                 (token - blockStart) * NZ_DIM_ALIGNMENT;

            const auto event = static_cast<event_t>(slot);
            WaitFlag<HardEvent::MTE3_MTE2>(event);
            auto out = resource.l1Buf.template GetBufferByByte<uint16_t>(slot * tileBytes);
            DataCopy(out, (isV ? srcV : srcK)[src], load);
            SetFlag<HardEvent::MTE2_MTE3>(event);
            WaitFlag<HardEvent::MTE2_MTE3>(event);

            const auto stored = static_cast<uint16_t>(validTokens);
            DataCopy((isV ? dstV : dstK)[dst], out,
                     DataCopyParams{headDimGroups, stored, static_cast<uint16_t>(TILE_TOKENS - stored),
                                    static_cast<uint16_t>(blockPitch - stored)});
            SetFlag<HardEvent::MTE3_MTE2>(event);
            slot ^= 1U;
        }
    }
    // Drain both slots before attention reuses their events and local memory.
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
#elif defined(__DAV_C220_VEC__)
    // Number AIV workers after the AICs using the flattened AIV block IDs.
    const uint32_t worker = cubeWorkers + GetBlockIdx();
    DataCopyExtParams load{TILE_TOKENS, headDim * 2U, (source.tokenStride - headDim) * 2U, 0, 0};
    const DataCopyPadExtParams<uint16_t> zero{true, 0, static_cast<uint8_t>(paddedHeadDim - headDim), 0};
    const CopyRepeatParams reorder{TILE_TOKENS, 1, 1, headDimGroups};

    // Mark both slots available for the first load. Subsequent loads wait for the previous GM write.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t slot = 0;
    for (uint32_t task = worker; task < totalTasks; task += totalWorkers) {
        const bool isV = (task & 1U) != 0;
        const uint32_t head = (task / 2U) % heads;
        // Traverse backwards so the first tiles are written last.
        const uint32_t start = (tilesPerHead - 1U - task / 2U / heads) * TILE_TOKENS;
        const uint32_t end = AscendC::Std::min(start + TILE_TOKENS, totalTokens);
        uint32_t nextToken = start;
        while (nextToken < end) {
            const uint32_t token = nextToken;
            uint64_t src;
            const uint32_t validTokens = source.NextSourceSpan(nextToken, end, head, isV, src);
            if (validTokens == 0) {
                continue;
            }
            load.blockCount = validTokens;

            const uint32_t blockStart = token / NZ_BLOCK_TOKENS * NZ_BLOCK_TOKENS;
            const uint32_t blockPitch = NZBlockPitch(blockStart, totalTokens);
            const uint64_t dst = head * headStride + static_cast<uint64_t>(blockStart) * paddedHeadDim +
                                 (token - blockStart) * NZ_DIM_ALIGNMENT;

            const auto event = static_cast<event_t>(slot);
            WaitFlag<HardEvent::MTE3_MTE2>(event);
            auto in = resource.ubBuf.template GetBufferByByte<uint16_t>(slot * tileBytes);
            auto out = resource.ubBuf.template GetBufferByByte<uint16_t>((slot + 2U) * tileBytes);
            DataCopyPad(in, (isV ? srcV : srcK)[src], load, zero);
            SetFlag<HardEvent::MTE2_V>(event);
            WaitFlag<HardEvent::MTE2_V>(event);
            for (uint32_t col = 0; col < paddedHeadDim; col += 128U) {
                const uint64_t valid = paddedHeadDim - col < 128U ? paddedHeadDim - col : 128U;
                Copy<uint16_t>(out[col * TILE_TOKENS], in[col], valid, static_cast<uint8_t>(TILE_TOKENS), reorder);
            }
            SetFlag<HardEvent::V_MTE3>(event);
            WaitFlag<HardEvent::V_MTE3>(event);

            const auto stored = static_cast<uint16_t>(validTokens);
            DataCopy((isV ? dstV : dstK)[dst], out,
                     DataCopyParams{headDimGroups, stored, static_cast<uint16_t>(TILE_TOKENS - stored),
                                    static_cast<uint16_t>(blockPitch - stored)});
            SetFlag<HardEvent::MTE3_MTE2>(event);
            slot ^= 1U;
        }
    }
    // Drain both slots before attention reuses their events and local memory.
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetVectorMask<int8_t>(~uint64_t{0}, ~uint64_t{0});
#endif
    // Synchronize all AICs and AIVs before attention reads the NZ buffers.
    SyncAll<false>();
}

// Load a KV tile from one or two NZ blocks in GM into L1.
// Each 16-element group occupies one 32-byte block per token.
template <class T>
__aicore__ inline void LoadNZTile(AscendC::LocalTensor<T> dst, AscendC::GlobalTensor<T> head, uint32_t width,
                                  uint32_t totalTokens, uint32_t token, uint32_t rows)
{
    const auto columns = static_cast<uint16_t>(width / NZ_DIM_ALIGNMENT);
    const uint32_t paddedRows = KernelCommon::AlignUp(rows, NZ_DIM_ALIGNMENT);
    const uint32_t blockStart = token / NZ_BLOCK_TOKENS * NZ_BLOCK_TOKENS;
    const uint32_t blockPitch = NZBlockPitch(blockStart, totalTokens);
    const uint32_t offset = token - blockStart;
    const uint32_t available = blockPitch - offset;
    const uint32_t first = rows < available ? rows : available;
    const uint64_t src = static_cast<uint64_t>(blockStart) * width + offset * NZ_DIM_ALIGNMENT;
    AscendC::DataCopy(dst, head[src],
                      AscendC::DataCopyParams{columns, static_cast<uint16_t>(first),
                                              static_cast<uint16_t>(blockPitch - first),
                                              static_cast<uint16_t>(paddedRows - first)});
    if (first < rows) {
        const uint32_t nextStart = blockStart + NZ_BLOCK_TOKENS;
        const uint32_t nextPitch = NZBlockPitch(nextStart, totalTokens);
        const auto rest = static_cast<uint16_t>(rows - first);
        AscendC::DataCopy(dst[first * NZ_DIM_ALIGNMENT], head[static_cast<uint64_t>(nextStart) * width],
                          AscendC::DataCopyParams{columns, rest, static_cast<uint16_t>(nextPitch - rest),
                                                  static_cast<uint16_t>(paddedRows - rest)});
    }
    // Pad the last rows in L1 to avoid reading tokens from the next sequence.
    if (paddedRows != rows) {
        AscendC::InitConstValue(dst.template ReinterpretCast<uint16_t>()[rows * NZ_DIM_ALIGNMENT],
                                AscendC::InitConstValueParams<uint16_t>(columns, paddedRows - rows, rows, 0));
    }
}
#endif // __CCE__
} // namespace KVPreprocess

#endif // FLASH_ATTN_NPU_910_KV_PREPROCESS_HPP
