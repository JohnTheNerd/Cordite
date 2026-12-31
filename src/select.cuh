// Fetch coalesced stripes before the dependent histogram or compaction
// atomics. The last stripe can be partial. Callers skip its unused lanes.
template <int batch>
__device__ __forceinline__ void load_scores(const float *scores, int base, int count,
                                             unsigned (&values)[batch]) {
#pragma unroll
    for (int k = 0; k < batch; ++k) {
        int pos = base + k * block_budget;
        values[k] = pos < count ? __float_as_uint(scores[pos]) & 0x7fffffff : 0;
    }
}

// Select nonnegative FP32 index scores. Every radix refinement rereads the
// entire cutoff bucket, even if it contains all 262144 candidates.
template <int batch = 1, class Row> __global__ void select_exact(Row *rows) {
    constexpr int threads = 512, slots = 2 * threads;
    static_assert(threads == block_budget);
    using Key = unsigned long long;
    using Scan = cub::BlockScan<int, threads>;
    using Sort = cub::BlockRadixSort<Key, threads, 2>;
    __shared__ union {
        unsigned bins[2048];
        Key winners[slots];
        typename Sort::TempStorage sort;
    } tmp;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned prefix, mask;
    __shared__ int before, mass, written;
    int t = threadIdx.x;
    int count = (rows[blockIdx.z].step.pos + 1) / 4;
    if (count <= block_budget)
        return;
    auto *s = &rows[blockIdx.z].sparse;
    auto scores = s->relevance;
    if (!t) {
        prefix = mask = 0;
        before = written = 0;
    }
    __syncthreads();
    unsigned cutoff = 0;
#pragma unroll 1
    for (int shift = 20; shift >= 0; shift -= 10) {
        int width = shift == 20 ? 2048 : 1024;
        for (int j = t; j < width; j += threads)
            tmp.bins[j] = 0;
        unsigned match = prefix, keep = mask;
        int higher = before;
        __syncthreads();
        for (int base = t; base < count; base += batch * threads) {
            unsigned values[batch];
            load_scores(scores, base, count, values);
#pragma unroll
            for (int k = 0; k < batch; ++k) {
                int j = base + k * threads;
                if (j >= count)
                    continue;
                unsigned v = values[k];
                if ((v & keep) == match) {
                    unsigned b = (v >> shift) & (width - 1);
                    unsigned peers = __match_any_sync(__activemask(), b);
                    if ((t & 31) == __ffs(peers) - 1)
                        atomicAdd(tmp.bins + b, __popc(peers));
                }
            }
        }
        __syncthreads();
        int hi = width - 1 - 4 * t;
        int block = 0;
        if (hi >= 0)
            for (int j = 0; j < 4; j++)
                block += tmp.bins[hi - j];
        int prior;
        Scan(scan).ExclusiveSum(block, prior);
        prior += higher;
        if (prior < block_budget && prior + block >= block_budget) {
            for (int j = 0; j < 4; j++) {
                int size = tmp.bins[hi - j];
                if (prior + size >= block_budget) {
                    prefix = match | ((hi - j) << shift);
                    mask = keep | ((width - 1) << shift);
                    before = prior;
                    mass = size;
                    break;
                }
                prior += size;
            }
        }
        __syncthreads();
        cutoff = prefix;
        if (before + mass <= slots)
            break;
        __syncthreads();
    }
    // Pack the score and reverse position so block scheduling never changes
    // tie order. Reserve zero as a sentinel, including for a real score of 0.
    constexpr unsigned last = (1u << 18) - 1;
    static_assert(long_limit / 4 <= last + 1);
    if (before + mass <= slots) {
        for (int base = t; base < count; base += batch * threads) {
            unsigned values[batch];
            load_scores(scores, base, count, values);
#pragma unroll
            for (int k = 0; k < batch; ++k) {
                int i = base + k * threads;
                if (i >= count)
                    continue;
                unsigned v = values[k];
                if (v >= cutoff) {
                    int slot = atomicAdd(&written, 1);
                    tmp.winners[slot] = (Key(v) << 18) + (last - i) + 1;
                }
            }
        }
    } else if (mass == count) {
        s->selected[t] = t;
        return;
    } else {
        // Exact tie overflow. All strictly higher scores fit. Keep the
        // earliest remaining tied IDs in input order using a block scan.
        int seen = 0;
        for (int start = 0; start < count; start += threads * 8) {
            unsigned bits[8];
            int equal = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int i = start + 8 * t + j;
                unsigned v = i < count ? (__float_as_uint(scores[i]) & 0x7fffffff) : 0;
                bits[j] = v;
                equal += i < count && v == cutoff;
            }
            int offset, total;
            Scan(scan).ExclusiveSum(equal, offset, total);
            offset += seen;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int i = start + 8 * t + j;
                unsigned v = bits[j];
                if (i < count && (v > cutoff || (v == cutoff && offset++ < block_budget - before))) {
                    int slot = atomicAdd(&written, 1);
                    tmp.winners[slot] = (Key(v) << 18) + (last - i) + 1;
                }
            }
            seen += total;
            __syncthreads();
        }
    }
    __syncthreads();
    Key keys[2];
    for (int j = 0; j < 2; j++)
        keys[j] = 2 * t + j < written ? tmp.winners[2 * t + j] : 0;
    __syncthreads();
    Sort(tmp.sort).SortDescending(keys, 0, 50);
    if (t < block_budget / 2)
        for (int j = 0; j < 2; j++)
            s->selected[2 * t + j] = last - unsigned((keys[j] - 1) & last);
}
