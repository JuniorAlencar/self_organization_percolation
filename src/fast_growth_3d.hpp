#ifndef FAST_GROWTH_3D_HPP
#define FAST_GROWTH_3D_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

#include "rand_utils.hpp"

namespace fast_growth_3d {

struct FrontierCoord3D {
    std::int32_t z;
    std::uint16_t x;
    std::uint16_t y;
};
static_assert(sizeof(FrontierCoord3D) == 8, "FrontierCoord3D must be 8 bytes");

// ============================================================================
// 1-Color 3D Paged 4x4x4 Cache-Line Brick Grid (1 byte/site = 64B per brick).
// Co-locates site state, per-step candidate count (0..6), and tested bond bits
// (+X, +Y, +Z) inside a single uint8_t, allocated lazily in 4-layer slabs via
// calloc (OS demand-zeroed anonymous pages, zero reallocation copy spikes).
// ============================================================================
struct BrickGrid3D_1C {
    static constexpr std::uint8_t STATE_MASK    = 0x07u;
    static constexpr std::uint8_t STATE_ACTIVE  = 0x07u;
    static constexpr std::uint8_t STATE_BLOCKED = 0x80u;
    static constexpr std::uint8_t BOND_X        = 0x08u;
    static constexpr std::uint8_t BOND_Y        = 0x10u;
    static constexpr std::uint8_t BOND_Z        = 0x20u;

    int L_ = 0;
    std::size_t nbx_ = 0;
    std::size_t slab_bytes_ = 0;
    std::size_t slabs_per_alloc_ = 1;
    std::vector<std::uint32_t> x_off_;
    std::vector<std::uint32_t> y_off_;
    std::vector<std::uint8_t*> slab_ptrs_;
    std::vector<void*> owned_allocs_;

    explicit BrickGrid3D_1C(const int L)
        : L_(L),
          nbx_(static_cast<std::size_t>((L + 3) >> 2)),
          slab_bytes_(nbx_ * nbx_ * 64u),
          x_off_(static_cast<std::size_t>(L), 0u),
          y_off_(static_cast<std::size_t>(L), 0u)
    {
        if (L <= 0 || L > 65535) {
            throw std::invalid_argument("BrickGrid3D_1C: L must be in [1, 65535]");
        }
        // Group slabs into >= 2 MiB calloc chunks (up to 16 slabs = 64 layers)
        // so Linux glibc uses demand-zeroed mmap pages without physical upfront memset.
        constexpr std::size_t target_chunk_bytes = 2u * 1024u * 1024u;
        if (slab_bytes_ >= target_chunk_bytes) {
            slabs_per_alloc_ = 2u;
        } else {
            slabs_per_alloc_ = std::min<std::size_t>(
                16u, std::max<std::size_t>(1u, target_chunk_bytes / std::max<std::size_t>(1u, slab_bytes_)));
        }

        for (int x = 0; x < L; ++x) {
            const std::size_t ux = static_cast<std::size_t>(x);
            x_off_[ux] = static_cast<std::uint32_t>(((ux >> 2) << 6) | (ux & 3u));
        }
        for (int y = 0; y < L; ++y) {
            const std::size_t uy = static_cast<std::size_t>(y);
            y_off_[uy] = static_cast<std::uint32_t>((((uy >> 2) * nbx_) << 6) | ((uy & 3u) << 2));
        }
    }

    ~BrickGrid3D_1C() {
        for (void* p : owned_allocs_) {
            std::free(p);
        }
    }

    BrickGrid3D_1C(const BrickGrid3D_1C&) = delete;
    BrickGrid3D_1C& operator=(const BrickGrid3D_1C&) = delete;

    void ensure_height(const int needed_z_layers) {
        if (needed_z_layers <= 0) return;
        const std::size_t needed_slabs = (static_cast<std::size_t>(needed_z_layers) + 3u) >> 2;
        while (slab_ptrs_.size() < needed_slabs) {
            const std::size_t batch = slabs_per_alloc_;
            void* raw = std::calloc(batch, slab_bytes_);
            if (!raw) {
                throw std::bad_alloc();
            }
            owned_allocs_.push_back(raw);
            auto* base = static_cast<std::uint8_t*>(raw);
            for (std::size_t i = 0; i < batch; ++i) {
                slab_ptrs_.push_back(base + i * slab_bytes_);
            }
        }
    }

    inline std::uint8_t& cell_at(const int x, const int y, const int z) {
        return slab_ptrs_[static_cast<std::size_t>(z >> 2)]
                         [y_off_[static_cast<std::size_t>(y)] +
                          x_off_[static_cast<std::size_t>(x)] +
                          static_cast<std::uint32_t>((z & 3) << 4)];
    }

    inline int get_site_xyz(const int x, const int y, const int z) const {
        if (z < 0) return -1;
        const std::size_t s = static_cast<std::size_t>(z >> 2);
        if (s >= slab_ptrs_.size()) return -1;
        const std::uint8_t c =
            slab_ptrs_[s][y_off_[static_cast<std::size_t>(y)] +
                          x_off_[static_cast<std::size_t>(x)] +
                          static_cast<std::uint32_t>((z & 3) << 4)];
        if ((c & STATE_MASK) == STATE_ACTIVE) return 1;
        if ((c & STATE_BLOCKED) != 0u) return 0;
        return -1;
    }

    inline bool try_activate_base(const int x, const int y) {
        ensure_height(1);
        std::uint8_t& c = cell_at(x, y, 0);
        if (c != 0u) return false;
        c = STATE_ACTIVE;
        return true;
    }
};

// ============================================================================
// Multi-Color (2..125 species) 3D Paged 4x4x4 Brick Grid (2 bytes/site = 128B/brick).
// state_plus_1 == 0 encodes unvisited gray (-1), enabling zero-init calloc pages!
// ============================================================================
struct CellNC3D {
    std::int8_t state_plus_1; // actual_state + 1 (0 => -1 gray; 1 => 0 blocked; c+3 => active color c)
    std::uint8_t flags;       // bits 0..1: tier (0, 1, 2+); bits 3..5: BOND_X, BOND_Y, BOND_Z
};
static_assert(sizeof(CellNC3D) == 2, "CellNC3D must be 2 bytes");

struct BrickGrid3D_NC {
    static constexpr std::uint8_t TIER_MASK = 0x03u;
    static constexpr std::uint8_t BOND_X    = 0x08u;
    static constexpr std::uint8_t BOND_Y    = 0x10u;
    static constexpr std::uint8_t BOND_Z    = 0x20u;

    int L_ = 0;
    std::size_t nbx_ = 0;
    std::size_t slab_cells_ = 0;
    std::size_t slabs_per_alloc_ = 1;
    std::vector<std::uint32_t> x_off_;
    std::vector<std::uint32_t> y_off_;
    std::vector<CellNC3D*> slab_ptrs_;
    std::vector<void*> owned_allocs_;

    explicit BrickGrid3D_NC(const int L)
        : L_(L),
          nbx_(static_cast<std::size_t>((L + 3) >> 2)),
          slab_cells_(nbx_ * nbx_ * 64u),
          x_off_(static_cast<std::size_t>(L), 0u),
          y_off_(static_cast<std::size_t>(L), 0u)
    {
        if (L <= 0 || L > 65535) {
            throw std::invalid_argument("BrickGrid3D_NC: L must be in [1, 65535]");
        }
        const std::size_t slab_bytes = slab_cells_ * sizeof(CellNC3D);
        constexpr std::size_t target_chunk_bytes = 2u * 1024u * 1024u;
        if (slab_bytes >= target_chunk_bytes) {
            slabs_per_alloc_ = 2u;
        } else {
            slabs_per_alloc_ = std::min<std::size_t>(
                16u, std::max<std::size_t>(1u, target_chunk_bytes / std::max<std::size_t>(1u, slab_bytes)));
        }

        for (int x = 0; x < L; ++x) {
            const std::size_t ux = static_cast<std::size_t>(x);
            x_off_[ux] = static_cast<std::uint32_t>(((ux >> 2) << 6) | (ux & 3u));
        }
        for (int y = 0; y < L; ++y) {
            const std::size_t uy = static_cast<std::size_t>(y);
            y_off_[uy] = static_cast<std::uint32_t>((((uy >> 2) * nbx_) << 6) | ((uy & 3u) << 2));
        }
    }

    ~BrickGrid3D_NC() {
        for (void* p : owned_allocs_) {
            std::free(p);
        }
    }

    BrickGrid3D_NC(const BrickGrid3D_NC&) = delete;
    BrickGrid3D_NC& operator=(const BrickGrid3D_NC&) = delete;

    void ensure_height(const int needed_z_layers) {
        if (needed_z_layers <= 0) return;
        const std::size_t needed_slabs = (static_cast<std::size_t>(needed_z_layers) + 3u) >> 2;
        while (slab_ptrs_.size() < needed_slabs) {
            const std::size_t batch = slabs_per_alloc_;
            void* raw = std::calloc(batch * slab_cells_, sizeof(CellNC3D));
            if (!raw) {
                throw std::bad_alloc();
            }
            owned_allocs_.push_back(raw);
            auto* base = static_cast<CellNC3D*>(raw);
            for (std::size_t i = 0; i < batch; ++i) {
                slab_ptrs_.push_back(base + i * slab_cells_);
            }
        }
    }

    inline CellNC3D& cell_at(const int x, const int y, const int z) {
        return slab_ptrs_[static_cast<std::size_t>(z >> 2)]
                         [y_off_[static_cast<std::size_t>(y)] +
                          x_off_[static_cast<std::size_t>(x)] +
                          static_cast<std::uint32_t>((z & 3) << 4)];
    }

    inline int get_site_xyz(const int x, const int y, const int z) const {
        if (z < 0) return -1;
        const std::size_t s = static_cast<std::size_t>(z >> 2);
        if (s >= slab_ptrs_.size()) return -1;
        const CellNC3D c =
            slab_ptrs_[s][y_off_[static_cast<std::size_t>(y)] +
                          x_off_[static_cast<std::size_t>(x)] +
                          static_cast<std::uint32_t>((z & 3) << 4)];
        return static_cast<int>(c.state_plus_1) - 1;
    }

    inline void set_site_xyz(const int x, const int y, const int z, const int val) {
        cell_at(x, y, z).state_plus_1 = static_cast<std::int8_t>(val + 1);
    }
};

// Small L2-cache-resident overflow table ONLY for targets receiving >= 2 candidates
// in the same step (< 5% of frontier targets). Single-candidate targets (~95%+)
// bypass hashing completely via inline cell tier bits.
struct OverflowCandTable3D {
    struct FirstEntry {
        std::int32_t z;
        std::uint16_t x;
        std::uint16_t y;
        std::uint8_t color0;
    };
    struct ExtraColors {
        std::array<std::uint8_t, 5> colors{};
        std::uint8_t count = 0; // number of extra colors (1..5), total = 1 + count
    };
    struct Bucket {
        std::uint64_t key = std::numeric_limits<std::uint64_t>::max();
        std::uint32_t val = 0;
    };

    std::vector<FirstEntry> first_entries;
    std::vector<ExtraColors> extra_pool;
    std::vector<Bucket> buckets;
    std::vector<std::uint32_t> touched_buckets;
    std::uint32_t mask = 0;

    static inline std::uint64_t pack_key(const int z, const std::uint16_t x, const std::uint16_t y) {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(z)) << 32) |
               (static_cast<std::uint64_t>(y) << 16) |
               static_cast<std::uint64_t>(x);
    }

    void reserve(const std::size_t expected_frontier) {
        first_entries.reserve(expected_frontier);
        const std::size_t expected_multi = std::max<std::size_t>(128u, expected_frontier / 12u);
        extra_pool.reserve(expected_multi);
        std::size_t cap = 256u;
        while (cap < expected_multi * 2u) cap <<= 1;
        if (cap > buckets.size()) {
            buckets.assign(cap, Bucket{});
            mask = static_cast<std::uint32_t>(cap - 1u);
            touched_buckets.reserve(expected_multi);
        }
    }

    void rehash(const std::size_t new_cap) {
        std::vector<Bucket> old = std::move(buckets);
        std::vector<std::uint32_t> old_touched = std::move(touched_buckets);
        buckets.assign(new_cap, Bucket{});
        mask = static_cast<std::uint32_t>(new_cap - 1u);
        touched_buckets.clear();
        touched_buckets.reserve(old_touched.size() * 2u);
        constexpr std::uint64_t empty_key = std::numeric_limits<std::uint64_t>::max();
        for (const std::uint32_t idx : old_touched) {
            const std::uint64_t k = old[idx].key;
            if (k == empty_key) continue;
            std::uint32_t h = static_cast<std::uint32_t>((k * 11400714819323198485ULL) >> 32) & mask;
            while (buckets[h].key != empty_key) {
                h = (h + 1u) & mask;
            }
            buckets[h].key = k;
            buckets[h].val = old[idx].val;
            touched_buckets.push_back(h);
        }
    }

    inline void add_candidate(CellNC3D& cv,
                              const int z,
                              const std::uint16_t x,
                              const std::uint16_t y,
                              const std::uint8_t color_idx) {
        const std::uint8_t tier = cv.flags & BrickGrid3D_NC::TIER_MASK;
        if (tier == 0u) {
            cv.flags = static_cast<std::uint8_t>((cv.flags & ~BrickGrid3D_NC::TIER_MASK) | 1u);
            first_entries.push_back(FirstEntry{z, x, y, color_idx});
            return;
        }
        constexpr std::uint64_t empty_key = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t k = pack_key(z, x, y);
        if (tier == 1u) {
            cv.flags = static_cast<std::uint8_t>((cv.flags & ~BrickGrid3D_NC::TIER_MASK) | 2u);
            if (mask == 0u || (touched_buckets.size() * 2u >= mask)) {
                rehash(buckets.empty() ? 512u : buckets.size() * 2u);
            }
            const std::uint32_t pool_idx = static_cast<std::uint32_t>(extra_pool.size());
            ExtraColors ec;
            ec.colors[0] = color_idx;
            ec.count = 1u;
            extra_pool.push_back(ec);

            std::uint32_t h = static_cast<std::uint32_t>((k * 11400714819323198485ULL) >> 32) & mask;
            while (buckets[h].key != empty_key && buckets[h].key != k) {
                h = (h + 1u) & mask;
            }
            if (buckets[h].key == empty_key) {
                buckets[h].key = k;
                touched_buckets.push_back(h);
            }
            buckets[h].val = pool_idx;
            return;
        }
        // tier == 2u: look up existing ExtraColors entry
        std::uint32_t h = static_cast<std::uint32_t>((k * 11400714819323198485ULL) >> 32) & mask;
        while (buckets[h].key != k) {
            h = (h + 1u) & mask;
        }
        ExtraColors& ec = extra_pool[buckets[h].val];
        if (ec.count < 5u) {
            ec.colors[ec.count++] = color_idx;
        }
    }

    inline const ExtraColors& find_extra(const int z,
                                         const std::uint16_t x,
                                         const std::uint16_t y) const {
        const std::uint64_t k = pack_key(z, x, y);
        std::uint32_t h = static_cast<std::uint32_t>((k * 11400714819323198485ULL) >> 32) & mask;
        while (buckets[h].key != k) {
            h = (h + 1u) & mask;
        }
        return extra_pool[buckets[h].val];
    }

    inline void clear() {
        first_entries.clear();
        extra_pool.clear();
        constexpr std::uint64_t empty_key = std::numeric_limits<std::uint64_t>::max();
        for (const std::uint32_t h : touched_buckets) {
            buckets[h].key = empty_key;
        }
        touched_buckets.clear();
    }
};

// ============================================================================
// Single time-step kernels for 1-Color 3D (Bond & Node)
// ============================================================================
template <bool IsNode, bool TrackHeight, typename RecordHeightFn>
int step_3d_1c(BrickGrid3D_1C& grid,
               const std::vector<FrontierCoord3D>& frontier,
               std::vector<FrontierCoord3D>& next_frontier,
               std::vector<FrontierCoord3D>& touched,
               all_random& rng,
               const double p_curr_0,
               const bool dynamic_height,
               const int fixed_top_coord,
               const bool stop_at_percolation,
               const int percolation_height,
               int& max_height_0,
               bool& percolated_0,
               int& percolation_rank_0,
               int& order_ctr,
               int& z_max_at_perc_0,
               int& next_max_frontier_z,
               RecordHeightFn&& record_height_xyz)
{
    touched.clear();
    next_frontier.clear();
    next_max_frontier_z = 0;

    const std::size_t f_size = frontier.size();
    if (f_size == 0u) return 0;

    const int L = grid.L_;
    const std::uint16_t L_m1 = static_cast<std::uint16_t>(L - 1);
    const std::uint64_t p_thresh = all_random::bernoulli_threshold(p_curr_0);

    const FrontierCoord3D* __restrict__ f_ptr = frontier.data();
    const std::uint32_t* __restrict__ x_off = grid.x_off_.data();
    const std::uint32_t* __restrict__ y_off = grid.y_off_.data();
    std::uint8_t* const* __restrict__ slabs = grid.slab_ptrs_.data();

    constexpr std::size_t PF_DIST = 12u;

    for (std::size_t fi = 0; fi < f_size; ++fi) {
        if (fi + PF_DIST < f_size) {
            const FrontierCoord3D pf = f_ptr[fi + PF_DIST];
            const std::size_t pf_off =
                static_cast<std::size_t>(y_off[pf.y] + x_off[pf.x] + static_cast<std::uint32_t>((pf.z & 3) << 4));
            __builtin_prefetch(slabs[pf.z >> 2] + pf_off, 1, 1);
            if ((pf.z & 3) == 0 && pf.z > 0) {
                __builtin_prefetch(slabs[(pf.z - 1) >> 2] + (pf_off + 48u), 1, 1);
            }
            if ((pf.z & 3) == 3 && (dynamic_height || pf.z < fixed_top_coord)) {
                __builtin_prefetch(slabs[(pf.z + 1) >> 2] + (pf_off - 48u), 1, 1);
            }
        }

        const FrontierCoord3D u = f_ptr[fi];
        const int z = u.z;
        const std::uint16_t x = u.x;
        const std::uint16_t y = u.y;

        std::uint8_t* const slab_z = slabs[z >> 2];
        const std::uint32_t z_in = static_cast<std::uint32_t>((z & 3) << 4);
        const std::uint32_t xo = x_off[x];
        const std::uint32_t yo = y_off[y];
        const std::uint32_t yx_base = yo + xo;
        const std::uint32_t zy_base = yo + z_in;
        const std::uint32_t zx_base = xo + z_in;

        if constexpr (IsNode) {
            auto try_node_neighbor = [&](std::uint8_t& cv,
                                         const int nz,
                                         const std::uint16_t nx,
                                         const std::uint16_t ny) {
                const std::uint8_t v = cv;
                if (v >= BrickGrid3D_1C::STATE_ACTIVE) return; // active (7) or blocked (0x80)
                if (v == 0u) touched.push_back(FrontierCoord3D{nz, nx, ny});
                if (v < 6u) cv = static_cast<std::uint8_t>(v + 1u);
            };

            const std::uint16_t xm = (x == 0u) ? L_m1 : static_cast<std::uint16_t>(x - 1u);
            try_node_neighbor(slab_z[zy_base + x_off[xm]], z, xm, y);

            const std::uint16_t xp = (x == L_m1) ? 0u : static_cast<std::uint16_t>(x + 1u);
            try_node_neighbor(slab_z[zy_base + x_off[xp]], z, xp, y);

            const std::uint16_t ym = (y == 0u) ? L_m1 : static_cast<std::uint16_t>(y - 1u);
            try_node_neighbor(slab_z[y_off[ym] + zx_base], z, x, ym);

            const std::uint16_t yp = (y == L_m1) ? 0u : static_cast<std::uint16_t>(y + 1u);
            try_node_neighbor(slab_z[y_off[yp] + zx_base], z, x, yp);

            if (z > 0) {
                const int zm = z - 1;
                try_node_neighbor(
                    slabs[zm >> 2][yx_base + static_cast<std::uint32_t>((zm & 3) << 4)],
                    zm, x, y);
            }
            if (dynamic_height || z < fixed_top_coord) {
                const int zp = z + 1;
                try_node_neighbor(
                    slabs[zp >> 2][yx_base + static_cast<std::uint32_t>((zp & 3) << 4)],
                    zp, x, y);
            }
        } else {
            const std::uint32_t off_u = yx_base + z_in;

            // 1. -X
            {
                const std::uint16_t xm = (x == 0u) ? L_m1 : static_cast<std::uint16_t>(x - 1u);
                std::uint8_t& cv = slab_z[zy_base + x_off[xm]];
                std::uint8_t v = cv;
                if ((v & BrickGrid3D_1C::BOND_X) == 0u) {
                    v |= BrickGrid3D_1C::BOND_X;
                    if (rng.bernoulli_thresh(p_thresh)) {
                        const std::uint8_t st = v & BrickGrid3D_1C::STATE_MASK;
                        if (st != BrickGrid3D_1C::STATE_ACTIVE) {
                            if (st == 0u) touched.push_back(FrontierCoord3D{z, xm, y});
                            if (st < 6u) ++v;
                        }
                    }
                    cv = v;
                }
            }
            // 2. +X
            {
                const std::uint8_t cu = slab_z[off_u];
                if ((cu & BrickGrid3D_1C::BOND_X) == 0u) {
                    slab_z[off_u] = static_cast<std::uint8_t>(cu | BrickGrid3D_1C::BOND_X);
                    if (rng.bernoulli_thresh(p_thresh)) {
                        const std::uint16_t xp = (x == L_m1) ? 0u : static_cast<std::uint16_t>(x + 1u);
                        std::uint8_t& cv = slab_z[zy_base + x_off[xp]];
                        const std::uint8_t v = cv;
                        const std::uint8_t st = v & BrickGrid3D_1C::STATE_MASK;
                        if (st != BrickGrid3D_1C::STATE_ACTIVE) {
                            if (st == 0u) touched.push_back(FrontierCoord3D{z, xp, y});
                            if (st < 6u) cv = static_cast<std::uint8_t>(v + 1u);
                        }
                    }
                }
            }
            // 3. -Y
            {
                const std::uint16_t ym = (y == 0u) ? L_m1 : static_cast<std::uint16_t>(y - 1u);
                std::uint8_t& cv = slab_z[y_off[ym] + zx_base];
                std::uint8_t v = cv;
                if ((v & BrickGrid3D_1C::BOND_Y) == 0u) {
                    v |= BrickGrid3D_1C::BOND_Y;
                    if (rng.bernoulli_thresh(p_thresh)) {
                        const std::uint8_t st = v & BrickGrid3D_1C::STATE_MASK;
                        if (st != BrickGrid3D_1C::STATE_ACTIVE) {
                            if (st == 0u) touched.push_back(FrontierCoord3D{z, x, ym});
                            if (st < 6u) ++v;
                        }
                    }
                    cv = v;
                }
            }
            // 4. +Y
            {
                const std::uint8_t cu = slab_z[off_u];
                if ((cu & BrickGrid3D_1C::BOND_Y) == 0u) {
                    slab_z[off_u] = static_cast<std::uint8_t>(cu | BrickGrid3D_1C::BOND_Y);
                    if (rng.bernoulli_thresh(p_thresh)) {
                        const std::uint16_t yp = (y == L_m1) ? 0u : static_cast<std::uint16_t>(y + 1u);
                        std::uint8_t& cv = slab_z[y_off[yp] + zx_base];
                        const std::uint8_t v = cv;
                        const std::uint8_t st = v & BrickGrid3D_1C::STATE_MASK;
                        if (st != BrickGrid3D_1C::STATE_ACTIVE) {
                            if (st == 0u) touched.push_back(FrontierCoord3D{z, x, yp});
                            if (st < 6u) cv = static_cast<std::uint8_t>(v + 1u);
                        }
                    }
                }
            }
            // 5. -Z
            if (z > 0) {
                const int zm = z - 1;
                std::uint8_t& cv = slabs[zm >> 2][yx_base + static_cast<std::uint32_t>((zm & 3) << 4)];
                std::uint8_t v = cv;
                if ((v & BrickGrid3D_1C::BOND_Z) == 0u) {
                    v |= BrickGrid3D_1C::BOND_Z;
                    if (rng.bernoulli_thresh(p_thresh)) {
                        const std::uint8_t st = v & BrickGrid3D_1C::STATE_MASK;
                        if (st != BrickGrid3D_1C::STATE_ACTIVE) {
                            if (st == 0u) touched.push_back(FrontierCoord3D{zm, x, y});
                            if (st < 6u) ++v;
                        }
                    }
                    cv = v;
                }
            }
            // 6. +Z
            if (dynamic_height || z < fixed_top_coord) {
                const std::uint8_t cu = slab_z[off_u];
                if ((cu & BrickGrid3D_1C::BOND_Z) == 0u) {
                    slab_z[off_u] = static_cast<std::uint8_t>(cu | BrickGrid3D_1C::BOND_Z);
                    if (rng.bernoulli_thresh(p_thresh)) {
                        const int zp = z + 1;
                        std::uint8_t& cv = slabs[zp >> 2][yx_base + static_cast<std::uint32_t>((zp & 3) << 4)];
                        const std::uint8_t v = cv;
                        const std::uint8_t st = v & BrickGrid3D_1C::STATE_MASK;
                        if (st != BrickGrid3D_1C::STATE_ACTIVE) {
                            if (st == 0u) touched.push_back(FrontierCoord3D{zp, x, y});
                            if (st < 6u) cv = static_cast<std::uint8_t>(v + 1u);
                        }
                    }
                }
            }
        }
    }

    // Phase 2: Resolve touched targets in exact discovery order
    int activated_count = 0;
    const std::size_t t_size = touched.size();
    const FrontierCoord3D* __restrict__ t_ptr = touched.data();

    for (std::size_t ti = 0; ti < t_size; ++ti) {
        if (ti + PF_DIST < t_size) {
            const FrontierCoord3D pf = t_ptr[ti + PF_DIST];
            const std::size_t pf_off =
                static_cast<std::size_t>(y_off[pf.y] + x_off[pf.x] + static_cast<std::uint32_t>((pf.z & 3) << 4));
            __builtin_prefetch(slabs[pf.z >> 2] + pf_off, 1, 1);
        }

        const FrontierCoord3D viz = t_ptr[ti];
        std::uint8_t& cell =
            slabs[viz.z >> 2][y_off[viz.y] + x_off[viz.x] + static_cast<std::uint32_t>((viz.z & 3) << 4)];
        const std::uint8_t raw = cell;
        const int n_cand = static_cast<int>(raw & BrickGrid3D_1C::STATE_MASK);

        // Advance RNG identically to boost::random::uniform_int_distribution<int>(0, n_cand - 1)
        // using precomputed bucket_size * n_cand acceptance limits (zero divisions).
        static constexpr std::uint64_t ACCEPT_LIMIT[7] = {
            0ULL,
            0ULL,
            0x100000000ULL, // n_cand == 2: bucket_size = 2^31, 0 rejections
            4294967295ULL,  // n_cand == 3: bucket_size = 1431655765
            0x100000000ULL, // n_cand == 4: bucket_size = 2^30, 0 rejections
            4294967295ULL,  // n_cand == 5: bucket_size = 858993459
            4294967292ULL   // n_cand == 6: bucket_size = 715827882
        };
        if (n_cand > 1) {
            const std::uint64_t lim = ACCEPT_LIMIT[n_cand];
            while (static_cast<std::uint64_t>(rng.get_gen()()) >= lim) {}
        }

        if constexpr (IsNode) {
            if (!rng.bernoulli_thresh(p_thresh)) {
                cell = BrickGrid3D_1C::STATE_BLOCKED;
                continue;
            }
            cell = BrickGrid3D_1C::STATE_ACTIVE;
        } else {
            cell = static_cast<std::uint8_t>((raw & ~BrickGrid3D_1C::STATE_MASK) | BrickGrid3D_1C::STATE_ACTIVE);
        }

        next_frontier.push_back(viz);
        ++activated_count;
        if constexpr (TrackHeight) {
            record_height_xyz(0, viz.x, viz.y, viz.z);
        }
        if (viz.z > next_max_frontier_z) {
            next_max_frontier_z = viz.z;
        }
        if (viz.z > max_height_0) {
            max_height_0 = viz.z;
        }
        if (__builtin_expect(stop_at_percolation && !percolated_0 && viz.z >= percolation_height, 0)) {
            percolated_0 = true;
            percolation_rank_0 = ++order_ctr;
            z_max_at_perc_0 = max_height_0;
        }
    }

    return activated_count;
}

// ============================================================================
// Single time-step kernels for Multi-Color (2..125 species) 3D (Bond & Node)
// ============================================================================
template <bool IsNode, bool TrackHeight, typename RecordHeightFn>
void step_3d_nc(BrickGrid3D_NC& grid,
                const int num_colors,
                const std::vector<FrontierCoord3D>& frontier,
                std::vector<FrontierCoord3D>& next_frontier,
                OverflowCandTable3D& cand_table,
                all_random& rng,
                const std::vector<double>& p_curr,
                const std::vector<bool>& finished,
                std::vector<int>& N_current,
                const bool dynamic_height,
                const int fixed_top_coord,
                const bool stop_at_percolation,
                const int percolation_height,
                std::vector<int>& max_heights,
                std::vector<bool>& percolated,
                std::vector<int>& percolation_rank,
                int& order_ctr,
                std::vector<int>& z_max_at_perc,
                int& next_max_frontier_z,
                RecordHeightFn&& record_height_xyz)
{
    cand_table.clear();
    next_frontier.clear();
    next_max_frontier_z = 0;

    const std::size_t f_size = frontier.size();
    if (f_size == 0u) return;

    const int L = grid.L_;
    const std::uint16_t L_m1 = static_cast<std::uint16_t>(L - 1);

    std::array<std::uint64_t, 128> p_thresh{};
    std::array<std::uint8_t, 128> is_finished{};
    for (int c = 0; c < num_colors; ++c) {
        p_thresh[static_cast<std::size_t>(c)] =
            all_random::bernoulli_threshold(p_curr[static_cast<std::size_t>(c)]);
        is_finished[static_cast<std::size_t>(c)] =
            finished[static_cast<std::size_t>(c)] ? 1u : 0u;
    }

    const FrontierCoord3D* __restrict__ f_ptr = frontier.data();
    const std::uint32_t* __restrict__ x_off = grid.x_off_.data();
    const std::uint32_t* __restrict__ y_off = grid.y_off_.data();
    CellNC3D* const* __restrict__ slabs = grid.slab_ptrs_.data();

    constexpr std::size_t PF_DIST = 10u;

    for (std::size_t fi = 0; fi < f_size; ++fi) {
        if (fi + PF_DIST < f_size) {
            const FrontierCoord3D pf = f_ptr[fi + PF_DIST];
            const std::size_t pf_off =
                static_cast<std::size_t>(y_off[pf.y] + x_off[pf.x] + static_cast<std::uint32_t>((pf.z & 3) << 4));
            __builtin_prefetch(slabs[pf.z >> 2] + pf_off, 1, 1);
        }

        const FrontierCoord3D u = f_ptr[fi];
        const int z = u.z;
        const std::uint16_t x = u.x;
        const std::uint16_t y = u.y;

        CellNC3D* const slab_z = slabs[z >> 2];
        const std::uint32_t z_in = static_cast<std::uint32_t>((z & 3) << 4);
        const std::uint32_t xo = x_off[x];
        const std::uint32_t yo = y_off[y];
        const std::uint32_t yx_base = yo + xo;
        const std::uint32_t zy_base = yo + z_in;
        const std::uint32_t zx_base = xo + z_in;
        const std::uint32_t off_u = yx_base + z_in;

        const int a_val = static_cast<int>(slab_z[off_u].state_plus_1) - 1;
        if (a_val <= 0) continue;
        const int cor_idx = a_val - 2;
        if (cor_idx < 0 || cor_idx >= num_colors || is_finished[static_cast<std::size_t>(cor_idx)]) {
            continue;
        }
        const std::uint8_t c_u8 = static_cast<std::uint8_t>(cor_idx);
        const std::uint64_t pt_c = p_thresh[static_cast<std::size_t>(cor_idx)];

        if constexpr (IsNode) {
            auto try_node_nc = [&](CellNC3D& cv,
                                   const int nz,
                                   const std::uint16_t nx,
                                   const std::uint16_t ny) {
                const int vv = static_cast<int>(cv.state_plus_1) - 1;
                if (vv >= 0) return;
                if (vv != -1 && vv != -(cor_idx + 2)) return;
                cand_table.add_candidate(cv, nz, nx, ny, c_u8);
            };

            const std::uint16_t xm = (x == 0u) ? L_m1 : static_cast<std::uint16_t>(x - 1u);
            try_node_nc(slab_z[zy_base + x_off[xm]], z, xm, y);

            const std::uint16_t xp = (x == L_m1) ? 0u : static_cast<std::uint16_t>(x + 1u);
            try_node_nc(slab_z[zy_base + x_off[xp]], z, xp, y);

            const std::uint16_t ym = (y == 0u) ? L_m1 : static_cast<std::uint16_t>(y - 1u);
            try_node_nc(slab_z[y_off[ym] + zx_base], z, x, ym);

            const std::uint16_t yp = (y == L_m1) ? 0u : static_cast<std::uint16_t>(y + 1u);
            try_node_nc(slab_z[y_off[yp] + zx_base], z, x, yp);

            if (z > 0) {
                const int zm = z - 1;
                try_node_nc(slabs[zm >> 2][yx_base + static_cast<std::uint32_t>((zm & 3) << 4)], zm, x, y);
            }
            if (dynamic_height || z < fixed_top_coord) {
                const int zp = z + 1;
                try_node_nc(slabs[zp >> 2][yx_base + static_cast<std::uint32_t>((zp & 3) << 4)], zp, x, y);
            }
        } else {
            auto try_bond_nc = [&](CellNC3D& cv,
                                   CellNC3D& bond_owner,
                                   const std::uint8_t bond_bit,
                                   const int nz,
                                   const std::uint16_t nx,
                                   const std::uint16_t ny) {
                const int vv = static_cast<int>(cv.state_plus_1) - 1;
                if (vv == 0) return;
                if (vv > 0) {
                    if ((vv - 2) != cor_idx) return;
                    if ((bond_owner.flags & bond_bit) != 0u) return;
                    bond_owner.flags |= bond_bit;
                    (void)rng.bernoulli_thresh(pt_c);
                    return;
                }
                if (vv != -1 && vv != -(cor_idx + 2)) return;
                if ((bond_owner.flags & bond_bit) != 0u) return;
                bond_owner.flags |= bond_bit;
                if (rng.bernoulli_thresh(pt_c)) {
                    cand_table.add_candidate(cv, nz, nx, ny, c_u8);
                }
            };

            CellNC3D& cu = slab_z[off_u];

            {
                const std::uint16_t xm = (x == 0u) ? L_m1 : static_cast<std::uint16_t>(x - 1u);
                CellNC3D& cv = slab_z[zy_base + x_off[xm]];
                try_bond_nc(cv, cv, BrickGrid3D_NC::BOND_X, z, xm, y);
            }
            {
                const std::uint16_t xp = (x == L_m1) ? 0u : static_cast<std::uint16_t>(x + 1u);
                CellNC3D& cv = slab_z[zy_base + x_off[xp]];
                try_bond_nc(cv, cu, BrickGrid3D_NC::BOND_X, z, xp, y);
            }
            {
                const std::uint16_t ym = (y == 0u) ? L_m1 : static_cast<std::uint16_t>(y - 1u);
                CellNC3D& cv = slab_z[y_off[ym] + zx_base];
                try_bond_nc(cv, cv, BrickGrid3D_NC::BOND_Y, z, x, ym);
            }
            {
                const std::uint16_t yp = (y == L_m1) ? 0u : static_cast<std::uint16_t>(y + 1u);
                CellNC3D& cv = slab_z[y_off[yp] + zx_base];
                try_bond_nc(cv, cu, BrickGrid3D_NC::BOND_Y, z, x, yp);
            }
            if (z > 0) {
                const int zm = z - 1;
                CellNC3D& cv = slabs[zm >> 2][yx_base + static_cast<std::uint32_t>((zm & 3) << 4)];
                try_bond_nc(cv, cv, BrickGrid3D_NC::BOND_Z, zm, x, y);
            }
            if (dynamic_height || z < fixed_top_coord) {
                const int zp = z + 1;
                CellNC3D& cv = slabs[zp >> 2][yx_base + static_cast<std::uint32_t>((zp & 3) << 4)];
                try_bond_nc(cv, cu, BrickGrid3D_NC::BOND_Z, zp, x, y);
            }
        }
    }

    // Phase 2: Resolve touched targets
    const auto& first_entries = cand_table.first_entries;
    const std::size_t t_size = first_entries.size();
    std::array<std::uint8_t, 6> cand_colors{};

    for (std::size_t ti = 0; ti < t_size; ++ti) {
        const auto& fe = first_entries[ti];
        CellNC3D& cv =
            slabs[fe.z >> 2][y_off[fe.y] + x_off[fe.x] + static_cast<std::uint32_t>((fe.z & 3) << 4)];
        const std::uint8_t tier = cv.flags & BrickGrid3D_NC::TIER_MASK;
        cv.flags &= static_cast<std::uint8_t>(~BrickGrid3D_NC::TIER_MASK);

        int n_cand = 1;
        cand_colors[0] = fe.color0;
        if (__builtin_expect(tier == 2u, 0)) {
            const auto& ec = cand_table.find_extra(fe.z, fe.x, fe.y);
            for (std::uint8_t i = 0; i < ec.count; ++i) {
                cand_colors[static_cast<std::size_t>(1u + i)] = ec.colors[i];
            }
            n_cand = 1 + static_cast<int>(ec.count);
        }

        int cor_idx = -1;
        if constexpr (IsNode) {
            const int pick = rng.uniform_int(0, n_cand - 1);
            cor_idx = static_cast<int>(cand_colors[static_cast<std::size_t>(pick)]);
            if (!rng.bernoulli_thresh(p_thresh[static_cast<std::size_t>(cor_idx)])) {
                cv.state_plus_1 = static_cast<std::int8_t>(0 + 1); // blocked = 0
                continue;
            }
        } else {
            const int target_before = static_cast<int>(cv.state_plus_1) - 1;
            if (target_before == -1) {
                const int pick = rng.uniform_int(0, n_cand - 1);
                cor_idx = static_cast<int>(cand_colors[static_cast<std::size_t>(pick)]);
            } else {
                cor_idx = std::abs(target_before) - 2;
                if (cor_idx < 0 || cor_idx >= num_colors) continue;
                int same_color_count = 0;
                for (int i = 0; i < n_cand; ++i) {
                    if (static_cast<int>(cand_colors[static_cast<std::size_t>(i)]) == cor_idx) {
                        ++same_color_count;
                    }
                }
                if (same_color_count <= 0) continue;
                (void)rng.uniform_int(0, same_color_count - 1);
            }
            if (cor_idx < 0 || cor_idx >= num_colors) continue;
        }

        cv.state_plus_1 = static_cast<std::int8_t>((cor_idx + 2) + 1);
        next_frontier.push_back(FrontierCoord3D{fe.z, fe.x, fe.y});
        ++N_current[static_cast<std::size_t>(cor_idx)];
        if constexpr (TrackHeight) {
            record_height_xyz(cor_idx, fe.x, fe.y, fe.z);
        }
        if (fe.z > next_max_frontier_z) {
            next_max_frontier_z = fe.z;
        }
        if (fe.z > max_heights[static_cast<std::size_t>(cor_idx)]) {
            max_heights[static_cast<std::size_t>(cor_idx)] = fe.z;
        }
        if (__builtin_expect(stop_at_percolation &&
                             !percolated[static_cast<std::size_t>(cor_idx)] &&
                             fe.z >= percolation_height, 0)) {
            percolated[static_cast<std::size_t>(cor_idx)] = true;
            percolation_rank[static_cast<std::size_t>(cor_idx)] = ++order_ctr;
            z_max_at_perc[static_cast<std::size_t>(cor_idx)] =
                max_heights[static_cast<std::size_t>(cor_idx)];
        }
    }
}

// ============================================================================
// Fast slab-restricted [bottom, top] surface & cluster mass observables for 3D
// ============================================================================
template <typename Grid3D>
std::vector<int> compute_upper_surface_heights_3d(const Grid3D& grid,
                                                  const int L,
                                                  const int grow_top_coord,
                                                  const int active_val,
                                                  const int lower_height,
                                                  const int upper_height)
{
    if (upper_height < lower_height) return {};
    const int bottom = std::max(0, lower_height);
    const int top = std::min(upper_height, grow_top_coord);
    if (top < bottom) return {};

    const std::size_t lat_size = static_cast<std::size_t>(L) * static_cast<std::size_t>(L);
    std::vector<int> heights(lat_size, -1);
    for (int z = bottom; z <= top; ++z) {
        for (int y = 0; y < L; ++y) {
            const std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(L);
            for (int x = 0; x < L; ++x) {
                if (grid.get_site_xyz(x, y, z) == active_val) {
                    heights[row_off + static_cast<std::size_t>(x)] = z;
                }
            }
        }
    }
    return heights;
}

template <typename Grid3D>
double compute_upper_surface_fraction_3d(const Grid3D& grid,
                                         const int L,
                                         const int grow_top_coord,
                                         const int active_val,
                                         const int upper_height,
                                         const int lower_height)
{
    if (upper_height < 0 || L <= 0) return 0.0;
    const int top = std::min(upper_height, grow_top_coord);
    const int bottom = std::max(0, std::min(lower_height, top));
    const int h_count = top - bottom + 1;
    const std::size_t layer_sites = static_cast<std::size_t>(L) * static_cast<std::size_t>(L);
    const std::size_t slab_sites = static_cast<std::size_t>(h_count) * layer_sites;

    std::vector<std::uint8_t> exterior_air(slab_sites, 0u);
    std::vector<std::size_t> queue;
    queue.reserve(layer_sites);

    const std::size_t top_base = static_cast<std::size_t>(top - bottom) * layer_sites;
    for (int y = 0; y < L; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(L);
        for (int x = 0; x < L; ++x) {
            if (grid.get_site_xyz(x, y, top) <= 0) {
                const std::size_t idx = top_base + row + static_cast<std::size_t>(x);
                exterior_air[idx] = 1u;
                queue.push_back(idx);
            }
        }
    }

    for (std::size_t head = 0; head < queue.size(); ++head) {
        const std::size_t u = queue[head];
        const int hz_loc = static_cast<int>(u / layer_sites);
        const std::size_t lat = u % layer_sites;
        const int y = static_cast<int>(lat / static_cast<std::size_t>(L));
        const int x = static_cast<int>(lat % static_cast<std::size_t>(L));
        const int z = bottom + hz_loc;
        const std::size_t z_base = static_cast<std::size_t>(hz_loc) * layer_sites;

        auto try_air = [&](const int nx, const int ny, const int nz_loc) {
            const std::size_t v =
                static_cast<std::size_t>(nz_loc) * layer_sites +
                static_cast<std::size_t>(ny) * static_cast<std::size_t>(L) +
                static_cast<std::size_t>(nx);
            if (exterior_air[v]) return;
            if (grid.get_site_xyz(nx, ny, bottom + nz_loc) > 0) return;
            exterior_air[v] = 1u;
            queue.push_back(v);
        };

        try_air((x == 0) ? (L - 1) : (x - 1), y, hz_loc);
        try_air((x + 1 == L) ? 0 : (x + 1), y, hz_loc);
        try_air(x, (y == 0) ? (L - 1) : (y - 1), hz_loc);
        try_air(x, (y + 1 == L) ? 0 : (y + 1), hz_loc);
        if (z > bottom) try_air(x, y, hz_loc - 1);
        if (z < top) try_air(x, y, hz_loc + 1);
    }

    std::uint64_t count = 0u;
    for (int hz_loc = 0; hz_loc < h_count; ++hz_loc) {
        const int z = bottom + hz_loc;
        const std::size_t z_base = static_cast<std::size_t>(hz_loc) * layer_sites;
        for (int y = 0; y < L; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(L);
            const std::size_t row_ym = static_cast<std::size_t>((y == 0) ? (L - 1) : (y - 1)) * static_cast<std::size_t>(L);
            const std::size_t row_yp = static_cast<std::size_t>((y + 1 == L) ? 0 : (y + 1)) * static_cast<std::size_t>(L);
            for (int x = 0; x < L; ++x) {
                if (grid.get_site_xyz(x, y, z) != active_val) continue;
                bool exposed = (z == top);
                if (!exposed) {
                    const std::size_t xm = static_cast<std::size_t>((x == 0) ? (L - 1) : (x - 1));
                    const std::size_t xp = static_cast<std::size_t>((x + 1 == L) ? 0 : (x + 1));
                    const std::size_t ux = static_cast<std::size_t>(x);
                    if (exterior_air[z_base + row + xm] ||
                        exterior_air[z_base + row + xp] ||
                        exterior_air[z_base + row_ym + ux] ||
                        exterior_air[z_base + row_yp + ux] ||
                        (hz_loc > 0 && exterior_air[z_base - layer_sites + row + ux]) ||
                        (hz_loc + 1 < h_count && exterior_air[z_base + layer_sites + row + ux])) {
                        exposed = true;
                    }
                }
                if (exposed) ++count;
            }
        }
    }

    const double layer_area = static_cast<double>(L) * static_cast<double>(L);
    return layer_area > 0.0 ? static_cast<double>(count) / layer_area : 0.0;
}

template <typename Grid3D>
double compute_volume_fraction_between_upper_surfaces_3d(
    const Grid3D& grid,
    const int L,
    const int grow_top_coord,
    const int active_val,
    const std::vector<int>& previous_heights,
    const std::vector<int>& current_heights,
    const int lower_height,
    const int upper_height)
{
    if (previous_heights.size() != current_heights.size() || L <= 0) return 0.0;
    const int bottom = std::max(0, lower_height);
    const int top = std::min(upper_height, grow_top_coord);
    if (top < bottom) return 0.0;

    long long occupied = 0;
    for (int y = 0; y < L; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(L);
        for (int x = 0; x < L; ++x) {
            const std::size_t lat = row + static_cast<std::size_t>(x);
            if (lat >= current_heights.size()) continue;
            const int z_lo = std::max(bottom, previous_heights[lat] + 1);
            const int z_hi = std::min(top, current_heights[lat]);
            for (int z = z_lo; z <= z_hi; ++z) {
                if (grid.get_site_xyz(x, y, z) == active_val) {
                    ++occupied;
                }
            }
        }
    }

    const double lateral_area = static_cast<double>(L) * static_cast<double>(L);
    const double max_volume = lateral_area * static_cast<double>(std::max(1, top - bottom + 1));
    return max_volume > 0.0 ? static_cast<double>(occupied) / max_volume : 0.0;
}

template <typename Grid3D>
void compute_slab_cluster_masses_3d(const Grid3D& grid,
                                    const int L,
                                    const int grow_top_coord,
                                    const int active_val,
                                    const int lower_height,
                                    const int upper_height,
                                    double& out_largest_spanning_mass,
                                    std::vector<std::int64_t>& out_cluster_sizes)
{
    out_largest_spanning_mass = 0.0;
    out_cluster_sizes.clear();
    if (upper_height < lower_height || L <= 0) return;

    const int bottom = std::max(0, lower_height);
    const int top = std::min(upper_height, grow_top_coord);
    if (top < bottom) return;

    const int h_count = top - bottom + 1;
    const std::size_t layer_sites = static_cast<std::size_t>(L) * static_cast<std::size_t>(L);
    const std::size_t slab_sites = static_cast<std::size_t>(h_count) * layer_sites;

    std::vector<std::uint8_t> visited(slab_sites, 0u);
    std::vector<std::size_t> queue;
    queue.reserve(layer_sites);
    std::uint64_t largest_spanning = 0u;

    for (int hz_loc = 0; hz_loc < h_count; ++hz_loc) {
        const int z = bottom + hz_loc;
        const std::size_t z_base = static_cast<std::size_t>(hz_loc) * layer_sites;
        for (int y = 0; y < L; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(L);
            for (int x = 0; x < L; ++x) {
                const std::size_t start_loc = z_base + row + static_cast<std::size_t>(x);
                if (visited[start_loc]) continue;
                if (grid.get_site_xyz(x, y, z) != active_val) continue;

                visited[start_loc] = 1u;
                queue.clear();
                queue.push_back(start_loc);
                std::uint64_t comp_mass = 0u;
                bool touches_bottom = false;
                bool touches_top = false;

                for (std::size_t head = 0; head < queue.size(); ++head) {
                    const std::size_t u = queue[head];
                    ++comp_mass;
                    const int uz_loc = static_cast<int>(u / layer_sites);
                    const std::size_t ulat = u % layer_sites;
                    const int uy = static_cast<int>(ulat / static_cast<std::size_t>(L));
                    const int ux = static_cast<int>(ulat % static_cast<std::size_t>(L));
                    touches_bottom = touches_bottom || (uz_loc == 0);
                    touches_top = touches_top || (uz_loc == h_count - 1);

                    auto try_push = [&](const int nx, const int ny, const int nz_loc) {
                        const std::size_t v =
                            static_cast<std::size_t>(nz_loc) * layer_sites +
                            static_cast<std::size_t>(ny) * static_cast<std::size_t>(L) +
                            static_cast<std::size_t>(nx);
                        if (visited[v]) return;
                        if (grid.get_site_xyz(nx, ny, bottom + nz_loc) != active_val) return;
                        visited[v] = 1u;
                        queue.push_back(v);
                    };

                    try_push((ux == 0) ? (L - 1) : (ux - 1), uy, uz_loc);
                    try_push((ux + 1 == L) ? 0 : (ux + 1), uy, uz_loc);
                    try_push(ux, (uy == 0) ? (L - 1) : (uy - 1), uz_loc);
                    try_push(ux, (uy + 1 == L) ? 0 : (uy + 1), uz_loc);
                    if (uz_loc > 0) try_push(ux, uy, uz_loc - 1);
                    if (uz_loc + 1 < h_count) try_push(ux, uy, uz_loc + 1);
                }

                out_cluster_sizes.push_back(static_cast<std::int64_t>(comp_mass));
                if (touches_bottom && touches_top) {
                    largest_spanning = std::max(largest_spanning, comp_mass);
                }
            }
        }
    }

    std::sort(out_cluster_sizes.begin(), out_cluster_sizes.end(), std::greater<std::int64_t>());
    out_largest_spanning_mass = static_cast<double>(largest_spanning);
}

} // namespace fast_growth_3d

#endif // FAST_GROWTH_3D_HPP
