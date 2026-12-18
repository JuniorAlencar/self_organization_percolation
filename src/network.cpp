#include "network.hpp"
#include "write_save.hpp"
#include "height_stop_config.hpp"
#include "fast_growth_3d.hpp"

#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <random>
#include <array>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <cstdint>
#include <deque>
#include <cstdlib>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <climits>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

namespace {

constexpr int ANIMATION_SPECIES_FACTOR = 10000000;

struct GridRegular {
    int dim;
    int SX;
    int SY;
    int SZ;
    int grow_axis;
    std::int64_t stride_y;
    std::int64_t stride_z;
    std::int64_t total_size;

    GridRegular(const int dim_,
                const int L,
                const int height_multiplier_ = HEIGHT_STOP_MULTIPLIER,
                const int height_extra_layers_ = 0)
        : dim(dim_),
          SX(L),
          SY(dim_ >= 2
                 ? (dim_ == 2
                        ? std::max(1, height_multiplier_) * L + std::max(0, height_extra_layers_)
                        : L)
                 : 1),
          SZ(dim_ == 3
                 ? std::max(1, height_multiplier_) * L + std::max(0, height_extra_layers_)
                 : 1),
          grow_axis(dim_ - 1),
          stride_y(SX),
          stride_z(static_cast<std::int64_t>(SX) * SY),
          total_size(static_cast<std::int64_t>(SX) * SY * SZ) {}

    inline int grow_height() const {
        return (dim == 2) ? SY : SZ;
    }

    void resize_growth_height(const int new_height) {
        const int h = std::max(1, new_height);
        if (dim == 2) {
            SY = h;
            stride_z = static_cast<std::int64_t>(SX) * SY;
            total_size = static_cast<std::int64_t>(SX) * SY;
        } else {
            SZ = h;
            total_size = static_cast<std::int64_t>(SX) * SY * SZ;
        }
    }

    inline std::int64_t lin_index(const int x, const int y = 0, const int z = 0) const {
        return static_cast<std::int64_t>(x) + static_cast<std::int64_t>(SX) * (static_cast<std::int64_t>(y) + static_cast<std::int64_t>(SY) * z);
    }

    inline int x_of(const std::int64_t idx) const {
        return static_cast<int>(idx % SX);
    }

    inline int y_of(const std::int64_t idx) const {
        return static_cast<int>((idx / SX) % SY);
    }

    inline int z_of(const std::int64_t idx) const {
        return static_cast<int>(idx / stride_z);
    }

    inline int grow_coord(const std::int64_t idx) const {
        return (dim == 2) ? y_of(idx) : z_of(idx);
    }

    inline int grow_top_coord() const {
        return (dim == 2) ? (SY - 1) : (SZ - 1);
    }

    inline void coords_of(const std::int64_t idx, int& x, int& y, int& z) const {
        x = x_of(idx);
        y = (dim >= 2 ? y_of(idx) : 0);
        z = (dim == 3 ? z_of(idx) : 0);
    }

    inline std::int64_t neighbor_xm(const std::int64_t idx) const {
        const int x = static_cast<int>(idx % SX);
        if (grow_axis == 0) {
            return (x == 0) ? -1 : (idx - 1);
        }
        return (x == 0) ? (idx + (SX - 1)) : (idx - 1);
    }

    inline std::int64_t neighbor_xp(const std::int64_t idx) const {
        const int x = static_cast<int>(idx % SX);
        if (grow_axis == 0) {
            return (x == SX - 1) ? -1 : (idx + 1);
        }
        return (x == SX - 1) ? (idx - (SX - 1)) : (idx + 1);
    }

    inline std::int64_t neighbor_ym(const std::int64_t idx) const {
        const int y = static_cast<int>((idx / SX) % SY);
        if (grow_axis == 1) {
            return (y == 0) ? -1 : (idx - SX);
        }
        return (y == 0) ? (idx + static_cast<std::int64_t>(SX) * (SY - 1)) : (idx - SX);
    }

    inline std::int64_t neighbor_yp(const std::int64_t idx) const {
        const int y = static_cast<int>((idx / SX) % SY);
        if (grow_axis == 1) {
            return (y == SY - 1) ? -1 : (idx + SX);
        }
        return (y == SY - 1) ? (idx - static_cast<std::int64_t>(SX) * (SY - 1)) : (idx + SX);
    }

    inline std::int64_t neighbor_zm(const std::int64_t idx) const {
        if (dim != 3) return -1;
        const int z = static_cast<int>(idx / stride_z);
        return (z == 0) ? -1 : (idx - stride_z);
    }

    inline std::int64_t neighbor_zp(const std::int64_t idx) const {
        if (dim != 3) return -1;
        const int z = static_cast<int>(idx / stride_z);
        return (z == SZ - 1) ? -1 : (idx + stride_z);
    }

    inline void for_each_neighbor(const std::int64_t idx, const std::function<void(std::int64_t)>& fn) const {
        const std::int64_t xm = neighbor_xm(idx);
        const std::int64_t xp = neighbor_xp(idx);
        if (xm >= 0) fn(xm);
        if (xp >= 0) fn(xp);

        if (dim >= 2) {
            const std::int64_t ym = neighbor_ym(idx);
            const std::int64_t yp = neighbor_yp(idx);
            if (ym >= 0) fn(ym);
            if (yp >= 0) fn(yp);
        }

        if (dim == 3) {
            const std::int64_t zm = neighbor_zm(idx);
            const std::int64_t zp = neighbor_zp(idx);
            if (zm >= 0) fn(zm);
            if (zp >= 0) fn(zp);
        }
    }
};

inline int color_to_active_value(const int num_colors, const int c) {
    return (num_colors == 1 ? 1 : (c + 2));
}

inline int color_to_negative_value(const int num_colors, const int c) {
    return (num_colors == 1 ? -1 : -(c + 2));
}

inline int value_to_color_index(const int num_colors, const int v) {
    return (num_colors == 1 ? 0 : (std::abs(v) - 2));
}

inline long long compute_base_size(const GridRegular& grid) {
    return (grid.dim == 2) ? static_cast<long long>(grid.SX)
                           : static_cast<long long>(grid.SX) * static_cast<long long>(grid.SY);
}

std::vector<std::int64_t> base_candidates_for_color(const GridRegular& grid,
                                                    const int num_colors,
                                                    const int color_idx,
                                                    const InitialBaseLayout layout,
                                                    const int quota)
{
    std::vector<std::int64_t> out;
    if (color_idx < 0 || color_idx >= num_colors) return out;

    const long long base_size = compute_base_size(grid);
    const bool has_gray_sites =
        static_cast<long long>(quota) * static_cast<long long>(num_colors) < base_size;

    // For two colors with unoccupied base sites, make the prescribed patterns
    // directly instead of spreading each color over its old candidate sector.
    // The ordering for dim=3 is x-major (a full y column before moving in x),
    // so "left / center / right" is visually a left-to-right base pattern.
    auto site_from_base_order = [&](const long long order) -> std::int64_t {
        if (grid.dim == 2) return grid.lin_index(static_cast<int>(order), 0, 0);
        const int x = static_cast<int>(order / grid.SY);
        const int y = static_cast<int>(order % grid.SY);
        return grid.lin_index(x, y, 0);
    };
    if (num_colors == 2 && has_gray_sites && quota > 0) {
        if (layout == InitialBaseLayout::Blocks) {
            out.reserve(static_cast<std::size_t>(quota));
            for (int k = 0; k < quota; ++k) {
                const long long order = (color_idx == 0) ? k : (base_size - 1 - k);
                out.push_back(site_from_base_order(order));
            }
            return out;
        }
        if (layout == InitialBaseLayout::Alternating && grid.dim == 2) {
            const long long gray_count = base_size - 2LL * quota;
            out.reserve(static_cast<std::size_t>(quota));
            // Spread gray sites as evenly as possible through the n+1 gaps
            // around the ordered (s1,s2) pairs.  For L=8, quota=2 and four
            // gray sites this yields: gray, s1, s2, gray, s1, s2, gray, gray.
            long long position = 0;
            for (long long pair = 0; pair <= quota; ++pair) {
                const long long gray_before =
                    ((pair + 1LL) * gray_count) / (quota + 1LL)
                    - (pair * gray_count) / (quota + 1LL);
                position += gray_before;
                if (pair < quota) {
                    out.push_back(site_from_base_order(position + color_idx));
                    position += 2LL;
                }
            }
            return out;
        }
    }

    if (layout == InitialBaseLayout::Blocks) {
        if (grid.dim == 2) {
            const int x0 = (color_idx * grid.SX) / num_colors;
            const int x1 = ((color_idx + 1) * grid.SX) / num_colors;
            out.reserve(static_cast<std::size_t>(std::max(0, x1 - x0)));
            for (int x = x0; x < x1; ++x) {
                out.push_back(grid.lin_index(x, 0, 0));
            }
            return out;
        }

        int nx = static_cast<int>(std::ceil(std::sqrt(
            static_cast<double>(num_colors))));
        while (nx < num_colors && (num_colors % nx) != 0) {
            ++nx;
        }
        const int ny = (num_colors + nx - 1) / nx;
        const int tx = color_idx % nx;
        const int ty = color_idx / nx;
        const int x0 = (tx * grid.SX) / nx;
        const int x1 = ((tx + 1) * grid.SX) / nx;
        const int y0 = (ty * grid.SY) / ny;
        const int y1 = ((ty + 1) * grid.SY) / ny;

        out.reserve(static_cast<std::size_t>(
            std::max(0, x1 - x0) * std::max(0, y1 - y0)));
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                out.push_back(grid.lin_index(x, y, 0));
            }
        }
        return out;
    }

    if (layout == InitialBaseLayout::Alternating) {
        if (grid.dim == 2) {
            out.reserve(static_cast<std::size_t>(
                (grid.SX + num_colors - 1) / num_colors));
            for (int x = 0; x < grid.SX; ++x) {
                if ((x % num_colors) == color_idx) {
                    out.push_back(grid.lin_index(x, 0, 0));
                }
            }
            return out;
        }

        out.reserve(static_cast<std::size_t>(
            (static_cast<std::int64_t>(grid.SX) * grid.SY + num_colors - 1) / num_colors));
        for (int y = 0; y < grid.SY; ++y) {
            for (int x = 0; x < grid.SX; ++x) {
                // Spatial parity gives a checkerboard in dim=3.  The former
                // linear-index rule (x + SX*y) degenerates into stripes when
                // SX is divisible by num_colors.
                if (((x + y) % num_colors) == color_idx) {
                    out.push_back(grid.lin_index(x, y, 0));
                }
            }
        }
    }

    return out;
}

template <typename ActivateSite>
int activate_deterministic_base_sites(const GridRegular& grid,
                                      const int num_colors,
                                      const int color_idx,
                                      const int quota,
                                      const InitialBaseLayout layout,
                                      ActivateSite activate_site)
{
    if (quota <= 0) return 0;

    const std::vector<std::int64_t> candidates =
        base_candidates_for_color(grid, num_colors, color_idx, layout, quota);
    if (candidates.empty()) return 0;

    const int n_activate = std::min<int>(quota, candidates.size());
    int activated = 0;
    int last_pos = -1;
    for (int k = 0; k < n_activate; ++k) {
        int pos = static_cast<int>(
            ((static_cast<long long>(2 * k + 1) *
              static_cast<long long>(candidates.size())) /
             static_cast<long long>(2 * n_activate)));
        pos = std::min<int>(pos, static_cast<int>(candidates.size()) - 1);
        if (pos <= last_pos) {
            pos = std::min<int>(
                last_pos + 1, static_cast<int>(candidates.size()) - 1);
        }
        last_pos = pos;

        if (activate_site(candidates[static_cast<std::size_t>(pos)])) {
            ++activated;
        }
    }
    return activated;
}

template <typename ActivateSite>
int activate_clustered_base_sites(const GridRegular& grid,
                                  const int num_colors,
                                  const int color_idx,
                                  const int quota,
                                  all_random& rng,
                                  ActivateSite activate_site)
{
    if (quota <= 0) return 0;
    int activated = 0;

    if (grid.dim == 2) {
        int x_center = 0;
        if (num_colors == 1) {
            x_center = rng.uniform_int(0, grid.SX - 1);
        } else {
            const int sector_w = grid.SX / num_colors;
            const int sector_start = color_idx * sector_w;
            x_center = sector_start + sector_w / 2;
        }

        int dx = 0;
        int step = 0;
        int tries = 0;
        const int max_tries = grid.SX * 2;
        while (activated < quota && tries < max_tries) {
            int x = 0;
            if (step == 0) {
                x = x_center;
            } else if (step % 2 == 1) {
                dx = (step + 1) / 2;
                x = (x_center + dx) % grid.SX;
                if (x < 0) x += grid.SX;
            } else {
                dx = step / 2;
                x = (x_center - dx) % grid.SX;
                if (x < 0) x += grid.SX;
            }
            ++step;
            ++tries;
            const std::int64_t idx = grid.lin_index(x, 0, 0);
            if (activate_site(idx)) {
                ++activated;
            }
        }
    } else {
        int x_center = 0;
        int y_center = 0;
        if (num_colors == 1) {
            x_center = rng.uniform_int(0, grid.SX - 1);
            y_center = rng.uniform_int(0, grid.SY - 1);
        } else {
            int nx = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(num_colors))));
            while (nx < num_colors && (num_colors % nx) != 0) ++nx;
            const int ny = (num_colors + nx - 1) / nx;
            const int tx = color_idx % nx;
            const int ty = color_idx / nx;
            x_center = (tx * grid.SX) / nx + grid.SX / (2 * nx);
            y_center = (ty * grid.SY) / ny + grid.SY / (2 * ny);
        }

        std::vector<char> visited(static_cast<std::size_t>(static_cast<std::int64_t>(grid.SX) * grid.SY), 0);
        std::deque<std::pair<int, int>> queue;
        queue.push_back({x_center, y_center});
        visited[static_cast<std::size_t>(x_center + static_cast<std::int64_t>(grid.SX) * y_center)] = 1;

        int tries = 0;
        const int max_tries = static_cast<int>(std::min<std::int64_t>(
            std::numeric_limits<int>::max(), static_cast<std::int64_t>(grid.SX) * grid.SY * 2));
        while (!queue.empty() && activated < quota && tries < max_tries) {
            const auto [cx, cy] = queue.front();
            queue.pop_front();
            ++tries;

            const std::int64_t idx = grid.lin_index(cx, cy, 0);
            if (activate_site(idx)) {
                ++activated;
            }

            const int dxs[4] = {1, -1, 0, 0};
            const int dys[4] = {0, 0, 1, -1};
            for (int dir = 0; dir < 4; ++dir) {
                int nx = (cx + dxs[dir]) % grid.SX;
                if (nx < 0) nx += grid.SX;
                int ny = (cy + dys[dir]) % grid.SY;
                if (ny < 0) ny += grid.SY;
                const std::size_t v_idx = static_cast<std::size_t>(nx + static_cast<std::int64_t>(grid.SX) * ny);
                if (!visited[v_idx]) {
                    visited[v_idx] = 1;
                    queue.push_back({nx, ny});
                }
            }
        }
    }
    return activated;
}

const char* initial_base_layout_name(const InitialBaseLayout layout)
{
    switch (layout) {
        case InitialBaseLayout::Clustered:
            return "clustered";
        case InitialBaseLayout::Blocks:
            return "blocks";
        case InitialBaseLayout::Alternating:
            return "alternating";
        case InitialBaseLayout::Random:
        default:
            return "random";
    }
}

struct DecodedValue {
    bool never_activated = false;
    bool blocked = false;
    int color_1b = -1;
    int color_idx = -1;
    int time = -1;
};


struct FrontCandidate {
    std::uint64_t activator = std::numeric_limits<std::uint64_t>::max();
    std::uint8_t color_idx = std::numeric_limits<std::uint8_t>::max();
    std::uint64_t edge_bit = std::numeric_limits<std::uint64_t>::max();

    FrontCandidate() = default;

    FrontCandidate(const std::int64_t activator_, const int color_idx_)
        : activator(static_cast<std::uint64_t>(activator_)),
          color_idx(static_cast<std::uint8_t>(color_idx_)) {}

    FrontCandidate(const std::int64_t activator_, const int color_idx_, const std::uint64_t edge_bit_)
        : activator(static_cast<std::uint64_t>(activator_)),
          color_idx(static_cast<std::uint8_t>(color_idx_)),
          edge_bit(edge_bit_) {}
};

struct NeighborBond {
    std::int64_t idx = -1;
    std::uint64_t edge_bit = std::numeric_limits<std::uint64_t>::max();
};

inline int collect_neighbors(const GridRegular& grid, const std::int64_t idx, std::int64_t out[6])
{
    if (grid.dim == 3 && grid.grow_axis == 2) {
        const std::uint64_t uidx = static_cast<std::uint64_t>(idx);
        const std::uint64_t ustride = static_cast<std::uint64_t>(grid.stride_z);
        const std::uint64_t uz = uidx / ustride;
        const std::uint64_t rem = uidx - uz * ustride;
        const std::uint64_t uSX = static_cast<std::uint64_t>(grid.SX);
        const std::uint64_t uy = rem / uSX;
        const std::uint64_t ux = rem - uy * uSX;

        int n = 0;
        out[n++] = (ux == 0u) ? (idx + (grid.SX - 1)) : (idx - 1);
        out[n++] = (ux + 1u == uSX) ? (idx - (grid.SX - 1)) : (idx + 1);

        const std::int64_t y_wrap = static_cast<std::int64_t>(grid.SX) * (grid.SY - 1);
        out[n++] = (uy == 0u) ? (idx + y_wrap) : (idx - grid.SX);
        out[n++] = (uy + 1u == static_cast<std::uint64_t>(grid.SY)) ? (idx - y_wrap) : (idx + grid.SX);

        if (uz > 0u) out[n++] = idx - grid.stride_z;
        if (static_cast<int>(uz) < grid.SZ - 1) out[n++] = idx + grid.stride_z;
        return n;
    }

    int n = 0;

    const std::int64_t xm = grid.neighbor_xm(idx);
    const std::int64_t xp = grid.neighbor_xp(idx);
    if (xm >= 0) out[n++] = xm;
    if (xp >= 0) out[n++] = xp;

    if (grid.dim >= 2) {
        const std::int64_t ym = grid.neighbor_ym(idx);
        const std::int64_t yp = grid.neighbor_yp(idx);
        if (ym >= 0) out[n++] = ym;
        if (yp >= 0) out[n++] = yp;
    }

    if (grid.dim == 3) {
        const std::int64_t zm = grid.neighbor_zm(idx);
        const std::int64_t zp = grid.neighbor_zp(idx);
        if (zm >= 0) out[n++] = zm;
        if (zp >= 0) out[n++] = zp;
    }

    return n;
}

inline int collect_neighbor_bonds(const GridRegular& grid, const std::int64_t idx, NeighborBond out[6])
{
    if (grid.dim == 3 && grid.grow_axis == 2) {
        const std::uint64_t uidx = static_cast<std::uint64_t>(idx);
        const std::uint64_t ustride = static_cast<std::uint64_t>(grid.stride_z);
        const std::uint64_t uz = uidx / ustride;
        const std::uint64_t rem = uidx - uz * ustride;
        const std::uint64_t uSX = static_cast<std::uint64_t>(grid.SX);
        const std::uint64_t uy = rem / uSX;
        const std::uint64_t ux = rem - uy * uSX;

        const std::uint64_t y_offset = static_cast<std::uint64_t>(grid.total_size);
        const std::uint64_t z_offset = 2ull * y_offset;
        const std::int64_t y_wrap = static_cast<std::int64_t>(grid.SX) * (grid.SY - 1);

        int n = 0;
        const std::int64_t xm = (ux == 0u) ? (idx + (grid.SX - 1)) : (idx - 1);
        const std::int64_t xp = (ux + 1u == uSX) ? (idx - (grid.SX - 1)) : (idx + 1);
        out[n++] = NeighborBond{xm, static_cast<std::uint64_t>(xm)};
        out[n++] = NeighborBond{xp, uidx};

        const std::int64_t ym = (uy == 0u) ? (idx + y_wrap) : (idx - grid.SX);
        const std::int64_t yp = (uy + 1u == static_cast<std::uint64_t>(grid.SY)) ? (idx - y_wrap) : (idx + grid.SX);
        out[n++] = NeighborBond{ym, y_offset + static_cast<std::uint64_t>(ym)};
        out[n++] = NeighborBond{yp, y_offset + uidx};

        if (uz > 0u) {
            const std::int64_t zm = idx - grid.stride_z;
            out[n++] = NeighborBond{zm, z_offset + static_cast<std::uint64_t>(zm)};
        }
        if (static_cast<int>(uz) < grid.SZ - 1) {
            out[n++] = NeighborBond{idx + grid.stride_z, z_offset + uidx};
        }
        return n;
    }

    int n = 0;

    const std::int64_t xm = grid.neighbor_xm(idx);
    const std::int64_t xp = grid.neighbor_xp(idx);
    if (xm >= 0) out[n++] = NeighborBond{xm, static_cast<std::uint64_t>(xm)};
    if (xp >= 0) out[n++] = NeighborBond{xp, static_cast<std::uint64_t>(idx)};

    if (grid.dim >= 2) {
        const std::uint64_t y_offset = static_cast<std::uint64_t>(grid.total_size);
        const std::int64_t ym = grid.neighbor_ym(idx);
        const std::int64_t yp = grid.neighbor_yp(idx);
        if (ym >= 0) out[n++] = NeighborBond{ym, y_offset + static_cast<std::uint64_t>(ym)};
        if (yp >= 0) out[n++] = NeighborBond{yp, y_offset + static_cast<std::uint64_t>(idx)};
    }

    if (grid.dim == 3) {
        const std::uint64_t z_offset = 2ull * static_cast<std::uint64_t>(grid.total_size);
        const std::int64_t zm = grid.neighbor_zm(idx);
        const std::int64_t zp = grid.neighbor_zp(idx);
        if (zm >= 0) out[n++] = NeighborBond{zm, z_offset + static_cast<std::uint64_t>(zm)};
        if (zp >= 0) out[n++] = NeighborBond{zp, z_offset + static_cast<std::uint64_t>(idx)};
    }

    return n;
}

inline std::uint64_t dynamic_bond_key(const int direction, const std::int64_t lower_idx)
{
    return (static_cast<std::uint64_t>(direction) << 62) |
           (static_cast<std::uint64_t>(lower_idx) & ((1ull << 62) - 1ull));
}

struct DynamicTestedBondBitmap {
    std::array<std::vector<std::uint64_t>, 3> words_by_direction;

    void ensure_capacity(const std::size_t total_sites)
    {
        const std::size_t needed = (total_sites + 63u) >> 6;
        for (auto& words : words_by_direction) {
            if (needed > words.size()) {
                if (needed > words.capacity()) {
                    words.reserve(needed + (needed >> 2));
                }
                words.resize(needed, 0ull);
            }
        }
    }

    inline bool mark_if_new(const std::uint64_t key)
    {
        const int direction = static_cast<int>(key >> 62);
        const std::uint64_t idx = key & ((1ull << 62) - 1ull);
        const std::size_t word_idx = static_cast<std::size_t>(idx >> 6);
        const std::uint64_t mask = 1ull << (idx & 63ull);

        auto& words = words_by_direction[static_cast<std::size_t>(direction)];
        if (__builtin_expect(word_idx >= words.size(), 0)) {
            words.resize(word_idx + 1u, 0ull);
        }

        const bool is_new = (words[word_idx] & mask) == 0ull;
        words[word_idx] |= mask;
        return is_new;
    }
};

inline int collect_neighbor_bonds_dynamic(const GridRegular& grid, const std::int64_t idx, NeighborBond out[6])
{
    if (grid.dim == 3 && grid.grow_axis == 2) {
        const std::uint64_t uidx = static_cast<std::uint64_t>(idx);
        const std::uint64_t ustride = static_cast<std::uint64_t>(grid.stride_z);
        const std::uint64_t uz = uidx / ustride;
        const std::uint64_t rem = uidx - uz * ustride;
        const std::uint64_t uSX = static_cast<std::uint64_t>(grid.SX);
        const std::uint64_t uy = rem / uSX;
        const std::uint64_t ux = rem - uy * uSX;

        const std::int64_t y_wrap = static_cast<std::int64_t>(grid.SX) * (grid.SY - 1);

        int n = 0;
        const std::int64_t xm = (ux == 0u) ? (idx + (grid.SX - 1)) : (idx - 1);
        const std::int64_t xp = (ux + 1u == uSX) ? (idx - (grid.SX - 1)) : (idx + 1);
        out[n++] = NeighborBond{xm, dynamic_bond_key(0, xm)};
        out[n++] = NeighborBond{xp, dynamic_bond_key(0, idx)};

        const std::int64_t ym = (uy == 0u) ? (idx + y_wrap) : (idx - grid.SX);
        const std::int64_t yp = (uy + 1u == static_cast<std::uint64_t>(grid.SY)) ? (idx - y_wrap) : (idx + grid.SX);
        out[n++] = NeighborBond{ym, dynamic_bond_key(1, ym)};
        out[n++] = NeighborBond{yp, dynamic_bond_key(1, idx)};

        if (uz > 0u) {
            const std::int64_t zm = idx - grid.stride_z;
            out[n++] = NeighborBond{zm, dynamic_bond_key(2, zm)};
        }
        if (static_cast<int>(uz) < grid.SZ - 1) {
            out[n++] = NeighborBond{idx + grid.stride_z, dynamic_bond_key(2, idx)};
        }
        return n;
    }

    int n = 0;

    const std::int64_t xm = grid.neighbor_xm(idx);
    const std::int64_t xp = grid.neighbor_xp(idx);
    if (xm >= 0) out[n++] = NeighborBond{xm, dynamic_bond_key(0, xm)};
    if (xp >= 0) out[n++] = NeighborBond{xp, dynamic_bond_key(0, idx)};

    if (grid.dim >= 2) {
        const std::int64_t ym = grid.neighbor_ym(idx);
        const std::int64_t yp = grid.neighbor_yp(idx);
        if (ym >= 0) out[n++] = NeighborBond{ym, dynamic_bond_key(1, ym)};
        if (yp >= 0) out[n++] = NeighborBond{yp, dynamic_bond_key(1, idx)};
    }

    if (grid.dim == 3) {
        const std::int64_t zm = grid.neighbor_zm(idx);
        const std::int64_t zp = grid.neighbor_zp(idx);
        if (zm >= 0) out[n++] = NeighborBond{zm, dynamic_bond_key(2, zm)};
        if (zp >= 0) out[n++] = NeighborBond{zp, dynamic_bond_key(2, idx)};
    }

    return n;
}

struct OpenBondGraph {
    std::vector<std::size_t> offsets;
    std::vector<std::int64_t> neighbors;

    OpenBondGraph() = default;

    OpenBondGraph(const std::int64_t total_size,
                  const std::vector<std::pair<std::uint64_t, std::uint64_t>>& edge_pairs)
    {
        build(total_size, edge_pairs);
    }

    void build(const std::int64_t total_size,
               const std::vector<std::pair<std::uint64_t, std::uint64_t>>& edge_pairs)
    {
        offsets.assign(static_cast<std::size_t>(total_size) + 1u, 0u);

        for (const auto& edge : edge_pairs) {
            if (static_cast<std::int64_t>(edge.first) >= total_size ||
                static_cast<std::int64_t>(edge.second) >= total_size) {
                continue;
            }
            ++offsets[static_cast<std::size_t>(edge.first) + 1u];
        }

        for (std::size_t i = 1; i <= static_cast<std::size_t>(total_size); ++i) {
            offsets[i] += offsets[i - 1u];
        }

        neighbors.assign(edge_pairs.size(), 0);
        std::vector<std::size_t> cursor = offsets;
        for (const auto& edge : edge_pairs) {
            if (static_cast<std::int64_t>(edge.first) >= total_size ||
                static_cast<std::int64_t>(edge.second) >= total_size) {
                continue;
            }
            neighbors[cursor[static_cast<std::size_t>(edge.first)]++] = static_cast<std::int64_t>(edge.second);
        }
    }
};

struct ComponentSummary {
    std::int64_t seed = -1;
    std::int64_t size = 0;
};

struct TimeSplit {
    std::int64_t pre = 0;
    std::int64_t post = 0;
};

std::vector<std::int64_t> shortest_open_bond_path_single_color(
    const GridRegular& grid,
    const OpenBondGraph& graph,
    const int active_val,
    const std::function<int(std::int64_t)>& get_site,
    const int target_height = -1)
{
    const int top_coord = (target_height >= 0)
        ? std::min(target_height, grid.grow_top_coord())
        : grid.grow_top_coord();
    std::vector<char> visited(static_cast<std::size_t>(grid.total_size), 0);
    std::vector<std::int64_t> parent(static_cast<std::size_t>(grid.total_size), -2);
    std::vector<std::int64_t> queue;
    queue.reserve(static_cast<std::size_t>(compute_base_size(grid)));

    for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
        if (get_site(idx) != active_val) continue;
        if (grid.grow_coord(idx) != 0) continue;
        visited[static_cast<std::size_t>(idx)] = 1;
        parent[static_cast<std::size_t>(idx)] = -1;
        queue.push_back(idx);
    }

    std::int64_t target = -1;
    for (std::size_t qi = 0; qi < queue.size(); ++qi) {
        const std::int64_t u = queue[qi];
        if (grid.grow_coord(u) == top_coord) {
            target = u;
            break;
        }

        const std::size_t begin = graph.offsets[static_cast<std::size_t>(u)];
        const std::size_t end = graph.offsets[static_cast<std::size_t>(u) + 1u];
        for (std::size_t k = begin; k < end; ++k) {
            const std::int64_t v = static_cast<std::int64_t>(graph.neighbors[k]);
            if (visited[static_cast<std::size_t>(v)]) continue;
            if (get_site(v) != active_val) continue;
            visited[static_cast<std::size_t>(v)] = 1;
            parent[static_cast<std::size_t>(v)] = u;
            queue.push_back(v);
        }
    }

    std::vector<std::int64_t> path;
    if (target < 0) return path;

    for (std::int64_t cur = target; cur >= 0; cur = parent[static_cast<std::size_t>(cur)]) {
        path.push_back(cur);
    }
    std::reverse(path.begin(), path.end());
    return path;
}

std::vector<std::int64_t> shortest_site_path_single_color(
    const GridRegular& grid,
    const int active_val,
    const std::function<int(std::int64_t)>& get_site,
    const int target_height = -1)
{
    const int top_coord = (target_height >= 0)
        ? std::min(target_height, grid.grow_top_coord())
        : grid.grow_top_coord();
    std::vector<std::int64_t> parent(static_cast<std::size_t>(grid.total_size), -2);
    std::vector<std::int64_t> current;
    std::vector<std::int64_t> next;
    current.reserve(static_cast<std::size_t>(compute_base_size(grid)));
    next.reserve(static_cast<std::size_t>(compute_base_size(grid)));

    for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
        if (grid.grow_coord(idx) != 0) continue;
        if (get_site(idx) != active_val) continue;
        parent[static_cast<std::size_t>(idx)] = -1;
        current.push_back(idx);
    }

    std::int64_t reached_top = -1;
    std::int64_t neigh[6];

    while (!current.empty() && reached_top < 0) {
        next.clear();

        for (const std::int64_t u : current) {
            if (grid.grow_coord(u) == top_coord) {
                reached_top = u;
                break;
            }

            const int nneigh = collect_neighbors(grid, u, neigh);
            for (int ni = 0; ni < nneigh; ++ni) {
                const std::int64_t v = neigh[ni];
                if (parent[static_cast<std::size_t>(v)] != -2) continue;
                if (get_site(v) != active_val) continue;

                parent[static_cast<std::size_t>(v)] = u;
                next.push_back(v);
            }
        }

        current.swap(next);
    }

    if (reached_top < 0) return {};

    std::vector<std::int64_t> path;
    for (std::int64_t at = reached_top; at != -1; at = parent[static_cast<std::size_t>(at)]) {
        path.push_back(at);
    }
    std::reverse(path.begin(), path.end());
    return path;
}

struct TestedBondBitmap {
    const GridRegular& grid;
    std::vector<std::uint64_t> words;

    explicit TestedBondBitmap(const GridRegular& grid_)
        : grid(grid_),
          words((static_cast<std::size_t>(grid_.dim) *
                     static_cast<std::size_t>(grid_.total_size) +
                 63u) / 64u,
                0u) {}

    std::uint64_t edge_index(const std::int64_t u, const std::int64_t v) const {
        const std::int64_t lo = std::min(u, v);
        const std::int64_t hi = std::max(u, v);
        const std::int64_t diff = hi - lo;

        // X bonds occupy [0, total_size). X is periodic for the 2D/3D
        // geometries used here, so the wrap bond is anchored at x = SX - 1.
        if (lo / grid.SX == hi / grid.SX) {
            if (diff == 1) {
                return static_cast<std::uint64_t>(lo);
            }
            if (diff == grid.SX - 1) {
                return static_cast<std::uint64_t>(hi);
            }
        }

        if (grid.dim >= 2) {
            const std::uint64_t y_offset = static_cast<std::uint64_t>(grid.total_size);
            if (lo % grid.SX == hi % grid.SX) {
                if (diff == grid.SX) {
                    return y_offset + static_cast<std::uint64_t>(lo);
                }
                // Y is periodic only when growth is along Z (3D).
                if (grid.grow_axis != 1 &&
                    diff == static_cast<std::int64_t>(grid.SX) * (grid.SY - 1) &&
                    lo / grid.stride_z == hi / grid.stride_z) {
                    return y_offset + static_cast<std::uint64_t>(hi);
                }
            }
        }

        if (grid.dim == 3 && diff == grid.stride_z) {
            const std::uint64_t z_offset = 2ull * static_cast<std::uint64_t>(grid.total_size);
            return z_offset + static_cast<std::uint64_t>(lo);
        }

        throw std::runtime_error("TestedBondBitmap: non-neighbor bond");
    }

    bool mark_if_new(const std::int64_t u, const std::int64_t v) {
        const std::uint64_t bit = edge_index(u, v);
        return mark_if_new(bit);
    }

    bool mark_if_new(const std::uint64_t bit) {
        const std::size_t word_idx = static_cast<std::size_t>(bit >> 6u);
        const std::uint64_t mask = 1ull << (bit & 63u);
        std::uint64_t& word = words[word_idx];
        if ((word & mask) != 0u) return false;
        word |= mask;
        return true;
    }

    void mark_open(const std::int64_t u, const std::int64_t v) {
        const std::uint64_t bit = edge_index(u, v);
        mark_open(bit);
    }

    void mark_open(const std::uint64_t bit) {
        words[static_cast<std::size_t>(bit >> 6u)] |= (1ull << (bit & 63u));
    }

    bool contains(const std::int64_t u, const std::int64_t v) const {
        const std::uint64_t bit = edge_index(u, v);
        return contains(bit);
    }

    bool contains(const std::uint64_t bit) const {
        const std::uint64_t word = words[static_cast<std::size_t>(bit >> 6u)];
        return (word & (1ull << (bit & 63u))) != 0u;
    }
};

inline bool mark_bond_if_new(TestedBondBitmap& tested_bonds,
                             const std::int64_t u,
                             const std::int64_t v)
{
    return tested_bonds.mark_if_new(u, v);
}

std::vector<std::int64_t> shortest_open_bond_path_single_color(
    const GridRegular& grid,
    const TestedBondBitmap& open_bonds,
    const int active_val,
    const std::function<int(std::int64_t)>& get_site,
    const int target_height = -1)
{
    const int top_coord = (target_height >= 0)
        ? std::min(target_height, grid.grow_top_coord())
        : grid.grow_top_coord();
    std::vector<std::int64_t> parent(static_cast<std::size_t>(grid.total_size), -2);
    std::vector<std::int64_t> current;
    std::vector<std::int64_t> next;
    current.reserve(static_cast<std::size_t>(compute_base_size(grid)));
    next.reserve(static_cast<std::size_t>(compute_base_size(grid)));

    for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
        if (grid.grow_coord(idx) != 0) continue;
        if (get_site(idx) != active_val) continue;
        parent[static_cast<std::size_t>(idx)] = -1;
        current.push_back(idx);
    }

    std::int64_t reached_top = -1;
    std::int64_t neigh[6];

    while (!current.empty() && reached_top < 0) {
        next.clear();

        for (const std::int64_t u : current) {
            if (grid.grow_coord(u) == top_coord) {
                reached_top = u;
                break;
            }

            const int nneigh = collect_neighbors(grid, u, neigh);
            for (int ni = 0; ni < nneigh; ++ni) {
                const std::int64_t v = neigh[ni];
                if (parent[static_cast<std::size_t>(v)] != -2) continue;
                if (get_site(v) != active_val) continue;
                if (!open_bonds.contains(u, v)) continue;

                parent[static_cast<std::size_t>(v)] = u;
                next.push_back(v);
            }
        }

        current.swap(next);
    }

    if (reached_top < 0) return {};

    std::vector<std::int64_t> path;
    for (std::int64_t at = reached_top; at != -1; at = parent[static_cast<std::size_t>(at)]) {
        path.push_back(at);
    }
    std::reverse(path.begin(), path.end());
    return path;
}

inline double topology_uniform01(std::mt19937_64& rng)
{
    return std::generate_canonical<double, 53>(rng);
}

struct FastSlotMap {
    struct Entry {
        std::int64_t key = -1;
        int val = -1;
    };
    std::vector<Entry> table;
    std::vector<uint32_t> touched_slots;
    uint32_t mask = 0;

    void ensure_capacity(const std::size_t expected) {
        std::size_t cap = 256;
        while (cap < expected * 2) cap <<= 1;
        if (cap > table.size()) {
            table.assign(cap, {-1, -1});
            mask = static_cast<uint32_t>(cap - 1);
            touched_slots.reserve(expected);
        }
    }

    inline int find(const std::int64_t key) const {
        if (mask == 0) return -1;
        uint32_t h = static_cast<uint32_t>((static_cast<std::uint64_t>(key) * 11400714819323198485ull) >> 32) & mask;
        while (table[h].key != -1) {
            if (table[h].key == key) return table[h].val;
            h = (h + 1) & mask;
        }
        return -1;
    }

    inline void insert(const std::int64_t key, const int val) {
        if (mask == 0 || (touched_slots.size() * 2 >= mask)) {
            rehash(table.empty() ? 512 : table.size() * 2);
        }
        uint32_t h = static_cast<uint32_t>((static_cast<std::uint64_t>(key) * 11400714819323198485ull) >> 32) & mask;
        while (table[h].key != -1 && table[h].key != key) {
            h = (h + 1) & mask;
        }
        if (table[h].key == -1) {
            table[h].key = key;
            touched_slots.push_back(h);
        }
        table[h].val = val;
    }

    void rehash(const std::size_t new_cap) {
        std::vector<Entry> old = std::move(table);
        std::vector<uint32_t> old_touched = std::move(touched_slots);
        table.assign(new_cap, {-1, -1});
        mask = static_cast<uint32_t>(new_cap - 1);
        touched_slots.reserve(old_touched.size() * 2);
        for (const uint32_t slot : old_touched) {
            if (old[slot].key != -1) {
                insert(old[slot].key, old[slot].val);
            }
        }
    }

    inline void clear() {
        for (const uint32_t h : touched_slots) {
            table[h].key = -1;
            table[h].val = -1;
        }
        touched_slots.clear();
    }
};

struct SparseFrontCandidates {
    // A site on the regular lattice has at most one candidate per incident
    // bond: four in 2D and six in 3D. Most touched targets (~95%+) only ever
    // receive 1 candidate in a step, so store the 1st candidate inline and
    // allocate overflow slots lazily only when count >= 2.
    static constexpr int max_candidates_per_target = 6;

    std::vector<std::int64_t> touched_targets;
    std::vector<int> slot_of_target;
    FastSlotMap sparse_slot_of_target;
    std::vector<FrontCandidate> first_cand;
    std::vector<int> overflow_idx;
    std::vector<std::array<FrontCandidate, max_candidates_per_target - 1>> extra_cands;
    std::vector<unsigned char> counts;
    bool sparse_lookup = false;

    explicit SparseFrontCandidates(const std::int64_t nsites = 0,
                                   const bool sparse_lookup_ = false)
        : slot_of_target(sparse_lookup_
                             ? 0u
                             : static_cast<std::size_t>(nsites),
                         -1),
          sparse_lookup(sparse_lookup_)
    {
    }

    void resize_site_count(const std::int64_t nsites) {
        if (sparse_lookup) return;
        slot_of_target.resize(static_cast<std::size_t>(nsites), -1);
    }

    void reserve_frontier(const std::size_t expected_targets) {
        touched_targets.reserve(expected_targets);
        first_cand.reserve(expected_targets);
        overflow_idx.reserve(expected_targets);
        extra_cands.reserve(std::max<std::size_t>(64u, expected_targets / 12u));
        counts.reserve(expected_targets);
        if (sparse_lookup) {
            sparse_slot_of_target.ensure_capacity(expected_targets);
        }
    }

    void clear() {
        if (sparse_lookup) {
            sparse_slot_of_target.clear();
        } else {
            for (const std::int64_t target : touched_targets) {
                slot_of_target[static_cast<std::size_t>(target)] = -1;
            }
        }
        touched_targets.clear();
        first_cand.clear();
        overflow_idx.clear();
        extra_cands.clear();
        counts.clear();
    }

    void add(const std::int64_t target, const FrontCandidate candidate) {
        int slot = -1;
        if (sparse_lookup) {
            slot = sparse_slot_of_target.find(target);
        } else {
            slot = slot_of_target[static_cast<std::size_t>(target)];
        }

        if (slot < 0) {
            slot = static_cast<int>(counts.size());
            if (sparse_lookup) {
                sparse_slot_of_target.insert(target, slot);
            } else {
                slot_of_target[static_cast<std::size_t>(target)] = slot;
            }
            touched_targets.push_back(target);
            first_cand.push_back(candidate);
            overflow_idx.push_back(-1);
            counts.push_back(1);
            return;
        }

        unsigned char& count = counts[static_cast<std::size_t>(slot)];
        if (count < max_candidates_per_target) {
            int ov = overflow_idx[static_cast<std::size_t>(slot)];
            if (ov < 0) {
                ov = static_cast<int>(extra_cands.size());
                overflow_idx[static_cast<std::size_t>(slot)] = ov;
                extra_cands.emplace_back();
            }
            extra_cands[static_cast<std::size_t>(ov)][static_cast<std::size_t>(count - 1)] = candidate;
            ++count;
        }
    }

    inline FrontCandidate candidate(const std::size_t slot, const int idx) const {
        if (idx == 0) {
            return first_cand[slot];
        }
        const int ov = overflow_idx[slot];
        return extra_cands[static_cast<std::size_t>(ov)][static_cast<std::size_t>(idx - 1)];
    }
};

inline DecodedValue decode_animation_value(const long long code,
                                           const int species_factor)
{
    DecodedValue out;

    if (code == -1) {
        out.never_activated = true;
        return out;
    }

    if (code == 0) {
        out.blocked = true;
        return out;
    }

    out.color_1b = static_cast<int>(code / species_factor);
    out.color_idx = out.color_1b - 1;
    out.time = static_cast<int>(code % species_factor);
    return out;
}

inline bool is_active_color_site_encoded(const std::vector<NetworkPattern::state_t>& activation_code,
                                         const std::int64_t idx,
                                         const int color_idx,
                                         const int species_factor,
                                         int* time_out = nullptr)
{
    const long long code =
        static_cast<long long>(activation_code[static_cast<std::size_t>(idx)]);

    const DecodedValue dv = decode_animation_value(code, species_factor);

    if (dv.never_activated || dv.blocked) return false;
    if (dv.color_idx != color_idx) return false;

    if (time_out) *time_out = dv.time;
    return true;
}

inline double mean_slice(const std::vector<double>& x, const int a, const int b)
{
    if (a >= b) return 0.0;
    double s = 0.0;
    for (int i = a; i < b; ++i) s += x[i];
    return s / static_cast<double>(b - a);
}

inline double std_slice(const std::vector<double>& x, const int a, const int b, const double mu)
{
    if (a >= b) return 0.0;
    double s = 0.0;
    for (int i = a; i < b; ++i) {
        const double d = x[i] - mu;
        s += d * d;
    }
    return std::sqrt(s / static_cast<double>(b - a));
}

inline std::vector<double> moving_average(const std::vector<double>& x, const int window)
{
    if (x.empty() || window <= 1) return x;

    std::vector<double> out(x.size(), 0.0);
    double acc = 0.0;
    int left = 0;

    for (int right = 0; right < static_cast<int>(x.size()); ++right) {
        acc += x[right];
        while (right - left + 1 > window) {
            acc -= x[left];
            ++left;
        }
        out[right] = acc / static_cast<double>(right - left + 1);
    }

    return out;
}

inline std::vector<double> centered_moving_average(const std::vector<double>& x, const int window)
{
    if (x.empty() || window <= 1) return x;

    const int n = static_cast<int>(x.size());
    const int half_left = window / 2;
    const int half_right = window - half_left - 1;

    std::vector<double> prefix(static_cast<std::size_t>(n + 1), 0.0);
    for (int i = 0; i < n; ++i) {
        prefix[static_cast<std::size_t>(i + 1)] =
            prefix[static_cast<std::size_t>(i)] + x[static_cast<std::size_t>(i)];
    }

    std::vector<double> out(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const int a = std::max(0, i - half_left);
        const int b = std::min(n, i + half_right + 1);
        out[static_cast<std::size_t>(i)] =
            (prefix[static_cast<std::size_t>(b)] - prefix[static_cast<std::size_t>(a)]) /
            static_cast<double>(b - a);
    }

    return out;
}

inline std::vector<double> centered_moving_average_tail(const std::vector<double>& x,
                                                       const int window,
                                                       const std::size_t start_idx)
{
    if (start_idx >= x.size()) return {};
    if (window <= 1) {
        return std::vector<double>(
            x.begin() + static_cast<std::ptrdiff_t>(start_idx),
            x.end());
    }

    const int n = static_cast<int>(x.size() - start_idx);
    const int half_left = window / 2;
    const int half_right = window - half_left - 1;

    std::vector<double> prefix(static_cast<std::size_t>(n + 1), 0.0);
    for (int i = 0; i < n; ++i) {
        prefix[static_cast<std::size_t>(i + 1)] =
            prefix[static_cast<std::size_t>(i)] +
            x[start_idx + static_cast<std::size_t>(i)];
    }

    std::vector<double> out(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const int a = std::max(0, i - half_left);
        const int b = std::min(n, i + half_right + 1);
        out[static_cast<std::size_t>(i)] =
            (prefix[static_cast<std::size_t>(b)] - prefix[static_cast<std::size_t>(a)]) /
            static_cast<double>(b - a);
    }

    return out;
}

inline void block_mean_regular_time(const std::vector<int>& t,
                                    const std::vector<double>& y,
                                    const int window_block,
                                    std::vector<double>& t_center,
                                    std::vector<double>& j_w,
                                    const std::size_t t_start_idx = 0)
{
    t_center.clear();
    j_w.clear();

    if (window_block < 1) {
        throw std::runtime_error("block_mean_regular_time: window_block deve ser >= 1");
    }

    if (t_start_idx >= t.size()) return;

    const int n = std::min(
        static_cast<int>(t.size() - t_start_idx),
        static_cast<int>(y.size()));
    const int n_blocks = n / window_block;
    if (n_blocks <= 0) return;

    t_center.reserve(static_cast<std::size_t>(n_blocks));
    j_w.reserve(static_cast<std::size_t>(n_blocks));

    for (int k = 0; k < n_blocks; ++k) {
        const int i0 = k * window_block;
        const int i1 = i0 + window_block;
        double st = 0.0;
        double sy = 0.0;
        int count = 0;

        for (int i = i0; i < i1; ++i) {
            const double yi = y[static_cast<std::size_t>(i)];
            if (!std::isfinite(yi)) continue;
            st += static_cast<double>(
                t[t_start_idx + static_cast<std::size_t>(i)]);
            sy += yi;
            ++count;
        }

        if (count == 0) continue;
        t_center.push_back(st / static_cast<double>(count));
        j_w.push_back(sy / static_cast<double>(count));
    }
}

inline std::vector<double> build_mean_p_series(const TimeSeries& ts)
{
    if (ts.t.empty()) {
        throw std::runtime_error("build_mean_p_series: TimeSeries.t vazio");
    }
    if (ts.num_colors <= 0) {
        throw std::runtime_error("build_mean_p_series: TimeSeries.num_colors inválido");
    }
    if (static_cast<int>(ts.p_t.size()) != ts.num_colors) {
        throw std::runtime_error("build_mean_p_series: p_t.size() incompatível com num_colors");
    }
    if (static_cast<int>(ts.f_t.size()) != ts.num_colors) {
        throw std::runtime_error("build_mean_p_series: f_t.size() incompatível com num_colors");
    }

    const std::size_t T = ts.t.size();
    std::vector<double> p_mean(T, 0.0);

    for (const auto& row : ts.p_t) {
        if (row.size() != T) {
            throw std::runtime_error("build_mean_p_series: linhas de p_t com tamanhos diferentes de t");
        }
        for (std::size_t i = 0; i < T; ++i) {
            p_mean[i] += row[i];
        }
    }

    for (const auto& row : ts.f_t) {
        if (row.size() != T) {
            throw std::runtime_error("build_mean_p_series: linhas de f_t com tamanhos diferentes de t");
        }
    }

    const double inv = 1.0 / static_cast<double>(ts.p_t.size());
    for (double& v : p_mean) v *= inv;

    return p_mean;
}

inline double estimate_t_eq_from_series(const std::vector<int>& t,
                                        const std::vector<double>& p,
                                        const int window_roll = 15,
                                        const int window_block = 10,
                                        const int min_stable_steps = 15,
                                        const double rel_tol = 2.5e-2,
                                        const double abs_tol = 1.0e-6,
                                        const double s_prime_threshold = 1.0e-5,
                                        const bool require_target = false,
                                        const double target = 0.0,
                                        const int validation_window_steps = 0,
                                        const std::size_t start_idx = 0)
{
    if (t.empty()) {
        throw std::runtime_error("estimate_t_eq_from_series: t vazio");
    }
    if (p.size() != t.size()) {
        throw std::runtime_error("estimate_t_eq_from_series: p.size != t.size");
    }
    if (start_idx >= t.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const std::vector<double> p_smoothed =
        centered_moving_average_tail(p, window_roll, start_idx);

    std::vector<double> t_j;
    std::vector<double> j_w;
    block_mean_regular_time(t, p_smoothed, window_block, t_j, j_w, start_idx);
    if (j_w.size() < 3) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const int ns = static_cast<int>(j_w.size()) - 1;
    std::vector<double> s(static_cast<std::size_t>(ns), 0.0);
    std::vector<double> t_s(static_cast<std::size_t>(ns), 0.0);
    for (int i = 0; i < ns; ++i) {
        s[static_cast<std::size_t>(i)] =
            std::abs(j_w[static_cast<std::size_t>(i + 1)] - j_w[static_cast<std::size_t>(i)]);
        t_s[static_cast<std::size_t>(i)] =
            0.5 * (t_j[static_cast<std::size_t>(i)] + t_j[static_cast<std::size_t>(i + 1)]);
    }

    if (ns < 2) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    int stable_run = 0;
    const int stable_links_required =
        std::max(1, static_cast<int>(std::ceil(
            static_cast<double>(min_stable_steps) /
            static_cast<double>(std::max(1, window_block)))));
    const int validation_links_required =
        validation_window_steps > 0
            ? std::max(1, static_cast<int>(std::ceil(
                static_cast<double>(validation_window_steps) /
                static_cast<double>(std::max(1, window_block)))))
            : 0;

    auto stationary_validation_ok = [&](const int first_point,
                                        const int last_point) -> bool {
        const int n_points = last_point - first_point + 1;
        if (n_points < 3) return false;

        const int edge_count = std::max(1, n_points / 3);
        double first_mean = 0.0;
        double last_mean = 0.0;
        for (int k = 0; k < edge_count; ++k) {
            first_mean += j_w[static_cast<std::size_t>(first_point + k)];
            last_mean += j_w[static_cast<std::size_t>(last_point - k)];
        }
        first_mean /= static_cast<double>(edge_count);
        last_mean /= static_cast<double>(edge_count);

        const double drift_scale =
            std::max(std::max(std::abs(first_mean), std::abs(last_mean)),
                     1.0e-12);
        const double drift_threshold = std::max(abs_tol, rel_tol * drift_scale);
        if (std::abs(last_mean - first_mean) > drift_threshold) {
            return false;
        }

        double sum_x = 0.0;
        double sum_y = 0.0;
        double sum_xx = 0.0;
        double sum_xy = 0.0;
        for (int k = first_point; k <= last_point; ++k) {
            const double x =
                t_j[static_cast<std::size_t>(k)] -
                t_j[static_cast<std::size_t>(first_point)];
            const double y = j_w[static_cast<std::size_t>(k)];
            sum_x += x;
            sum_y += y;
            sum_xx += x * x;
            sum_xy += x * y;
        }
        const double n = static_cast<double>(n_points);
        const double denom = n * sum_xx - sum_x * sum_x;
        if (denom > 0.0) {
            const double slope = (n * sum_xy - sum_x * sum_y) / denom;
            const double projected_drift =
                std::abs(slope) *
                (t_j[static_cast<std::size_t>(last_point)] -
                 t_j[static_cast<std::size_t>(first_point)]);
            if (projected_drift > drift_threshold) {
                return false;
            }
        }

        if (require_target) {
            const double target_threshold =
                std::max(abs_tol,
                         rel_tol * std::max(std::abs(target), 1.0e-12));
            const double window_mean = sum_y / n;
            if (std::abs(window_mean - target) > target_threshold) {
                return false;
            }
        }

        return true;
    };

    if (validation_links_required > 0) {
        for (int first_point = 0;
             first_point + validation_links_required < static_cast<int>(j_w.size());
             ++first_point) {
            const int last_point = first_point + validation_links_required;
            const int tail_last_point = static_cast<int>(j_w.size()) - 1;
            if (stationary_validation_ok(first_point, last_point) &&
                stationary_validation_ok(first_point, tail_last_point)) {
                return t_j[static_cast<std::size_t>(first_point)];
            }
        }
        return std::numeric_limits<double>::quiet_NaN();
    }

    for (int i = 0; i < ns; ++i) {
        double sp = std::numeric_limits<double>::quiet_NaN();
        if (i == 0) {
            const double dt = t_s[1] - t_s[0];
            if (dt != 0.0) sp = (s[1] - s[0]) / dt;
        } else if (i == ns - 1) {
            const double dt = t_s[static_cast<std::size_t>(i)] - t_s[static_cast<std::size_t>(i - 1)];
            if (dt != 0.0) {
                sp = (s[static_cast<std::size_t>(i)] - s[static_cast<std::size_t>(i - 1)]) / dt;
            }
        } else {
            const double dt =
                t_s[static_cast<std::size_t>(i + 1)] - t_s[static_cast<std::size_t>(i - 1)];
            if (dt != 0.0) {
                sp = (s[static_cast<std::size_t>(i + 1)] - s[static_cast<std::size_t>(i - 1)]) / dt;
            }
        }

        const double p_scale = std::max(
            std::abs(j_w[static_cast<std::size_t>(i)]),
            std::abs(j_w[static_cast<std::size_t>(i + 1)]));
        const double s_threshold = std::max(abs_tol, rel_tol * p_scale);
        const double target_threshold = std::max(
            abs_tol,
            rel_tol * std::max(std::abs(target), 1.0e-12));
        const bool target_ok =
            !require_target ||
            (std::abs(j_w[static_cast<std::size_t>(i)] - target) <= target_threshold &&
             std::abs(j_w[static_cast<std::size_t>(i + 1)] - target) <= target_threshold);
        const bool stable =
            std::isfinite(sp) &&
            std::abs(sp) < s_prime_threshold &&
            s[static_cast<std::size_t>(i)] <= s_threshold &&
            target_ok;

        if (stable) {
            ++stable_run;
            if (stable_run >= stable_links_required) {
                const int first_stable = i - stable_run + 1;
                if (validation_links_required > 0) {
                    const int validation_last =
                        first_stable + validation_links_required - 1;
                    if (validation_last >= ns) {
                        continue;
                    }

                    const int first_point = first_stable;
                    const int last_point = validation_last + 1;
                    const int n_points = last_point - first_point + 1;
                    const int edge_count = std::max(1, n_points / 3);
                    double first_mean = 0.0;
                    double last_mean = 0.0;
                    for (int k = 0; k < edge_count; ++k) {
                        first_mean +=
                            j_w[static_cast<std::size_t>(first_point + k)];
                        last_mean +=
                            j_w[static_cast<std::size_t>(last_point - k)];
                    }
                    first_mean /= static_cast<double>(edge_count);
                    last_mean /= static_cast<double>(edge_count);

                    const double start = first_mean;
                    const double end = last_mean;
                    const double drift_scale =
                        std::max(std::max(std::abs(start), std::abs(end)),
                                 1.0e-12);
                    const double drift_threshold =
                        std::max(abs_tol, rel_tol * drift_scale);
                    if (std::abs(end - start) > drift_threshold) {
                        continue;
                    }

                    double sum_x = 0.0;
                    double sum_y = 0.0;
                    double sum_xx = 0.0;
                    double sum_xy = 0.0;
                    for (int k = first_point; k <= last_point; ++k) {
                        const double x =
                            t_j[static_cast<std::size_t>(k)] -
                            t_j[static_cast<std::size_t>(first_point)];
                        const double y = j_w[static_cast<std::size_t>(k)];
                        sum_x += x;
                        sum_y += y;
                        sum_xx += x * x;
                        sum_xy += x * y;
                    }
                    const double n = static_cast<double>(n_points);
                    const double denom = n * sum_xx - sum_x * sum_x;
                    if (denom > 0.0) {
                        const double slope =
                            (n * sum_xy - sum_x * sum_y) / denom;
                        const double projected_drift =
                            std::abs(slope) *
                            (t_j[static_cast<std::size_t>(last_point)] -
                             t_j[static_cast<std::size_t>(first_point)]);
                        if (projected_drift > drift_threshold) {
                            continue;
                        }
                    }
                }
                return t_s[static_cast<std::size_t>(first_stable)];
            }
        } else {
            stable_run = 0;
        }
    }

    return std::numeric_limits<double>::quiet_NaN();
}

inline double growth_test_effective_rel_tol(const double base_rel_tol,
                                            const int num_colors)
{
    (void) num_colors;
    return base_rel_tol;
}

inline int growth_test_global_min_stable_steps(const int configured_steps,
                                               const int window_block)
{
    return std::max(configured_steps, 10 * std::max(1, window_block));
}

inline int growth_test_global_validation_window_steps(const int extra_steps,
                                                      const int window_block)
{
    return std::max(std::max(0, extra_steps), 20 * std::max(1, window_block));
}

double compute_upper_surface_fraction(
    const GridRegular& grid,
    const int num_colors,
    const int color_idx,
    const std::vector<std::int8_t>& site_state,
    const int upper_height,
    const int lower_height)
{
    if (num_colors <= 0 || color_idx < 0 || color_idx >= num_colors ||
        upper_height < 0) {
        return 0.0;
    }

    const int active_val = color_to_active_value(num_colors, color_idx);
    const int top = std::min(upper_height, grid.grow_top_coord());
    const int bottom = std::max(0, std::min(lower_height, top));
    const std::int64_t n_sites = std::min(
        grid.total_size,
        static_cast<std::int64_t>(site_state.size()));

    const std::int64_t layer_stride = (grid.dim == 2)
        ? static_cast<std::int64_t>(grid.SX)
        : grid.stride_z;
    const std::int64_t slab_begin = std::min(n_sites, static_cast<std::int64_t>(bottom) * layer_stride);
    const std::int64_t slab_end = std::min(n_sites, static_cast<std::int64_t>(top + 1) * layer_stride);
    if (slab_end <= slab_begin) return 0.0;

    std::vector<char> exterior_air(static_cast<std::size_t>(slab_end - slab_begin), 0);
    std::vector<std::int64_t> queue;
    queue.reserve(static_cast<std::size_t>(layer_stride));

    const std::int64_t top_begin = std::min(n_sites, static_cast<std::int64_t>(top) * layer_stride);
    for (std::int64_t idx = top_begin; idx < slab_end; ++idx) {
        if (static_cast<int>(site_state[static_cast<std::size_t>(idx)]) > 0) {
            continue;
        }
        exterior_air[static_cast<std::size_t>(idx - slab_begin)] = 1;
        queue.push_back(idx);
    }

    std::int64_t neigh[6];
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const std::int64_t u = queue[head];

        const int nneigh = collect_neighbors(grid, u, neigh);
        for (int ni = 0; ni < nneigh; ++ni) {
            const std::int64_t v = neigh[ni];
            if (v < slab_begin || v >= slab_end) continue;
            if (exterior_air[static_cast<std::size_t>(v - slab_begin)]) continue;
            if (static_cast<int>(site_state[static_cast<std::size_t>(v)]) > 0) {
                continue;
            }
            exterior_air[static_cast<std::size_t>(v - slab_begin)] = 1;
            queue.push_back(v);
        }
    }

    std::uint32_t count = 0u;
    for (std::int64_t idx = slab_begin; idx < slab_end; ++idx) {
        if (static_cast<int>(site_state[static_cast<std::size_t>(idx)]) == active_val) {
            bool exposed_to_upper_air = (idx >= top_begin);
            const int nneigh = collect_neighbors(grid, idx, neigh);
            for (int ni = 0; ni < nneigh && !exposed_to_upper_air; ++ni) {
                const std::int64_t v = neigh[ni];
                if (v < 0 || v >= n_sites) continue;
                if (v >= slab_end ||
                    (v >= slab_begin && exterior_air[static_cast<std::size_t>(v - slab_begin)])) {
                    exposed_to_upper_air = true;
                }
            }
            if (exposed_to_upper_air) ++count;
        }
    }

    const double layer_area = (grid.dim == 2)
        ? static_cast<double>(grid.SX)
        : static_cast<double>(grid.SX) * static_cast<double>(grid.SY);
    return layer_area > 0.0 ? static_cast<double>(count) / layer_area : 0.0;
}

std::vector<int> compute_upper_surface_heights(
    const GridRegular& grid,
    const int num_colors,
    const int color_idx,
    const std::vector<std::int8_t>& site_state,
    const int lower_height,
    const int upper_height)
{
    if (num_colors <= 0 || color_idx < 0 || color_idx >= num_colors ||
        upper_height < lower_height) {
        return {};
    }

    const int active_val = color_to_active_value(num_colors, color_idx);
    const int bottom = std::max(0, lower_height);
    const int top = std::min(upper_height, grid.grow_top_coord());
    if (top < bottom) return {};
    const std::int64_t lateral_size = (grid.dim == 2) ? grid.SX : static_cast<std::int64_t>(grid.SX) * grid.SY;
    std::vector<int> heights(static_cast<std::size_t>(lateral_size), -1);

    const std::int64_t n_sites = std::min(
        grid.total_size,
        static_cast<std::int64_t>(site_state.size()));
    const std::int64_t layer_stride = (grid.dim == 2)
        ? static_cast<std::int64_t>(grid.SX)
        : grid.stride_z;
    for (int h = bottom; h <= top; ++h) {
        const std::int64_t h_begin = static_cast<std::int64_t>(h) * layer_stride;
        if (h_begin >= n_sites) break;
        const std::int64_t max_lat = std::min(lateral_size, n_sites - h_begin);
        for (std::int64_t lat = 0; lat < max_lat; ++lat) {
            if (static_cast<int>(site_state[static_cast<std::size_t>(h_begin + lat)]) == active_val) {
                heights[static_cast<std::size_t>(lat)] = h;
            }
        }
    }

    return heights;
}

double compute_surface_width(const std::vector<int>& heights)
{
    double sum = 0.0;
    double sum_sq = 0.0;
    int n = 0;
    for (const int h : heights) {
        if (h < 0) continue;
        const double value = static_cast<double>(h);
        sum += value;
        sum_sq += value * value;
        ++n;
    }
    if (n <= 0) return 0.0;
    const double mean = sum / static_cast<double>(n);
    const double mean_sq = sum_sq / static_cast<double>(n);
    return std::sqrt(std::max(0.0, mean_sq - mean * mean));
}

double compute_surface_gradient(
    const GridRegular& grid,
    const std::vector<int>& heights)
{
    if (heights.empty()) return 0.0;

    double sum = 0.0;
    int n = 0;

    if (grid.dim == 2) {
        for (int x = 0; x < grid.SX; ++x) {
            const int h0 = heights[static_cast<std::size_t>(x)];
            const int h1 = heights[static_cast<std::size_t>((x + 1) % grid.SX)];
            if (h0 < 0 || h1 < 0) continue;
            sum += std::abs(h1 - h0);
            ++n;
        }
    } else {
        for (int y = 0; y < grid.SY; ++y) {
            for (int x = 0; x < grid.SX; ++x) {
                const std::int64_t idx = x + static_cast<std::int64_t>(grid.SX) * y;
                const std::int64_t hx = ((x + 1) % grid.SX) + static_cast<std::int64_t>(grid.SX) * y;
                const std::int64_t hy = x + static_cast<std::int64_t>(grid.SX) * ((y + 1) % grid.SY);
                const int h0 = heights[static_cast<std::size_t>(idx)];
                const int h_x = heights[static_cast<std::size_t>(hx)];
                const int h_y = heights[static_cast<std::size_t>(hy)];
                if (h0 >= 0 && h_x >= 0) {
                    sum += std::abs(h_x - h0);
                    ++n;
                }
                if (h0 >= 0 && h_y >= 0) {
                    sum += std::abs(h_y - h0);
                    ++n;
                }
            }
        }
    }

    return n > 0 ? sum / static_cast<double>(n) : 0.0;
}

double compute_lateral_area(const GridRegular& grid)
{
    return (grid.dim == 2)
        ? static_cast<double>(grid.SX)
        : static_cast<double>(grid.SX) * static_cast<double>(grid.SY);
}

struct SlabClusterMassResult {
    double largest_spanning_mass = 0.0;
    std::vector<std::int64_t> cluster_sizes;
};

SlabClusterMassResult compute_slab_cluster_masses(
    const GridRegular& grid,
    const int num_colors,
    const int color_idx,
    const std::vector<std::int8_t>& site_state,
    const int lower_height,
    const int upper_height)
{
    if (num_colors <= 0 || color_idx < 0 || color_idx >= num_colors ||
        upper_height < lower_height) {
        return {};
    }

    const int active_val = color_to_active_value(num_colors, color_idx);
    const int bottom = std::max(0, lower_height);
    const int top = std::min(upper_height, grid.grow_top_coord());
    if (top < bottom) return {};

    const std::int64_t n_sites = std::min(
        grid.total_size,
        static_cast<std::int64_t>(site_state.size()));
    const std::int64_t layer_stride = (grid.dim == 2)
        ? static_cast<std::int64_t>(grid.SX)
        : grid.stride_z;
    const std::int64_t slab_begin = std::min(n_sites, static_cast<std::int64_t>(bottom) * layer_stride);
    const std::int64_t slab_end = std::min(n_sites, static_cast<std::int64_t>(top + 1) * layer_stride);
    if (slab_end <= slab_begin) return {};
    const std::int64_t top_begin = std::min(n_sites, static_cast<std::int64_t>(top) * layer_stride);
    const std::int64_t bottom_end = std::min(n_sites, static_cast<std::int64_t>(bottom + 1) * layer_stride);

    std::vector<char> visited(static_cast<std::size_t>(slab_end - slab_begin), 0);
    std::vector<std::int64_t> queue;
    queue.reserve(static_cast<std::size_t>(layer_stride));
    std::int64_t neigh[6];
    std::uint64_t largest_spanning_mass = 0u;
    std::vector<std::int64_t> cluster_sizes;

    for (std::int64_t idx = slab_begin; idx < slab_end; ++idx) {
        if (visited[static_cast<std::size_t>(idx - slab_begin)]) continue;
        if (static_cast<int>(site_state[static_cast<std::size_t>(idx)]) != active_val) {
            continue;
        }

        visited[static_cast<std::size_t>(idx - slab_begin)] = 1;
        queue.clear();
        queue.push_back(idx);
        std::uint64_t component_mass = 0u;
        bool touches_bottom = false;
        bool touches_top = false;

        for (std::size_t head = 0; head < queue.size(); ++head) {
            const std::int64_t u = queue[head];
            ++component_mass;
            touches_bottom = touches_bottom || (u < bottom_end);
            touches_top = touches_top || (u >= top_begin);

            const int nneigh = collect_neighbors(grid, u, neigh);
            for (int ni = 0; ni < nneigh; ++ni) {
                const std::int64_t v = neigh[ni];
                if (v < slab_begin || v >= slab_end) continue;
                if (visited[static_cast<std::size_t>(v - slab_begin)]) continue;
                if (static_cast<int>(site_state[static_cast<std::size_t>(v)]) != active_val) {
                    continue;
                }

                visited[static_cast<std::size_t>(v - slab_begin)] = 1;
                queue.push_back(v);
            }
        }

        cluster_sizes.push_back(static_cast<std::int64_t>(component_mass));
        if (touches_bottom && touches_top) {
            largest_spanning_mass =
                std::max(largest_spanning_mass, component_mass);
        }
    }

    std::sort(cluster_sizes.begin(), cluster_sizes.end(), std::greater<std::int64_t>());
    return {
        static_cast<double>(largest_spanning_mass),
        std::move(cluster_sizes)
    };
}

double compute_volume_fraction_between_upper_surfaces(
    const GridRegular& grid,
    const int num_colors,
    const int color_idx,
    const std::vector<std::int8_t>& site_state,
    const std::vector<int>& previous_heights,
    const std::vector<int>& current_heights,
    const int lower_height,
    const int upper_height)
{
    if (num_colors <= 0 || color_idx < 0 || color_idx >= num_colors) return 0.0;
    if (previous_heights.size() != current_heights.size()) return 0.0;

    const int active_val = color_to_active_value(num_colors, color_idx);
    const int bottom = std::max(0, lower_height);
    const int top = std::min(upper_height, grid.grow_top_coord());
    if (top < bottom) return 0.0;

    long long occupied_between_surfaces = 0;
    const std::int64_t n_sites = std::min(
        grid.total_size,
        static_cast<std::int64_t>(site_state.size()));
    const std::int64_t layer_stride = (grid.dim == 2)
        ? static_cast<std::int64_t>(grid.SX)
        : grid.stride_z;
    const std::int64_t lat_limit = static_cast<std::int64_t>(current_heights.size());
    for (int h = bottom; h <= top; ++h) {
        const std::int64_t h_begin = static_cast<std::int64_t>(h) * layer_stride;
        if (h_begin >= n_sites) break;
        const std::int64_t max_lat = std::min(lat_limit, n_sites - h_begin);
        for (std::int64_t lat = 0; lat < max_lat; ++lat) {
            if (h <= previous_heights[static_cast<std::size_t>(lat)] ||
                h > current_heights[static_cast<std::size_t>(lat)]) {
                continue;
            }
            if (static_cast<int>(site_state[static_cast<std::size_t>(h_begin + lat)]) == active_val) {
                ++occupied_between_surfaces;
            }
        }
    }

    const double lateral_area = (grid.dim == 2)
        ? static_cast<double>(grid.SX)
        : static_cast<double>(grid.SX) * static_cast<double>(grid.SY);
    const double max_volume =
        lateral_area * static_cast<double>(std::max(1, top - bottom + 1));
    return max_volume > 0.0
        ? static_cast<double>(occupied_between_surfaces) / max_volume
        : 0.0;
}

inline double estimate_t_eq_from_timeseries(const TimeSeries& ts,
                                            const int window_roll = 15,
                                            const int window_block = 10,
                                            const int min_stable_steps = 15,
                                            const double rel_tol = 2.5e-2,
                                            const double abs_tol = 1.0e-6,
                                            const double s_prime_threshold = 1.0e-5)
{
    if (ts.t.empty()) {
        throw std::runtime_error("estimate_t_eq_from_timeseries: ts.t vazio");
    }

    const std::vector<double> p_mean = build_mean_p_series(ts);
    return estimate_t_eq_from_series(
        ts.t,
        p_mean,
        window_roll,
        window_block,
        min_stable_steps,
        rel_tol,
        abs_tol,
        s_prime_threshold);
}

inline std::vector<double> estimate_t_eq_by_species_from_timeseries(
    const TimeSeries& ts,
    const int window_roll = 15,
    const int window_block = 10,
    const int min_stable_steps = 15,
    const double rel_tol = 2.5e-2,
    const double abs_tol = 1.0e-6,
    const double s_prime_threshold = 1.0e-5,
    const bool use_front_fraction = false,
    const bool require_target = false,
    const double target = 0.0,
    const int validation_window_steps = 0)
{
    if (ts.t.empty()) {
        throw std::runtime_error("estimate_t_eq_by_species_from_timeseries: ts.t vazio");
    }
    if (ts.num_colors <= 0 ||
        static_cast<int>(ts.p_t.size()) != ts.num_colors ||
        static_cast<int>(ts.f_t.size()) != ts.num_colors) {
        throw std::runtime_error(
            "estimate_t_eq_by_species_from_timeseries: p_t/f_t incompatível");
    }

    std::vector<double> out(static_cast<std::size_t>(ts.num_colors),
                            std::numeric_limits<double>::quiet_NaN());
    for (int c = 0; c < ts.num_colors; ++c) {
        const auto& series = use_front_fraction
            ? ts.f_t[static_cast<std::size_t>(c)]
            : ts.p_t[static_cast<std::size_t>(c)];
        out[static_cast<std::size_t>(c)] = estimate_t_eq_from_series(
            ts.t,
            series,
            window_roll,
            window_block,
            min_stable_steps,
            rel_tol,
            abs_tol,
            s_prime_threshold,
            require_target,
            target,
            validation_window_steps);
    }
    return out;
}

inline double mean_finite_values(const std::vector<double>& values)
{
    double sum = 0.0;
    int count = 0;
    for (const double v : values) {
        if (!std::isfinite(v)) continue;
        sum += v;
        ++count;
    }
    if (count == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return sum / static_cast<double>(count);
}

inline std::uint64_t splitmix64_hash(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct AbsSiteKeyHash {
    std::size_t operator()(const std::uint64_t key) const noexcept {
        return static_cast<std::size_t>(splitmix64_hash(key));
    }
};

inline std::uint64_t abs_site_key(const int x, const int y, const int z)
{
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(z)) << 32) |
           (static_cast<std::uint64_t>(static_cast<std::uint16_t>(y)) << 16) |
           static_cast<std::uint64_t>(static_cast<std::uint16_t>(x));
}

inline void decode_abs_site_key(const std::uint64_t key, int& x, int& y, int& z)
{
    x = static_cast<int>(key & 0xffffu);
    y = static_cast<int>((key >> 16) & 0xffffu);
    z = static_cast<int>((key >> 32) & 0xffffffffu);
}

inline int abs_grow_coord_from_key(const std::uint64_t key, const int dim)
{
    int x = 0, y = 0, z = 0;
    decode_abs_site_key(key, x, y, z);
    return (dim == 2) ? y : z;
}

inline std::uint64_t abs_bond_key(std::uint64_t a, std::uint64_t b)
{
    if (b < a) std::swap(a, b);
    return splitmix64_hash(a) ^ (splitmix64_hash(b) + 0x9e3779b97f4a7c15ULL +
                                 (splitmix64_hash(a) << 6) + (splitmix64_hash(a) >> 2));
}

struct AbsBondKey {
    std::uint64_t a = 0;
    std::uint64_t b = 0;

    bool operator==(const AbsBondKey& other) const noexcept {
        return a == other.a && b == other.b;
    }
};

struct AbsBondKeyHash {
    std::size_t operator()(const AbsBondKey& key) const noexcept {
        return static_cast<std::size_t>(
            splitmix64_hash(key.a) ^
            (splitmix64_hash(key.b) + 0x9e3779b97f4a7c15ULL +
             (splitmix64_hash(key.a) << 6) + (splitmix64_hash(key.a) >> 2)));
    }
};

inline AbsBondKey make_abs_bond_key(std::uint64_t a, std::uint64_t b)
{
    if (b < a) std::swap(a, b);
    return {a, b};
}

inline void collect_abs_neighbors(const int dim,
                                  const int L,
                                  const std::uint64_t key,
                                  std::uint64_t out[6],
                                  int& count)
{
    int x = 0, y = 0, z = 0;
    decode_abs_site_key(key, x, y, z);
    count = 0;

    out[count++] = abs_site_key((x + L - 1) % L, y, z);
    out[count++] = abs_site_key((x + 1) % L, y, z);

    if (dim == 2) {
        if (y > 0) out[count++] = abs_site_key(x, y - 1, 0);
        out[count++] = abs_site_key(x, y + 1, 0);
        return;
    }

    out[count++] = abs_site_key(x, (y + L - 1) % L, z);
    out[count++] = abs_site_key(x, (y + 1) % L, z);
    if (z > 0) out[count++] = abs_site_key(x, y, z - 1);
    out[count++] = abs_site_key(x, y, z + 1);
}

struct PackedBitset {
    std::vector<std::uint64_t> words;

    explicit PackedBitset(const std::uint64_t nbits = 0)
        : words(static_cast<std::size_t>((nbits + 63ULL) >> 6), 0ULL) {}

    inline void clear() {
        std::fill(words.begin(), words.end(), 0ULL);
    }

    inline bool test(const std::uint64_t idx) const {
        return ((words[static_cast<std::size_t>(idx >> 6)] >> (idx & 63ULL)) & 1ULL) != 0ULL;
    }

    inline void set(const std::uint64_t idx) {
        words[static_cast<std::size_t>(idx >> 6)] |= (1ULL << (idx & 63ULL));
    }

    inline bool test_and_set(const std::uint64_t idx) {
        std::uint64_t& w = words[static_cast<std::size_t>(idx >> 6)];
        const std::uint64_t m = (1ULL << (idx & 63ULL));
        if ((w & m) != 0ULL) return false;
        w |= m;
        return true;
    }
};

struct SlabBondCell {
    std::uint8_t state = 0u; // 0 = -1 (gray), 1 = 0 (blocked), 2..127 = active_val + 1
    std::uint8_t flags = 0u; // bits 0..2: tested (+x,+y,+h); bits 3..5: open (+x,+y,+h); bits 6..7: cand tier
};
static_assert(sizeof(SlabBondCell) == 2, "SlabBondCell must be 2 bytes");

struct SlidingSlabGrid {
    int dim = 2;
    int L = 1;
    int SY_lat = 1;
    bool is_node = false;
    std::size_t layer_sites = 1;
    int min_retained_h = 0;

    static constexpr std::uint8_t NODE_TIER_BIT = 0x80u;
    static constexpr std::uint8_t NODE_TIER_1   = 0x80u;
    static constexpr std::uint8_t NODE_TIER_2   = 0x81u;

    static constexpr std::uint8_t BOND_TIER_MASK = 0xC0u;
    static constexpr std::uint8_t BOND_TIER_1    = 0x40u;
    static constexpr std::uint8_t BOND_TIER_2    = 0x80u;

    struct Layer {
        std::vector<std::uint8_t> node_state;   // active node layer (1 byte/site)
        std::vector<std::uint8_t> node_packed;  // frozen node layer (0.5 byte/site, 4 bits/site, nc <= 12)
        std::vector<SlabBondCell> bond_cells;   // active bond layer (2 bytes/site)
        std::vector<std::uint8_t> bond_packed;  // frozen bond layer (1 byte/site: bits 0..3 state, bits 4..6 open)
    };
    std::deque<Layer> layers;
    int compacted_until_h = 0;

    SlidingSlabGrid(const int dim_, const int L_, const bool is_node_)
        : dim(dim_),
          L(L_),
          SY_lat(dim_ == 2 ? 1 : L_),
          is_node(is_node_),
          layer_sites(static_cast<std::size_t>(L_) *
                      static_cast<std::size_t>(dim_ == 2 ? 1 : L_)),
          min_retained_h(0),
          compacted_until_h(0) {}

    static inline int decode_state_u8(const std::uint8_t raw) {
        if (raw == 0u || (raw & NODE_TIER_BIT) != 0u) return -1;
        return static_cast<int>(raw) - 1;
    }

    static inline std::uint8_t encode_state_u8(const int value) {
        if (value < 0) return 0u;
        return static_cast<std::uint8_t>(value + 1);
    }

    inline std::size_t lat_index(const int x, const int y_lat = 0) const {
        return static_cast<std::size_t>(y_lat) * static_cast<std::size_t>(L) +
               static_cast<std::size_t>(x);
    }

    inline void decode_lat(const std::size_t lat, int& x, int& y_lat) const {
        const std::size_t l_sz = static_cast<std::size_t>(L);
        x = static_cast<int>(lat % l_sz);
        y_lat = (dim == 3) ? static_cast<int>(lat / l_sz) : 0;
    }

    inline std::int64_t encode_key(const int h, const std::size_t lat) const {
        return static_cast<std::int64_t>(h) * static_cast<std::int64_t>(layer_sites) +
               static_cast<std::int64_t>(lat);
    }

    inline std::int64_t encode_coords(const int x, const int y_lat, const int h) const {
        return encode_key(h, lat_index(x, y_lat));
    }

    inline void decode_key(const std::int64_t key, int& h, std::size_t& lat) const {
        const std::int64_t ls = static_cast<std::int64_t>(layer_sites);
        h = static_cast<int>(key / ls);
        lat = static_cast<std::size_t>(key % ls);
    }

    inline int grow_coord(const std::int64_t key) const {
        return static_cast<int>(key / static_cast<std::int64_t>(layer_sites));
    }

    inline void unpack_layer_if_needed(Layer& lyr) const {
        if (is_node) {
            if (!lyr.node_packed.empty()) {
                lyr.node_state.resize(layer_sites);
                const std::uint8_t* src = lyr.node_packed.data();
                std::uint8_t* dst = lyr.node_state.data();
                const std::size_t pairs = layer_sites >> 1;
                for (std::size_t p = 0; p < pairs; ++p) {
                    const std::uint8_t b = src[p];
                    dst[p << 1] = static_cast<std::uint8_t>(b & 0x0Fu);
                    dst[(p << 1) | 1u] = static_cast<std::uint8_t>(b >> 4);
                }
                if ((layer_sites & 1u) != 0u) {
                    dst[layer_sites - 1u] = static_cast<std::uint8_t>(src[pairs] & 0x0Fu);
                }
                std::vector<std::uint8_t>().swap(lyr.node_packed);
            }
        } else {
            if (!lyr.bond_packed.empty()) {
                lyr.bond_cells.resize(layer_sites);
                const std::uint8_t* src = lyr.bond_packed.data();
                SlabBondCell* dst = lyr.bond_cells.data();
                for (std::size_t i = 0; i < layer_sites; ++i) {
                    const std::uint8_t b = src[i];
                    dst[i].state = static_cast<std::uint8_t>(b & 0x0Fu);
                    dst[i].flags = static_cast<std::uint8_t>((b & 0x70u) >> 1);
                }
                std::vector<std::uint8_t>().swap(lyr.bond_packed);
            }
        }
    }

    inline void ensure_layer(const int h) {
        if (h < min_retained_h) return;
        const std::size_t rel = static_cast<std::size_t>(h - min_retained_h);
        if (rel >= layers.size()) {
            layers.resize(rel + 1u);
        }
        Layer& lyr = layers[rel];
        unpack_layer_if_needed(lyr);
        if (is_node) {
            if (lyr.node_state.empty()) {
                lyr.node_state.assign(layer_sites, 0u);
            }
        } else {
            if (lyr.bond_cells.empty()) {
                lyr.bond_cells.assign(layer_sites, SlabBondCell{0u, 0u});
            }
        }
        if (h < compacted_until_h) compacted_until_h = h;
    }

    inline void ensure_range(const int h_lo, const int h_hi) {
        const int start_h = std::max(min_retained_h, h_lo);
        if (h_hi < start_h) return;
        const std::size_t need = static_cast<std::size_t>(h_hi - min_retained_h) + 1u;
        if (need > layers.size()) {
            layers.resize(need);
        }
        for (int h = start_h; h <= h_hi; ++h) {
            Layer& lyr = layers[static_cast<std::size_t>(h - min_retained_h)];
            unpack_layer_if_needed(lyr);
            if (is_node) {
                if (lyr.node_state.empty()) lyr.node_state.assign(layer_sites, 0u);
            } else {
                if (lyr.bond_cells.empty()) lyr.bond_cells.assign(layer_sites, SlabBondCell{0u, 0u});
            }
        }
        if (start_h < compacted_until_h) compacted_until_h = start_h;
    }

    inline std::uint8_t* node_layer_ptr(const int h) {
        return layers[static_cast<std::size_t>(h - min_retained_h)].node_state.data();
    }

    inline const std::uint8_t* node_layer_ptr_const(const int h) const {
        if (h < min_retained_h) return nullptr;
        const std::size_t rel = static_cast<std::size_t>(h - min_retained_h);
        if (rel >= layers.size()) return nullptr;
        const auto& v = layers[rel].node_state;
        return v.empty() ? nullptr : v.data();
    }

    inline const std::uint8_t* node_packed_ptr_const(const int h) const {
        if (h < min_retained_h) return nullptr;
        const std::size_t rel = static_cast<std::size_t>(h - min_retained_h);
        if (rel >= layers.size()) return nullptr;
        const auto& v = layers[rel].node_packed;
        return v.empty() ? nullptr : v.data();
    }

    inline SlabBondCell* bond_layer_ptr(const int h) {
        return layers[static_cast<std::size_t>(h - min_retained_h)].bond_cells.data();
    }

    inline const SlabBondCell* bond_layer_ptr_const(const int h) const {
        if (h < min_retained_h) return nullptr;
        const std::size_t rel = static_cast<std::size_t>(h - min_retained_h);
        if (rel >= layers.size()) return nullptr;
        const auto& v = layers[rel].bond_cells;
        return v.empty() ? nullptr : v.data();
    }

    inline const std::uint8_t* bond_packed_ptr_const(const int h) const {
        if (h < min_retained_h) return nullptr;
        const std::size_t rel = static_cast<std::size_t>(h - min_retained_h);
        if (rel >= layers.size()) return nullptr;
        const auto& v = layers[rel].bond_packed;
        return v.empty() ? nullptr : v.data();
    }

    inline int get_site(const int h, const std::size_t lat) const {
        if (h < min_retained_h) return 0; // discarded history or h < 0 acts as blocked
        const std::size_t rel = static_cast<std::size_t>(h - min_retained_h);
        if (rel >= layers.size()) return -1;
        const Layer& lyr = layers[rel];
        if (is_node) {
            if (!lyr.node_packed.empty()) {
                const std::uint8_t b = lyr.node_packed[lat >> 1];
                const std::uint8_t code = ((lat & 1u) == 0u)
                    ? static_cast<std::uint8_t>(b & 0x0Fu)
                    : static_cast<std::uint8_t>(b >> 4);
                return decode_state_u8(code);
            }
            if (lyr.node_state.empty()) return -1;
            return decode_state_u8(lyr.node_state[lat]);
        }
        if (!lyr.bond_packed.empty()) {
            return decode_state_u8(static_cast<std::uint8_t>(lyr.bond_packed[lat] & 0x0Fu));
        }
        if (lyr.bond_cells.empty()) return -1;
        return decode_state_u8(lyr.bond_cells[lat].state);
    }

    inline int get_site_key(const std::int64_t key) const {
        if (key < 0) return 0;
        int h = 0;
        std::size_t lat = 0;
        decode_key(key, h, lat);
        return get_site(h, lat);
    }

    inline void set_site(const int h, const std::size_t lat, const int value) {
        if (h < min_retained_h) return;
        ensure_layer(h);
        Layer& lyr = layers[static_cast<std::size_t>(h - min_retained_h)];
        if (is_node) {
            lyr.node_state[lat] = encode_state_u8(value);
        } else {
            lyr.bond_cells[lat].state = encode_state_u8(value);
        }
    }

    inline void set_site_key(const std::int64_t key, const int value) {
        if (key < 0) return;
        int h = 0;
        std::size_t lat = 0;
        decode_key(key, h, lat);
        set_site(h, lat, value);
    }

    inline void set_open_bond_dir(const int owner_h,
                                  const std::size_t owner_lat,
                                  const int dir) {
        if (is_node || owner_h < min_retained_h) return;
        ensure_layer(owner_h);
        layers[static_cast<std::size_t>(owner_h - min_retained_h)].bond_cells[owner_lat].flags |=
            static_cast<std::uint8_t>(1u << (dir + 3));
    }

    inline bool is_open_bond(const int owner_h,
                             const std::size_t owner_lat,
                             const int dir) const {
        if (is_node || owner_h < min_retained_h) return false;
        const std::size_t rel = static_cast<std::size_t>(owner_h - min_retained_h);
        if (rel >= layers.size()) return false;
        const Layer& lyr = layers[rel];
        if (!lyr.bond_packed.empty()) {
            return (lyr.bond_packed[owner_lat] & static_cast<std::uint8_t>(1u << (dir + 4))) != 0u;
        }
        if (lyr.bond_cells.empty()) return false;
        return (lyr.bond_cells[owner_lat].flags & static_cast<std::uint8_t>(1u << (dir + 3))) != 0u;
    }

    void compact_below(const int target_h, const int num_colors, const bool trim_heap = false) {
        if (num_colors > 12) return; // 4-bit state supports up to 12 species (codes 0..14)
        const int start_h = std::max(min_retained_h, compacted_until_h);
        const int max_h = std::min(target_h, min_retained_h + static_cast<int>(layers.size()));
        if (max_h <= start_h) return;
        bool compacted_any = false;
        for (int h = start_h; h < max_h; ++h) {
            Layer& lyr = layers[static_cast<std::size_t>(h - min_retained_h)];
            if (is_node) {
                if (!lyr.node_state.empty()) {
                    const std::size_t packed_bytes = (layer_sites + 1u) >> 1;
                    lyr.node_packed.resize(packed_bytes);
                    const std::uint8_t* src = lyr.node_state.data();
                    std::uint8_t* dst = lyr.node_packed.data();
                    const std::size_t pairs = layer_sites >> 1;
                    for (std::size_t p = 0; p < pairs; ++p) {
                        const std::uint8_t r0 = src[p << 1];
                        const std::uint8_t r1 = src[(p << 1) | 1u];
                        const std::uint8_t c0 = ((r0 & NODE_TIER_BIT) != 0u) ? 0u : static_cast<std::uint8_t>(r0 & 0x0Fu);
                        const std::uint8_t c1 = ((r1 & NODE_TIER_BIT) != 0u) ? 0u : static_cast<std::uint8_t>(r1 & 0x0Fu);
                        dst[p] = static_cast<std::uint8_t>(c0 | (c1 << 4));
                    }
                    if ((layer_sites & 1u) != 0u) {
                        const std::uint8_t r0 = src[layer_sites - 1u];
                        dst[pairs] = ((r0 & NODE_TIER_BIT) != 0u) ? 0u : static_cast<std::uint8_t>(r0 & 0x0Fu);
                    }
                    std::vector<std::uint8_t>().swap(lyr.node_state);
                    compacted_any = true;
                }
            } else {
                if (!lyr.bond_cells.empty()) {
                    lyr.bond_packed.resize(layer_sites);
                    const SlabBondCell* src = lyr.bond_cells.data();
                    std::uint8_t* dst = lyr.bond_packed.data();
                    for (std::size_t i = 0; i < layer_sites; ++i) {
                        const std::uint8_t st = static_cast<std::uint8_t>(src[i].state & 0x0Fu);
                        const std::uint8_t op = static_cast<std::uint8_t>((src[i].flags & 0x38u) << 1);
                        dst[i] = static_cast<std::uint8_t>(st | op);
                    }
                    std::vector<SlabBondCell>().swap(lyr.bond_cells);
                    compacted_any = true;
                }
            }
        }
        if (max_h > compacted_until_h) compacted_until_h = max_h;
#if defined(__linux__) && defined(__GLIBC__)
        if (trim_heap && compacted_any) {
            malloc_trim(0);
        }
#else
        (void)trim_heap;
        (void)compacted_any;
#endif
    }

    void discard_below(const int target_min_h, const bool trim_heap = false) {
        if (target_min_h <= min_retained_h) return;
        bool freed_any = false;
        while (min_retained_h < target_min_h && !layers.empty()) {
            layers.pop_front();
            ++min_retained_h;
            freed_any = true;
        }
        if (layers.empty() && min_retained_h < target_min_h) {
            min_retained_h = target_min_h;
        }
        if (compacted_until_h < min_retained_h) {
            compacted_until_h = min_retained_h;
        }
#if defined(__linux__) && defined(__GLIBC__)
        if (trim_heap && freed_any) {
            malloc_trim(0);
        }
#else
        (void)trim_heap;
        (void)freed_any;
#endif
    }
};

// Row-aligned 1-bit-per-site bitset for ultra-fast word-level exterior flood-fill
// and 64-site-at-a-time POPCOUNT site-based hull / full-boundary evaluation.
struct RowAlignedBitset {
    int L = 1;
    int SY_lat = 1;
    int h_count = 1;
    std::size_t words_per_row = 1;
    std::size_t words_per_layer = 1;
    std::uint64_t last_row_mask = ~0ULL;
    int last_row_top_bit = 63;
    std::vector<std::uint64_t> words;

    RowAlignedBitset(const int L_, const int SY_lat_, const int h_count_)
        : L(L_),
          SY_lat(SY_lat_),
          h_count(h_count_),
          words_per_row(static_cast<std::size_t>((L_ + 63) >> 6)),
          words_per_layer(static_cast<std::size_t>(SY_lat_) * words_per_row),
          last_row_mask(((L_ & 63) == 0) ? ~0ULL : ((1ULL << (L_ & 63)) - 1ULL)),
          last_row_top_bit((L_ - 1) & 63),
          words(static_cast<std::size_t>(h_count_) * words_per_layer, 0ULL) {}

    inline void clear() {
        std::fill(words.begin(), words.end(), 0ULL);
    }

    inline std::size_t word_index(const int h_local, const int y_lat, const int x) const {
        return static_cast<std::size_t>(h_local) * words_per_layer +
               static_cast<std::size_t>(y_lat) * words_per_row +
               static_cast<std::size_t>(x >> 6);
    }

    inline bool test_xyz(const int h_local, const int y_lat, const int x) const {
        return ((words[word_index(h_local, y_lat, x)] >> (x & 63)) & 1ULL) != 0ULL;
    }

    inline void set_xyz(const int h_local, const int y_lat, const int x) {
        words[word_index(h_local, y_lat, x)] |= (1ULL << (x & 63));
    }

    inline bool test_and_set_xyz(const int h_local, const int y_lat, const int x) {
        std::uint64_t& w = words[word_index(h_local, y_lat, x)];
        const std::uint64_t m = (1ULL << (x & 63));
        if ((w & m) != 0ULL) return false;
        w |= m;
        return true;
    }
};

// Lightweight open-addressed overflow table ONLY for frontier targets receiving
// >= 2 candidates in the same step (< 5% of targets); single-candidate targets
// (~95%) bypass hashing completely via inline cell tier bits.
struct SlabOverflowCandTable {
    struct FirstEntry {
        std::int32_t h;
        std::uint16_t x;
        std::uint16_t y;
        std::uint8_t color0;
        std::uint8_t dir0;
    };
    struct ExtraEntry {
        std::array<std::uint8_t, 5> colors{};
        std::array<std::uint8_t, 5> dirs{};
        std::uint8_t count = 0u;
    };
    struct Bucket {
        std::uint64_t key = std::numeric_limits<std::uint64_t>::max();
        std::uint32_t val = 0u;
    };

    std::vector<FirstEntry> first_entries;
    std::vector<ExtraEntry> extra_pool;
    std::vector<Bucket> buckets;
    std::vector<std::uint32_t> touched_buckets;
    std::uint32_t mask = 0u;

    static inline std::uint64_t pack_key(const int h, const std::uint16_t x, const std::uint16_t y) {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(h)) << 32) |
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
            std::uint32_t slot = static_cast<std::uint32_t>((k * 11400714819323198485ULL) >> 32) & mask;
            while (buckets[slot].key != empty_key) {
                slot = (slot + 1u) & mask;
            }
            buckets[slot].key = k;
            buckets[slot].val = old[idx].val;
            touched_buckets.push_back(slot);
        }
    }

    inline void add_extra(const int h,
                          const std::uint16_t x,
                          const std::uint16_t y,
                          const std::uint8_t color_idx,
                          const std::uint8_t dir_code,
                          const bool is_first_extra) {
        constexpr std::uint64_t empty_key = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t k = pack_key(h, x, y);
        if (is_first_extra) {
            if (mask == 0u || (touched_buckets.size() * 2u >= mask)) {
                rehash(buckets.empty() ? 512u : buckets.size() * 2u);
            }
            const std::uint32_t pool_idx = static_cast<std::uint32_t>(extra_pool.size());
            ExtraEntry ee;
            ee.colors[0] = color_idx;
            ee.dirs[0] = dir_code;
            ee.count = 1u;
            extra_pool.push_back(ee);

            std::uint32_t slot = static_cast<std::uint32_t>((k * 11400714819323198485ULL) >> 32) & mask;
            while (buckets[slot].key != empty_key && buckets[slot].key != k) {
                slot = (slot + 1u) & mask;
            }
            if (buckets[slot].key == empty_key) {
                buckets[slot].key = k;
                touched_buckets.push_back(slot);
            }
            buckets[slot].val = pool_idx;
            return;
        }
        std::uint32_t slot = static_cast<std::uint32_t>((k * 11400714819323198485ULL) >> 32) & mask;
        while (buckets[slot].key != k) {
            slot = (slot + 1u) & mask;
        }
        ExtraEntry& ee = extra_pool[buckets[slot].val];
        if (ee.count < 5u) {
            ee.colors[ee.count] = color_idx;
            ee.dirs[ee.count] = dir_code;
            ++ee.count;
        }
    }

    inline const ExtraEntry& find_extra(const int h,
                                        const std::uint16_t x,
                                        const std::uint16_t y) const {
        const std::uint64_t k = pack_key(h, x, y);
        std::uint32_t slot = static_cast<std::uint32_t>((k * 11400714819323198485ULL) >> 32) & mask;
        while (buckets[slot].key != k) {
            slot = (slot + 1u) & mask;
        }
        return extra_pool[buckets[slot].val];
    }

    inline void clear() {
        first_entries.clear();
        extra_pool.clear();
        constexpr std::uint64_t empty_key = std::numeric_limits<std::uint64_t>::max();
        for (const std::uint32_t slot : touched_buckets) {
            buckets[slot].key = empty_key;
        }
        touched_buckets.clear();
    }
};

struct SlabFractionResult {
    double p_node = 0.0;
    double p_bond = 0.0;
    std::vector<double> p_node_by_species;
    std::vector<double> p_bond_by_species;
    int num_spanning_clusters = 0;
    long long largest_spanning_sites = 0;
    long long largest_spanning_bonds = 0;
    int largest_spanning_sp = -1;
    long long largest_spanning_hull = 0;
    long long largest_spanning_full_boundary = 0;
    int largest_spanning_species = 0;
    long long largest_spanning_interspecies_bonds = 0;
    std::vector<long long> largest_spanning_sites_by_species;
    std::vector<long long> largest_spanning_bonds_by_species;
    std::vector<int> largest_spanning_sp_by_species;
    std::vector<long long> largest_spanning_hull_by_species;
    std::vector<long long> largest_spanning_full_boundary_by_species;
    std::vector<long long> largest_spanning_interspecies_bonds_by_species;
    std::vector<long long> spanning_interspecies_sites_by_species;
    std::vector<std::pair<std::string, long long>> spanning_interface_sites_by_pair;
    std::vector<std::pair<std::string, long long>> spanning_interface_bonds_by_pair;
    std::vector<long long> other_spanning_sites;
    std::vector<long long> other_spanning_bonds;
    std::vector<int> other_spanning_sp;
    std::vector<long long> other_spanning_hull;
    std::vector<int> other_spanning_species;
    std::vector<long long> other_spanning_interspecies_bonds;
    long long interspecies_contact_bonds = 0;
    long long interspecies_contact_sites = 0;
    long long spanning_interspecies_bonds = 0;
    long long spanning_interspecies_sites = 0;
    FractalCountsSample fractal_counts;
};

void sort_spanning_clusters(FractalCountsSample& sample)
{
    std::sort(sample.spanning_clusters.begin(), sample.spanning_clusters.end(),
              [](const FractalClusterCounts& a, const FractalClusterCounts& b) {
        if (a.largest_component_sites != b.largest_component_sites)
            return a.largest_component_sites > b.largest_component_sites;
        if (a.largest_component_bonds != b.largest_component_bonds)
            return a.largest_component_bonds > b.largest_component_bonds;
        return a.largest_component_seed < b.largest_component_seed;
    });
}

// Computes stabilized slab metrics on [bottom, top] (where top = bottom + L - 1):
// - Box counting, yardstick sphere covering, and chemical distance origins are OFF for all sizes.
// - Monochromatic spanning clusters (touching both bottom and top, strictly separated by species)
//   are detected for all lattice sizes L in 2D and 3D using row-aligned 1-bit-per-site bitsets.
// - Computes: largest spanning cluster size, other spanning cluster sizes (if any),
//   accessible exterior hull site count (Hull sites), full boundary site count,
//   and shortest path of the spanning cluster(s).
SlabFractionResult compute_slab_stabilized(
    const SlidingSlabGrid& grid,
    const int num_colors,
    const int bottom,
    const int top,
    const int sample_index,
    const int t_stab)
{
    SlabFractionResult res;
    const std::size_t n_sp = static_cast<std::size_t>(std::max(1, num_colors));
    res.p_node_by_species.assign(n_sp, 0.0);
    res.p_bond_by_species.assign(n_sp, 0.0);
    res.largest_spanning_sites_by_species.assign(n_sp, 0LL);
    res.largest_spanning_bonds_by_species.assign(n_sp, 0LL);
    res.largest_spanning_sp_by_species.assign(n_sp, -1);
    res.largest_spanning_hull_by_species.assign(n_sp, 0LL);
    res.largest_spanning_full_boundary_by_species.assign(n_sp, 0LL);
    res.largest_spanning_interspecies_bonds_by_species.assign(n_sp, 0LL);
    res.spanning_interspecies_sites_by_species.assign(n_sp, 0LL);
    if (num_colors > 1) {
        const std::size_t n_pairs =
            static_cast<std::size_t>(num_colors) * static_cast<std::size_t>(num_colors - 1) / 2u;
        res.spanning_interface_sites_by_pair.reserve(n_pairs);
        res.spanning_interface_bonds_by_pair.reserve(n_pairs);
        for (int i = 0; i < num_colors; ++i) {
            for (int j = i + 1; j < num_colors; ++j) {
                const std::string key = std::to_string(i + 1) + "-" + std::to_string(j + 1);
                res.spanning_interface_sites_by_pair.emplace_back(key, 0LL);
                res.spanning_interface_bonds_by_pair.emplace_back(key, 0LL);
            }
        }
    }
    if (top < bottom || grid.L <= 0) {
        return res;
    }

    const int dim = grid.dim;
    const int L = grid.L;
    const int SY_lat = grid.SY_lat;
    const bool is_node = grid.is_node;
    const int h_count = top - bottom + 1;
    const std::size_t layer_sites = grid.layer_sites;
    const std::uint64_t slab_sites =
        static_cast<std::uint64_t>(h_count) * static_cast<std::uint64_t>(layer_sites);

    const long long total_sites = static_cast<long long>(slab_sites);
    const long long lateral_area = static_cast<long long>(layer_sites);
    const long long total_bonds = (dim == 2)
        ? (lateral_area * static_cast<long long>(h_count) +
           lateral_area * static_cast<long long>(std::max(0, h_count - 1)))
        : (2LL * lateral_area * static_cast<long long>(h_count) +
           lateral_area * static_cast<long long>(std::max(0, h_count - 1)));

    // Pre-cache raw layer pointers once (eliminates std::deque indirection in all loops).
    // Supports both active (unpacked) and frozen (packed) layers transparently.
    std::vector<const std::uint8_t*> node_ptrs;
    std::vector<const std::uint8_t*> node_packed_ptrs;
    std::vector<const SlabBondCell*> bond_ptrs;
    std::vector<const std::uint8_t*> bond_packed_ptrs;
    if (is_node) {
        node_ptrs.resize(static_cast<std::size_t>(h_count), nullptr);
        node_packed_ptrs.resize(static_cast<std::size_t>(h_count), nullptr);
        for (int hl = 0; hl < h_count; ++hl) {
            node_ptrs[static_cast<std::size_t>(hl)] = grid.node_layer_ptr_const(bottom + hl);
            node_packed_ptrs[static_cast<std::size_t>(hl)] = grid.node_packed_ptr_const(bottom + hl);
        }
    } else {
        bond_ptrs.resize(static_cast<std::size_t>(h_count), nullptr);
        bond_packed_ptrs.resize(static_cast<std::size_t>(h_count), nullptr);
        for (int hl = 0; hl < h_count; ++hl) {
            bond_ptrs[static_cast<std::size_t>(hl)] = grid.bond_layer_ptr_const(bottom + hl);
            bond_packed_ptrs[static_cast<std::size_t>(hl)] = grid.bond_packed_ptr_const(bottom + hl);
        }
    }

    auto state_code_at = [&](const int hl, const std::size_t lat) -> std::uint8_t {
        if (is_node) {
            const std::uint8_t* p = node_packed_ptrs[static_cast<std::size_t>(hl)];
            if (p) {
                const std::uint8_t b = p[lat >> 1];
                return ((lat & 1u) == 0u)
                    ? static_cast<std::uint8_t>(b & 0x0Fu)
                    : static_cast<std::uint8_t>(b >> 4);
            }
            const std::uint8_t* ptr = node_ptrs[static_cast<std::size_t>(hl)];
            if (!ptr) return 0u;
            const std::uint8_t r = ptr[lat];
            return ((r & SlidingSlabGrid::NODE_TIER_BIT) != 0u) ? 0u : r;
        }
        const std::uint8_t* bp = bond_packed_ptrs[static_cast<std::size_t>(hl)];
        if (bp) return static_cast<std::uint8_t>(bp[lat] & 0x0Fu);
        const SlabBondCell* ptr = bond_ptrs[static_cast<std::size_t>(hl)];
        return ptr ? ptr[lat].state : 0u;
    };

    auto open_bond_at = [&](const int hl, const std::size_t lat, const int dir) -> bool {
        const std::uint8_t* bp = bond_packed_ptrs[static_cast<std::size_t>(hl)];
        if (bp) {
            return (bp[lat] & static_cast<std::uint8_t>(1u << (dir + 4))) != 0u;
        }
        const SlabBondCell* ptr = bond_ptrs[static_cast<std::size_t>(hl)];
        return ptr != nullptr &&
               ((ptr[lat].flags & static_cast<std::uint8_t>(1u << (dir + 3))) != 0u);
    };

    // Map encoded state_code (>= 2) -> species index (0..num_colors-1).
    auto code_to_color = [&](const std::uint8_t code) -> int {
        if (code < 2u) return -1;
        return (num_colors == 1) ? (code == 2u ? 0 : -1) : (static_cast<int>(code) - 3);
    };

    long long occupied_sites = 0;
    long long open_bonds_in_slab = 0;
    long long interspecies_contact_bonds = 0;
    long long interspecies_contact_sites = 0;
    std::vector<long long> occ_by_sp(static_cast<std::size_t>(num_colors), 0);
    std::vector<long long> bonds_by_sp(static_cast<std::size_t>(num_colors), 0);

    for (int hl = 0; hl < h_count; ++hl) {
        if (is_node && !node_ptrs[static_cast<std::size_t>(hl)] &&
            !node_packed_ptrs[static_cast<std::size_t>(hl)]) continue;
        if (!is_node && !bond_ptrs[static_cast<std::size_t>(hl)] &&
            !bond_packed_ptrs[static_cast<std::size_t>(hl)]) continue;
        const bool has_hp = (hl + 1 < h_count);
        const bool has_hm = (hl > 0);

        std::size_t lat = 0;
        for (int y_lat = 0; y_lat < SY_lat; ++y_lat) {
            const std::size_t row_off = static_cast<std::size_t>(y_lat) * static_cast<std::size_t>(L);
            const std::size_t row_yp = (dim == 3)
                ? static_cast<std::size_t>((y_lat + 1 == L) ? 0 : (y_lat + 1)) * static_cast<std::size_t>(L)
                : 0u;
            const std::size_t row_ym = (dim == 3)
                ? static_cast<std::size_t>((y_lat == 0) ? (L - 1) : (y_lat - 1)) * static_cast<std::size_t>(L)
                : 0u;
            for (int x = 0; x < L; ++x, ++lat) {
                const std::uint8_t code = state_code_at(hl, lat);
                if (code < 2u) continue;
                ++occupied_sites;
                const int c = code_to_color(code);
                if (c >= 0 && c < num_colors) {
                    ++occ_by_sp[static_cast<std::size_t>(c)];
                }
                if (!is_node || num_colors > 1) {
                    const std::size_t lat_xp = row_off + static_cast<std::size_t>((x + 1 == L) ? 0 : (x + 1));
                    const std::uint8_t c_xp = state_code_at(hl, lat_xp);
                    if (!is_node && open_bond_at(hl, lat, 0) && c_xp == code) {
                        ++open_bonds_in_slab;
                        if (c >= 0 && c < num_colors) ++bonds_by_sp[static_cast<std::size_t>(c)];
                    }
                    std::uint8_t c_yp = 0u;
                    if (dim == 3) {
                        const std::size_t lat_yp = row_yp + static_cast<std::size_t>(x);
                        c_yp = state_code_at(hl, lat_yp);
                        if (!is_node && open_bond_at(hl, lat, 1) && c_yp == code) {
                            ++open_bonds_in_slab;
                            if (c >= 0 && c < num_colors) ++bonds_by_sp[static_cast<std::size_t>(c)];
                        }
                    }
                    const std::uint8_t c_hp = has_hp ? state_code_at(hl + 1, lat) : 0u;
                    if (!is_node && has_hp && open_bond_at(hl, lat, 2) && c_hp == code) {
                        ++open_bonds_in_slab;
                        if (c >= 0 && c < num_colors) ++bonds_by_sp[static_cast<std::size_t>(c)];
                    }

                    if (num_colors > 1) {
                        bool touches_other_sp = false;
                        if (L > 1) {
                            if (c_xp >= 2u && c_xp != code) {
                                ++interspecies_contact_bonds;
                                touches_other_sp = true;
                            }
                            const std::uint8_t c_xm = state_code_at(
                                hl, row_off + static_cast<std::size_t>((x == 0) ? (L - 1) : (x - 1)));
                            if (c_xm >= 2u && c_xm != code) touches_other_sp = true;
                            if (dim == 3) {
                                if (c_yp >= 2u && c_yp != code) {
                                    ++interspecies_contact_bonds;
                                    touches_other_sp = true;
                                }
                                const std::uint8_t c_ym = state_code_at(hl, row_ym + static_cast<std::size_t>(x));
                                if (c_ym >= 2u && c_ym != code) touches_other_sp = true;
                            }
                        }
                        if (has_hp && c_hp >= 2u && c_hp != code) {
                            ++interspecies_contact_bonds;
                            touches_other_sp = true;
                        }
                        if (has_hm) {
                            const std::uint8_t c_hm = state_code_at(hl - 1, lat);
                            if (c_hm >= 2u && c_hm != code) touches_other_sp = true;
                        }
                        if (touches_other_sp) {
                            ++interspecies_contact_sites;
                        }
                    }
                }
            }
        }
    }

    res.interspecies_contact_bonds = interspecies_contact_bonds;
    res.interspecies_contact_sites = interspecies_contact_sites;

    res.p_node = total_sites > 0
        ? static_cast<double>(occupied_sites) / static_cast<double>(total_sites)
        : 0.0;
    res.p_bond = total_bonds > 0
        ? static_cast<double>(open_bonds_in_slab) / static_cast<double>(total_bonds)
        : 0.0;
    for (int c = 0; c < num_colors; ++c) {
        res.p_node_by_species[static_cast<std::size_t>(c)] = total_sites > 0
            ? static_cast<double>(occ_by_sp[static_cast<std::size_t>(c)]) /
              static_cast<double>(total_sites)
            : 0.0;
        res.p_bond_by_species[static_cast<std::size_t>(c)] = total_bonds > 0
            ? static_cast<double>(bonds_by_sp[static_cast<std::size_t>(c)]) /
              static_cast<double>(total_bonds)
            : 0.0;
    }

    // Zero-division coordinate packer:
    // - dim==2 (L<=65535): uint32_t (h << 16) | x
    // - dim==3 && L<=1024: uint32_t (h << 20) | (y << 10) | x
    // - dim==3 && L>1024:  uint64_t (h << 32) | (y << 16) | x
    const bool use_u32_coords = (dim == 2 && L <= 65535 && h_count <= 65535) ||
                                (dim == 3 && L <= 1024 && h_count <= 4095);
    const bool is_3d = (dim == 3);

    auto run_topology_with_coord_type = [&](auto coord_tag) {
        using CoordT = decltype(coord_tag);

        auto pack_coord = [&](const int hl, const int yl, const int x) -> CoordT {
            if constexpr (sizeof(CoordT) == 4) {
                if (!is_3d) {
                    return static_cast<CoordT>((static_cast<std::uint32_t>(hl) << 16) |
                                               static_cast<std::uint32_t>(x));
                }
                return static_cast<CoordT>((static_cast<std::uint32_t>(hl) << 20) |
                                           (static_cast<std::uint32_t>(yl) << 10) |
                                           static_cast<std::uint32_t>(x));
            } else {
                return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(hl)) << 32) |
                       (static_cast<std::uint64_t>(static_cast<std::uint32_t>(yl)) << 16) |
                       static_cast<std::uint64_t>(static_cast<std::uint32_t>(x));
            }
        };

        auto unpack_coord = [&](const CoordT u, int& hl, int& yl, int& x) {
            if constexpr (sizeof(CoordT) == 4) {
                if (!is_3d) {
                    x = static_cast<int>(u & 0xFFFFu);
                    yl = 0;
                    hl = static_cast<int>(u >> 16);
                } else {
                    x = static_cast<int>(u & 0x3FFu);
                    yl = static_cast<int>((u >> 10) & 0x3FFu);
                    hl = static_cast<int>(u >> 20);
                }
            } else {
                x = static_cast<int>(u & 0xFFFFULL);
                yl = static_cast<int>((u >> 16) & 0xFFFFULL);
                hl = static_cast<int>(u >> 32);
            }
        };

        auto for_each_connected_neighbor = [&](const int hl,
                                               const int yl,
                                               const int x,
                                               const std::uint8_t target_code,
                                               auto&& fn) {
            const std::size_t row_off = static_cast<std::size_t>(yl) * static_cast<std::size_t>(L);
            const std::size_t lat = row_off + static_cast<std::size_t>(x);

            // -x
            {
                const int nx = (x == 0) ? (L - 1) : (x - 1);
                const std::size_t nlat = row_off + static_cast<std::size_t>(nx);
                if (state_code_at(hl, nlat) == target_code &&
                    (is_node || open_bond_at(hl, nlat, 0))) {
                    fn(hl, yl, nx);
                }
            }
            // +x
            if (L > 1) {
                const int nx = (x + 1 == L) ? 0 : (x + 1);
                const std::size_t nlat = row_off + static_cast<std::size_t>(nx);
                if (state_code_at(hl, nlat) == target_code &&
                    (is_node || open_bond_at(hl, lat, 0))) {
                    fn(hl, yl, nx);
                }
            }
            if (is_3d) {
                // -y
                {
                    const int ny = (yl == 0) ? (L - 1) : (yl - 1);
                    const std::size_t nlat = static_cast<std::size_t>(ny) * static_cast<std::size_t>(L) +
                                             static_cast<std::size_t>(x);
                    if (state_code_at(hl, nlat) == target_code &&
                        (is_node || open_bond_at(hl, nlat, 1))) {
                        fn(hl, ny, x);
                    }
                }
                // +y
                if (L > 1) {
                    const int ny = (yl + 1 == L) ? 0 : (yl + 1);
                    const std::size_t nlat = static_cast<std::size_t>(ny) * static_cast<std::size_t>(L) +
                                             static_cast<std::size_t>(x);
                    if (state_code_at(hl, nlat) == target_code &&
                        (is_node || open_bond_at(hl, lat, 1))) {
                        fn(hl, ny, x);
                    }
                }
            }
            // -h
            if (hl > 0) {
                if (state_code_at(hl - 1, lat) == target_code &&
                    (is_node || open_bond_at(hl - 1, lat, 2))) {
                    fn(hl - 1, yl, x);
                }
            }
            // +h
            if (hl + 1 < h_count) {
                if (state_code_at(hl + 1, lat) == target_code &&
                    (is_node || open_bond_at(hl, lat, 2))) {
                    fn(hl + 1, yl, x);
                }
            }
        };

        struct SpanningCandidate {
            std::uint64_t seed_local = 0;
            std::uint8_t state_code = 0;
            int species = 1;
            long long num_sites = 0;
            long long num_bonds = 0;
            std::vector<CoordT> bottom_sources;
        };

        RowAlignedBitset bits_a(L, SY_lat, h_count);
        std::vector<CoordT> curr_wave;
        std::vector<CoordT> next_wave;
        curr_wave.reserve(std::min<std::size_t>(layer_sites, 1024u * 1024u));
        next_wave.reserve(std::min<std::size_t>(layer_sites, 1024u * 1024u));

        std::vector<SpanningCandidate> spanning_candidates;
        std::vector<CoordT> temp_bottom_sources;

        // Every spanning cluster must touch z = bottom (h_local = 0).
        // Seeding exclusively on z = bottom discovers 100% of spanning clusters
        // across all species while collecting each cluster's bottom_sources in the same pass.
        if ((is_node && (node_ptrs[0] != nullptr || node_packed_ptrs[0] != nullptr)) ||
            (!is_node && (bond_ptrs[0] != nullptr || bond_packed_ptrs[0] != nullptr))) {
            std::size_t lat = 0;
            for (int yl = 0; yl < SY_lat; ++yl) {
                for (int x = 0; x < L; ++x, ++lat) {
                    const std::uint8_t seed_code = state_code_at(0, lat);
                    if (seed_code < 2u) continue;
                    if (!bits_a.test_and_set_xyz(0, yl, x)) continue;

                    const int c_idx = code_to_color(seed_code);
                    if (c_idx < 0 || c_idx >= num_colors) continue;

                    long long comp_sites = 0;
                    long long comp_edge_visits = 0;
                    bool touches_top = (h_count == 1);

                    temp_bottom_sources.clear();
                    curr_wave.clear();
                    const CoordT seed_c = pack_coord(0, yl, x);
                    curr_wave.push_back(seed_c);
                    temp_bottom_sources.push_back(seed_c);

                    while (!curr_wave.empty()) {
                        next_wave.clear();
                        for (const CoordT u : curr_wave) {
                            ++comp_sites;
                            int uhl = 0, uyl = 0, ux = 0;
                            unpack_coord(u, uhl, uyl, ux);
                            if (uhl == h_count - 1) touches_top = true;

                            for_each_connected_neighbor(
                                uhl, uyl, ux, seed_code,
                                [&](const int vhl, const int vyl, const int vx) {
                                    ++comp_edge_visits;
                                    if (vhl == h_count - 1) touches_top = true;
                                    if (bits_a.test_and_set_xyz(vhl, vyl, vx)) {
                                        const CoordT vc = pack_coord(vhl, vyl, vx);
                                        next_wave.push_back(vc);
                                        if (vhl == 0) {
                                            temp_bottom_sources.push_back(vc);
                                        }
                                    }
                                });
                        }
                        curr_wave.swap(next_wave);
                    }

                    if (touches_top) {
                        SpanningCandidate cand;
                        cand.seed_local = static_cast<std::uint64_t>(lat);
                        cand.state_code = seed_code;
                        cand.species = c_idx + 1;
                        cand.num_sites = comp_sites;
                        cand.num_bonds = comp_edge_visits / 2;
                        cand.bottom_sources = std::move(temp_bottom_sources);
                        spanning_candidates.push_back(std::move(cand));
                        temp_bottom_sources.clear();
                    }
                }
            }
        }

        std::sort(spanning_candidates.begin(), spanning_candidates.end(),
                  [](const SpanningCandidate& a, const SpanningCandidate& b) {
                      if (a.num_sites != b.num_sites) return a.num_sites > b.num_sites;
                      if (a.num_bonds != b.num_bonds) return a.num_bonds > b.num_bonds;
                      return a.seed_local < b.seed_local;
                  });

        // For multi-species (num_colors > 1), keep strictly the single largest
        // spanning (percolating) cluster per species (at most 1 per species).
        if (num_colors > 1 && spanning_candidates.size() > 1u) {
            std::vector<char> seen_species(static_cast<std::size_t>(num_colors), 0);
            std::vector<SpanningCandidate> best_per_species;
            best_per_species.reserve(static_cast<std::size_t>(num_colors));
            for (auto& cand : spanning_candidates) {
                const int sp_idx = cand.species - 1;
                if (sp_idx < 0 || sp_idx >= num_colors) continue;
                if (seen_species[static_cast<std::size_t>(sp_idx)]) continue;
                seen_species[static_cast<std::size_t>(sp_idx)] = 1;
                best_per_species.push_back(std::move(cand));
                if (static_cast<int>(best_per_species.size()) == num_colors) break;
            }
            spanning_candidates.swap(best_per_species);
        }

        res.fractal_counts.sample_index = sample_index;
        res.fractal_counts.anchor_z = bottom;
        res.fractal_counts.slab_top_z = top;
        res.fractal_counts.t_stab = t_stab;
        res.fractal_counts.interspecies_contact_bonds = interspecies_contact_bonds;
        res.fractal_counts.interspecies_contact_sites = interspecies_contact_sites;
        res.num_spanning_clusters = static_cast<int>(spanning_candidates.size());

        if (spanning_candidates.empty()) {
            return;
        }

        RowAlignedBitset bits_b(L, SY_lat, h_count);
        const std::size_t wpr = bits_a.words_per_row;
        const std::size_t wpl = bits_a.words_per_layer;
        const std::size_t total_words = bits_a.words.size();
        const std::uint64_t last_mask = bits_a.last_row_mask;
        const int last_top_bit = bits_a.last_row_top_bit;

        // Active-word wave buffers for 64-sites-at-a-time exterior flood-fill (64x smaller queue).
        std::vector<std::uint32_t> curr_words;
        std::vector<std::uint32_t> next_words;
        curr_words.reserve(std::min<std::size_t>(wpl * 2u, 262144u));
        next_words.reserve(std::min<std::size_t>(wpl * 2u, 262144u));
        PackedBitset word_queued(static_cast<std::uint64_t>(total_words));

        for (std::size_t ci = 0; ci < spanning_candidates.size(); ++ci) {
            const SpanningCandidate& cand = spanning_candidates[ci];

            // 1+2. Single BFS from cand.bottom_sources simultaneously marks cluster
            //      membership in bits_a AND computes exact shortest path sp_edges!
            bits_a.clear();
            curr_wave.clear();
            for (const CoordT src : cand.bottom_sources) {
                int shl = 0, syl = 0, sx = 0;
                unpack_coord(src, shl, syl, sx);
                if (bits_a.test_and_set_xyz(shl, syl, sx)) {
                    curr_wave.push_back(src);
                }
            }
            int sp_edges = -1;
            int top_x = 0, top_y = 0;
            std::uint64_t top_reached_local = cand.seed_local;
            int dist = 0;
            while (!curr_wave.empty()) {
                next_wave.clear();
                for (const CoordT u : curr_wave) {
                    int uhl = 0, uyl = 0, ux = 0;
                    unpack_coord(u, uhl, uyl, ux);
                    if (sp_edges < 0 && uhl == h_count - 1) {
                        sp_edges = dist;
                        top_x = ux;
                        top_y = uyl;
                        top_reached_local =
                            static_cast<std::uint64_t>(uhl) * static_cast<std::uint64_t>(layer_sites) +
                            static_cast<std::uint64_t>(uyl) * static_cast<std::uint64_t>(L) +
                            static_cast<std::uint64_t>(ux);
                    }
                    for_each_connected_neighbor(
                        uhl, uyl, ux, cand.state_code,
                        [&](const int vhl, const int vyl, const int vx) {
                            if (bits_a.test_and_set_xyz(vhl, vyl, vx)) {
                                next_wave.push_back(pack_coord(vhl, vyl, vx));
                            }
                        });
                }
                curr_wave.swap(next_wave);
                ++dist;
            }

            // 3. Word-level active-word flood-fill of exterior accessible complement in bits_b.
            bits_b.clear();
            curr_words.clear();
            std::uint64_t* __restrict__ wa = bits_a.words.data();
            std::uint64_t* __restrict__ wb = bits_b.words.data();

            auto seed_layer_words = [&](const int hl) {
                const std::size_t lbase = static_cast<std::size_t>(hl) * wpl;
                for (int yl = 0; yl < SY_lat; ++yl) {
                    const std::size_t rbase = lbase + static_cast<std::size_t>(yl) * wpr;
                    for (std::size_t wx = 0; wx < wpr; ++wx) {
                        const std::size_t w = rbase + wx;
                        const std::uint64_t mask = (wx + 1u == wpr) ? last_mask : ~0ULL;
                        const std::uint64_t open = (~wa[w]) & mask;
                        if (open != 0ULL) {
                            wb[w] = open;
                            curr_words.push_back(static_cast<std::uint32_t>(w));
                        }
                    }
                }
            };
            seed_layer_words(0);
            if (h_count > 1) {
                seed_layer_words(h_count - 1);
            }

            auto push_word_bits = [&](const std::size_t nw, const std::uint64_t incoming, const std::uint64_t mask) {
                const std::uint64_t gain = incoming & (~wa[nw]) & mask & (~wb[nw]);
                if (gain != 0ULL) {
                    wb[nw] |= gain;
                    if (word_queued.test_and_set(static_cast<std::uint64_t>(nw))) {
                        next_words.push_back(static_cast<std::uint32_t>(nw));
                    }
                }
            };

            while (!curr_words.empty()) {
                next_words.clear();
                for (const std::uint32_t w32 : curr_words) {
                    const std::size_t w = static_cast<std::size_t>(w32);
                    const std::size_t hl = w / wpl;
                    const std::size_t rem = w - hl * wpl;
                    const std::size_t yl = rem / wpr;
                    const std::size_t wx = rem - yl * wpr;
                    const std::uint64_t mask_w = (wx + 1u == wpr) ? last_mask : ~0ULL;
                    const int top_bit_w = (wx + 1u == wpr) ? last_top_bit : 63;

                    // Intra-word X smear inside free (~wa[w]) sites
                    const std::uint64_t free_w = (~wa[w]) & mask_w;
                    std::uint64_t bw = wb[w];
                    for (;;) {
                        const std::uint64_t grown = (bw | (bw << 1) | (bw >> 1)) & free_w;
                        if (grown == bw) break;
                        bw = grown;
                    }
                    wb[w] = bw;

                    // Cross-word X carries (periodic in X)
                    const std::size_t rbase = hl * wpl + yl * wpr;
                    if (bw & 1ULL) {
                        const std::size_t wx_prev = (wx == 0u) ? (wpr - 1u) : (wx - 1u);
                        const std::size_t nw = rbase + wx_prev;
                        const int prev_top_bit = (wx_prev + 1u == wpr) ? last_top_bit : 63;
                        const std::uint64_t prev_mask = (wx_prev + 1u == wpr) ? last_mask : ~0ULL;
                        push_word_bits(nw, 1ULL << prev_top_bit, prev_mask);
                    }
                    if ((bw >> top_bit_w) & 1ULL) {
                        const std::size_t wx_next = (wx + 1u == wpr) ? 0u : (wx + 1u);
                        const std::size_t nw = rbase + wx_next;
                        const std::uint64_t next_mask = (wx_next + 1u == wpr) ? last_mask : ~0ULL;
                        push_word_bits(nw, 1ULL, next_mask);
                    }

                    // Y neighbors (3D, periodic in Y)
                    if (is_3d) {
                        const std::size_t lbase = hl * wpl;
                        const std::size_t ym = (yl == 0u) ? static_cast<std::size_t>(L - 1) : (yl - 1u);
                        const std::size_t yp = (yl + 1u == static_cast<std::size_t>(L)) ? 0u : (yl + 1u);
                        push_word_bits(lbase + ym * wpr + wx, bw, mask_w);
                        push_word_bits(lbase + yp * wpr + wx, bw, mask_w);
                    }

                    // H neighbors (open in H)
                    if (hl > 0u) {
                        push_word_bits(w - wpl, bw, mask_w);
                    }
                    if (hl + 1u < static_cast<std::size_t>(h_count)) {
                        push_word_bits(w + wpl, bw, mask_w);
                    }
                }
                for (const std::uint32_t nw : next_words) {
                    const std::size_t idx = static_cast<std::size_t>(nw);
                    word_queued.words[idx >> 6] &= ~(1ULL << (idx & 63u));
                }
                curr_words.swap(next_words);
            }

            // 4. Site-based Hull count & Full Boundary count via 64-site POPCOUNT!
            //    A cluster site u belongs to the accessible exterior hull iff it touches
            //    the open bottom/top boundary (h_local == 0 or h_count - 1) OR has at
            //    least one nearest neighbor in the accessible exterior complement (bits_b).
            long long cluster_hull = 0;
            long long cluster_full_boundary = 0;
            long long cluster_interspecies_boundary = 0;

            for (int hl = 0; hl < h_count; ++hl) {
                const std::size_t lbase = static_cast<std::size_t>(hl) * wpl;
                const bool at_bottom = (hl == 0);
                const bool at_top = (hl == h_count - 1);
                for (int yl = 0; yl < SY_lat; ++yl) {
                    const std::size_t rbase = lbase + static_cast<std::size_t>(yl) * wpr;
                    const std::size_t ym_rbase = is_3d
                        ? (lbase + static_cast<std::size_t>((yl == 0) ? (L - 1) : (yl - 1)) * wpr)
                        : 0u;
                    const std::size_t yp_rbase = is_3d
                        ? (lbase + static_cast<std::size_t>((yl + 1 == L) ? 0 : (yl + 1)) * wpr)
                        : 0u;

                    for (std::size_t wx = 0; wx < wpr; ++wx) {
                        const std::size_t w = rbase + wx;
                        const std::uint64_t a = wa[w];
                        if (a == 0ULL) continue;

                        const std::uint64_t mask = (wx + 1u == wpr) ? last_mask : ~0ULL;
                        const int cur_top_bit = (wx + 1u == wpr) ? last_top_bit : 63;
                        const std::size_t wx_prev = (wx == 0u) ? (wpr - 1u) : (wx - 1u);
                        const std::size_t wx_next = (wx + 1u == wpr) ? 0u : (wx + 1u);
                        const int prev_top_bit = (wx_prev + 1u == wpr) ? last_top_bit : 63;
                        const std::uint64_t prev_mask = (wx_prev + 1u == wpr) ? last_mask : ~0ULL;
                        const std::uint64_t next_mask = (wx_next + 1u == wpr) ? last_mask : ~0ULL;

                        const std::uint64_t b_cur = wb[w];
                        const std::uint64_t b_prev = wb[rbase + wx_prev];
                        const std::uint64_t b_next = wb[rbase + wx_next];
                        std::uint64_t b_adj =
                            ((b_cur << 1) & mask) | ((b_prev >> prev_top_bit) & 1ULL) |
                            (b_cur >> 1) | ((b_next & 1ULL) << cur_top_bit);

                        const std::uint64_t na_cur = (~a) & mask;
                        const std::uint64_t na_prev = (~wa[rbase + wx_prev]) & prev_mask;
                        const std::uint64_t na_next = (~wa[rbase + wx_next]) & next_mask;
                        std::uint64_t na_adj =
                            ((na_cur << 1) & mask) | ((na_prev >> prev_top_bit) & 1ULL) |
                            (na_cur >> 1) | ((na_next & 1ULL) << cur_top_bit);

                        if (is_3d) {
                            b_adj |= wb[ym_rbase + wx] | wb[yp_rbase + wx];
                            na_adj |= ((~wa[ym_rbase + wx]) | (~wa[yp_rbase + wx])) & mask;
                        }
                        if (at_bottom || at_top) {
                            b_adj = mask;
                            na_adj = mask;
                        } else {
                            b_adj |= wb[w - wpl] | wb[w + wpl];
                            na_adj |= ((~wa[w - wpl]) | (~wa[w + wpl])) & mask;
                        }

                        const std::uint64_t hull_word = a & b_adj;
                        const std::uint64_t fb_word = a & na_adj;
                        cluster_hull += static_cast<long long>(__builtin_popcountll(hull_word));
                        cluster_full_boundary += static_cast<long long>(__builtin_popcountll(fb_word));

                        // For multi-species, count interspecies boundary faces ONLY on boundary sites!
                        if (num_colors > 1 && fb_word != 0ULL) {
                            const int x_base = static_cast<int>(wx << 6);
                            const std::size_t row_off =
                                static_cast<std::size_t>(yl) * static_cast<std::size_t>(L);
                            const std::size_t ym_row = is_3d
                                ? static_cast<std::size_t>((yl == 0) ? (L - 1) : (yl - 1)) * static_cast<std::size_t>(L)
                                : 0u;
                            const std::size_t yp_row = is_3d
                                ? static_cast<std::size_t>((yl + 1 == L) ? 0 : (yl + 1)) * static_cast<std::size_t>(L)
                                : 0u;
                            std::uint64_t mw = fb_word;
                            while (mw != 0ULL) {
                                const int bit = __builtin_ctzll(mw);
                                mw &= (mw - 1ULL);
                                const int x = x_base + bit;
                                const std::size_t lat = row_off + static_cast<std::size_t>(x);
                                auto check_inter = [&](const int nhl, const std::size_t nlat) {
                                    const std::uint8_t nc = state_code_at(nhl, nlat);
                                    if (nc >= 2u && nc != cand.state_code) {
                                        ++cluster_interspecies_boundary;
                                    }
                                };
                                check_inter(hl, row_off + static_cast<std::size_t>((x == 0) ? (L - 1) : (x - 1)));
                                check_inter(hl, row_off + static_cast<std::size_t>((x + 1 == L) ? 0 : (x + 1)));
                                if (is_3d) {
                                    check_inter(hl, ym_row + static_cast<std::size_t>(x));
                                    check_inter(hl, yp_row + static_cast<std::size_t>(x));
                                }
                                if (!at_bottom) check_inter(hl - 1, lat);
                                if (!at_top) check_inter(hl + 1, lat);
                            }
                        }
                    }
                }
            }

            FractalClusterCounts fc;
            fc.eligible = true;
            fc.sample_index = sample_index;
            fc.species = cand.species;
            fc.dim = dim;
            fc.L = L;
            fc.anchor_z = bottom;
            fc.slab_top_z = top;
            fc.t_stab = t_stab;
            fc.type_percolation = is_node ? "node" : "bond";
            fc.boundary_conditions = (dim == 2)
                ? std::vector<std::string>{"x:periodic", "y:open"}
                : std::vector<std::string>{"x:periodic", "y:periodic", "z:open"};
            fc.total_occupied_sites = occupied_sites;
            fc.total_active_bonds = open_bonds_in_slab;
            fc.largest_component_sites = cand.num_sites;
            fc.largest_component_bonds = cand.num_bonds;
            fc.hull_length = cluster_hull;
            fc.full_boundary_length = cluster_full_boundary;
            fc.interspecies_boundary_length = cluster_interspecies_boundary;
            fc.shortest_path_edges = sp_edges;
            fc.largest_component_seed = cand.seed_local;

            int bx = 0, by = 0;
            grid.decode_lat(static_cast<std::size_t>(cand.seed_local % layer_sites), bx, by);
            fc.minimum_path_yardstick.defined = (sp_edges >= 0);
            fc.minimum_path_yardstick.reason_if_undefined =
                (sp_edges >= 0) ? "" : "no_spanning_path";
            fc.minimum_path_yardstick.path_length = sp_edges;
            fc.minimum_path_yardstick.base_site = cand.seed_local;
            fc.minimum_path_yardstick.top_site = top_reached_local;
            fc.minimum_path_yardstick.base_coordinates = (dim == 2)
                ? std::vector<int>{bx, bottom}
                : std::vector<int>{bx, by, bottom};
            fc.minimum_path_yardstick.top_coordinates = (dim == 2)
                ? std::vector<int>{top_x, top}
                : std::vector<int>{top_x, top_y, top};

            res.fractal_counts.spanning_clusters.push_back(std::move(fc));

            const int sp_idx = cand.species - 1;
            if (sp_idx >= 0 && sp_idx < num_colors &&
                res.largest_spanning_sites_by_species[static_cast<std::size_t>(sp_idx)] == 0LL) {
                const std::size_t si = static_cast<std::size_t>(sp_idx);
                res.largest_spanning_sites_by_species[si] = cand.num_sites;
                res.largest_spanning_bonds_by_species[si] = cand.num_bonds;
                res.largest_spanning_sp_by_species[si] = sp_edges;
                res.largest_spanning_hull_by_species[si] = cluster_hull;
                res.largest_spanning_full_boundary_by_species[si] = cluster_full_boundary;
                res.largest_spanning_interspecies_bonds_by_species[si] = cluster_interspecies_boundary;
            }

            if (ci == 0) {
                res.largest_spanning_sites = cand.num_sites;
                res.largest_spanning_bonds = cand.num_bonds;
                res.largest_spanning_sp = sp_edges;
                res.largest_spanning_hull = cluster_hull;
                res.largest_spanning_full_boundary = cluster_full_boundary;
                res.largest_spanning_species = cand.species;
                res.largest_spanning_interspecies_bonds = cluster_interspecies_boundary;
            } else {
                res.other_spanning_sites.push_back(cand.num_sites);
                res.other_spanning_bonds.push_back(cand.num_bonds);
                res.other_spanning_sp.push_back(sp_edges);
                res.other_spanning_hull.push_back(cluster_hull);
                res.other_spanning_species.push_back(cand.species);
                res.other_spanning_interspecies_bonds.push_back(cluster_interspecies_boundary);
            }
        }

        // 5. Direct intersection between spanning clusters of different species (0 extra bitset RAM).
        if (num_colors > 1 && spanning_candidates.size() >= 2) {
            bool has_multiple_spanning_species = false;
            const int first_sp = spanning_candidates[0].species;
            for (std::size_t ci = 1; ci < spanning_candidates.size(); ++ci) {
                if (spanning_candidates[ci].species != first_sp) {
                    has_multiple_spanning_species = true;
                    break;
                }
            }
            if (has_multiple_spanning_species) {
                // bits_a currently holds the last spanning cluster; add all remaining spanning clusters.
                for (std::size_t ci = 0; ci + 1 < spanning_candidates.size(); ++ci) {
                    const auto& cand = spanning_candidates[ci];
                    curr_wave.clear();
                    for (const CoordT src : cand.bottom_sources) {
                        int shl = 0, syl = 0, sx = 0;
                        unpack_coord(src, shl, syl, sx);
                        if (bits_a.test_and_set_xyz(shl, syl, sx)) {
                            curr_wave.push_back(src);
                        }
                    }
                    while (!curr_wave.empty()) {
                        next_wave.clear();
                        for (const CoordT u : curr_wave) {
                            int uhl = 0, uyl = 0, ux = 0;
                            unpack_coord(u, uhl, uyl, ux);
                            for_each_connected_neighbor(
                                uhl, uyl, ux, cand.state_code,
                                [&](const int vhl, const int vyl, const int vx) {
                                    if (bits_a.test_and_set_xyz(vhl, vyl, vx)) {
                                        next_wave.push_back(pack_coord(vhl, vyl, vx));
                                    }
                                });
                        }
                        curr_wave.swap(next_wave);
                    }
                }

                long long span_inter_bonds = 0;
                long long span_inter_sites = 0;
                const std::size_t nc_sz = static_cast<std::size_t>(num_colors);
                std::vector<long long> pair_bonds(nc_sz * nc_sz, 0LL);
                std::vector<long long> pair_sites(nc_sz * nc_sz, 0LL);
                const std::uint64_t* __restrict__ wa = bits_a.words.data();
                for (int hl = 0; hl < h_count; ++hl) {
                    const std::size_t lbase = static_cast<std::size_t>(hl) * wpl;
                    for (int yl = 0; yl < SY_lat; ++yl) {
                        const std::size_t rbase = lbase + static_cast<std::size_t>(yl) * wpr;
                        const std::size_t row_off = static_cast<std::size_t>(yl) * static_cast<std::size_t>(L);
                        const int yp_idx = (yl + 1 == L) ? 0 : (yl + 1);
                        const int ym_idx = (yl == 0) ? (L - 1) : (yl - 1);
                        const std::size_t yp_row = static_cast<std::size_t>(yp_idx) * static_cast<std::size_t>(L);
                        const std::size_t ym_row = static_cast<std::size_t>(ym_idx) * static_cast<std::size_t>(L);
                        for (std::size_t wx = 0; wx < wpr; ++wx) {
                            std::uint64_t word = wa[rbase + wx];
                            if (word == 0ULL) continue;
                            const int x_base = static_cast<int>(wx << 6);
                            while (word != 0ULL) {
                                const int bit = __builtin_ctzll(word);
                                word &= (word - 1ULL);
                                const int x = x_base + bit;
                                const std::size_t lat = row_off + static_cast<std::size_t>(x);
                                const std::uint8_t code_u = state_code_at(hl, lat);
                                const int c_u = code_to_color(code_u);
                                int touched_others[6];
                                int n_touched = 0;

                                auto record_other = [&](const std::uint8_t code_v, const bool count_bond) {
                                    const int c_v = code_to_color(code_v);
                                    if (c_v < 0 || c_v >= num_colors || c_v == c_u) return;
                                    if (count_bond && c_u >= 0 && c_u < num_colors) {
                                        ++span_inter_bonds;
                                        const int lo = (c_u < c_v) ? c_u : c_v;
                                        const int hi = (c_u < c_v) ? c_v : c_u;
                                        ++pair_bonds[static_cast<std::size_t>(lo) * nc_sz + static_cast<std::size_t>(hi)];
                                    }
                                    for (int k = 0; k < n_touched; ++k) {
                                        if (touched_others[k] == c_v) return;
                                    }
                                    touched_others[n_touched++] = c_v;
                                };

                                if (L > 1) {
                                    const int xp = (x + 1 == L) ? 0 : (x + 1);
                                    if (bits_a.test_xyz(hl, yl, xp)) {
                                        const std::uint8_t cv = state_code_at(hl, row_off + static_cast<std::size_t>(xp));
                                        if (cv != code_u) record_other(cv, true);
                                    }
                                    const int xm = (x == 0) ? (L - 1) : (x - 1);
                                    if (bits_a.test_xyz(hl, yl, xm)) {
                                        const std::uint8_t cv = state_code_at(hl, row_off + static_cast<std::size_t>(xm));
                                        if (cv != code_u) record_other(cv, false);
                                    }
                                    if (is_3d) {
                                        if (bits_a.test_xyz(hl, yp_idx, x)) {
                                            const std::uint8_t cv = state_code_at(hl, yp_row + static_cast<std::size_t>(x));
                                            if (cv != code_u) record_other(cv, true);
                                        }
                                        if (bits_a.test_xyz(hl, ym_idx, x)) {
                                            const std::uint8_t cv = state_code_at(hl, ym_row + static_cast<std::size_t>(x));
                                            if (cv != code_u) record_other(cv, false);
                                        }
                                    }
                                }
                                if (hl + 1 < h_count) {
                                    if (bits_a.test_xyz(hl + 1, yl, x)) {
                                        const std::uint8_t cv = state_code_at(hl + 1, lat);
                                        if (cv != code_u) record_other(cv, true);
                                    }
                                }
                                if (hl > 0) {
                                    if (bits_a.test_xyz(hl - 1, yl, x)) {
                                        const std::uint8_t cv = state_code_at(hl - 1, lat);
                                        if (cv != code_u) record_other(cv, false);
                                    }
                                }
                                if (n_touched > 0) {
                                    ++span_inter_sites;
                                    if (c_u >= 0 && c_u < num_colors) {
                                        ++res.spanning_interspecies_sites_by_species[static_cast<std::size_t>(c_u)];
                                        for (int k = 0; k < n_touched; ++k) {
                                            const int c_v = touched_others[k];
                                            const int lo = (c_u < c_v) ? c_u : c_v;
                                            const int hi = (c_u < c_v) ? c_v : c_u;
                                            ++pair_sites[static_cast<std::size_t>(lo) * nc_sz + static_cast<std::size_t>(hi)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                res.spanning_interspecies_bonds = span_inter_bonds;
                res.spanning_interspecies_sites = span_inter_sites;
                res.fractal_counts.spanning_interspecies_bonds = span_inter_bonds;
                res.fractal_counts.spanning_interspecies_sites = span_inter_sites;
                std::size_t pair_idx = 0u;
                for (int i = 0; i < num_colors; ++i) {
                    for (int j = i + 1; j < num_colors; ++j, ++pair_idx) {
                        const std::size_t flat = static_cast<std::size_t>(i) * nc_sz + static_cast<std::size_t>(j);
                        res.spanning_interface_sites_by_pair[pair_idx].second = pair_sites[flat];
                        res.spanning_interface_bonds_by_pair[pair_idx].second = pair_bonds[flat];
                    }
                }
            }
        }
    };

    if (use_u32_coords) {
        run_topology_with_coord_type(std::uint32_t{0});
    } else {
        run_topology_with_coord_type(std::uint64_t{0});
    }

    return res;
}

inline bool all_values_finite(const std::vector<double>& values)
{
    if (values.empty()) return false;
    for (const double v : values) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

inline bool any_value_finite(const std::vector<double>& values)
{
    for (const double v : values) {
        if (std::isfinite(v)) return true;
    }
    return false;
}

inline void set_species_order_from_t_eq(PercolationSeries& ps,
                                        const std::vector<double>& t_eq_by_species,
                                        const bool include_unequilibrated = false)
{
    ps.color_percolation.clear();
    ps.percolation_order.clear();
    ps.M_size_at_perc.clear();

    if (!include_unequilibrated && !any_value_finite(t_eq_by_species)) {
        return;
    }

    struct SpeciesEq {
        bool is_finite;
        double t_eq;
        int color_idx;
    };

    std::vector<SpeciesEq> ordered;
    ordered.reserve(t_eq_by_species.size());
    for (int c = 0; c < static_cast<int>(t_eq_by_species.size()); ++c) {
        const double val = t_eq_by_species[static_cast<std::size_t>(c)];
        const bool finite = std::isfinite(val);
        if (!include_unequilibrated && !finite) {
            continue;
        }
        ordered.push_back({finite, val, c});
    }

    std::sort(ordered.begin(), ordered.end(),
              [](const SpeciesEq& a, const SpeciesEq& b) {
                  if (a.is_finite != b.is_finite) return a.is_finite > b.is_finite;
                  if (a.is_finite && a.t_eq != b.t_eq) return a.t_eq < b.t_eq;
                  return a.color_idx < b.color_idx;
              });

    int order = 0;
    for (const auto& item : ordered) {
        ps.color_percolation.push_back(item.color_idx + 1);
        ps.percolation_order.push_back(order++);
    }
}

} // anonymous namespace


double network::target_fT_create(const int type_f_T,
                                const int t_i,
                                const double f_T,
                                const double a,
                                const double alpha)
{
    if (type_f_T == 0) return f_T;
    if (type_f_T == 1) return a * std::pow(t_i, alpha);
    throw std::invalid_argument("Invalid type_f_T value: " + std::to_string(type_f_T));
}

double network::generate_p(const int type_f_T,
                           const double p_t,
                           const int t_i,
                           const double f_current,
                           const double c,
                           const double f_T,
                           const double a,
                           const double alpha,
                           const FeedbackControlRule control_rule)
{
    const double f_target = target_fT_create(type_f_T, t_i, f_T, a, alpha);
    double p_step = 0.0;

    switch (control_rule) {
        case FeedbackControlRule::RelativeError: {
            if (f_target > 0.0) {
                p_step = c * ((f_target - f_current) / f_target);
            } else {
                p_step = c * (f_target - f_current);
            }
            // Symmetrical protection against excessive step:
            if (p_step < -c) {
                p_step = -c;
            }
            if (p_step > c) {
                p_step = c;
            }
            break;
        }
        case FeedbackControlRule::Linear:
            p_step = c * (f_target - f_current);
            break;
    }

    double p_next = p_t + p_step;

    if (p_next > 1.0) p_next = 1.0;
    if (p_next < 0.0) p_next = 0.0;

    return p_next;
}

RawFractionsSeries network::create_raw_fractions(
    const int dim,
    const int lenght_network,
    const int fraction_samples,
    const double c_value,
    const double f_T,
    const int type_f_T,
    const std::vector<double> p0,
    const double P0,
    const double a,
    const double alpha,
    const std::string& type_percolation,
    const int& num_colors,
    const std::vector<double>& rho,
    all_random& rng,
    const double sample_gap_over_L,
    const GrowthStopConfig stop_config)
{
    this->c = c_value;
    this->f_T = f_T;

    if (dim != 2 && dim != 3) {
        throw std::runtime_error("create_raw_fractions: dim must be 2 or 3");
    }
    if (lenght_network <= 0) {
        throw std::runtime_error("create_raw_fractions: L must be positive");
    }
    if (num_colors <= 0 || num_colors > 125) {
        throw std::runtime_error("create_raw_fractions: invalid num_colors");
    }

    const bool is_node = (type_percolation == "node");
    const int L = lenght_network;
    const long long base_size = (dim == 2)
        ? static_cast<long long>(L)
        : static_cast<long long>(L) * static_cast<long long>(L);
    const double norm_factor = static_cast<double>(base_size);
    const int requested = std::max(1, fraction_samples);
    const double gap_over_L = std::max(0.0, sample_gap_over_L);
    const int sample_gap_layers = std::max(
        0,
        static_cast<int>(std::llround(gap_over_L * static_cast<double>(L))));
    double stability_over_L = 0.25;
    bool custom_stability_over_L = false;
    if (const char* env_stab = std::getenv("SOP_FRACTION_STABILITY_OVER_L")) {
        if (*env_stab != '\0') {
            stability_over_L = std::max(0.0, std::stod(env_stab));
            custom_stability_over_L = true;
        }
    }
    int sample_stability_layers = std::max(
        0,
        static_cast<int>(std::llround(stability_over_L * static_cast<double>(L))));
    if (!custom_stability_over_L) {
        // Keep at least min(L, 64) layers of downward-branch buffer for small L while
        // bounding memory to 0.25*L for large 3D/2D lattices (e.g. 512 layers at L=2048).
        sample_stability_layers = std::max(sample_stability_layers, std::min(L, 64));
    }
    int hard_max_steps = stop_config.hard_max_steps;
    if (const char* env_steps = std::getenv("SOP_FRACTION_MAX_STEPS")) {
        if (*env_steps != '\0') {
            hard_max_steps = std::max(1, std::stoi(env_steps));
        }
    }
    int progress_interval = std::max(500, L);
    if (const char* env_progress = std::getenv("SOP_FRACTION_PROGRESS_INTERVAL")) {
        if (*env_progress != '\0') {
            progress_interval = std::max(0, std::stoi(env_progress));
        }
    }

    RawFractionsSeries out;
    out.dim = dim;
    out.L = L;
    out.seed = rng.get_seed();
    out.num_colors = num_colors;
    out.requested_samples = requested;
    if (dim == 2) {
        const long long LL = static_cast<long long>(L);
        out.N_total = LL * LL;
        out.E_total = 2LL * LL * LL - LL;
    } else {
        const long long LL = static_cast<long long>(L);
        out.N_total = LL * LL * LL;
        out.E_total = 3LL * LL * LL * LL - LL * LL;
    }
    out.sample_stability_layers = sample_stability_layers;
    out.sample_stability_over_L = stability_over_L;
    out.sample_gap_layers = sample_gap_layers;
    out.sample_gap_over_L = gap_over_L;
    out.type_percolation = type_percolation;
    out.rho = rho;
    out.t_eq_by_species.assign(static_cast<std::size_t>(num_colors),
                               std::numeric_limits<double>::quiet_NaN());
    out.z_stat_by_species.assign(static_cast<std::size_t>(num_colors), -1);
    out.stop_reason = "not_stopped";

    // Optional 2D snapshot environment flags (opt-in only; zero memory cost when unset).
    const char* snapshot_dir_env = std::getenv("SOP_FRACTION_SNAPSHOT_DIR");
    const bool capture_2d_snapshots =
        (dim == 2) && snapshot_dir_env != nullptr && snapshot_dir_env[0] != '\0';
    const char* base_snapshot_env = std::getenv("SOP_FRACTION_BASE_SNAPSHOT");
    const bool need_base_snapshot =
        capture_2d_snapshots && base_snapshot_env != nullptr && base_snapshot_env[0] != '\0';
    const char* gap_snapshot_env = std::getenv("SOP_FRACTION_GAP_SNAPSHOT");
    const bool need_gap_snapshot =
        capture_2d_snapshots && gap_snapshot_env != nullptr && gap_snapshot_env[0] != '\0';

    SlidingSlabGrid grid(dim, L, is_node);
    GridRegular base_grid(dim, L, 0, 1);

    std::vector<double> p_curr = p0;
    if (static_cast<int>(p_curr.size()) < num_colors) {
        p_curr.resize(static_cast<std::size_t>(num_colors),
                      p_curr.empty() ? 0.5 : p_curr.back());
    }
    std::vector<double> p_next(static_cast<std::size_t>(num_colors), 0.0);
    std::vector<long long> N_current(static_cast<std::size_t>(num_colors), 0);
    std::vector<double> f_current(static_cast<std::size_t>(num_colors), 0.0);
    std::vector<int> max_heights(static_cast<std::size_t>(num_colors), 0);

    struct SlabFrontSite {
        std::int32_t h;
        std::uint16_t x;
        std::uint16_t y_lat;
    };
    static_assert(sizeof(SlabFrontSite) == 8, "SlabFrontSite must be 8 bytes");

    std::vector<SlabFrontSite> frontier;
    std::vector<SlabFrontSite> next_frontier;
    frontier.reserve(static_cast<std::size_t>(base_size));
    next_frontier.reserve(static_cast<std::size_t>(base_size));

    SlabOverflowCandTable cand_table;
    cand_table.reserve(static_cast<std::size_t>(base_size));

    std::array<std::uint8_t, 128> active_state_code{};
    for (int color = 0; color < num_colors; ++color) {
        active_state_code[static_cast<std::size_t>(color)] =
            SlidingSlabGrid::encode_state_u8(color_to_active_value(num_colors, color));
    }

    std::vector<std::vector<double>> p_series(static_cast<std::size_t>(num_colors));
    std::vector<std::vector<double>> f_series(static_cast<std::size_t>(num_colors));
    std::vector<int> t_list;
    t_list.reserve(4096);
    auto commit_equilibrium_step = [&](const int t_step) {
        t_list.push_back(t_step);
        for (int color = 0; color < num_colors; ++color) {
            p_series[static_cast<std::size_t>(color)].push_back(
                p_curr[static_cast<std::size_t>(color)]);
            f_series[static_cast<std::size_t>(color)].push_back(
                f_current[static_cast<std::size_t>(color)]);
        }
    };

    std::vector<int> seeds_quota(static_cast<std::size_t>(num_colors), 0);
    for (int color = 0; color < num_colors; ++color) {
        const double rho_c = (color < static_cast<int>(rho.size()))
            ? rho[static_cast<std::size_t>(color)]
            : (1.0 / static_cast<double>(num_colors));
        long long q = std::llround(P0 * rho_c * static_cast<double>(base_size));
        q = std::max<long long>(0, std::min<long long>(q, base_size));
        seeds_quota[static_cast<std::size_t>(color)] = static_cast<int>(q);
    }

    // Exact same base initialization as create_network / animate_network for all 1..N species
    // and all layouts (Clustered, Random, Blocks, Alternating) in both 2D and 3D.
    for (int color = 0; color < num_colors; ++color) {
        const int prefer_neg = color_to_negative_value(num_colors, color);
        const int active_val = color_to_active_value(num_colors, color);

        auto activate_base_site = [&](const std::int64_t base_idx) -> bool {
            const std::size_t lat = static_cast<std::size_t>(base_idx);
            const int v = grid.get_site(0, lat);
            if (v != prefer_neg && v != -1) return false;
            grid.set_site(0, lat, active_val);
            int bx = 0, by_lat = 0;
            grid.decode_lat(lat, bx, by_lat);
            frontier.push_back(SlabFrontSite{
                0,
                static_cast<std::uint16_t>(bx),
                static_cast<std::uint16_t>(by_lat)});
            ++N_current[static_cast<std::size_t>(color)];
            return true;
        };

        if (stop_config.initial_base_layout == InitialBaseLayout::Clustered) {
            activate_clustered_base_sites(
                base_grid,
                num_colors,
                color,
                seeds_quota[static_cast<std::size_t>(color)],
                rng,
                activate_base_site);
        } else if (stop_config.initial_base_layout == InitialBaseLayout::Random) {
            int activated = 0;
            int tries = 0;
            const int max_tries = static_cast<int>(
                std::min<long long>(static_cast<long long>(std::numeric_limits<int>::max()),
                                    base_size * 20LL));
            while (activated < seeds_quota[static_cast<std::size_t>(color)] &&
                   tries < max_tries) {
                const int x = rng.uniform_int(0, L - 1);
                const int y_lat = (dim == 3) ? rng.uniform_int(0, L - 1) : 0;
                if (activate_base_site(static_cast<std::int64_t>(grid.lat_index(x, y_lat)))) {
                    ++activated;
                }
                ++tries;
            }
        } else {
            activate_deterministic_base_sites(
                base_grid,
                num_colors,
                color,
                seeds_quota[static_cast<std::size_t>(color)],
                stop_config.initial_base_layout,
                activate_base_site);
        }
    }

    for (int color = 0; color < num_colors; ++color) {
        f_current[static_cast<std::size_t>(color)] =
            static_cast<double>(N_current[static_cast<std::size_t>(color)]) / norm_factor;
    }
    commit_equilibrium_step(0);

    std::vector<bool> died(static_cast<std::size_t>(num_colors), false);
    std::vector<bool> species_equilibrated(static_cast<std::size_t>(num_colors), false);
    bool all_equilibrated = false;
    int anchor = -1;
    std::deque<int> pending_anchors;

    auto compute_alive_height_bounds = [&](int& min_alive_max_h, int& max_alive_max_h) -> bool {
        bool any_alive = false;
        min_alive_max_h = std::numeric_limits<int>::max();
        max_alive_max_h = 0;
        for (int c = 0; c < num_colors; ++c) {
            if (died[static_cast<std::size_t>(c)]) continue;
            any_alive = true;
            min_alive_max_h = std::min(min_alive_max_h, max_heights[static_cast<std::size_t>(c)]);
            max_alive_max_h = std::max(max_alive_max_h, max_heights[static_cast<std::size_t>(c)]);
        }
        if (!any_alive) {
            min_alive_max_h = *std::max_element(max_heights.begin(), max_heights.end());
            max_alive_max_h = min_alive_max_h;
        }
        return any_alive;
    };

    auto write_optional_2d_snapshots = [&](const int bottom,
                                           const int top,
                                           const int sample_idx) {
        if (!capture_2d_snapshots) return;
        const int h_count = top - bottom + 1;
        const std::size_t slab_sites =
            static_cast<std::size_t>(h_count) * static_cast<std::size_t>(L);
        std::vector<std::uint32_t> component_labels(slab_sites, 0u);
        std::vector<std::uint32_t> queue;
        queue.reserve(static_cast<std::size_t>(L));
        std::uint32_t next_label = 0u;
        std::uint32_t largest_spanning_label = 0u;
        long long best_spanning_sites = 0;

        for (int y = bottom; y <= top; ++y) {
            for (int x = 0; x < L; ++x) {
                const std::size_t local =
                    static_cast<std::size_t>(y - bottom) * static_cast<std::size_t>(L) +
                    static_cast<std::size_t>(x);
                const int seed_val = grid.get_site(y, static_cast<std::size_t>(x));
                if (seed_val <= 0 || component_labels[local] != 0u) continue;
                const std::uint32_t label = ++next_label;
                bool touches_b = false, touches_t = false;
                long long comp_sz = 0;
                queue.clear();
                queue.push_back(static_cast<std::uint32_t>(local));
                component_labels[local] = label;
                for (std::size_t head = 0; head < queue.size(); ++head) {
                    const std::uint32_t cur = queue[head];
                    const int cy = bottom + static_cast<int>(cur / static_cast<std::uint32_t>(L));
                    const int cx = static_cast<int>(cur % static_cast<std::uint32_t>(L));
                    ++comp_sz;
                    touches_b |= (cy == bottom);
                    touches_t |= (cy == top);
                    const int nx_arr[4] = {(cx == 0 ? L - 1 : cx - 1), (cx + 1 == L ? 0 : cx + 1), cx, cx};
                    const int ny_arr[4] = {cy, cy, cy - 1, cy + 1};
                    for (int ni = 0; ni < 4; ++ni) {
                        const int nx = nx_arr[ni];
                        const int ny = ny_arr[ni];
                        if (ny < bottom || ny > top) continue;
                        if (grid.get_site(ny, static_cast<std::size_t>(nx)) != seed_val) continue;
                        if (!is_node) {
                            const bool ok = (ni == 0) ? grid.is_open_bond(cy, static_cast<std::size_t>(nx), 0)
                                          : (ni == 1) ? grid.is_open_bond(cy, static_cast<std::size_t>(cx), 0)
                                          : (ni == 2) ? grid.is_open_bond(ny, static_cast<std::size_t>(cx), 2)
                                                      : grid.is_open_bond(cy, static_cast<std::size_t>(cx), 2);
                            if (!ok) continue;
                        }
                        const std::size_t nloc =
                            static_cast<std::size_t>(ny - bottom) * static_cast<std::size_t>(L) +
                            static_cast<std::size_t>(nx);
                        if (component_labels[nloc] != 0u) continue;
                        component_labels[nloc] = label;
                        queue.push_back(static_cast<std::uint32_t>(nloc));
                    }
                }
                if (touches_b && touches_t && comp_sz > best_spanning_sites) {
                    best_spanning_sites = comp_sz;
                    largest_spanning_label = label;
                }
            }
        }

        const std::filesystem::path snapshot_dir(snapshot_dir_env);
        std::filesystem::create_directories(snapshot_dir);
        const auto snapshot_path =
            snapshot_dir / ("sample_" + std::to_string(sample_idx + 1) + ".components");
        std::ofstream snapshot(snapshot_path, std::ios::binary | std::ios::trunc);
        if (!snapshot) {
            throw std::runtime_error("Could not open fraction snapshot: " + snapshot_path.string());
        }
        snapshot.write("SOPCOMP1", 8);
        const std::uint32_t header[] = {
            static_cast<std::uint32_t>(L),
            static_cast<std::uint32_t>(h_count),
            largest_spanning_label
        };
        snapshot.write(reinterpret_cast<const char*>(header), sizeof(header));
        std::vector<std::uint32_t> row(static_cast<std::size_t>(L), 0u);
        for (int y = top; y >= bottom; --y) {
            const std::size_t row_off =
                static_cast<std::size_t>(y - bottom) * static_cast<std::size_t>(L);
            for (int x = 0; x < L; ++x) {
                row[static_cast<std::size_t>(x)] =
                    grid.get_site(y, static_cast<std::size_t>(x)) <= 0
                        ? 0u
                        : component_labels[row_off + static_cast<std::size_t>(x)];
            }
            snapshot.write(reinterpret_cast<const char*>(row.data()),
                           static_cast<std::streamsize>(row.size() * sizeof(row[0])));
        }

        if (sample_idx == 0 && need_base_snapshot) {
            const std::filesystem::path base_path(base_snapshot_env);
            if (!base_path.parent_path().empty()) {
                std::filesystem::create_directories(base_path.parent_path());
            }
            std::ofstream base_snap(base_path, std::ios::binary | std::ios::trunc);
            if (base_snap) {
                base_snap.write("SOPBASE1", 8);
                const std::uint32_t bheader[] = {
                    static_cast<std::uint32_t>(L),
                    static_cast<std::uint32_t>(bottom)
                };
                base_snap.write(reinterpret_cast<const char*>(bheader), sizeof(bheader));
                std::vector<unsigned char> brow(static_cast<std::size_t>(L), 0u);
                for (int y = bottom - 1; y >= 0; --y) {
                    for (int x = 0; x < L; ++x) {
                        brow[static_cast<std::size_t>(x)] =
                            grid.get_site(y, static_cast<std::size_t>(x)) > 0 ? 1u : 0u;
                    }
                    base_snap.write(reinterpret_cast<const char*>(brow.data()),
                                    static_cast<std::streamsize>(brow.size()));
                }
            }
        }

        if (sample_idx == 1 && need_gap_snapshot) {
            const std::filesystem::path gap_path(gap_snapshot_env);
            if (!gap_path.parent_path().empty()) {
                std::filesystem::create_directories(gap_path.parent_path());
            }
            std::ofstream gap_snap(gap_path, std::ios::binary | std::ios::trunc);
            if (gap_snap) {
                gap_snap.write("SOPGAP1", 8);
                const int actual_gap_h = sample_gap_layers > 0 ? sample_gap_layers : L;
                const std::uint32_t gheader[] = {
                    static_cast<std::uint32_t>(L),
                    static_cast<std::uint32_t>(actual_gap_h)
                };
                gap_snap.write(reinterpret_cast<const char*>(gheader), sizeof(gheader));
                std::vector<unsigned char> grow(static_cast<std::size_t>(L), 0u);
                for (int y = bottom - 1; y >= bottom - actual_gap_h; --y) {
                    for (int x = 0; x < L; ++x) {
                        grow[static_cast<std::size_t>(x)] =
                            grid.get_site(y, static_cast<std::size_t>(x)) > 0 ? 1u : 0u;
                    }
                    gap_snap.write(reinterpret_cast<const char*>(grow.data()),
                                   static_cast<std::streamsize>(grow.size()));
                }
            }
        }

        if (sample_idx == requested - 1) {
            const char* tail_snapshot_env = std::getenv("SOP_FRACTION_TAIL_SNAPSHOT");
            if (tail_snapshot_env != nullptr && tail_snapshot_env[0] != '\0') {
                const std::filesystem::path tail_path(tail_snapshot_env);
                if (!tail_path.parent_path().empty()) {
                    std::filesystem::create_directories(tail_path.parent_path());
                }
                std::ofstream tail_snap(tail_path, std::ios::binary | std::ios::trunc);
                if (tail_snap) {
                    tail_snap.write("SOPTAIL1", 8);
                    double tail_over_L = 0.75;
                    if (const char* tail_env = std::getenv("SOP_FRACTION_TAIL_OVER_L")) {
                        tail_over_L = std::max(0.0, std::stod(tail_env));
                    }
                    const int cur_z_max = *std::max_element(max_heights.begin(), max_heights.end());
                    const int desired_tail_h = static_cast<int>(
                        std::llround(tail_over_L * static_cast<double>(L)));
                    const int tail_bottom = top + 1;
                    const int avail_h = std::max(0, cur_z_max - tail_bottom + 1);
                    const int actual_tail_h =
                        desired_tail_h > 0 ? std::min(desired_tail_h, avail_h) : avail_h;
                    const std::uint32_t theader[] = {
                        static_cast<std::uint32_t>(L),
                        static_cast<std::uint32_t>(actual_tail_h)
                    };
                    tail_snap.write(reinterpret_cast<const char*>(theader), sizeof(theader));
                    std::vector<unsigned char> trow(static_cast<std::size_t>(L), 0u);
                    for (int y = tail_bottom + actual_tail_h - 1; y >= tail_bottom; --y) {
                        for (int x = 0; x < L; ++x) {
                            trow[static_cast<std::size_t>(x)] =
                                grid.get_site(y, static_cast<std::size_t>(x)) > 0 ? 1u : 0u;
                        }
                        tail_snap.write(reinterpret_cast<const char*>(trow.data()),
                                        static_cast<std::streamsize>(trow.size()));
                    }
                }
            }
        }
    };

    for (int t = 1; hard_max_steps <= 0 || t <= hard_max_steps; ++t) {
        std::fill(N_current.begin(), N_current.end(), 0);
        std::fill(f_current.begin(), f_current.end(), 0.0);
        next_frontier.clear();
        cand_table.clear();

        std::array<std::uint64_t, 128> p_thresh{};
        std::array<std::uint8_t, 128> is_died{};
        for (int c_i = 0; c_i < num_colors; ++c_i) {
            p_thresh[static_cast<std::size_t>(c_i)] =
                all_random::bernoulli_threshold(p_curr[static_cast<std::size_t>(c_i)]);
            is_died[static_cast<std::size_t>(c_i)] =
                died[static_cast<std::size_t>(c_i)] ? 1u : 0u;
        }

        int min_frontier_h = std::numeric_limits<int>::max();

        if (!frontier.empty()) {
            int cur_min_h = frontier[0].h;
            int cur_max_h = frontier[0].h;
            for (const SlabFrontSite& fs : frontier) {
                if (fs.h < cur_min_h) cur_min_h = fs.h;
                if (fs.h > cur_max_h) cur_max_h = fs.h;
            }
            grid.ensure_range(std::max(0, cur_min_h - 2), cur_max_h + 1);
        }

        const int min_ret_h = grid.min_retained_h;
        const std::uint16_t L_m1 = static_cast<std::uint16_t>(L - 1);
        const std::size_t L_sz = static_cast<std::size_t>(L);
        const bool is_3d = (dim == 3);

        if (is_node) {
            for (const SlabFrontSite& u_site : frontier) {
                const int h = u_site.h;
                if (h < min_ret_h) continue;
                const std::uint16_t x = u_site.x;
                const std::uint16_t y_lat = u_site.y_lat;
                const std::size_t row_off = static_cast<std::size_t>(y_lat) * L_sz;
                const std::size_t lat = row_off + static_cast<std::size_t>(x);

                std::uint8_t* const lyr_h = grid.node_layer_ptr(h);
                const std::uint8_t a_code = lyr_h[lat];
                if (a_code < 2u || (a_code & SlidingSlabGrid::NODE_TIER_BIT) != 0u) continue;
                const int cor_idx = (num_colors == 1) ? 0 : (static_cast<int>(a_code) - 3);
                if (cor_idx < 0 || cor_idx >= num_colors || is_died[static_cast<std::size_t>(cor_idx)]) {
                    continue;
                }
                const std::uint8_t c_u8 = static_cast<std::uint8_t>(cor_idx);

                auto try_add_node_target = [&](std::uint8_t& cell,
                                               const int nh,
                                               const std::uint16_t nx,
                                               const std::uint16_t ny) {
                    const std::uint8_t raw = cell;
                    if (raw == 0u) {
                        cell = SlidingSlabGrid::NODE_TIER_1;
                        cand_table.first_entries.push_back(
                            SlabOverflowCandTable::FirstEntry{nh, nx, ny, c_u8, 0u});
                    } else if (raw == SlidingSlabGrid::NODE_TIER_1) {
                        cell = SlidingSlabGrid::NODE_TIER_2;
                        cand_table.add_extra(nh, nx, ny, c_u8, 0u, true);
                    } else if (raw == SlidingSlabGrid::NODE_TIER_2) {
                        cand_table.add_extra(nh, nx, ny, c_u8, 0u, false);
                    }
                };

                const std::uint16_t xm = (x == 0u) ? L_m1 : static_cast<std::uint16_t>(x - 1u);
                try_add_node_target(lyr_h[row_off + xm], h, xm, y_lat);

                const std::uint16_t xp = (x == L_m1) ? 0u : static_cast<std::uint16_t>(x + 1u);
                try_add_node_target(lyr_h[row_off + xp], h, xp, y_lat);

                if (is_3d) {
                    const std::uint16_t ym = (y_lat == 0u) ? L_m1 : static_cast<std::uint16_t>(y_lat - 1u);
                    try_add_node_target(lyr_h[static_cast<std::size_t>(ym) * L_sz + x], h, x, ym);

                    const std::uint16_t yp = (y_lat == L_m1) ? 0u : static_cast<std::uint16_t>(y_lat + 1u);
                    try_add_node_target(lyr_h[static_cast<std::size_t>(yp) * L_sz + x], h, x, yp);
                }
                if (h > 0 && h - 1 >= min_ret_h) {
                    try_add_node_target(grid.node_layer_ptr(h - 1)[lat], h - 1, x, y_lat);
                }
                try_add_node_target(grid.node_layer_ptr(h + 1)[lat], h + 1, x, y_lat);
            }

            for (const SlabOverflowCandTable::FirstEntry& fe : cand_table.first_entries) {
                std::uint8_t& cell =
                    grid.node_layer_ptr(fe.h)[static_cast<std::size_t>(fe.y) * L_sz + fe.x];
                int cor_idx = static_cast<int>(fe.color0);
                if (cell == SlidingSlabGrid::NODE_TIER_2) {
                    const auto& extra = cand_table.find_extra(fe.h, fe.x, fe.y);
                    const int n_cand = 1 + static_cast<int>(extra.count);
                    const int pick = rng.uniform_int(0, n_cand - 1);
                    if (pick > 0) {
                        cor_idx = static_cast<int>(extra.colors[static_cast<std::size_t>(pick - 1)]);
                    }
                }

                if (!rng.bernoulli_thresh(p_thresh[static_cast<std::size_t>(cor_idx)])) {
                    cell = 1u; // blocked (0)
                    continue;
                }

                cell = active_state_code[static_cast<std::size_t>(cor_idx)];
                next_frontier.push_back(SlabFrontSite{fe.h, fe.x, fe.y});
                if (fe.h < min_frontier_h) min_frontier_h = fe.h;
                ++N_current[static_cast<std::size_t>(cor_idx)];
                if (fe.h > max_heights[static_cast<std::size_t>(cor_idx)]) {
                    max_heights[static_cast<std::size_t>(cor_idx)] = fe.h;
                }
            }
        } else {
            for (const SlabFrontSite& u_site : frontier) {
                const int h = u_site.h;
                if (h < min_ret_h) continue;
                const std::uint16_t x = u_site.x;
                const std::uint16_t y_lat = u_site.y_lat;
                const std::size_t row_off = static_cast<std::size_t>(y_lat) * L_sz;
                const std::size_t lat = row_off + static_cast<std::size_t>(x);

                SlabBondCell* const lyr_h = grid.bond_layer_ptr(h);
                SlabBondCell& cu = lyr_h[lat];
                const std::uint8_t a_code = cu.state;
                if (a_code < 2u) continue;
                const int cor_idx = (num_colors == 1) ? 0 : (static_cast<int>(a_code) - 3);
                if (cor_idx < 0 || cor_idx >= num_colors || is_died[static_cast<std::size_t>(cor_idx)]) {
                    continue;
                }
                const std::uint8_t c_u8 = static_cast<std::uint8_t>(cor_idx);
                const std::uint64_t pt_c = p_thresh[static_cast<std::size_t>(cor_idx)];

                auto try_bond_neighbor = [&](SlabBondCell& cv,
                                             SlabBondCell& owner,
                                             const std::uint8_t tested_bit,
                                             const int nh,
                                             const std::uint16_t nx,
                                             const std::uint16_t ny,
                                             const std::uint8_t dir_code) {
                    const std::uint8_t vs = cv.state;
                    if (vs == 1u) return; // blocked
                    if (vs >= 2u) {
                        if (vs != a_code) return;
                        if ((owner.flags & tested_bit) != 0u) return;
                        owner.flags |= tested_bit;
                        if (rng.bernoulli_thresh(pt_c)) {
                            owner.flags |= static_cast<std::uint8_t>(tested_bit << 3);
                        }
                        return;
                    }
                    // vs == 0u (unvisited gray)
                    if ((owner.flags & tested_bit) != 0u) return;
                    owner.flags |= tested_bit;
                    if (rng.bernoulli_thresh(pt_c)) {
                        const std::uint8_t tier = cv.flags & SlidingSlabGrid::BOND_TIER_MASK;
                        if (tier == 0u) {
                            cv.flags = static_cast<std::uint8_t>((cv.flags & ~SlidingSlabGrid::BOND_TIER_MASK) |
                                                                 SlidingSlabGrid::BOND_TIER_1);
                            cand_table.first_entries.push_back(
                                SlabOverflowCandTable::FirstEntry{nh, nx, ny, c_u8, dir_code});
                        } else if (tier == SlidingSlabGrid::BOND_TIER_1) {
                            cv.flags = static_cast<std::uint8_t>((cv.flags & ~SlidingSlabGrid::BOND_TIER_MASK) |
                                                                 SlidingSlabGrid::BOND_TIER_2);
                            cand_table.add_extra(nh, nx, ny, c_u8, dir_code, true);
                        } else {
                            cand_table.add_extra(nh, nx, ny, c_u8, dir_code, false);
                        }
                    }
                };

                // dir_code: 0=-x (owner=cv, bit 0), 1=+x (owner=cu, bit 0),
                //           2=-y (owner=cv, bit 1), 3=+y (owner=cu, bit 1),
                //           4=-h (owner=cv, bit 2), 5=+h (owner=cu, bit 2)
                {
                    const std::uint16_t xm = (x == 0u) ? L_m1 : static_cast<std::uint16_t>(x - 1u);
                    SlabBondCell& cv = lyr_h[row_off + xm];
                    try_bond_neighbor(cv, cv, 1u << 0, h, xm, y_lat, 0u);
                }
                {
                    const std::uint16_t xp = (x == L_m1) ? 0u : static_cast<std::uint16_t>(x + 1u);
                    SlabBondCell& cv = lyr_h[row_off + xp];
                    try_bond_neighbor(cv, cu, 1u << 0, h, xp, y_lat, 1u);
                }
                if (is_3d) {
                    {
                        const std::uint16_t ym = (y_lat == 0u) ? L_m1 : static_cast<std::uint16_t>(y_lat - 1u);
                        SlabBondCell& cv = lyr_h[static_cast<std::size_t>(ym) * L_sz + x];
                        try_bond_neighbor(cv, cv, 1u << 1, h, x, ym, 2u);
                    }
                    {
                        const std::uint16_t yp = (y_lat == L_m1) ? 0u : static_cast<std::uint16_t>(y_lat + 1u);
                        SlabBondCell& cv = lyr_h[static_cast<std::size_t>(yp) * L_sz + x];
                        try_bond_neighbor(cv, cu, 1u << 1, h, x, yp, 3u);
                    }
                }
                if (h > 0 && h - 1 >= min_ret_h) {
                    SlabBondCell& cv = grid.bond_layer_ptr(h - 1)[lat];
                    try_bond_neighbor(cv, cv, 1u << 2, h - 1, x, y_lat, 4u);
                }
                {
                    SlabBondCell& cv = grid.bond_layer_ptr(h + 1)[lat];
                    try_bond_neighbor(cv, cu, 1u << 2, h + 1, x, y_lat, 5u);
                }
            }

            auto open_bond_from_dir = [&](const int hv,
                                          const std::uint16_t xv,
                                          const std::uint16_t yv,
                                          const std::uint8_t dir_code) {
                switch (dir_code) {
                    case 0u:
                        grid.bond_layer_ptr(hv)[static_cast<std::size_t>(yv) * L_sz + xv].flags |=
                            static_cast<std::uint8_t>(1u << 3);
                        break;
                    case 1u: {
                        const std::uint16_t ox = (xv == 0u) ? L_m1 : static_cast<std::uint16_t>(xv - 1u);
                        grid.bond_layer_ptr(hv)[static_cast<std::size_t>(yv) * L_sz + ox].flags |=
                            static_cast<std::uint8_t>(1u << 3);
                        break;
                    }
                    case 2u:
                        grid.bond_layer_ptr(hv)[static_cast<std::size_t>(yv) * L_sz + xv].flags |=
                            static_cast<std::uint8_t>(1u << 4);
                        break;
                    case 3u: {
                        const std::uint16_t oy = (yv == 0u) ? L_m1 : static_cast<std::uint16_t>(yv - 1u);
                        grid.bond_layer_ptr(hv)[static_cast<std::size_t>(oy) * L_sz + xv].flags |=
                            static_cast<std::uint8_t>(1u << 4);
                        break;
                    }
                    case 4u:
                        grid.bond_layer_ptr(hv)[static_cast<std::size_t>(yv) * L_sz + xv].flags |=
                            static_cast<std::uint8_t>(1u << 5);
                        break;
                    case 5u:
                        if (hv - 1 >= min_ret_h) {
                            grid.bond_layer_ptr(hv - 1)[static_cast<std::size_t>(yv) * L_sz + xv].flags |=
                                static_cast<std::uint8_t>(1u << 5);
                        }
                        break;
                    default:
                        break;
                }
            };

            for (const SlabOverflowCandTable::FirstEntry& fe : cand_table.first_entries) {
                SlabBondCell& cv =
                    grid.bond_layer_ptr(fe.h)[static_cast<std::size_t>(fe.y) * L_sz + fe.x];
                const std::uint8_t tier = cv.flags & SlidingSlabGrid::BOND_TIER_MASK;
                cv.flags &= static_cast<std::uint8_t>(~SlidingSlabGrid::BOND_TIER_MASK);

                int winning_color = static_cast<int>(fe.color0);
                if (tier == SlidingSlabGrid::BOND_TIER_2) {
                    const auto& extra = cand_table.find_extra(fe.h, fe.x, fe.y);
                    const int n_cand = 1 + static_cast<int>(extra.count);
                    if (num_colors > 1) {
                        const int pick = rng.uniform_int(0, n_cand - 1);
                        if (pick > 0) {
                            winning_color = static_cast<int>(extra.colors[static_cast<std::size_t>(pick - 1)]);
                        }
                    } else {
                        winning_color = 0;
                    }
                    cv.state = active_state_code[static_cast<std::size_t>(winning_color)];
                    if (static_cast<int>(fe.color0) == winning_color) {
                        open_bond_from_dir(fe.h, fe.x, fe.y, fe.dir0);
                    }
                    for (std::uint8_t ei = 0u; ei < extra.count; ++ei) {
                        if (static_cast<int>(extra.colors[ei]) == winning_color) {
                            open_bond_from_dir(fe.h, fe.x, fe.y, extra.dirs[ei]);
                        }
                    }
                } else {
                    cv.state = active_state_code[static_cast<std::size_t>(winning_color)];
                    open_bond_from_dir(fe.h, fe.x, fe.y, fe.dir0);
                }

                next_frontier.push_back(SlabFrontSite{fe.h, fe.x, fe.y});
                if (fe.h < min_frontier_h) min_frontier_h = fe.h;
                ++N_current[static_cast<std::size_t>(winning_color)];
                if (fe.h > max_heights[static_cast<std::size_t>(winning_color)]) {
                    max_heights[static_cast<std::size_t>(winning_color)] = fe.h;
                }
            }
        }

        for (int color = 0; color < num_colors; ++color) {
            f_current[static_cast<std::size_t>(color)] =
                static_cast<double>(N_current[static_cast<std::size_t>(color)]) / norm_factor;
            if (!died[static_cast<std::size_t>(color)] &&
                N_current[static_cast<std::size_t>(color)] == 0) {
                died[static_cast<std::size_t>(color)] = true;
            }
        }

        if (!all_equilibrated) {
            commit_equilibrium_step(t);
            constexpr int teq_window_block = 10;
            const double teq_rel_tol = growth_test_effective_rel_tol(
                stop_config.equilibrium_rel_tol, num_colors);
            const int teq_min_stable_steps =
                growth_test_global_min_stable_steps(
                    stop_config.equilibrium_consecutive_steps,
                    teq_window_block);
            const int teq_validation_window_steps =
                growth_test_global_validation_window_steps(
                    stop_config.post_equilibrium_extra_steps,
                    teq_window_block);

            if (t % teq_window_block == 0) {
                for (int color = 0; color < num_colors; ++color) {
                    if (died[static_cast<std::size_t>(color)] ||
                        species_equilibrated[static_cast<std::size_t>(color)]) {
                        continue;
                    }
                    const bool use_front_fraction_teq = (std::abs(c_value) <= 1e-12);
                    if (!use_front_fraction_teq &&
                        max_heights[static_cast<std::size_t>(color)] < L) {
                        continue;
                    }
                    const auto& series_to_check = use_front_fraction_teq
                        ? f_series[static_cast<std::size_t>(color)]
                        : p_series[static_cast<std::size_t>(color)];
                    const double t_eq = estimate_t_eq_from_series(
                        t_list,
                        series_to_check,
                        15,
                        teq_window_block,
                        teq_min_stable_steps,
                        teq_rel_tol,
                        stop_config.equilibrium_abs_tol,
                        1.0e-5,
                        false,
                        0.0,
                        teq_validation_window_steps,
                        0u);
                    if (std::isfinite(t_eq)) {
                        species_equilibrated[static_cast<std::size_t>(color)] = true;
                        out.t_eq_by_species[static_cast<std::size_t>(color)] = t_eq;
                        out.z_stat_by_species[static_cast<std::size_t>(color)] =
                            max_heights[static_cast<std::size_t>(color)];
                    }
                }
            }

            bool any_alive = false;
            all_equilibrated = true;
            for (int color = 0; color < num_colors; ++color) {
                if (died[static_cast<std::size_t>(color)]) continue;
                any_alive = true;
                if (!species_equilibrated[static_cast<std::size_t>(color)]) {
                    all_equilibrated = false;
                }
            }
            if (!any_alive) {
                out.stop_reason = "all_dead";
                out.stop_time = t;
                break;
            }

            // Keep memory bounded during long equilibration transients.
            if (!need_base_snapshot && !next_frontier.empty()) {
                int min_alive_h = 0, max_alive_h = 0;
                compute_alive_height_bounds(min_alive_h, max_alive_h);
                int safe_keep = std::min(min_frontier_h - 2,
                                         min_alive_h - std::max(L, sample_stability_layers));
                for (int c = 0; c < num_colors; ++c) {
                    if (species_equilibrated[static_cast<std::size_t>(c)] &&
                        out.z_stat_by_species[static_cast<std::size_t>(c)] >= 0) {
                        safe_keep = std::min(safe_keep,
                                             out.z_stat_by_species[static_cast<std::size_t>(c)] - 2);
                    }
                }
                if (safe_keep > grid.min_retained_h) {
                    grid.discard_below(safe_keep, (t & 63) == 0);
                }
                const int compact_margin = is_node ? 4 : std::min(64, std::max(16, L / 16));
                grid.compact_below(min_frontier_h - compact_margin, num_colors, (t & 63) == 0);
            }

            if (all_equilibrated) {
                anchor = *std::max_element(out.z_stat_by_species.begin(),
                                           out.z_stat_by_species.end());
                out.z_stab = anchor;
                std::cout << "[fractions] stabilized"
                          << " t=" << t
                          << " z_stab=" << out.z_stab
                          << " next_stab_z=" << (anchor + L + sample_stability_layers)
                          << " stability_layers=" << sample_stability_layers
                          << " gap_layers=" << sample_gap_layers
                          << " requested=" << requested
                          << std::endl;
                p_series.clear();
                p_series.shrink_to_fit();
                f_series.clear();
                f_series.shrink_to_fit();
                t_list.clear();
                t_list.shrink_to_fit();
                if (!need_base_snapshot && !next_frontier.empty()) {
                    const int safe_keep = std::min(anchor, min_frontier_h - 2);
                    if (safe_keep > grid.min_retained_h) {
                        grid.discard_below(safe_keep, true);
                    }
                }
            }
        } else {
            int z_ready = 0, z_max = 0;
            const bool any_alive = compute_alive_height_bounds(z_ready, z_max);
            while (out.collected_samples + static_cast<int>(pending_anchors.size()) < requested &&
                   z_ready >= anchor + L) {
                pending_anchors.push_back(anchor);
                anchor += L + sample_gap_layers;
            }

            while (!pending_anchors.empty() &&
                   z_ready >= pending_anchors.front() + L + sample_stability_layers &&
                   (next_frontier.empty() || min_frontier_h > pending_anchors.front() + L)) {
                const int sample_anchor = pending_anchors.front();
                pending_anchors.pop_front();
                const int sample_top = sample_anchor + L - 1;
                const int sample_idx = out.collected_samples;

                // Free layers strictly below sample_anchor before allocating temporary bitsets,
                // unless opt-in 2D base/gap snapshots still need them.
                if (!need_base_snapshot && !(need_gap_snapshot && sample_idx <= 1)) {
                    const int pre_keep = next_frontier.empty()
                        ? sample_anchor
                        : std::min(sample_anchor, min_frontier_h - 2);
                    grid.discard_below(pre_keep, true);
                }

                const SlabFractionResult stab = compute_slab_stabilized(
                    grid, num_colors, sample_anchor, sample_top, sample_idx, t);

                if (capture_2d_snapshots) {
                    write_optional_2d_snapshots(sample_anchor, sample_top, sample_idx);
                }

                out.anchor_z.push_back(sample_anchor);
                out.slab_top_z.push_back(sample_top);
                out.t_stab.push_back(t);
                out.p_stab_bond.push_back(stab.p_bond);
                out.p_stab_node.push_back(stab.p_node);
                out.p_stab_bond_by_species.push_back(stab.p_bond_by_species);
                out.p_stab_node_by_species.push_back(stab.p_node_by_species);
                out.num_spanning_clusters.push_back(stab.num_spanning_clusters);
                out.S_stab.push_back(stab.largest_spanning_sites);
                out.E_stab.push_back(stab.largest_spanning_bonds);
                out.SP_stab.push_back(stab.largest_spanning_sp);
                out.hull_length.push_back(stab.largest_spanning_hull);
                out.full_boundary_length.push_back(stab.largest_spanning_full_boundary);
                out.largest_spanning_species.push_back(stab.largest_spanning_species);
                out.largest_spanning_interspecies_bonds.push_back(
                    stab.largest_spanning_interspecies_bonds);
                out.S_stab_by_species.push_back(stab.largest_spanning_sites_by_species);
                out.E_stab_by_species.push_back(stab.largest_spanning_bonds_by_species);
                out.SP_stab_by_species.push_back(stab.largest_spanning_sp_by_species);
                out.hull_length_by_species.push_back(stab.largest_spanning_hull_by_species);
                out.full_boundary_length_by_species.push_back(
                    stab.largest_spanning_full_boundary_by_species);
                out.interspecies_bonds_by_species.push_back(
                    stab.largest_spanning_interspecies_bonds_by_species);
                out.spanning_interspecies_sites_by_species.push_back(
                    stab.spanning_interspecies_sites_by_species);
                out.spanning_interface_sites_by_pair.push_back(
                    stab.spanning_interface_sites_by_pair);
                out.spanning_interface_bonds_by_pair.push_back(
                    stab.spanning_interface_bonds_by_pair);
                out.other_spanning_sites.push_back(stab.other_spanning_sites);
                out.other_spanning_bonds.push_back(stab.other_spanning_bonds);
                out.other_spanning_sp.push_back(stab.other_spanning_sp);
                out.other_spanning_hull.push_back(stab.other_spanning_hull);
                out.other_spanning_species.push_back(stab.other_spanning_species);
                out.other_spanning_interspecies_bonds.push_back(
                    stab.other_spanning_interspecies_bonds);
                out.interspecies_contact_bonds.push_back(stab.interspecies_contact_bonds);
                out.interspecies_contact_sites.push_back(stab.interspecies_contact_sites);
                out.spanning_interspecies_bonds.push_back(stab.spanning_interspecies_bonds);
                out.spanning_interspecies_sites.push_back(stab.spanning_interspecies_sites);
                out.fractal_counts.push_back(stab.fractal_counts);
                out.collected_samples = static_cast<int>(out.S_stab.size());

                std::cout << "[fractions] sample_collected"
                          << " sample=" << out.collected_samples << "/" << requested
                          << " t=" << t
                          << " window=[" << sample_anchor << "," << sample_top << "]"
                          << " spanning_clusters=" << stab.num_spanning_clusters
                          << " S=" << stab.largest_spanning_sites
                          << " hull=" << stab.largest_spanning_hull
                          << " SP=" << stab.largest_spanning_sp;
                if (num_colors > 1) {
                    std::cout << " inter_span=" << stab.spanning_interspecies_bonds
                              << " inter_total=" << stab.interspecies_contact_bonds;
                }
                std::cout << std::endl;

                // Immediately discard the completed slab below the next oldest anchor.
                const int next_oldest = pending_anchors.empty() ? anchor : pending_anchors.front();
                if (!(need_gap_snapshot && out.collected_samples == 1)) {
                    const int post_keep = next_frontier.empty()
                        ? next_oldest
                        : std::min(next_oldest, min_frontier_h - 32);
                    grid.discard_below(post_keep, true);
                }

                if (out.collected_samples >= requested) {
                    out.stop_reason = "requested_samples_collected";
                    out.stop_time = t;
                    break;
                }
            }

            // Continuously discard completed gap layers and compact frozen layers below the frontier.
            if (!next_frontier.empty()) {
                if (!need_base_snapshot && !(need_gap_snapshot && out.collected_samples <= 1)) {
                    const int next_oldest = pending_anchors.empty() ? anchor : pending_anchors.front();
                    const int live_keep = std::min(next_oldest, min_frontier_h - 32);
                    if (live_keep > grid.min_retained_h) {
                        grid.discard_below(live_keep, (t & 63) == 0);
                    }
                }
                const int compact_margin = is_node ? 4 : std::min(64, std::max(16, L / 16));
                grid.compact_below(min_frontier_h - compact_margin, num_colors, (t & 63) == 0);
            }

            if (out.collected_samples >= requested) {
                break;
            }
            if (!any_alive) {
                out.stop_reason = "all_dead";
                out.stop_time = t;
                break;
            }
        }

        if (progress_interval > 0 && (t % progress_interval) == 0) {
            int min_alive_h = 0, max_alive_h = 0;
            compute_alive_height_bounds(min_alive_h, max_alive_h);
            const int next_target = !all_equilibrated
                ? L
                : ((pending_anchors.empty() ? anchor : pending_anchors.front()) +
                   L + sample_stability_layers);
            std::cout << "[fractions] phase=" << (!all_equilibrated ? "equilibrating" : "waiting_stab")
                      << " t=" << t
                      << " z_ready=" << min_alive_h
                      << " z_max=" << max_alive_h
                      << " next_stab_z=" << next_target
                      << " collected=" << out.collected_samples << "/" << requested
                      << " retained_layers=" << grid.layers.size()
                      << " anchor=" << (pending_anchors.empty() ? anchor : pending_anchors.front());
            for (int c = 0; c < num_colors; ++c) {
                std::cout << " p" << (c + 1) << "=" << p_curr[static_cast<std::size_t>(c)];
            }
            std::cout << std::endl;
        }

        if (std::all_of(died.begin(), died.end(), [](const bool v) { return v; })) {
            out.stop_reason = "all_dead";
            out.stop_time = t;
            break;
        }

        for (int color = 0; color < num_colors; ++color) {
            p_next[static_cast<std::size_t>(color)] =
                died[static_cast<std::size_t>(color)]
                    ? p_curr[static_cast<std::size_t>(color)]
                    : generate_p(type_f_T,
                                 p_curr[static_cast<std::size_t>(color)],
                                 t,
                                 f_current[static_cast<std::size_t>(color)],
                                 c_value,
                                 f_T,
                                 a,
                                 alpha,
                                 stop_config.feedback_control_rule);
        }

        frontier.swap(next_frontier);
        p_curr.swap(p_next);
    }

    if (out.stop_time < 0 && hard_max_steps > 0) {
        out.stop_time = hard_max_steps;
        out.stop_reason = "hard_max_steps";
    }

    return out;
}

NetworkPattern network::create_network(
    const int dim, const int lenght_network, const int num_of_samples,
    const double c_value, const double f_T, const int type_f_T,
    const std::vector<double> p0, const double P0, const double a, const double alpha,
    const std::string& type_percolation, const int& num_colors, const std::vector<double>& rho,
    TimeSeries& ts_out, PercolationSeries& ps_out, all_random& rng,
    const bool save_compact, const bool calculate_detailed_properties,
    const bool calculate_height_timeseries,
    const GrowthStopConfig stop_config)
{
    this->c = c_value;
    this->f_T = f_T;

    GridRegular grid(
        dim,
        lenght_network,
        stop_config.height_multiplier,
        stop_config.height_extra_layers);
    const bool is_node = (type_percolation == "node");
    const long long base_size = compute_base_size(grid);
    const double norm_factor = static_cast<double>(base_size);
    const int percolation_height = lenght_network - 1;
    const int hard_max_steps = stop_config.hard_max_steps > 0
        ? std::min(num_of_samples - 1, stop_config.hard_max_steps)
        : (num_of_samples - 1);
    const int dynamic_min_stop_height = -1;
    const int dynamic_max_stop_height = -1;

    if (num_colors > 125) {
        throw std::runtime_error(
            "create_network: num_colors exceeds int8_t site-state encoding capacity");
    }

    const int net_seed = rng.get_seed();

    const bool save_lateral_observables = stop_config.save_lateral_observables;

    // Activation times are only required by consumers that retain/revisit the
    // complete network.  The time-series-only path never reads them: keeping
    // an uint32_t for every visited site was its largest avoidable allocation.
    const bool needs_activation_time =
        save_compact || calculate_detailed_properties || save_lateral_observables;

    const bool use_fast_3d_brick =
        (dim == 3) &&
        (lenght_network >= 1 && lenght_network <= 65535) &&
        !needs_activation_time;

    std::vector<std::int8_t> site_state;
    if (!use_fast_3d_brick) {
        site_state.assign(
            static_cast<std::size_t>(grid.total_size),
            static_cast<std::int8_t>(-1));
    }
    auto get_site = [&](const std::int64_t idx) -> int {
        return static_cast<int>(site_state[static_cast<std::size_t>(idx)]);
    };
    auto set_site = [&](const std::int64_t idx, const int value) {
        site_state[static_cast<std::size_t>(idx)] = static_cast<std::int8_t>(value);
    };

    std::unique_ptr<fast_growth_3d::BrickGrid3D_1C> brick_1c;
    std::unique_ptr<fast_growth_3d::BrickGrid3D_NC> brick_nc;
    std::vector<fast_growth_3d::FrontierCoord3D> frontier_3d;
    std::vector<fast_growth_3d::FrontierCoord3D> next_frontier_3d;
    std::vector<fast_growth_3d::FrontierCoord3D> touched_3d;
    fast_growth_3d::OverflowCandTable3D cand_table_3d;

    if (use_fast_3d_brick) {
        const std::size_t init_front_cap =
            std::min<std::size_t>(static_cast<std::size_t>(base_size), 1024u * 1024u);
        frontier_3d.reserve(init_front_cap);
        next_frontier_3d.reserve(init_front_cap);
        if (num_colors == 1) {
            brick_1c = std::make_unique<fast_growth_3d::BrickGrid3D_1C>(lenght_network);
            touched_3d.reserve(init_front_cap);
        } else {
            brick_nc = std::make_unique<fast_growth_3d::BrickGrid3D_NC>(lenght_network);
            cand_table_3d.reserve(init_front_cap);
        }
    }

    // activation times: UINT32_MAX means never activated
    std::vector<uint32_t> activation_time;
    if (needs_activation_time) {
        activation_time.assign(
            static_cast<std::size_t>(grid.total_size),
            std::numeric_limits<uint32_t>::max());
    }
    std::vector<std::int64_t> activated_indices_for_lateral;
    if (save_lateral_observables) {
        activated_indices_for_lateral.reserve(static_cast<std::size_t>(base_size));
    }
    auto set_activation_time = [&](const std::int64_t idx, const uint32_t t_value)
    {
        if (!needs_activation_time) return;
        activation_time[static_cast<std::size_t>(idx)] = t_value;
        if (save_lateral_observables) {
            activated_indices_for_lateral.push_back(idx);
        }
    };

    std::vector<std::vector<double>> p_series(num_colors);
    std::vector<std::vector<double>> f_series(num_colors);
    std::vector<std::vector<double>> y_mean_series(num_colors);
    std::vector<std::vector<double>> y_width_series(num_colors);
    std::vector<std::vector<int>> y_max_series(num_colors);
    std::vector<std::vector<double>> y_front_mean_series(num_colors);
    std::vector<std::vector<double>> y_front_width_series(num_colors);
    std::vector<std::vector<uint32_t>> y_front_count_series(num_colors);
    std::vector<int>                 t_list;
    t_list.reserve(num_of_samples);

    std::vector<double> p_curr = p0;
    std::vector<double> p_next(num_colors, 0.0);
    std::vector<int>    N_current(num_colors, 0);
    std::vector<double> f_current(num_colors, 0.0);
    std::vector<int>    max_heights(num_colors, 0);
    std::vector<int>    z_max_at_perc(num_colors, -1);
    std::vector<std::int64_t> frontier;
    std::vector<std::int64_t> next_frontier;

    const std::size_t lateral_size = static_cast<std::size_t>(base_size);
    std::vector<std::vector<int>> surface_height;
    if (calculate_height_timeseries) {
        surface_height.assign(
            static_cast<std::size_t>(num_colors),
            std::vector<int>(lateral_size, -1));
    }
    std::vector<double> surface_sum_height(static_cast<std::size_t>(num_colors), 0.0);
    std::vector<double> surface_sum_height_sq(static_cast<std::size_t>(num_colors), 0.0);
    std::vector<uint32_t> surface_active_columns(static_cast<std::size_t>(num_colors), 0);
    std::vector<int> surface_max_height(static_cast<std::size_t>(num_colors), -1);
    std::vector<double> front_sum_height(static_cast<std::size_t>(num_colors), 0.0);
    std::vector<double> front_sum_height_sq(static_cast<std::size_t>(num_colors), 0.0);
    std::vector<uint32_t> front_count(static_cast<std::size_t>(num_colors), 0);

    auto lateral_index_of = [&](const std::int64_t idx) -> std::size_t {
        if (dim == 2) {
            return static_cast<std::size_t>(grid.x_of(idx));
        }
        return static_cast<std::size_t>(
            grid.x_of(idx) + static_cast<std::int64_t>(grid.SX) * grid.y_of(idx));
    };

    auto reset_front_height_accumulators = [&]() {
        if (!calculate_height_timeseries) return;
        std::fill(front_sum_height.begin(), front_sum_height.end(), 0.0);
        std::fill(front_sum_height_sq.begin(), front_sum_height_sq.end(), 0.0);
        std::fill(front_count.begin(), front_count.end(), 0u);
    };

    auto record_height_activation_xyz = [&](const int color_idx,
                                            const int x,
                                            const int y,
                                            const int h) {
        if (!calculate_height_timeseries) return;
        if (color_idx < 0 || color_idx >= num_colors) return;
        const std::size_t c = static_cast<std::size_t>(color_idx);
        front_sum_height[c] += static_cast<double>(h);
        front_sum_height_sq[c] += static_cast<double>(h) * static_cast<double>(h);
        ++front_count[c];

        const std::size_t lateral_idx = (dim == 2)
            ? static_cast<std::size_t>(x)
            : static_cast<std::size_t>(x + static_cast<std::int64_t>(grid.SX) * y);
        int& old_h = surface_height[c][lateral_idx];
        if (h <= old_h) return;

        if (old_h < 0) {
            ++surface_active_columns[c];
            surface_sum_height[c] += static_cast<double>(h);
            surface_sum_height_sq[c] += static_cast<double>(h) * static_cast<double>(h);
        } else {
            surface_sum_height[c] += static_cast<double>(h - old_h);
            surface_sum_height_sq[c] +=
                static_cast<double>(h) * static_cast<double>(h) -
                static_cast<double>(old_h) * static_cast<double>(old_h);
        }
        old_h = h;
        if (h > surface_max_height[c]) {
            surface_max_height[c] = h;
        }
    };

    auto record_height_activation = [&](const int color_idx, const std::int64_t idx) {
        if (!calculate_height_timeseries) return;
        const int x = grid.x_of(idx);
        const int y = (dim == 3) ? grid.y_of(idx) : 0;
        const int h = grid.grow_coord(idx);
        record_height_activation_xyz(color_idx, x, y, h);
    };
    
    if (!use_fast_3d_brick) {
        frontier.reserve(static_cast<std::size_t>(base_size));
        next_frontier.reserve(static_cast<std::size_t>(base_size));
    }

    SparseFrontCandidates front_candidates(
        (use_fast_3d_brick || stop_config.dynamic_height) ? 0 : grid.total_size,
        use_fast_3d_brick || stop_config.dynamic_height);
    if (!use_fast_3d_brick) {
        front_candidates.reserve_frontier(static_cast<std::size_t>(base_size));
    }

    auto commit_step = [&](const int t_k,
                           const std::vector<double>& p_vec,
                           const std::vector<double>& f_vec)
    {
        t_list.push_back(t_k);
        for (int c = 0; c < num_colors; ++c) {
            p_series[c].push_back(p_vec[c]);
            f_series[c].push_back(f_vec[c]);
            if (!calculate_height_timeseries) continue;

            const std::size_t row = static_cast<std::size_t>(c);
            const uint32_t ncols = surface_active_columns[row];
            if (ncols > 0) {
                const double mean =
                    surface_sum_height[row] / static_cast<double>(ncols);
                const double mean_sq =
                    surface_sum_height_sq[row] / static_cast<double>(ncols);
                y_mean_series[row].push_back(mean);
                y_width_series[row].push_back(
                    std::sqrt(std::max(0.0, mean_sq - mean * mean)));
            } else {
                y_mean_series[row].push_back(
                    std::numeric_limits<double>::quiet_NaN());
                y_width_series[row].push_back(
                    std::numeric_limits<double>::quiet_NaN());
            }
            y_max_series[row].push_back(surface_max_height[row]);

            const uint32_t nf = front_count[row];
            if (nf > 0) {
                const double mean =
                    front_sum_height[row] / static_cast<double>(nf);
                const double mean_sq =
                    front_sum_height_sq[row] / static_cast<double>(nf);
                y_front_mean_series[row].push_back(mean);
                y_front_width_series[row].push_back(
                    std::sqrt(std::max(0.0, mean_sq - mean * mean)));
            } else {
                y_front_mean_series[row].push_back(
                    std::numeric_limits<double>::quiet_NaN());
                y_front_width_series[row].push_back(
                    std::numeric_limits<double>::quiet_NaN());
            }
            y_front_count_series[row].push_back(nf);
        }
    };

    std::vector<int> seeds_quota(num_colors, 0);
    for (int c = 0; c < num_colors; ++c) {
        long long q = std::llround(P0 * rho[c] * base_size);
        if (q < 0) q = 0;
        if (q > base_size) q = base_size;
        seeds_quota[c] = static_cast<int>(q);
    }

    for (int c = 0; c < num_colors; ++c) {
        const int prefer_neg = color_to_negative_value(num_colors, c);
        const int active_val = color_to_active_value(num_colors, c);

        auto activate_base_site = [&](const std::int64_t idx) -> bool {
            if (use_fast_3d_brick) {
                const int x = static_cast<int>(idx % grid.SX);
                const int y = static_cast<int>((idx / grid.SX) % grid.SY);
                if (num_colors == 1) {
                    if (!brick_1c->try_activate_base(x, y)) return false;
                } else {
                    brick_nc->ensure_height(1);
                    const int v = brick_nc->get_site_xyz(x, y, 0);
                    if (v != prefer_neg && v != -1) return false;
                    brick_nc->set_site_xyz(x, y, 0, active_val);
                }
                frontier_3d.push_back(fast_growth_3d::FrontierCoord3D{
                    0,
                    static_cast<std::uint16_t>(x),
                    static_cast<std::uint16_t>(y)
                });
                ++N_current[c];
                record_height_activation_xyz(c, x, y, 0);
                return true;
            }

            const int v = get_site(idx);
            if (v != prefer_neg && v != -1) return false;

            set_site(idx, active_val);
            frontier.push_back(idx);
            ++N_current[c];
            set_activation_time(idx, 0u);
            record_height_activation(c, idx);
            return true;
        };

        if (stop_config.initial_base_layout == InitialBaseLayout::Clustered) {
            activate_clustered_base_sites(
                grid,
                num_colors,
                c,
                seeds_quota[static_cast<std::size_t>(c)],
                rng,
                activate_base_site);
        } else if (stop_config.initial_base_layout == InitialBaseLayout::Random) {
            int activated = 0;
            int tries = 0;
            const int max_tries = static_cast<int>(std::min<long long>(static_cast<long long>(std::numeric_limits<int>::max()), base_size * 20));

            while (activated < seeds_quota[c] && tries < max_tries) {
                const int x = rng.uniform_int(0, grid.SX - 1);
                const int y = (dim == 3 ? rng.uniform_int(0, grid.SY - 1) : 0);
                const int z = 0;
                const std::int64_t idx = grid.lin_index(x, y, z);

                if (activate_base_site(idx)) {
                    ++activated;
                }
                ++tries;
            }
        } else {
            activate_deterministic_base_sites(
                grid,
                num_colors,
                c,
                seeds_quota[static_cast<std::size_t>(c)],
                stop_config.initial_base_layout,
                activate_base_site);
        }
    }

    // initialize PercolationSeries temporal decomposition containers
    ps_out.initial_base_layout =
        initial_base_layout_name(stop_config.initial_base_layout);
    ps_out.sp_lin_preteq.assign(num_colors, -1);
    ps_out.sp_path_lin_preteq.assign(num_colors, std::vector<std::int64_t>{});
    ps_out.sp_lin_posteq.assign(num_colors, -1);
    ps_out.sp_path_lin_posteq.assign(num_colors, std::vector<std::int64_t>{});
    ps_out.M_size_preteq.assign(num_colors, -1);
    ps_out.M_size_posteq.assign(num_colors, -1);

    ps_out.sp_len.assign(num_colors, -1);
    ps_out.sp_path_lin.assign(num_colors, std::vector<std::int64_t>{});
    ps_out.color_percolation.clear();
    ps_out.percolation_order.clear();
    ps_out.M_size_at_perc.clear();

    for (int c = 0; c < num_colors; ++c) {
        f_current[c] = static_cast<double>(N_current[c]) / norm_factor;
    }
    commit_step(0, p_curr, f_current);

    int order_ctr = 0;
    std::vector<bool> percolated(num_colors, false);
    std::vector<bool> died(num_colors, false);
    std::vector<bool> finished(num_colors, false);

    // Guarda a ordem bruta de chegada ao topo, mas só escreve no ps_out no final
    std::vector<int> percolation_rank(num_colors, -1);

    std::string growth_test_stop_reason = "not_stopped";
    int growth_test_stop_time = -1;

    auto finalize_time_series_only = [&]()
    {
        ps_out.color_percolation.clear();
        ps_out.percolation_order.clear();
        ps_out.M_size_at_perc.clear();
        ps_out.sp_len.assign(num_colors, -1);
        ps_out.sp_path_lin.assign(num_colors, std::vector<std::int64_t>{});

        struct ValidPercolation {
            int rank;
            int color_idx;
        };
        std::vector<ValidPercolation> valid_percs;
        valid_percs.reserve(num_colors);

        for (int c = 0; c < num_colors; ++c) {
            if (!died[c] && percolated[c]) {
                valid_percs.push_back({percolation_rank[c], c});
            }
        }

        std::sort(valid_percs.begin(), valid_percs.end(),
                  [](const ValidPercolation& a, const ValidPercolation& b) {
                      return a.rank < b.rank;
                  });

        int valid_order_ctr = 0;
        std::vector<char> included(static_cast<std::size_t>(num_colors), 0);
        for (const auto& vp : valid_percs) {
            ps_out.color_percolation.push_back(vp.color_idx + 1);
            ps_out.percolation_order.push_back(++valid_order_ctr);
            included[static_cast<std::size_t>(vp.color_idx)] = 1;
        }
        if (growth_test_stop_reason == "hard_max_steps") {
            for (int c = 0; c < num_colors; ++c) {
                if (included[static_cast<std::size_t>(c)]) continue;
                ps_out.color_percolation.push_back(c + 1);
                ps_out.percolation_order.push_back(++valid_order_ctr);
            }
        }
    };

    auto largest_component_single_color = [&](const int color_idx) -> std::int64_t
    {
        const int active_val = color_to_active_value(num_colors, color_idx);

        std::vector<char> visited(static_cast<std::size_t>(grid.total_size), 0);
        std::vector<std::int64_t> stack;
        std::int64_t max_component = 0;

        for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
            if (visited[static_cast<std::size_t>(idx)]) continue;
            if (get_site(idx) != active_val) continue;

            std::int64_t comp_size = 0;
            stack.clear();
            stack.push_back(idx);
            visited[static_cast<std::size_t>(idx)] = 1;

            while (!stack.empty()) {
                const std::int64_t u = stack.back();
                stack.pop_back();
                ++comp_size;

                grid.for_each_neighbor(u, [&](const std::int64_t v) {
                    if (v < 0) return;
                    if (visited[static_cast<std::size_t>(v)]) return;
                    if (get_site(v) != active_val) return;

                    visited[static_cast<std::size_t>(v)] = 1;
                    stack.push_back(v);
                });
            }

            if (comp_size > max_component) {
                max_component = comp_size;
            }
        }

        return max_component;
    };

    // Union-find for open bonds. Encoding: 0 = inactive, negative = root
    // storing -component_size, positive = parent_index + 1.
    std::vector<std::int64_t> dsu;
    if (calculate_detailed_properties) {
        dsu.assign(static_cast<std::size_t>(grid.total_size), 0);
    }

    auto dsu_make_active = [&](const std::int64_t idx)
    {
        if (!calculate_detailed_properties) return;
        if (idx < 0 || idx >= grid.total_size) return;
        if (dsu[static_cast<std::size_t>(idx)] != 0) return;
        dsu[static_cast<std::size_t>(idx)] = -1;
    };

    auto dsu_find = [&](std::int64_t x)
    {
        std::int64_t root = x;
        while (dsu[static_cast<std::size_t>(root)] > 0) {
            root = dsu[static_cast<std::size_t>(root)] - 1;
        }
        while (x != root) {
            const std::int64_t next = dsu[static_cast<std::size_t>(x)] - 1;
            dsu[static_cast<std::size_t>(x)] = root + 1;
            x = next;
        }
        return root;
    };

    auto dsu_union = [&](const std::int64_t a, const std::int64_t b)
    {
        if (!calculate_detailed_properties) return;
        if (a < 0 || b < 0 || a >= grid.total_size || b >= grid.total_size) return;
        dsu_make_active(a);
        dsu_make_active(b);

        std::int64_t ra = dsu_find(a);
        std::int64_t rb = dsu_find(b);
        if (ra == rb) return;

        if (dsu[static_cast<std::size_t>(ra)] >
            dsu[static_cast<std::size_t>(rb)]) {
            std::swap(ra, rb);
        }

        dsu[static_cast<std::size_t>(ra)] += dsu[static_cast<std::size_t>(rb)];
        dsu[static_cast<std::size_t>(rb)] = ra + 1;
    };

    auto largest_open_component_single_color = [&](const int color_idx) -> std::int64_t
    {
        const int active_val = color_to_active_value(num_colors, color_idx);
        std::int64_t max_component = 0;

        for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
            if (get_site(idx) != active_val) continue;
            if (dsu[static_cast<std::size_t>(idx)] == 0) continue;
            const std::int64_t root = dsu_find(idx);
            max_component = std::max(
                max_component,
                -dsu[static_cast<std::size_t>(root)]
            );
        }

        return max_component;
    };

    // To store chosen edge pairs during the simulation.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> edge_pairs;
    std::unique_ptr<TestedBondBitmap> tested_bonds_bitmap;
    DynamicTestedBondBitmap tested_bonds_dynamic;
    if (!use_fast_3d_brick && !is_node) {
        if (stop_config.dynamic_height) {
            tested_bonds_dynamic.ensure_capacity(static_cast<std::size_t>(grid.total_size));
        } else {
            tested_bonds_bitmap = std::make_unique<TestedBondBitmap>(grid);
        }
    }
    std::unique_ptr<TestedBondBitmap> open_bonds;
    if (calculate_detailed_properties) {
        if (stop_config.dynamic_height) {
            throw std::runtime_error(
                "growth_test dynamic_height ainda nao suporta Properties=true.");
        }
        if (!is_node) {
            open_bonds = std::make_unique<TestedBondBitmap>(grid);
        }
    }
    auto mark_tested_bond = [&](const std::uint64_t edge_bit) -> bool
    {
        if (stop_config.dynamic_height) {
            return tested_bonds_dynamic.mark_if_new(edge_bit);
        }
        return tested_bonds_bitmap->mark_if_new(edge_bit);
    };
    auto open_bond = [&](const std::int64_t u,
                         const std::int64_t v,
                         const std::uint64_t edge_bit =
                             std::numeric_limits<std::uint64_t>::max())
    {
        if (calculate_detailed_properties) {
            dsu_union(u, v);
            if (open_bonds) {
                if (edge_bit == std::numeric_limits<std::uint64_t>::max()) {
                    open_bonds->mark_open(u, v);
                } else {
                    open_bonds->mark_open(edge_bit);
                }
            }
            if (save_compact || is_node) {
                edge_pairs.emplace_back(static_cast<std::uint64_t>(u),
                                        static_cast<std::uint64_t>(v));
                edge_pairs.emplace_back(static_cast<std::uint64_t>(v),
                                        static_cast<std::uint64_t>(u));
            }
        }
    };

    auto ensure_growth_capacity = [&](const int min_grow_coord)
    {
        if (!stop_config.dynamic_height) return;
        if (min_grow_coord <= grid.grow_top_coord()) return;

        const std::int64_t old_total = grid.total_size;
        grid.resize_growth_height(min_grow_coord + 1);
        const std::int64_t new_total = grid.total_size;
        if (new_total <= old_total) return;

        if (static_cast<std::size_t>(new_total) > site_state.capacity()) {
            site_state.reserve(static_cast<std::size_t>(new_total) +
                               (static_cast<std::size_t>(new_total) >> 2));
        }
        site_state.resize(
            static_cast<std::size_t>(new_total),
            static_cast<std::int8_t>(-1));

        if (!is_node) {
            tested_bonds_dynamic.ensure_capacity(static_cast<std::size_t>(new_total));
        }

        if (needs_activation_time) {
            if (static_cast<std::size_t>(new_total) > activation_time.capacity()) {
                activation_time.reserve(static_cast<std::size_t>(new_total) +
                                       (static_cast<std::size_t>(new_total) >> 2));
            }
            activation_time.resize(
                static_cast<std::size_t>(new_total),
                std::numeric_limits<uint32_t>::max());
        }
        if (calculate_detailed_properties) {
            dsu.resize(static_cast<std::size_t>(new_total), 0);
        }
        front_candidates.resize_site_count(new_total);
    };

    if (calculate_detailed_properties) {
        for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
            if (get_site(idx) > 0) {
                dsu_make_active(idx);
            }
        }
    }

    // Independent RNG for purely topological active-active bonds.
    // These bonds must not consume the dynamical RNG used for active-inactive
    // activation attempts; otherwise p(t) changes even though N(t) does not.
    const std::uint64_t topology_seed =
        static_cast<std::uint64_t>(rng.get_seed()) ^
        0x9E3779B97F4A7C15ULL ^
        (static_cast<std::uint64_t>(lenght_network) << 32) ^
        (static_cast<std::uint64_t>(num_colors) << 48);
    std::mt19937_64 topology_rng(topology_seed);

    constexpr int progress_interval = 200;
    std::vector<int> equilibrium_stable_run_by_species(
        static_cast<std::size_t>(num_colors), 0);
    std::vector<bool> species_equilibrated(
        static_cast<std::size_t>(num_colors), false);
    std::vector<int> z_stat_by_species(
        static_cast<std::size_t>(num_colors), -1);
    std::vector<double> t_eq_online_by_species(
        static_cast<std::size_t>(num_colors),
        std::numeric_limits<double>::quiet_NaN());
    constexpr int surface_deltaT = 15;
    const int post_equilibrium_sampling_height_increment =
        std::max(1, lenght_network);
    const int post_equilibrium_height_increment =
        (5 * std::max(1, lenght_network) + 1) / 2;
    std::vector<int> equilibrium_detection_time_by_species(
        static_cast<std::size_t>(num_colors), -1);
    std::vector<int> post_equilibrium_sampling_stop_height_by_species(
        static_cast<std::size_t>(num_colors), -1);
    std::vector<int> post_equilibrium_stop_height_by_species(
        static_cast<std::size_t>(num_colors), -1);
    std::vector<int> next_surface_sample_time_by_species(
        static_cast<std::size_t>(num_colors), -1);
    std::vector<bool> surface_sampling_finished_by_species(
        static_cast<std::size_t>(num_colors), false);
    std::vector<std::vector<double>> f_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<int>> t_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<double>> volume_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<int>> t_volume_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<std::vector<int>>> h_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<double>> w_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<double>> grad_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<double>> S_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<int>> previous_surface_heights_by_species(
        static_cast<std::size_t>(num_colors));
    std::deque<double> error_window;
    std::deque<double> derivative_window;
    std::vector<std::deque<double>> control_derivative_windows(
        static_cast<std::size_t>(num_colors));
    std::vector<double> previous_p_for_dynamics = p_curr;
    double previous_error = std::numeric_limits<double>::quiet_NaN();

    int cur_max_frontier_z = 0;
    int next_max_frontier_z = 0;

    for (int t = 1; t <= hard_max_steps; ++t) {
        if (use_fast_3d_brick) {
            if (stop_config.dynamic_height && !frontier_3d.empty()) {
                if (cur_max_frontier_z + 1 > grid.grow_top_coord()) {
                    grid.resize_growth_height(cur_max_frontier_z + 2);
                }
            }
        } else if (stop_config.dynamic_height && !frontier.empty()) {
            int max_frontier_h = 0;
            for (const std::int64_t idx : frontier) {
                max_frontier_h = std::max(max_frontier_h, grid.grow_coord(idx));
            }
            ensure_growth_capacity(max_frontier_h + 1);
        }

        std::fill(N_current.begin(), N_current.end(), 0);
        std::fill(f_current.begin(), f_current.end(), 0.0);
        reset_front_height_accumulators();

        if (use_fast_3d_brick) {
            const int fixed_top_coord = grid.grow_top_coord();
            const int needed_z = stop_config.dynamic_height
                ? (cur_max_frontier_z + 2)
                : std::min(grid.SZ, cur_max_frontier_z + 2);
            if (num_colors == 1) {
                brick_1c->ensure_height(needed_z);
                if (!finished[0]) {
                    bool perc_0 = percolated[0];
                    if (is_node) {
                        N_current[0] = calculate_height_timeseries
                            ? fast_growth_3d::step_3d_1c<true, true>(
                                *brick_1c, frontier_3d, next_frontier_3d, touched_3d,
                                rng, p_curr[0], stop_config.dynamic_height, fixed_top_coord,
                                stop_config.stop_at_percolation, percolation_height,
                                max_heights[0], perc_0, percolation_rank[0], order_ctr,
                                z_max_at_perc[0], next_max_frontier_z, record_height_activation_xyz)
                            : fast_growth_3d::step_3d_1c<true, false>(
                                *brick_1c, frontier_3d, next_frontier_3d, touched_3d,
                                rng, p_curr[0], stop_config.dynamic_height, fixed_top_coord,
                                stop_config.stop_at_percolation, percolation_height,
                                max_heights[0], perc_0, percolation_rank[0], order_ctr,
                                z_max_at_perc[0], next_max_frontier_z, record_height_activation_xyz);
                    } else {
                        N_current[0] = calculate_height_timeseries
                            ? fast_growth_3d::step_3d_1c<false, true>(
                                *brick_1c, frontier_3d, next_frontier_3d, touched_3d,
                                rng, p_curr[0], stop_config.dynamic_height, fixed_top_coord,
                                stop_config.stop_at_percolation, percolation_height,
                                max_heights[0], perc_0, percolation_rank[0], order_ctr,
                                z_max_at_perc[0], next_max_frontier_z, record_height_activation_xyz)
                            : fast_growth_3d::step_3d_1c<false, false>(
                                *brick_1c, frontier_3d, next_frontier_3d, touched_3d,
                                rng, p_curr[0], stop_config.dynamic_height, fixed_top_coord,
                                stop_config.stop_at_percolation, percolation_height,
                                max_heights[0], perc_0, percolation_rank[0], order_ctr,
                                z_max_at_perc[0], next_max_frontier_z, record_height_activation_xyz);
                    }
                    percolated[0] = perc_0;
                } else {
                    next_frontier_3d.clear();
                    next_max_frontier_z = 0;
                }
            } else {
                brick_nc->ensure_height(needed_z);
                if (is_node) {
                    if (calculate_height_timeseries) {
                        fast_growth_3d::step_3d_nc<true, true>(
                            *brick_nc, num_colors, frontier_3d, next_frontier_3d, cand_table_3d,
                            rng, p_curr, finished, N_current, stop_config.dynamic_height,
                            fixed_top_coord, stop_config.stop_at_percolation, percolation_height,
                            max_heights, percolated, percolation_rank, order_ctr, z_max_at_perc,
                            next_max_frontier_z, record_height_activation_xyz);
                    } else {
                        fast_growth_3d::step_3d_nc<true, false>(
                            *brick_nc, num_colors, frontier_3d, next_frontier_3d, cand_table_3d,
                            rng, p_curr, finished, N_current, stop_config.dynamic_height,
                            fixed_top_coord, stop_config.stop_at_percolation, percolation_height,
                            max_heights, percolated, percolation_rank, order_ctr, z_max_at_perc,
                            next_max_frontier_z, record_height_activation_xyz);
                    }
                } else {
                    if (calculate_height_timeseries) {
                        fast_growth_3d::step_3d_nc<false, true>(
                            *brick_nc, num_colors, frontier_3d, next_frontier_3d, cand_table_3d,
                            rng, p_curr, finished, N_current, stop_config.dynamic_height,
                            fixed_top_coord, stop_config.stop_at_percolation, percolation_height,
                            max_heights, percolated, percolation_rank, order_ctr, z_max_at_perc,
                            next_max_frontier_z, record_height_activation_xyz);
                    } else {
                        fast_growth_3d::step_3d_nc<false, false>(
                            *brick_nc, num_colors, frontier_3d, next_frontier_3d, cand_table_3d,
                            rng, p_curr, finished, N_current, stop_config.dynamic_height,
                            fixed_top_coord, stop_config.stop_at_percolation, percolation_height,
                            max_heights, percolated, percolation_rank, order_ctr, z_max_at_perc,
                            next_max_frontier_z, record_height_activation_xyz);
                    }
                }
            }
        } else {
        next_frontier.clear();
        front_candidates.clear();
        std::array<std::uint64_t, 128> p_thresh{};
        for (int c_i = 0; c_i < num_colors; ++c_i) {
            p_thresh[static_cast<std::size_t>(c_i)] =
                all_random::bernoulli_threshold(p_curr[static_cast<std::size_t>(c_i)]);
        }

        if (is_node) {
            // Site percolation (Leath/SOP): each perimeter target exposed by
            // the current growth front is considered once. If the selected
            // attempt fails, the target is blocked forever.
            std::int64_t neigh[6];

            for (const std::int64_t idx : frontier) {
                const int a_val = get_site(idx);
                if (a_val <= 0) continue;

                const int cor_idx = value_to_color_index(num_colors, a_val);
                if (cor_idx < 0 || cor_idx >= num_colors) continue;
                if (finished[cor_idx]) continue;

                const int nneigh = collect_neighbors(grid, idx, neigh);
                for (int ni = 0; ni < nneigh; ++ni) {
                    const std::int64_t viz_idx = neigh[ni];

                    const int vv = get_site(viz_idx);
                    if (vv >= 0) continue; // already active/blocked

                    const bool same_color = (num_colors == 1) || (vv == -(cor_idx + 2));
                    const bool no_color   = (vv == -1);
                    if (!same_color && !no_color) continue;

                    front_candidates.add(viz_idx, FrontCandidate{idx, cor_idx});
                }
            }

            for (std::size_t slot = 0; slot < front_candidates.touched_targets.size(); ++slot) {
                const std::int64_t viz = front_candidates.touched_targets[slot];
                const int n_cand = static_cast<int>(front_candidates.counts[slot]);
                if (n_cand <= 0) continue;

                const int pick = rng.uniform_int(0, n_cand - 1);
                const FrontCandidate chosen = front_candidates.candidate(slot, pick);
                const int cor_idx = chosen.color_idx;

                if (!rng.bernoulli_thresh(p_thresh[static_cast<std::size_t>(cor_idx)])) {
                    set_site(viz, 0);
                    continue;
                }

                const int new_val = color_to_active_value(num_colors, cor_idx);
                set_site(viz, new_val);
                next_frontier.push_back(viz);
                ++N_current[cor_idx];
                set_activation_time(viz, static_cast<uint32_t>(t));
                record_height_activation(cor_idx, viz);

                const int h = grid.grow_coord(viz);
                if (h > max_heights[cor_idx]) {
                    max_heights[cor_idx] = h;
                }

                if (stop_config.stop_at_percolation &&
                    !percolated[cor_idx] && h >= percolation_height) {
                    percolated[cor_idx] = true;
                    percolation_rank[cor_idx] = ++order_ctr;
                    z_max_at_perc[cor_idx] = max_heights[cor_idx];
                }

                open_bond(chosen.activator, viz);
            }
        } else {
            // Bond percolation (SOP): test every allowed bond from the current
            // growth front. A target activates if at least one incident allowed
            // bond opens in this time step.
            NeighborBond neigh[6];

            for (const std::int64_t idx : frontier) {
                const int a_val = get_site(idx);
                if (a_val <= 0) continue;

                const int cor_idx = value_to_color_index(num_colors, a_val);
                if (cor_idx < 0 || cor_idx >= num_colors) continue;
                if (finished[cor_idx]) continue;

                const int nneigh = stop_config.dynamic_height
                    ? collect_neighbor_bonds_dynamic(grid, idx, neigh)
                    : collect_neighbor_bonds(grid, idx, neigh);
                for (int ni = 0; ni < nneigh; ++ni) {
                    const std::int64_t viz_idx = neigh[ni].idx;
                    const std::uint64_t edge_bit = neigh[ni].edge_bit;

                    const int vv = get_site(viz_idx);

                    if (vv == 0) {
                        continue; // blocked site
                    }

                    if (vv > 0) {
                        const int neigh_color_idx = value_to_color_index(num_colors, vv);
                        if (neigh_color_idx != cor_idx) continue;
                        if (!mark_tested_bond(edge_bit)) continue;

                        if (rng.bernoulli_thresh(p_thresh[static_cast<std::size_t>(cor_idx)])) {
                            open_bond(idx, viz_idx, edge_bit);
                        }
                        continue;
                    }

                    // Dynamical bond: active frontier site to an inactive
                    // compatible neighbor. Only this case can activate sites
                    // and therefore contribute to N(t), f(t), and p(t).
                    const bool same_color = (num_colors == 1) || (vv == -(cor_idx + 2));
                    const bool no_color   = (vv == -1);
                    if (!same_color && !no_color) continue;

                    if (!mark_tested_bond(edge_bit)) continue;

                    if (rng.bernoulli_thresh(p_thresh[static_cast<std::size_t>(cor_idx)])) {
                        front_candidates.add(viz_idx, FrontCandidate{idx, cor_idx, edge_bit});
                    }
                }
            }

            for (std::size_t slot = 0; slot < front_candidates.touched_targets.size(); ++slot) {
                const std::int64_t viz = front_candidates.touched_targets[slot];
                const int n_cand = static_cast<int>(front_candidates.counts[slot]);
                if (n_cand <= 0) continue;

                const int target_before = get_site(viz);
                const bool target_without_species = (num_colors > 1 && target_before == -1);

                int cor_idx = -1;
                std::int64_t chosen_u = -1;

                if (target_without_species) {
                    // For a species-free target, the accepted bond is picked
                    // uniformly, preserving the weight of species with more
                    // accepted links. Once that species wins, all accepted
                    // links from that same species become effective.
                    const int pick = rng.uniform_int(0, n_cand - 1);
                    const FrontCandidate chosen = front_candidates.candidate(slot, pick);
                    cor_idx = chosen.color_idx;
                    chosen_u = chosen.activator;
                } else {
                    // For a target that already belongs to a species, all
                    // accepted bonds from that same species are kept.
                    cor_idx = (num_colors == 1)
                        ? 0
                        : value_to_color_index(num_colors, target_before);

                    if (cor_idx < 0 || cor_idx >= num_colors) {
                        continue;
                    }

                    int same_color_count = 0;
                    for (int i = 0; i < n_cand; ++i) {
                        if (front_candidates.candidate(slot, i).color_idx == cor_idx) {
                            ++same_color_count;
                        }
                    }
                    if (same_color_count <= 0) continue;

                    const int parent_pick = rng.uniform_int(0, same_color_count - 1);
                    int seen = 0;
                    for (int i = 0; i < n_cand; ++i) {
                        const FrontCandidate fc = front_candidates.candidate(slot, i);
                        if (fc.color_idx != cor_idx) continue;
                        if (seen == parent_pick) {
                            chosen_u = fc.activator;
                            break;
                        }
                        ++seen;
                    }
                }

                if (chosen_u < 0 || cor_idx < 0 || cor_idx >= num_colors) {
                    continue;
                }

                const int new_val = color_to_active_value(num_colors, cor_idx);
                set_site(viz, new_val);
                dsu_make_active(viz);
                next_frontier.push_back(viz);
                ++N_current[cor_idx];
                set_activation_time(viz, static_cast<uint32_t>(t));
                record_height_activation(cor_idx, viz);

                const int h = grid.grow_coord(viz);
                if (h > max_heights[cor_idx]) {
                    max_heights[cor_idx] = h;
                }

                if (stop_config.stop_at_percolation &&
                    !percolated[cor_idx] && h >= percolation_height) {
                    percolated[cor_idx] = true;
                    percolation_rank[cor_idx] = ++order_ctr;
                    z_max_at_perc[cor_idx] = max_heights[cor_idx];
                }

                for (int i = 0; i < n_cand; ++i) {
                    const FrontCandidate fc = front_candidates.candidate(slot, i);
                    if (fc.color_idx != cor_idx) continue;
                    open_bond(fc.activator, viz, fc.edge_bit);
                }
            }
        }
        } // end !use_fast_3d_brick

        for (int c = 0; c < num_colors; ++c) {
            f_current[c] = static_cast<double>(N_current[c]) / norm_factor;
        }

        if (t < 10 || t % progress_interval == 0) {
            const std::size_t cur_next_f_sz =
                use_fast_3d_brick ? next_frontier_3d.size() : next_frontier.size();
            std::cout << "[" << type_percolation << "] t=" << t
                      << ", frontier=" << cur_next_f_sz;
            for (int c = 0; c < num_colors; ++c) {
                std::cout
                    << ", p" << (c + 1) << "=" << p_curr[c]
                    << ", f" << (c + 1) << "=" << f_current[c]
                    << ", h" << (c + 1) << "=" << max_heights[c]
                    << "/" << grid.grow_top_coord();
            }
            std::cout << '\n';
        }

        commit_step(t, p_curr, f_current);

        // Se a espécie não cresceu neste passo, então f_i(t) = 0.
        // Caso ainda não tenha percolado, ela morreu; caso já tenha percolado,
        // apenas finalizou o crescimento sem ser congelada no instante de percolação.
        for (int c = 0; c < num_colors; ++c) {
            if (f_current[c] <= 0.0) {
                if (!percolated[c]) {
                    died[c] = true;
                }
                finished[c] = true;
            }
        }

        bool all_dead = true;
        bool all_percolated = true;
        bool any_dead = false;
        bool any_percolated = false;
        bool all_terminal = true;
        bool all_finished = true;

        for (int c = 0; c < num_colors; ++c) {
            if (!finished[c]) {
                all_finished = false;
            }

            if (!died[c]) {
                all_dead = false;
            } else {
                any_dead = true;
            }

            if (!percolated[c]) {
                all_percolated = false;
            } else {
                any_percolated = true;
            }

            // Estado terminal para a simulação global:
            // - percolated[c] == true: a espécie já atingiu o topo;
            // - died[c] == true: a espécie não tem mais crescimento, f_i(t)=0.
            // Espécies percoladas continuam crescendo enquanto a simulação global
            // não terminou, mas para o critério global elas já contam como terminais.
            if (!(stop_config.stop_at_percolation && percolated[c]) && !died[c]) {
                all_terminal = false;
            }
        }

        // Condições de parada:
        // 1) todas morreram sem percolar
        const bool stop_all_dead = all_dead || all_finished;

        // 2) todas percolaram
        const bool stop_all_percolated =
            stop_config.stop_at_percolation && all_percolated;

        // 3) percolação parcial: pelo menos uma espécie percolou e todas as
        // demais espécies que não percolaram já morreram.
        const bool stop_partial_percolation =
            stop_config.stop_at_percolation &&
            all_terminal && any_percolated && any_dead;

        bool stop_equilibrated = false;
        if (stop_config.stop_at_equilibrium) {
            bool any_running = false;
            bool all_running_equilibrated = true;
            constexpr int teq_window_block = 10;
            const double teq_rel_tol = growth_test_effective_rel_tol(
                stop_config.equilibrium_rel_tol, num_colors);
            const int teq_min_stable_steps =
                growth_test_global_min_stable_steps(
                    stop_config.equilibrium_consecutive_steps,
                    teq_window_block);
            const int teq_validation_window_steps =
                growth_test_global_validation_window_steps(
                    stop_config.post_equilibrium_extra_steps,
                    teq_window_block);
            for (int c = 0; c < num_colors; ++c) {
                if (finished[c]) continue;
                any_running = true;

                if (!species_equilibrated[static_cast<std::size_t>(c)] &&
                    t % teq_window_block == 0) {
                    const bool use_front_fraction_teq = (std::abs(c_value) <= 1e-12);
                    const auto& series_to_check = use_front_fraction_teq
                        ? f_series[static_cast<std::size_t>(c)]
                        : p_series[static_cast<std::size_t>(c)];
                    const bool reached_global_height = use_front_fraction_teq
                        ? true
                        : (stop_config.hard_max_steps > 0 ||
                           !stop_config.dynamic_height ||
                           max_heights[static_cast<std::size_t>(c)] >= lenght_network);
                    const double t_eq_candidate = reached_global_height
                        ? estimate_t_eq_from_series(
                            t_list,
                            series_to_check,
                            15,
                            teq_window_block,
                            teq_min_stable_steps,
                            teq_rel_tol,
                            stop_config.equilibrium_abs_tol,
                            1.0e-5,
                            false,
                            0.0,
                            teq_validation_window_steps,
                            0u)
                        : std::numeric_limits<double>::quiet_NaN();
                    if (std::isfinite(t_eq_candidate)) {
                        species_equilibrated[static_cast<std::size_t>(c)] = true;
                        t_eq_online_by_species[static_cast<std::size_t>(c)] =
                            t_eq_candidate;
                        z_stat_by_species[static_cast<std::size_t>(c)] =
                            max_heights[static_cast<std::size_t>(c)];
                        equilibrium_detection_time_by_species[static_cast<std::size_t>(c)] = t;
                        post_equilibrium_sampling_stop_height_by_species[static_cast<std::size_t>(c)] =
                            z_stat_by_species[static_cast<std::size_t>(c)] +
                            post_equilibrium_sampling_height_increment;
                        post_equilibrium_stop_height_by_species[static_cast<std::size_t>(c)] =
                            z_stat_by_species[static_cast<std::size_t>(c)] +
                            post_equilibrium_height_increment;
                        next_surface_sample_time_by_species[static_cast<std::size_t>(c)] =
                            t + surface_deltaT;
                    }
                }

                if (!species_equilibrated[static_cast<std::size_t>(c)]) {
                    all_running_equilibrated = false;
                    continue;
                }

                const int next_surface_t =
                    next_surface_sample_time_by_species[static_cast<std::size_t>(c)];
                const int sampling_stop_height =
                    post_equilibrium_sampling_stop_height_by_species[static_cast<std::size_t>(c)];
                const bool reached_sampling_height =
                    sampling_stop_height >= 0 &&
                    max_heights[static_cast<std::size_t>(c)] >= sampling_stop_height;
                const bool should_sample_surface =
                    stop_config.save_surface_observables &&
                    !surface_sampling_finished_by_species[static_cast<std::size_t>(c)] &&
                    next_surface_t >= 0 &&
                    (t >= next_surface_t || reached_sampling_height);
                if (should_sample_surface) {
                    const int analysis_bottom =
                        z_stat_by_species[static_cast<std::size_t>(c)];
                    const int analysis_top = sampling_stop_height;
                    const int sample_top = std::min(
                        max_heights[static_cast<std::size_t>(c)],
                        analysis_top);
                    const int active_val_c = color_to_active_value(num_colors, c);
                    std::vector<int> current_surface_heights = use_fast_3d_brick
                        ? (num_colors == 1
                            ? fast_growth_3d::compute_upper_surface_heights_3d(
                                *brick_1c, lenght_network, grid.grow_top_coord(),
                                active_val_c, analysis_bottom, sample_top)
                            : fast_growth_3d::compute_upper_surface_heights_3d(
                                *brick_nc, lenght_network, grid.grow_top_coord(),
                                active_val_c, analysis_bottom, sample_top))
                        : compute_upper_surface_heights(
                            grid,
                            num_colors,
                            c,
                            site_state,
                            analysis_bottom,
                            sample_top);
                    std::vector<int>& previous_surface_heights =
                        previous_surface_heights_by_species[static_cast<std::size_t>(c)];
                    if (!previous_surface_heights.empty()) {
                        const double vol_frac = use_fast_3d_brick
                            ? (num_colors == 1
                                ? fast_growth_3d::compute_volume_fraction_between_upper_surfaces_3d(
                                    *brick_1c, lenght_network, grid.grow_top_coord(),
                                    active_val_c, previous_surface_heights,
                                    current_surface_heights, analysis_bottom, analysis_top)
                                : fast_growth_3d::compute_volume_fraction_between_upper_surfaces_3d(
                                    *brick_nc, lenght_network, grid.grow_top_coord(),
                                    active_val_c, previous_surface_heights,
                                    current_surface_heights, analysis_bottom, analysis_top))
                            : compute_volume_fraction_between_upper_surfaces(
                                grid,
                                num_colors,
                                c,
                                site_state,
                                previous_surface_heights,
                                current_surface_heights,
                                analysis_bottom,
                                analysis_top);
                        volume_sur_by_species[static_cast<std::size_t>(c)].push_back(vol_frac);
                        t_volume_sur_by_species[static_cast<std::size_t>(c)].push_back(
                            static_cast<int>(
                                t_volume_sur_by_species[static_cast<std::size_t>(c)].size()) + 1);
                    }

                    t_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        static_cast<int>(
                            t_sur_by_species[static_cast<std::size_t>(c)].size()) + 1);
                    w_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        compute_surface_width(current_surface_heights));
                    grad_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        compute_surface_gradient(grid, current_surface_heights));
                    h_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        current_surface_heights);
                    const double f_sur_value = use_fast_3d_brick
                        ? (num_colors == 1
                            ? fast_growth_3d::compute_upper_surface_fraction_3d(
                                *brick_1c, lenght_network, grid.grow_top_coord(),
                                active_val_c, sample_top, analysis_bottom)
                            : fast_growth_3d::compute_upper_surface_fraction_3d(
                                *brick_nc, lenght_network, grid.grow_top_coord(),
                                active_val_c, sample_top, analysis_bottom))
                        : compute_upper_surface_fraction(
                            grid,
                            num_colors,
                            c,
                            site_state,
                            sample_top,
                            analysis_bottom);
                    f_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        f_sur_value);
                    S_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        f_sur_value * compute_lateral_area(grid));
                    if (reached_sampling_height) {
                        surface_sampling_finished_by_species[static_cast<std::size_t>(c)] = true;
                        next_surface_sample_time_by_species[static_cast<std::size_t>(c)] = -1;
                    } else {
                        next_surface_sample_time_by_species[static_cast<std::size_t>(c)] =
                            t + surface_deltaT;
                    }
                    previous_surface_heights = std::move(current_surface_heights);
                }
            }
            if (stop_config.hard_max_steps <= 0 &&
                any_running && all_running_equilibrated) {
                bool all_reached_post_equilibrium_height = true;
                for (int c = 0; c < num_colors; ++c) {
                    if (finished[c]) continue;
                    const int target_height =
                        post_equilibrium_stop_height_by_species[static_cast<std::size_t>(c)];
                    if (target_height < 0 ||
                        max_heights[static_cast<std::size_t>(c)] < target_height) {
                        all_reached_post_equilibrium_height = false;
                        break;
                    }
                }
                stop_equilibrated =
                    all_reached_post_equilibrium_height &&
                    t % teq_window_block == 0;
            }
        }

        const bool stop_hard_limit =
            (stop_config.stop_at_equilibrium || stop_config.hard_max_steps > 0) &&
            (t >= hard_max_steps);
        bool stop_stationary_dynamics = false;

        if (stop_all_dead || stop_all_percolated ||
            stop_partial_percolation || stop_equilibrated ||
            stop_stationary_dynamics || stop_hard_limit) {
            growth_test_stop_time = t;
            if (stop_all_dead) {
                growth_test_stop_reason = all_dead ? "all_dead" : "all_finished";
            } else if (stop_all_percolated) {
                growth_test_stop_reason = "all_percolated";
            } else if (stop_partial_percolation) {
                growth_test_stop_reason = "partial_percolation";
            } else if (stop_equilibrated) {
                growth_test_stop_reason = "post_equilibrium_height_reached";
            } else if (stop_stationary_dynamics) {
                growth_test_stop_reason = "stationary_dynamics";
            } else if (stop_hard_limit) {
                growth_test_stop_reason = "hard_max_steps";
            }
            if (!calculate_detailed_properties) {
                finalize_time_series_only();
                break;
            }

            ps_out.color_percolation.clear();
            ps_out.percolation_order.clear();
            ps_out.M_size_at_perc.clear();

            struct ValidPercolation {
                int rank;
                int color_idx;
            };
            std::vector<ValidPercolation> valid_percs;
            valid_percs.reserve(num_colors);

            for (int c = 0; c < num_colors; ++c) {
                // morreu antes de percolar -> ignora
                if (died[c]) {
                    ps_out.sp_len[c] = -1;
                    ps_out.sp_path_lin[c].clear();
                    continue;
                }

                // nunca atingiu o topo -> ignora
                if (!percolated[c]) {
                    ps_out.sp_len[c] = -1;
                    ps_out.sp_path_lin[c].clear();
                    continue;
                }

                const int active_val = color_to_active_value(num_colors, c);
                std::vector<std::int64_t> path = is_node
                    ? shortest_site_path_single_color(grid, active_val, get_site)
                    : shortest_open_bond_path_single_color(
                        grid, *open_bonds, active_val, get_site);

                if (path.empty()) {
                    ps_out.sp_len[c] = -1;
                    ps_out.sp_path_lin[c].clear();
                    continue;
                }

                ps_out.sp_path_lin[c] = std::move(path);
                ps_out.sp_len[c] = static_cast<int>(ps_out.sp_path_lin[c].size()) - 1;

                valid_percs.push_back({percolation_rank[c], c});
            }

            std::sort(valid_percs.begin(), valid_percs.end(),
                    [](const ValidPercolation& a, const ValidPercolation& b) {
                        return a.rank < b.rank;
                    });

            int valid_order_ctr = 0;
            for (const auto& vp : valid_percs) {
                const int c = vp.color_idx;

                ps_out.color_percolation.push_back(c + 1);
                ps_out.percolation_order.push_back(++valid_order_ctr);
                ps_out.M_size_at_perc.push_back(
                    is_node
                        ? largest_component_single_color(c)
                        : largest_open_component_single_color(c)
                );
            }

            if (growth_test_stop_reason == "hard_max_steps") {
                std::vector<char> included(static_cast<std::size_t>(num_colors), 0);
                for (const auto& vp : valid_percs) {
                    included[static_cast<std::size_t>(vp.color_idx)] = 1;
                }
                for (int c = 0; c < num_colors; ++c) {
                    if (included[static_cast<std::size_t>(c)]) continue;
                    ps_out.color_percolation.push_back(c + 1);
                    ps_out.percolation_order.push_back(++valid_order_ctr);
                    ps_out.M_size_at_perc.push_back(
                        is_node
                            ? largest_component_single_color(c)
                            : largest_open_component_single_color(c)
                    );
                }
            }

            break;
        }

        std::fill(p_next.begin(), p_next.end(), 0.0);
        for (int c = 0; c < num_colors; ++c) {
            p_next[c] = finished[c] ? p_curr[c]
                                    : generate_p(
                                        type_f_T, p_curr[c], t, f_current[c],
                                        c_value, f_T, a, alpha,
                                        stop_config.feedback_control_rule);
        }

        if (use_fast_3d_brick) {
            frontier_3d.swap(next_frontier_3d);
            cur_max_frontier_z = next_max_frontier_z;
        } else {
            frontier.swap(next_frontier);
        }
        p_curr.swap(p_next);
    }

    for (int c = 0; c < num_colors; ++c) {
        if (!died[static_cast<std::size_t>(c)] &&
            !species_equilibrated[static_cast<std::size_t>(c)]) {
            const bool use_front_fraction_teq = (std::abs(c_value) <= 1e-12);
            const auto& series_to_check = use_front_fraction_teq
                ? f_series[static_cast<std::size_t>(c)]
                : p_series[static_cast<std::size_t>(c)];
            const bool allow_fallback_teq =
                (stop_config.hard_max_steps > 0) ||
                use_front_fraction_teq ||
                (!stop_config.dynamic_height ||
                 max_heights[static_cast<std::size_t>(c)] >= lenght_network);
            if (allow_fallback_teq) {
                constexpr int teq_window_block = 10;
                const double teq_rel_tol = growth_test_effective_rel_tol(
                    stop_config.equilibrium_rel_tol, num_colors);
                const int teq_min_stable_steps =
                    growth_test_global_min_stable_steps(
                        stop_config.equilibrium_consecutive_steps,
                        teq_window_block);
                int teq_validation_window_steps =
                    growth_test_global_validation_window_steps(
                        stop_config.post_equilibrium_extra_steps,
                        teq_window_block);
                const int available_steps = static_cast<int>(t_list.size());
                if (available_steps > 0 &&
                    available_steps < 2 * teq_validation_window_steps) {
                    teq_validation_window_steps =
                        std::max(3 * teq_window_block, available_steps / 2);
                }
                const double t_eq_candidate = estimate_t_eq_from_series(
                    t_list,
                    series_to_check,
                    15,
                    teq_window_block,
                    teq_min_stable_steps,
                    teq_rel_tol,
                    stop_config.equilibrium_abs_tol,
                    1.0e-5,
                    false,
                    0.0,
                    teq_validation_window_steps,
                    0u);
                if (std::isfinite(t_eq_candidate)) {
                    species_equilibrated[static_cast<std::size_t>(c)] = true;
                    t_eq_online_by_species[static_cast<std::size_t>(c)] = t_eq_candidate;
                    z_stat_by_species[static_cast<std::size_t>(c)] =
                        max_heights[static_cast<std::size_t>(c)];
                }
            }
        }
    }

    if (save_lateral_observables) {
        ts_out.lateral_observables = compute_lateral_observables(
            dim,
            lenght_network,
            grid.SX,
            grid.SY,
            grid.SZ,
            activation_time,
            t_list,
            "periodic",
            false,
            &activated_indices_for_lateral);
    }

    ts_out.num_colors = num_colors;
    ts_out.p_t = std::move(p_series);
    ts_out.f_t = std::move(f_series);
    ts_out.y_mean_t = std::move(y_mean_series);
    ts_out.y_width_t = std::move(y_width_series);
    ts_out.y_max_t = std::move(y_max_series);
    ts_out.y_front_mean_t = std::move(y_front_mean_series);
    ts_out.y_front_width_t = std::move(y_front_width_series);
    ts_out.y_front_count_t = std::move(y_front_count_series);
    ts_out.t   = std::move(t_list);

    ps_out.rho.clear();
    for (int i = 0; i < num_colors; ++i) {
        if (i < static_cast<int>(rho.size())) {
            ps_out.rho.push_back(rho[i]);
        }
    }
    ps_out.feedback_control_param = c_value;

    if (stop_config.stop_at_equilibrium) {
        if (stop_config.stop_at_percolation) {
            ps_out.z_max_at_perc = std::move(z_max_at_perc);
        } else {
            ps_out.z_max_at_perc.clear();
        }
        ps_out.z_max_final = max_heights;
        ps_out.z_stat_by_species = z_stat_by_species;
        ps_out.species_final_status.assign(
            static_cast<std::size_t>(num_colors), 0);
        for (int c = 0; c < num_colors; ++c) {
            if (species_equilibrated[static_cast<std::size_t>(c)]) {
                ps_out.species_final_status[static_cast<std::size_t>(c)] = 1;
            } else if (died[static_cast<std::size_t>(c)]) {
                ps_out.species_final_status[static_cast<std::size_t>(c)] = -1;
            }
        }
        ps_out.growth_test_stop_reason = growth_test_stop_reason;
        ps_out.growth_test_stop_time = growth_test_stop_time;
        ps_out.configured_hard_max_steps =
            (stop_config.hard_max_steps > 0) ? hard_max_steps : 0;
        ps_out.equilibrium_consecutive_steps =
            stop_config.equilibrium_consecutive_steps;
        ps_out.dynamics_window_steps = stop_config.dynamics_window_steps;
        ps_out.post_equilibrium_extra_steps =
            stop_config.post_equilibrium_extra_steps;
        ps_out.dynamic_min_stop_height = dynamic_min_stop_height;
        ps_out.dynamic_max_stop_height = dynamic_max_stop_height;
        ps_out.equilibrium_rel_tol = stop_config.equilibrium_rel_tol;
        ps_out.equilibrium_abs_tol = stop_config.equilibrium_abs_tol;
    } else {
        ps_out.z_max_at_perc.clear();
        ps_out.z_max_final.clear();
        ps_out.z_stat_by_species.clear();
        ps_out.species_final_status.clear();
        ps_out.growth_test_stop_reason.clear();
        ps_out.growth_test_stop_time = -1;
        ps_out.configured_hard_max_steps = -1;
        ps_out.equilibrium_consecutive_steps = -1;
        ps_out.dynamics_window_steps = -1;
        ps_out.post_equilibrium_extra_steps = -1;
        ps_out.dynamic_min_stop_height = -1;
        ps_out.dynamic_max_stop_height = -1;
        ps_out.equilibrium_rel_tol = std::numeric_limits<double>::quiet_NaN();
        ps_out.equilibrium_abs_tol = std::numeric_limits<double>::quiet_NaN();
    }

    if (stop_config.stop_at_equilibrium && !stop_config.stop_at_percolation) {
        ps_out.t_eq_by_species = t_eq_online_by_species;
        for (int c = 0; c < num_colors; ++c) {
            if (died[static_cast<std::size_t>(c)] ||
                !species_equilibrated[static_cast<std::size_t>(c)]) {
                ps_out.t_eq_by_species[static_cast<std::size_t>(c)] =
                    std::numeric_limits<double>::quiet_NaN();
                ps_out.z_stat_by_species[static_cast<std::size_t>(c)] = -1;
            }
        }
        ts_out.t_eq = any_value_finite(ps_out.t_eq_by_species)
            ? mean_finite_values(ps_out.t_eq_by_species)
            : std::numeric_limits<double>::quiet_NaN();
    } else {
        ps_out.t_eq_by_species.clear();
        ts_out.t_eq = estimate_t_eq_from_timeseries(
            ts_out,
            15,      // window_roll
            10,      // window_block
            15,      // min stable steps
            2.5e-2,  // relative block-change tolerance
            1.0e-6,  // absolute block-change tolerance
            1.0e-5   // |s_prime| threshold
        );
    }
    ps_out.t_eq = ts_out.t_eq;

    if (stop_config.stop_at_equilibrium && !stop_config.stop_at_percolation) {
        set_species_order_from_t_eq(
            ps_out,
            ps_out.t_eq_by_species,
            growth_test_stop_reason == "hard_max_steps");
    }

    if (stop_config.stop_at_equilibrium && stop_config.save_surface_observables) {
        ps_out.f_sur_by_species = std::move(f_sur_by_species);
        ps_out.t_sur_by_species = std::move(t_sur_by_species);
        ps_out.volume_sur_by_species = std::move(volume_sur_by_species);
        ps_out.t_volume_sur_by_species = std::move(t_volume_sur_by_species);
        ps_out.h_sur_by_species = std::move(h_sur_by_species);
        ps_out.w_sur_by_species = std::move(w_sur_by_species);
        ps_out.grad_sur_by_species = std::move(grad_sur_by_species);
        ps_out.M_L_by_species.assign(
            static_cast<std::size_t>(num_colors),
            std::numeric_limits<double>::quiet_NaN());
        ps_out.M_cluster_sizes_by_species.assign(
            static_cast<std::size_t>(num_colors),
            std::vector<std::int64_t>{});
        for (int c = 0; c < num_colors; ++c) {
            const int z_stat = z_stat_by_species[static_cast<std::size_t>(c)];
            if (z_stat >= 0) {
                const int analysis_top = z_stat + post_equilibrium_sampling_height_increment;
                const int analysis_bottom = z_stat;
                SlabClusterMassResult cluster_masses;
                if (use_fast_3d_brick) {
                    const int active_val_c = color_to_active_value(num_colors, c);
                    if (num_colors == 1) {
                        fast_growth_3d::compute_slab_cluster_masses_3d(
                            *brick_1c, lenght_network, grid.grow_top_coord(),
                            active_val_c, analysis_bottom, analysis_top,
                            cluster_masses.largest_spanning_mass,
                            cluster_masses.cluster_sizes);
                    } else {
                        fast_growth_3d::compute_slab_cluster_masses_3d(
                            *brick_nc, lenght_network, grid.grow_top_coord(),
                            active_val_c, analysis_bottom, analysis_top,
                            cluster_masses.largest_spanning_mass,
                            cluster_masses.cluster_sizes);
                    }
                } else {
                    cluster_masses = compute_slab_cluster_masses(
                        grid,
                        num_colors,
                        c,
                        site_state,
                        analysis_bottom,
                        analysis_top);
                }
                ps_out.M_L_by_species[static_cast<std::size_t>(c)] =
                    cluster_masses.largest_spanning_mass;
                ps_out.M_cluster_sizes_by_species[static_cast<std::size_t>(c)] =
                    std::move(cluster_masses.cluster_sizes);
            }
        }
        ps_out.S_sur_by_species = std::move(S_sur_by_species);
        ps_out.surface_deltaT = surface_deltaT;
        ps_out.surface_observables_enabled = true;
    } else {
        ps_out.f_sur_by_species.clear();
        ps_out.t_sur_by_species.clear();
        ps_out.volume_sur_by_species.clear();
        ps_out.t_volume_sur_by_species.clear();
        ps_out.h_sur_by_species.clear();
        ps_out.w_sur_by_species.clear();
        ps_out.grad_sur_by_species.clear();
        ps_out.S_sur_by_species.clear();
        ps_out.M_L_by_species.clear();
        ps_out.M_cluster_sizes_by_species.clear();
        ps_out.surface_deltaT = -1;
        ps_out.surface_observables_enabled = false;
    }

    if (calculate_detailed_properties) {
        if (!std::isfinite(ps_out.t_eq)) {
            for (int c = 0; c < num_colors; ++c) {
                ps_out.sp_lin_preteq[c] = -1;
                ps_out.sp_path_lin_preteq[c].clear();
                ps_out.sp_lin_posteq[c] = -1;
                ps_out.sp_path_lin_posteq[c].clear();
                ps_out.M_size_preteq[c] = -1;
                ps_out.M_size_posteq[c] = -1;
            }
        } else {
        for (int c = 0; c < num_colors; ++c) {
            if (ps_out.sp_len.size() <= static_cast<size_t>(c)) continue;
            if (ps_out.sp_len[c] < 0) {
                ps_out.sp_lin_preteq[c] = -1;
                ps_out.sp_path_lin_preteq[c].clear();
                ps_out.sp_lin_posteq[c] = -1;
                ps_out.sp_path_lin_posteq[c].clear();
                ps_out.M_size_preteq[c] = -1;
                ps_out.M_size_posteq[c] = -1;
                continue;
            }

            const int active_val = color_to_active_value(num_colors, c);
            const std::vector<std::int64_t>& path = ps_out.sp_path_lin[c];
            ps_out.sp_path_lin_preteq[c].clear();
            ps_out.sp_path_lin_posteq[c].clear();
            if (!path.empty()) {
                ps_out.sp_path_lin_preteq[c].push_back(path.front());
                ps_out.sp_path_lin_posteq[c].push_back(path.front());
            }

            int sp_pre = 0;
            int sp_post = 0;
            for (std::size_t k = 1; k < path.size(); ++k) {
                const std::int64_t idx = path[k];
                if (idx < 0 || idx >= grid.total_size ||
                    get_site(idx) != active_val ||
                    activation_time[static_cast<std::size_t>(idx)] ==
                        std::numeric_limits<uint32_t>::max()) {
                    throw std::runtime_error(
                        "create_network: shortest path contains invalid activation time");
                }

                if (static_cast<int>(activation_time[static_cast<std::size_t>(idx)]) <= ps_out.t_eq) {
                    ++sp_pre;
                    ps_out.sp_path_lin_preteq[c].push_back(idx);
                } else {
                    ++sp_post;
                    ps_out.sp_path_lin_posteq[c].push_back(idx);
                }
            }
            ps_out.sp_lin_preteq[c] = sp_pre;
            ps_out.sp_lin_posteq[c] = sp_post;

            std::int64_t m_pre = 0;
            std::int64_t m_post = 0;

            if (is_node) {
                std::vector<char> visited(static_cast<std::size_t>(grid.total_size), 0);
                std::vector<std::int64_t> stack;
                std::vector<std::int64_t> comp_nodes;
                std::vector<std::int64_t> best_nodes;

                for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
                    if (visited[static_cast<std::size_t>(idx)]) continue;
                    if (get_site(idx) != active_val) continue;

                    stack.clear();
                    comp_nodes.clear();

                    stack.push_back(idx);
                    visited[static_cast<std::size_t>(idx)] = 1;

                    while (!stack.empty()) {
                        const std::int64_t u = stack.back();
                        stack.pop_back();
                        comp_nodes.push_back(u);

                        grid.for_each_neighbor(u, [&](const std::int64_t v) {
                            if (v < 0) return;
                            if (visited[static_cast<std::size_t>(v)]) return;
                            if (get_site(v) != active_val) return;

                            visited[static_cast<std::size_t>(v)] = 1;
                            stack.push_back(v);
                        });
                    }

                    if (comp_nodes.size() > best_nodes.size()) {
                        best_nodes = comp_nodes;
                    }
                }

                for (const std::int64_t idx : best_nodes) {
                    if (activation_time[static_cast<std::size_t>(idx)] ==
                        std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error(
                            "create_network: largest component contains invalid activation time");
                    }
                    if (static_cast<int>(activation_time[static_cast<std::size_t>(idx)]) <= ps_out.t_eq) ++m_pre;
                    else ++m_post;
                }
            } else {
                std::int64_t best_root = -1;
                std::int64_t best_size = 0;

                for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
                    if (get_site(idx) != active_val) continue;
                    if (dsu[static_cast<std::size_t>(idx)] == 0) continue;
                    const std::int64_t root = dsu_find(idx);
                    const std::int64_t size = -dsu[static_cast<std::size_t>(root)];
                    if (size > best_size) {
                        best_size = size;
                        best_root = root;
                    }
                }

                if (best_root >= 0) {
                    for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
                        if (get_site(idx) != active_val) continue;
                        if (dsu[static_cast<std::size_t>(idx)] == 0) continue;
                        if (dsu_find(idx) != best_root) continue;
                        if (activation_time[static_cast<std::size_t>(idx)] ==
                            std::numeric_limits<uint32_t>::max()) {
                            throw std::runtime_error(
                                "create_network: largest bond component contains invalid activation time");
                        }
                        if (static_cast<int>(activation_time[static_cast<std::size_t>(idx)]) <= ps_out.t_eq) ++m_pre;
                        else ++m_post;
                    }
                }
            }

            ps_out.M_size_preteq[c] = m_pre;
            ps_out.M_size_posteq[c] = m_post;
        }
        }
    }

    if (save_compact) {
        NetworkCompact netc;
        netc.N = static_cast<NetworkCompact::index_t>(grid.total_size);
        netc.pos_flat.resize(netc.N);
        for (NetworkCompact::index_t i = 0; i < netc.N; ++i) netc.pos_flat[i] = i;

        netc.species.resize(netc.N);
        for (NetworkCompact::index_t i = 0; i < netc.N; ++i) {
            const int v = get_site(static_cast<std::int64_t>(i));
            if (v <= 0) {
                netc.species[i] = 0;
            } else {
                const int color_idx = value_to_color_index(num_colors, v);
                netc.species[i] = static_cast<uint8_t>(color_idx + 1);
            }
        }

        netc.activation_time.resize(netc.N);
        for (NetworkCompact::index_t i = 0; i < netc.N; ++i) netc.activation_time[i] = activation_time[i];

        if (!edge_pairs.empty()) {
            netc.build_csr_from_edge_pairs(edge_pairs);
        } else {
            netc.edge_offsets.assign(netc.N + 1, 0);
            netc.edges.clear();
        }

        if (!ps_out.color_percolation.empty()) {
            try {
                std::ostringstream fn;
                fn << "results/network_compact_seed_" << net_seed
                   << "_L_" << lenght_network << "_T_" << num_of_samples << ".bin";
                save_data sd;
                sd.save_network_compact_bin(netc, fn.str());
            } catch (const std::exception &e) {
                std::cerr << "Warning: failed to write compact network: " << e.what() << '\n';
            }
        } else {
            std::cout << "[create_network] no species percolated: not saving compact network." << std::endl;
        }
    }

    std::vector<uint32_t>().swap(activation_time);
    std::vector<std::int64_t>().swap(dsu);
    std::vector<std::pair<std::uint64_t,std::uint64_t>>().swap(edge_pairs);
    SparseFrontCandidates empty_front_candidates;
    std::swap(front_candidates, empty_front_candidates);

    // grid may have grown beyond the initial shape in dynamic-height runs.
    // Allocate the returned pattern with its final extent before copying it.
    const std::vector<int> final_shape = (dim == 2)
        ? std::vector<int>{grid.SX, grid.SY}
        : std::vector<int>{grid.SX, grid.SY, grid.SZ};
    NetworkPattern net(dim, final_shape, num_colors, rho, save_compact);
    net.seed = net_seed;
    if (save_compact) {
        for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
            net.set(idx, get_site(idx));
        }
    }
    return net;
}

NetworkPattern network::animate_network(
    const int dim, const int lenght_network, const int num_of_samples,
    const double c_value, const double f_T, const int type_f_T,
    const std::vector<double> p0, const double P0, const double a, const double alpha,
    const std::string& type_percolation, const int& num_colors, const std::vector<double>& rho,
    TimeSeries& ts_out, PercolationSeries& ps_out, all_random& rng,
    const bool calculate_detailed_properties,
    const bool calculate_height_timeseries,
    const GrowthStopConfig stop_config)
{
    this->c = c_value;
    this->f_T = f_T;

    GridRegular grid(
        dim,
        lenght_network,
        stop_config.height_multiplier,
        stop_config.height_extra_layers);
    const std::vector<int> shape = (dim == 2)
        ? std::vector<int>{grid.SX, grid.SY}
        : std::vector<int>{grid.SX, grid.SY, grid.SZ};

    const bool is_node = (type_percolation == "node");
    const long long base_size = compute_base_size(grid);
    const double norm_factor = static_cast<double>(base_size);
    const int percolation_height = lenght_network - 1;
    const int hard_max_steps = stop_config.hard_max_steps > 0
        ? std::min(num_of_samples - 1, stop_config.hard_max_steps)
        : (num_of_samples - 1);
    const int dynamic_min_stop_height = -1;
    const int dynamic_max_stop_height = -1;

    if (num_colors > 125) {
        throw std::runtime_error(
            "animate_network: num_colors exceeds int8_t site-state encoding capacity");
    }

    std::vector<std::int8_t> site_state(
        static_cast<std::size_t>(grid.total_size),
        static_cast<std::int8_t>(-1));
    auto get_site = [&](const std::int64_t idx) -> int {
        return static_cast<int>(site_state[static_cast<std::size_t>(idx)]);
    };
    auto set_site = [&](const std::int64_t idx, const int value) {
        site_state[static_cast<std::size_t>(idx)] = static_cast<std::int8_t>(value);
    };

    // Codificação:
    //   -1 : nunca ativado
    //    0 : bloqueado no caso node
    // NUMBER*(c+1) + t : espécie c ativada no tempo t
    const int SPECIES_FACTOR = ANIMATION_SPECIES_FACTOR;

    if (num_of_samples >= SPECIES_FACTOR) {
        throw std::runtime_error(
            "animate_network: num_of_samples deve ser menor que SPECIES_FACTOR "
            "para evitar colisao entre especie e tempo.");
    }

    const long long max_code_needed =
        static_cast<long long>(SPECIES_FACTOR) * num_colors + num_of_samples;

    if (max_code_needed >
        static_cast<long long>(std::numeric_limits<NetworkPattern::state_t>::max()))
    {
        throw std::runtime_error(
            "animate_network: codificacao excede NetworkPattern::state_t. "
            "Reduza SPECIES_FACTOR/num_colors/num_of_samples ou aumente state_t.");
    }

    std::vector<NetworkPattern::state_t> activation_code(
        static_cast<std::size_t>(grid.total_size),
        static_cast<NetworkPattern::state_t>(-1));

    std::vector<int> color_mul(num_colors, 0);
    for (int c = 0; c < num_colors; ++c) {
        color_mul[c] = (c + 1) * SPECIES_FACTOR;
    }

    std::vector<std::vector<double>> p_series(num_colors);
    std::vector<std::vector<double>> f_series(num_colors);
    std::vector<std::vector<double>> y_mean_series(num_colors);
    std::vector<std::vector<double>> y_width_series(num_colors);
    std::vector<std::vector<int>> y_max_series(num_colors);
    std::vector<std::vector<double>> y_front_mean_series(num_colors);
    std::vector<std::vector<double>> y_front_width_series(num_colors);
    std::vector<std::vector<uint32_t>> y_front_count_series(num_colors);
    std::vector<int>                 t_list;
    t_list.reserve(num_of_samples);

    std::vector<double> p_curr = p0;
    std::vector<double> p_next(num_colors, 0.0);
    std::vector<int>    N_current(num_colors, 0);
    std::vector<double> f_current(num_colors, 0.0);
    std::vector<int>    max_heights(num_colors, 0);
    std::vector<int>    z_max_at_perc(num_colors, -1);
    std::vector<std::int64_t> frontier;
    std::vector<std::int64_t> next_frontier;

    const std::size_t lateral_size = static_cast<std::size_t>(base_size);
    std::vector<std::vector<int>> surface_height;
    if (calculate_height_timeseries) {
        surface_height.assign(
            static_cast<std::size_t>(num_colors),
            std::vector<int>(lateral_size, -1));
    }
    std::vector<double> surface_sum_height(static_cast<std::size_t>(num_colors), 0.0);
    std::vector<double> surface_sum_height_sq(static_cast<std::size_t>(num_colors), 0.0);
    std::vector<uint32_t> surface_active_columns(static_cast<std::size_t>(num_colors), 0);
    std::vector<int> surface_max_height(static_cast<std::size_t>(num_colors), -1);
    std::vector<double> front_sum_height(static_cast<std::size_t>(num_colors), 0.0);
    std::vector<double> front_sum_height_sq(static_cast<std::size_t>(num_colors), 0.0);
    std::vector<uint32_t> front_count(static_cast<std::size_t>(num_colors), 0);

    auto lateral_index_of = [&](const std::int64_t idx) -> std::size_t {
        if (dim == 2) {
            return static_cast<std::size_t>(grid.x_of(idx));
        }
        return static_cast<std::size_t>(
            grid.x_of(idx) + static_cast<std::int64_t>(grid.SX) * grid.y_of(idx));
    };

    auto reset_front_height_accumulators = [&]() {
        if (!calculate_height_timeseries) return;
        std::fill(front_sum_height.begin(), front_sum_height.end(), 0.0);
        std::fill(front_sum_height_sq.begin(), front_sum_height_sq.end(), 0.0);
        std::fill(front_count.begin(), front_count.end(), 0u);
    };

    auto record_height_activation = [&](const int color_idx, const std::int64_t idx) {
        if (!calculate_height_timeseries) return;
        if (color_idx < 0 || color_idx >= num_colors) return;
        const std::size_t c = static_cast<std::size_t>(color_idx);
        const int h = grid.grow_coord(idx);
        front_sum_height[c] += static_cast<double>(h);
        front_sum_height_sq[c] += static_cast<double>(h) * static_cast<double>(h);
        ++front_count[c];

        const std::size_t lateral_idx = lateral_index_of(idx);
        int& old_h = surface_height[c][lateral_idx];
        if (h <= old_h) return;

        if (old_h < 0) {
            ++surface_active_columns[c];
            surface_sum_height[c] += static_cast<double>(h);
            surface_sum_height_sq[c] += static_cast<double>(h) * static_cast<double>(h);
        } else {
            surface_sum_height[c] += static_cast<double>(h - old_h);
            surface_sum_height_sq[c] +=
                static_cast<double>(h) * static_cast<double>(h) -
                static_cast<double>(old_h) * static_cast<double>(old_h);
        }
        old_h = h;
        if (h > surface_max_height[c]) {
            surface_max_height[c] = h;
        }
    };

    frontier.reserve(static_cast<std::size_t>(base_size));
    next_frontier.reserve(static_cast<std::size_t>(base_size));

    SparseFrontCandidates front_candidates(
        stop_config.dynamic_height ? 0 : grid.total_size,
        stop_config.dynamic_height);
    front_candidates.reserve_frontier(static_cast<std::size_t>(base_size));

    auto commit_step = [&](const int t_k,
                           const std::vector<double>& p_vec,
                           const std::vector<double>& f_vec)
    {
        t_list.push_back(t_k);
        for (int c = 0; c < num_colors; ++c) {
            p_series[c].push_back(p_vec[c]);
            f_series[c].push_back(f_vec[c]);
            if (!calculate_height_timeseries) continue;

            const std::size_t row = static_cast<std::size_t>(c);
            const uint32_t ncols = surface_active_columns[row];
            if (ncols > 0) {
                const double mean =
                    surface_sum_height[row] / static_cast<double>(ncols);
                const double mean_sq =
                    surface_sum_height_sq[row] / static_cast<double>(ncols);
                y_mean_series[row].push_back(mean);
                y_width_series[row].push_back(
                    std::sqrt(std::max(0.0, mean_sq - mean * mean)));
            } else {
                y_mean_series[row].push_back(
                    std::numeric_limits<double>::quiet_NaN());
                y_width_series[row].push_back(
                    std::numeric_limits<double>::quiet_NaN());
            }
            y_max_series[row].push_back(surface_max_height[row]);

            const uint32_t nf = front_count[row];
            if (nf > 0) {
                const double mean =
                    front_sum_height[row] / static_cast<double>(nf);
                const double mean_sq =
                    front_sum_height_sq[row] / static_cast<double>(nf);
                y_front_mean_series[row].push_back(mean);
                y_front_width_series[row].push_back(
                    std::sqrt(std::max(0.0, mean_sq - mean * mean)));
            } else {
                y_front_mean_series[row].push_back(
                    std::numeric_limits<double>::quiet_NaN());
                y_front_width_series[row].push_back(
                    std::numeric_limits<double>::quiet_NaN());
            }
            y_front_count_series[row].push_back(nf);
        }
    };

    std::vector<int> seeds_quota(num_colors, 0);
    for (int c = 0; c < num_colors; ++c) {
        long long q = std::llround(P0 * rho[c] * base_size);
        if (q < 0) q = 0;
        if (q > base_size) q = base_size;
        seeds_quota[c] = static_cast<int>(q);
    }

    // métricas globais
    ps_out.initial_base_layout =
        initial_base_layout_name(stop_config.initial_base_layout);
    ps_out.color_percolation.clear();
    ps_out.percolation_order.clear();
    ps_out.M_size_at_perc.clear();
    ps_out.sp_len.assign(num_colors, -1);
    ps_out.sp_path_lin.assign(num_colors, std::vector<std::int64_t>{});

    // novas métricas temporais
    ps_out.t_eq = std::numeric_limits<double>::quiet_NaN();
    ps_out.sp_lin_preteq.assign(num_colors, -1);
    ps_out.sp_path_lin_preteq.assign(num_colors, std::vector<std::int64_t>{});
    ps_out.sp_lin_posteq.assign(num_colors, -1);
    ps_out.sp_path_lin_posteq.assign(num_colors, std::vector<std::int64_t>{});
    ps_out.M_size_preteq.assign(num_colors, 0);
    ps_out.M_size_posteq.assign(num_colors, 0);

    // Ativação inicial na base
    for (int c = 0; c < num_colors; ++c) {
        const int prefer_neg = color_to_negative_value(num_colors, c);
        const int active_val = color_to_active_value(num_colors, c);

        auto activate_base_site = [&](const std::int64_t idx) -> bool {
            const int v = get_site(idx);
            if (v != prefer_neg && v != -1) return false;

            set_site(idx, active_val);
            activation_code[static_cast<std::size_t>(idx)] =
                static_cast<NetworkPattern::state_t>(color_mul[c]);
            frontier.push_back(idx);
            ++N_current[c];
            record_height_activation(c, idx);
            return true;
        };

        if (stop_config.initial_base_layout == InitialBaseLayout::Clustered) {
            activate_clustered_base_sites(
                grid,
                num_colors,
                c,
                seeds_quota[static_cast<std::size_t>(c)],
                rng,
                activate_base_site);
        } else if (stop_config.initial_base_layout == InitialBaseLayout::Random) {
            int activated = 0;
            int tries = 0;
            const int max_tries = static_cast<int>(std::min<long long>(static_cast<long long>(std::numeric_limits<int>::max()), base_size * 20));

            while (activated < seeds_quota[c] && tries < max_tries) {
                const int x = rng.uniform_int(0, grid.SX - 1);
                const int y = (dim == 3 ? rng.uniform_int(0, grid.SY - 1) : 0);
                const int z = 0;
                const std::int64_t idx = grid.lin_index(x, y, z);

                if (activate_base_site(idx)) {
                    ++activated;
                }
                ++tries;
            }
        } else {
            activate_deterministic_base_sites(
                grid,
                num_colors,
                c,
                seeds_quota[static_cast<std::size_t>(c)],
                stop_config.initial_base_layout,
                activate_base_site);
        }
    }

    for (int c = 0; c < num_colors; ++c) {
        f_current[c] = static_cast<double>(N_current[c]) / norm_factor;
    }
    commit_step(0, p_curr, f_current);

    int order_ctr = 0;
    std::vector<bool> percolated(num_colors, false);
    std::vector<bool> died(num_colors, false);
    std::vector<bool> finished(num_colors, false);
    std::vector<int>  percolation_rank(num_colors, -1);
    std::string growth_test_stop_reason = "not_stopped";
    int growth_test_stop_time = -1;
    std::vector<int> equilibrium_stable_run_by_species(
        static_cast<std::size_t>(num_colors), 0);
    std::vector<bool> species_equilibrated(
        static_cast<std::size_t>(num_colors), false);
    std::vector<int> z_stat_by_species(
        static_cast<std::size_t>(num_colors), -1);
    std::vector<double> t_eq_online_by_species(
        static_cast<std::size_t>(num_colors),
        std::numeric_limits<double>::quiet_NaN());
    constexpr int surface_deltaT = 15;
    const int post_equilibrium_sampling_height_increment =
        std::max(1, lenght_network);
    const int post_equilibrium_height_increment =
        (5 * std::max(1, lenght_network) + 1) / 2;
    std::vector<int> equilibrium_detection_time_by_species(
        static_cast<std::size_t>(num_colors), -1);
    std::vector<int> post_equilibrium_sampling_stop_height_by_species(
        static_cast<std::size_t>(num_colors), -1);
    std::vector<int> post_equilibrium_stop_height_by_species(
        static_cast<std::size_t>(num_colors), -1);
    std::vector<int> next_surface_sample_time_by_species(
        static_cast<std::size_t>(num_colors), -1);
    std::vector<bool> surface_sampling_finished_by_species(
        static_cast<std::size_t>(num_colors), false);
    std::vector<std::vector<double>> f_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<int>> t_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<double>> volume_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<int>> t_volume_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<std::vector<int>>> h_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<double>> w_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<double>> grad_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<double>> S_sur_by_species(
        static_cast<std::size_t>(num_colors));
    std::vector<std::vector<int>> previous_surface_heights_by_species(
        static_cast<std::size_t>(num_colors));
    std::deque<double> error_window;
    std::deque<double> derivative_window;
    std::vector<std::deque<double>> control_derivative_windows(
        static_cast<std::size_t>(num_colors));
    std::vector<double> previous_p_for_dynamics = p_curr;
    double previous_error = std::numeric_limits<double>::quiet_NaN();

    // cache leve do maior componente global por cor: semente + tamanho.
    std::vector<ComponentSummary> largest_comp_cache(num_colors);
    bool global_metrics_finalized = false;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> edge_pairs;

    auto largest_component_single_color_summary = [&](const int color_idx) -> ComponentSummary
    {
        const int active_val = color_to_active_value(num_colors, color_idx);

        std::vector<char> visited(static_cast<std::size_t>(grid.total_size), 0);
        std::vector<std::int64_t> stack;
        ComponentSummary best;

        for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
            if (visited[static_cast<std::size_t>(idx)]) continue;
            if (get_site(idx) != active_val) continue;

            std::int64_t comp_size = 0;
            stack.clear();
            stack.push_back(idx);
            visited[static_cast<std::size_t>(idx)] = 1;

            while (!stack.empty()) {
                const std::int64_t u = stack.back();
                stack.pop_back();
                ++comp_size;

                grid.for_each_neighbor(u, [&](const std::int64_t v) {
                    if (v < 0) return;
                    if (visited[static_cast<std::size_t>(v)]) return;
                    if (get_site(v) != active_val) return;

                    visited[static_cast<std::size_t>(v)] = 1;
                    stack.push_back(v);
                });
            }

            if (comp_size > best.size) {
                best.seed = idx;
                best.size = comp_size;
            }
        }

        return best;
    };

    auto largest_open_component_single_color_summary =
        [&](const int color_idx, const OpenBondGraph& graph) -> ComponentSummary
    {
        const int active_val = color_to_active_value(num_colors, color_idx);

        std::vector<char> visited(static_cast<std::size_t>(grid.total_size), 0);
        std::vector<std::int64_t> stack;
        ComponentSummary best;

        for (std::int64_t idx = 0; idx < grid.total_size; ++idx) {
            if (visited[static_cast<std::size_t>(idx)]) continue;
            if (get_site(idx) != active_val) continue;

            std::int64_t comp_size = 0;
            stack.clear();
            stack.push_back(idx);
            visited[static_cast<std::size_t>(idx)] = 1;

            while (!stack.empty()) {
                const std::int64_t u = stack.back();
                stack.pop_back();
                ++comp_size;

                const std::uint64_t begin = graph.offsets[static_cast<std::size_t>(u)];
                const std::uint64_t end = graph.offsets[static_cast<std::size_t>(u) + 1u];
                for (std::uint64_t k = begin; k < end; ++k) {
                    const std::int64_t v = graph.neighbors[static_cast<std::size_t>(k)];
                    if (visited[static_cast<std::size_t>(v)]) continue;
                    if (get_site(v) != active_val) continue;
                    visited[static_cast<std::size_t>(v)] = 1;
                    stack.push_back(v);
                }
            }

            if (comp_size > best.size) {
                best.seed = idx;
                best.size = comp_size;
            }
        }

        return best;
    };

    auto count_component_time_split_single_color =
        [&](const std::int64_t seed, const int color_idx) -> TimeSplit
    {
        TimeSplit split;
        if (seed < 0) return split;

        const int active_val = color_to_active_value(num_colors, color_idx);
        std::vector<char> visited(static_cast<std::size_t>(grid.total_size), 0);
        std::vector<std::int64_t> stack;
        stack.push_back(seed);
        visited[static_cast<std::size_t>(seed)] = 1;

        while (!stack.empty()) {
            const std::int64_t u = stack.back();
            stack.pop_back();

            int t_site = -1;
            const bool ok = is_active_color_site_encoded(
                activation_code, u, color_idx, SPECIES_FACTOR, &t_site);
            if (!ok) {
                throw std::runtime_error(
                    "animate_network: maior componente contém nó inválido no encoded");
            }
            if (t_site <= ps_out.t_eq) ++split.pre;
            else ++split.post;

            grid.for_each_neighbor(u, [&](const std::int64_t v) {
                if (v < 0) return;
                if (visited[static_cast<std::size_t>(v)]) return;
                if (get_site(v) != active_val) return;
                visited[static_cast<std::size_t>(v)] = 1;
                stack.push_back(v);
            });
        }

        return split;
    };

    auto count_open_component_time_split_single_color =
        [&](const std::int64_t seed, const int color_idx, const OpenBondGraph& graph) -> TimeSplit
    {
        TimeSplit split;
        if (seed < 0) return split;

        const int active_val = color_to_active_value(num_colors, color_idx);
        std::vector<char> visited(static_cast<std::size_t>(grid.total_size), 0);
        std::vector<std::int64_t> stack;
        stack.push_back(seed);
        visited[static_cast<std::size_t>(seed)] = 1;

        while (!stack.empty()) {
            const std::int64_t u = stack.back();
            stack.pop_back();

            int t_site = -1;
            const bool ok = is_active_color_site_encoded(
                activation_code, u, color_idx, SPECIES_FACTOR, &t_site);
            if (!ok) {
                throw std::runtime_error(
                    "animate_network: maior componente contém nó inválido no encoded");
            }
            if (t_site <= ps_out.t_eq) ++split.pre;
            else ++split.post;

            const std::uint64_t begin = graph.offsets[static_cast<std::size_t>(u)];
            const std::uint64_t end = graph.offsets[static_cast<std::size_t>(u) + 1u];
            for (std::uint64_t k = begin; k < end; ++k) {
                const std::int64_t v = graph.neighbors[static_cast<std::size_t>(k)];
                if (visited[static_cast<std::size_t>(v)]) continue;
                if (get_site(v) != active_val) continue;
                visited[static_cast<std::size_t>(v)] = 1;
                stack.push_back(v);
            }
        }

        return split;
    };

    auto finalize_global_metrics = [&]()
    {
        ps_out.color_percolation.clear();
        ps_out.percolation_order.clear();
        ps_out.M_size_at_perc.clear();

        ps_out.sp_len.assign(num_colors, -1);
        ps_out.sp_path_lin.assign(num_colors, std::vector<std::int64_t>{});

        std::fill(largest_comp_cache.begin(), largest_comp_cache.end(), ComponentSummary{});
        const OpenBondGraph open_bond_graph(grid.total_size, edge_pairs);

        struct ValidPercolation {
            int rank;
            int color_idx;
        };

        std::vector<ValidPercolation> valid_percs;
        valid_percs.reserve(static_cast<std::size_t>(num_colors));
        const bool dynamic_equilibrium_mode =
            stop_config.dynamic_height &&
            stop_config.stop_at_equilibrium &&
            !stop_config.stop_at_percolation;

        for (int c = 0; c < num_colors; ++c) {
            if (died[c]) {
                ps_out.sp_len[c] = -1;
                ps_out.sp_path_lin[c].clear();
                continue;
            }

            const bool valid_species = dynamic_equilibrium_mode
                ? species_equilibrated[static_cast<std::size_t>(c)]
                : percolated[c];
            if (!valid_species) {
                ps_out.sp_len[c] = -1;
                ps_out.sp_path_lin[c].clear();
                continue;
            }

            const int active_val = color_to_active_value(num_colors, c);
            const int target_height = dynamic_equilibrium_mode
                ? max_heights[static_cast<std::size_t>(c)]
                : grid.grow_top_coord();
            std::vector<std::int64_t> path = is_node
                ? shortest_site_path_single_color(
                    grid, active_val, get_site, target_height)
                : shortest_open_bond_path_single_color(
                    grid, open_bond_graph, active_val, get_site, target_height);

            if (path.empty()) {
                ps_out.sp_len[c] = -1;
                ps_out.sp_path_lin[c].clear();
                continue;
            }

            ps_out.sp_path_lin[c] = std::move(path);
            ps_out.sp_len[c] = static_cast<int>(ps_out.sp_path_lin[c].size()) - 1;

            largest_comp_cache[c] = is_node
                ? largest_component_single_color_summary(c)
                : largest_open_component_single_color_summary(c, open_bond_graph);

            valid_percs.push_back({
                dynamic_equilibrium_mode ? c : percolation_rank[c],
                c
            });
        }

        std::sort(valid_percs.begin(), valid_percs.end(),
                  [](const ValidPercolation& a, const ValidPercolation& b) {
                      return a.rank < b.rank;
                  });

        int valid_order_ctr = 0;
        for (const auto& vp : valid_percs) {
            const int c = vp.color_idx;

            ps_out.color_percolation.push_back(c + 1);
            ps_out.percolation_order.push_back(++valid_order_ctr);
            ps_out.M_size_at_perc.push_back(largest_comp_cache[c].size);
        }

        if (growth_test_stop_reason == "hard_max_steps") {
            std::vector<char> included(static_cast<std::size_t>(num_colors), 0);
            for (const auto& vp : valid_percs) {
                included[static_cast<std::size_t>(vp.color_idx)] = 1;
            }
            for (int c = 0; c < num_colors; ++c) {
                if (included[static_cast<std::size_t>(c)]) continue;
                ps_out.color_percolation.push_back(c + 1);
                ps_out.percolation_order.push_back(++valid_order_ctr);
                ps_out.M_size_at_perc.push_back(largest_comp_cache[c].size);
            }
        }

        global_metrics_finalized = true;
    };

    auto finalize_time_series_only = [&]()
    {
        ps_out.color_percolation.clear();
        ps_out.percolation_order.clear();
        ps_out.M_size_at_perc.clear();
        ps_out.sp_len.assign(num_colors, -1);
        ps_out.sp_path_lin.assign(num_colors, std::vector<std::int64_t>{});

        struct ValidPercolation {
            int rank;
            int color_idx;
        };
        std::vector<ValidPercolation> valid_percs;
        valid_percs.reserve(static_cast<std::size_t>(num_colors));

        for (int c = 0; c < num_colors; ++c) {
            if (!died[c] && percolated[c]) {
                valid_percs.push_back({percolation_rank[c], c});
            }
        }

        std::sort(valid_percs.begin(), valid_percs.end(),
                  [](const ValidPercolation& a, const ValidPercolation& b) {
                      return a.rank < b.rank;
                  });

        int valid_order_ctr = 0;
        std::vector<char> included(static_cast<std::size_t>(num_colors), 0);
        for (const auto& vp : valid_percs) {
            ps_out.color_percolation.push_back(vp.color_idx + 1);
            ps_out.percolation_order.push_back(++valid_order_ctr);
            included[static_cast<std::size_t>(vp.color_idx)] = 1;
        }
        if (growth_test_stop_reason == "hard_max_steps") {
            for (int c = 0; c < num_colors; ++c) {
                if (included[static_cast<std::size_t>(c)]) continue;
                ps_out.color_percolation.push_back(c + 1);
                ps_out.percolation_order.push_back(++valid_order_ctr);
            }
        }

        global_metrics_finalized = true;
    };

    std::unique_ptr<TestedBondBitmap> tested_bonds_bitmap;
    DynamicTestedBondBitmap tested_bonds_dynamic;
    if (!is_node) {
        if (!stop_config.dynamic_height) {
            tested_bonds_bitmap = std::make_unique<TestedBondBitmap>(grid);
        }
    }
    auto mark_tested_bond = [&](const std::uint64_t edge_bit) -> bool
    {
        if (stop_config.dynamic_height) {
            return tested_bonds_dynamic.mark_if_new(edge_bit);
        }
        return tested_bonds_bitmap->mark_if_new(edge_bit);
    };

    auto ensure_growth_capacity = [&](const int min_grow_coord)
    {
        if (!stop_config.dynamic_height) return;
        if (min_grow_coord <= grid.grow_top_coord()) return;

        const std::int64_t old_total = grid.total_size;
        grid.resize_growth_height(min_grow_coord + 1);
        const std::int64_t new_total = grid.total_size;
        if (new_total <= old_total) return;

        site_state.resize(
            static_cast<std::size_t>(new_total),
            static_cast<std::int8_t>(-1));
        activation_code.resize(
            static_cast<std::size_t>(new_total),
            static_cast<NetworkPattern::state_t>(-1));
        front_candidates.resize_site_count(new_total);
    };
    const std::uint64_t topology_seed =
        static_cast<std::uint64_t>(rng.get_seed()) ^
        0x9E3779B97F4A7C15ULL ^
        (static_cast<std::uint64_t>(lenght_network) << 32) ^
        (static_cast<std::uint64_t>(num_colors) << 48);
    std::mt19937_64 topology_rng(topology_seed);

    constexpr int progress_interval = 200;

    for (int t = 1; t <= hard_max_steps; ++t) {
        if (stop_config.dynamic_height && !frontier.empty()) {
            int max_frontier_h = 0;
            for (const std::int64_t idx : frontier) {
                max_frontier_h = std::max(max_frontier_h, grid.grow_coord(idx));
            }
            ensure_growth_capacity(max_frontier_h + 1);
        }

        std::fill(N_current.begin(), N_current.end(), 0);
        std::fill(f_current.begin(), f_current.end(), 0.0);
        reset_front_height_accumulators();
        next_frontier.clear();
        front_candidates.clear();
        std::array<std::uint64_t, 128> p_thresh{};
        for (int c_i = 0; c_i < num_colors; ++c_i) {
            p_thresh[static_cast<std::size_t>(c_i)] =
                all_random::bernoulli_threshold(p_curr[static_cast<std::size_t>(c_i)]);
        }

        if (is_node) {
            // Same activation logic used by create_network for site/SOP.
            std::int64_t neigh[6];

            for (const std::int64_t idx : frontier) {
                const int a_val = get_site(idx);
                if (a_val <= 0) continue;

                const int cor_idx = value_to_color_index(num_colors, a_val);
                if (cor_idx < 0 || cor_idx >= num_colors) continue;
                if (finished[cor_idx]) continue;

                const int nneigh = collect_neighbors(grid, idx, neigh);
                for (int ni = 0; ni < nneigh; ++ni) {
                    const std::int64_t viz_idx = neigh[ni];

                    const int vv = get_site(viz_idx);
                    if (vv >= 0) continue;

                    const bool same_color = (num_colors == 1) || (vv == -(cor_idx + 2));
                    const bool no_color   = (vv == -1);
                    if (!same_color && !no_color) continue;

                    front_candidates.add(viz_idx, FrontCandidate{idx, cor_idx});
                }
            }

            for (std::size_t slot = 0; slot < front_candidates.touched_targets.size(); ++slot) {
                const std::int64_t viz = front_candidates.touched_targets[slot];
                const int n_cand = static_cast<int>(front_candidates.counts[slot]);
                if (n_cand <= 0) continue;

                const int pick = rng.uniform_int(0, n_cand - 1);
                const FrontCandidate chosen = front_candidates.candidate(slot, pick);
                const int cor_idx = chosen.color_idx;

                if (!rng.bernoulli_thresh(p_thresh[static_cast<std::size_t>(cor_idx)])) {
                    set_site(viz, 0);
                    activation_code[static_cast<std::size_t>(viz)] =
                        static_cast<NetworkPattern::state_t>(0);
                    continue;
                }

                const int new_val = color_to_active_value(num_colors, cor_idx);
                set_site(viz, new_val);
                activation_code[static_cast<std::size_t>(viz)] =
                    static_cast<NetworkPattern::state_t>(color_mul[cor_idx] + t);
                next_frontier.push_back(viz);
                ++N_current[cor_idx];
                record_height_activation(cor_idx, viz);

                const int h = grid.grow_coord(viz);
                if (h > max_heights[cor_idx]) {
                    max_heights[cor_idx] = h;
                }

                if (stop_config.stop_at_percolation &&
                    !percolated[cor_idx] && h >= percolation_height) {
                    percolated[cor_idx] = true;
                    percolation_rank[cor_idx] = ++order_ctr;
                    z_max_at_perc[cor_idx] = max_heights[cor_idx];
                }

                edge_pairs.emplace_back(chosen.activator,
                                        static_cast<std::uint64_t>(viz));
                edge_pairs.emplace_back(static_cast<std::uint64_t>(viz),
                                        chosen.activator);
            }
        } else {
            // Same activation logic used by create_network for bond/SOP.
            // All accepted bonds from the current front are collected before
            // any target site is activated, removing for-loop order bias.
            NeighborBond neigh[6];

            for (const std::int64_t idx : frontier) {
                const int a_val = get_site(idx);
                if (a_val <= 0) continue;

                const int cor_idx = value_to_color_index(num_colors, a_val);
                if (cor_idx < 0 || cor_idx >= num_colors) continue;
                if (finished[cor_idx]) continue;

                const int nneigh = stop_config.dynamic_height
                    ? collect_neighbor_bonds_dynamic(grid, idx, neigh)
                    : collect_neighbor_bonds(grid, idx, neigh);
                for (int ni = 0; ni < nneigh; ++ni) {
                    const std::int64_t viz_idx = neigh[ni].idx;
                    const std::uint64_t edge_bit = neigh[ni].edge_bit;

                    const int vv = get_site(viz_idx);

                    if (vv == 0) {
                        continue;
                    }

                    if (vv > 0) {
                        const int neigh_color_idx = value_to_color_index(num_colors, vv);
                        if (neigh_color_idx != cor_idx) continue;

                        if (!mark_tested_bond(edge_bit)) continue;

                        if (rng.bernoulli_thresh(p_thresh[static_cast<std::size_t>(cor_idx)])) {
                            edge_pairs.emplace_back(static_cast<std::uint64_t>(idx),
                                                    static_cast<std::uint64_t>(viz_idx));
                            edge_pairs.emplace_back(static_cast<std::uint64_t>(viz_idx),
                                                    static_cast<std::uint64_t>(idx));
                        }
                        continue;
                    }

                    const bool same_color = (num_colors == 1) || (vv == -(cor_idx + 2));
                    const bool no_color   = (vv == -1);
                    if (!same_color && !no_color) continue;

                    if (!mark_tested_bond(edge_bit)) continue;

                    if (rng.bernoulli_thresh(p_thresh[static_cast<std::size_t>(cor_idx)])) {
                        front_candidates.add(viz_idx, FrontCandidate{idx, cor_idx, edge_bit});
                    }
                }
            }

            for (std::size_t slot = 0; slot < front_candidates.touched_targets.size(); ++slot) {
                const std::int64_t viz = front_candidates.touched_targets[slot];
                const int n_cand = static_cast<int>(front_candidates.counts[slot]);
                if (n_cand <= 0) continue;

                const int target_before = get_site(viz);
                const bool target_without_species = (num_colors > 1 && target_before == -1);

                int cor_idx = -1;
                std::int64_t chosen_u = -1;

                if (target_without_species) {
                    const int pick = rng.uniform_int(0, n_cand - 1);
                    const FrontCandidate chosen = front_candidates.candidate(slot, pick);
                    cor_idx = chosen.color_idx;
                    chosen_u = static_cast<std::int64_t>(chosen.activator);
                } else {
                    cor_idx = (num_colors == 1)
                        ? 0
                        : value_to_color_index(num_colors, target_before);

                    if (cor_idx < 0 || cor_idx >= num_colors) {
                        continue;
                    }

                    int same_color_count = 0;
                    for (int i = 0; i < n_cand; ++i) {
                        if (front_candidates.candidate(slot, i).color_idx == cor_idx) {
                            ++same_color_count;
                        }
                    }
                    if (same_color_count <= 0) continue;

                    const int parent_pick = rng.uniform_int(0, same_color_count - 1);
                    int seen = 0;
                    for (int i = 0; i < n_cand; ++i) {
                        const FrontCandidate fc = front_candidates.candidate(slot, i);
                        if (fc.color_idx != cor_idx) continue;
                        if (seen == parent_pick) {
                            chosen_u = static_cast<std::int64_t>(fc.activator);
                            break;
                        }
                        ++seen;
                    }
                }

                if (chosen_u < 0 || cor_idx < 0 || cor_idx >= num_colors) {
                    continue;
                }

                const int new_val = color_to_active_value(num_colors, cor_idx);
                set_site(viz, new_val);
                activation_code[static_cast<std::size_t>(viz)] =
                    static_cast<NetworkPattern::state_t>(color_mul[cor_idx] + t);
                next_frontier.push_back(viz);
                ++N_current[cor_idx];
                record_height_activation(cor_idx, viz);

                const int h = grid.grow_coord(viz);
                if (h > max_heights[cor_idx]) {
                    max_heights[cor_idx] = h;
                }

                if (stop_config.stop_at_percolation &&
                    !percolated[cor_idx] && h >= percolation_height) {
                    percolated[cor_idx] = true;
                    percolation_rank[cor_idx] = ++order_ctr;
                    z_max_at_perc[cor_idx] = max_heights[cor_idx];
                }

                for (int i = 0; i < n_cand; ++i) {
                    const FrontCandidate fc = front_candidates.candidate(slot, i);
                    if (fc.color_idx != cor_idx) continue;
                    edge_pairs.emplace_back(fc.activator,
                                            static_cast<std::uint64_t>(viz));
                    edge_pairs.emplace_back(static_cast<std::uint64_t>(viz),
                                            fc.activator);
                }
            }
        }

        for (int c = 0; c < num_colors; ++c) {
            f_current[c] = static_cast<double>(N_current[c]) / norm_factor;
        }

        if (t < 10 || t % progress_interval == 0) {
            std::cout << "[" << type_percolation << "] t=" << t
                      << ", frontier=" << next_frontier.size();
            for (int c = 0; c < num_colors; ++c) {
                std::cout
                    << ", p" << (c + 1) << "=" << p_curr[c]
                    << ", f" << (c + 1) << "=" << f_current[c]
                    << ", h" << (c + 1) << "=" << max_heights[c]
                    << "/" << grid.grow_top_coord();
            }
            std::cout << '\n';
        }

        commit_step(t, p_curr, f_current);

        for (int c = 0; c < num_colors; ++c) {
            if (f_current[c] <= 0.0) {
                if (!percolated[c]) {
                    died[c] = true;
                }
                finished[c] = true;
            }
        }

        bool all_dead = true;
        bool all_percolated = true;
        bool any_dead = false;
        bool any_percolated = false;
        bool all_terminal = true;
        bool all_finished = true;

        for (int c = 0; c < num_colors; ++c) {
            if (!finished[c]) {
                all_finished = false;
            }

            if (!died[c]) {
                all_dead = false;
            } else {
                any_dead = true;
            }

            if (!percolated[c]) {
                all_percolated = false;
            } else {
                any_percolated = true;
            }

            if (!(stop_config.stop_at_percolation && percolated[c]) && !died[c]) {
                all_terminal = false;
            }
        }

        const bool stop_all_dead = all_dead || all_finished;
        const bool stop_all_percolated =
            stop_config.stop_at_percolation && all_percolated;
        const bool stop_partial_percolation =
            stop_config.stop_at_percolation &&
            all_terminal && any_percolated && any_dead;

        bool stop_equilibrated = false;
        if (stop_config.stop_at_equilibrium) {
            bool any_running = false;
            bool all_running_equilibrated = true;
            constexpr int teq_window_block = 10;
            const double teq_rel_tol = growth_test_effective_rel_tol(
                stop_config.equilibrium_rel_tol, num_colors);
            const int teq_min_stable_steps =
                growth_test_global_min_stable_steps(
                    stop_config.equilibrium_consecutive_steps,
                    teq_window_block);
            const int teq_validation_window_steps =
                growth_test_global_validation_window_steps(
                    stop_config.post_equilibrium_extra_steps,
                    teq_window_block);
            for (int c = 0; c < num_colors; ++c) {
                if (finished[c]) continue;
                any_running = true;

                if (!species_equilibrated[static_cast<std::size_t>(c)] &&
                    t % teq_window_block == 0) {
                    const bool use_front_fraction_teq = (std::abs(c_value) <= 1e-12);
                    const auto& series_to_check = use_front_fraction_teq
                        ? f_series[static_cast<std::size_t>(c)]
                        : p_series[static_cast<std::size_t>(c)];
                    const bool reached_global_height = use_front_fraction_teq
                        ? true
                        : (stop_config.hard_max_steps > 0 ||
                           !stop_config.dynamic_height ||
                           max_heights[static_cast<std::size_t>(c)] >= lenght_network);
                    const double t_eq_candidate = reached_global_height
                        ? estimate_t_eq_from_series(
                            t_list,
                            series_to_check,
                            15,
                            teq_window_block,
                            teq_min_stable_steps,
                            teq_rel_tol,
                            stop_config.equilibrium_abs_tol,
                            1.0e-5,
                            false,
                            0.0,
                            teq_validation_window_steps,
                            0u)
                        : std::numeric_limits<double>::quiet_NaN();
                    if (std::isfinite(t_eq_candidate)) {
                        species_equilibrated[static_cast<std::size_t>(c)] = true;
                        t_eq_online_by_species[static_cast<std::size_t>(c)] =
                            t_eq_candidate;
                        z_stat_by_species[static_cast<std::size_t>(c)] =
                            max_heights[static_cast<std::size_t>(c)];
                        equilibrium_detection_time_by_species[static_cast<std::size_t>(c)] = t;
                        post_equilibrium_sampling_stop_height_by_species[static_cast<std::size_t>(c)] =
                            z_stat_by_species[static_cast<std::size_t>(c)] +
                            post_equilibrium_sampling_height_increment;
                        post_equilibrium_stop_height_by_species[static_cast<std::size_t>(c)] =
                            z_stat_by_species[static_cast<std::size_t>(c)] +
                            post_equilibrium_height_increment;
                        next_surface_sample_time_by_species[static_cast<std::size_t>(c)] =
                            t + surface_deltaT;
                    }
                }

                if (!species_equilibrated[static_cast<std::size_t>(c)]) {
                    all_running_equilibrated = false;
                    continue;
                }

                const int next_surface_t =
                    next_surface_sample_time_by_species[static_cast<std::size_t>(c)];
                const int sampling_stop_height =
                    post_equilibrium_sampling_stop_height_by_species[static_cast<std::size_t>(c)];
                const bool reached_sampling_height =
                    sampling_stop_height >= 0 &&
                    max_heights[static_cast<std::size_t>(c)] >= sampling_stop_height;
                const bool should_sample_surface =
                    stop_config.save_surface_observables &&
                    !surface_sampling_finished_by_species[static_cast<std::size_t>(c)] &&
                    next_surface_t >= 0 &&
                    (t >= next_surface_t || reached_sampling_height);
                if (should_sample_surface) {
                    const int analysis_bottom =
                        z_stat_by_species[static_cast<std::size_t>(c)];
                    const int analysis_top = sampling_stop_height;
                    const int sample_top = std::min(
                        max_heights[static_cast<std::size_t>(c)],
                        analysis_top);
                    std::vector<int> current_surface_heights =
                        compute_upper_surface_heights(
                            grid,
                            num_colors,
                            c,
                            site_state,
                            analysis_bottom,
                            sample_top);
                    std::vector<int>& previous_surface_heights =
                        previous_surface_heights_by_species[static_cast<std::size_t>(c)];
                    if (!previous_surface_heights.empty()) {
                        volume_sur_by_species[static_cast<std::size_t>(c)].push_back(
                            compute_volume_fraction_between_upper_surfaces(
                                grid,
                                num_colors,
                                c,
                                site_state,
                                previous_surface_heights,
                                current_surface_heights,
                                analysis_bottom,
                                analysis_top));
                        t_volume_sur_by_species[static_cast<std::size_t>(c)].push_back(
                            static_cast<int>(
                                t_volume_sur_by_species[static_cast<std::size_t>(c)].size()) + 1);
                    }

                    t_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        static_cast<int>(
                            t_sur_by_species[static_cast<std::size_t>(c)].size()) + 1);
                    w_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        compute_surface_width(current_surface_heights));
                    grad_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        compute_surface_gradient(grid, current_surface_heights));
                    h_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        current_surface_heights);
                    const double f_sur_value =
                        compute_upper_surface_fraction(
                            grid,
                            num_colors,
                            c,
                            site_state,
                            sample_top,
                            analysis_bottom);
                    f_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        f_sur_value);
                    S_sur_by_species[static_cast<std::size_t>(c)].push_back(
                        f_sur_value * compute_lateral_area(grid));
                    if (reached_sampling_height) {
                        surface_sampling_finished_by_species[static_cast<std::size_t>(c)] = true;
                        next_surface_sample_time_by_species[static_cast<std::size_t>(c)] = -1;
                    } else {
                        next_surface_sample_time_by_species[static_cast<std::size_t>(c)] =
                            t + surface_deltaT;
                    }
                    previous_surface_heights = std::move(current_surface_heights);
                }
            }
            if (stop_config.hard_max_steps <= 0 &&
                any_running && all_running_equilibrated) {
                bool all_reached_post_equilibrium_height = true;
                for (int c = 0; c < num_colors; ++c) {
                    if (finished[c]) continue;
                    const int target_height =
                        post_equilibrium_stop_height_by_species[static_cast<std::size_t>(c)];
                    if (target_height < 0 ||
                        max_heights[static_cast<std::size_t>(c)] < target_height) {
                        all_reached_post_equilibrium_height = false;
                        break;
                    }
                }
                stop_equilibrated =
                    all_reached_post_equilibrium_height &&
                    t % teq_window_block == 0;
            }
        }

        const bool stop_hard_limit =
            (stop_config.stop_at_equilibrium || stop_config.hard_max_steps > 0) &&
            (t >= hard_max_steps);
        bool stop_stationary_dynamics = false;

        if (stop_all_dead || stop_all_percolated ||
            stop_partial_percolation || stop_equilibrated ||
            stop_stationary_dynamics || stop_hard_limit) {
            growth_test_stop_time = t;
            if (stop_all_dead) {
                growth_test_stop_reason = all_dead ? "all_dead" : "all_finished";
            } else if (stop_all_percolated) {
                growth_test_stop_reason = "all_percolated";
            } else if (stop_partial_percolation) {
                growth_test_stop_reason = "partial_percolation";
            } else if (stop_equilibrated) {
                growth_test_stop_reason = "post_equilibrium_height_reached";
            } else if (stop_stationary_dynamics) {
                growth_test_stop_reason = "stationary_dynamics";
            } else if (stop_hard_limit) {
                growth_test_stop_reason = "hard_max_steps";
            }
            if (calculate_detailed_properties) {
                finalize_global_metrics();
            } else {
                finalize_time_series_only();
            }
            break;
        }

        std::fill(p_next.begin(), p_next.end(), 0.0);
        for (int c = 0; c < num_colors; ++c) {
            p_next[c] = finished[c]
                ? p_curr[c]
                : generate_p(
                    type_f_T, p_curr[c], t, f_current[c],
                    c_value, f_T, a, alpha,
                    stop_config.feedback_control_rule);
        }

        frontier.swap(next_frontier);
        p_curr.swap(p_next);
    }

    for (int c = 0; c < num_colors; ++c) {
        if (!died[static_cast<std::size_t>(c)] &&
            !species_equilibrated[static_cast<std::size_t>(c)]) {
            const bool use_front_fraction_teq = (std::abs(c_value) <= 1e-12);
            const auto& series_to_check = use_front_fraction_teq
                ? f_series[static_cast<std::size_t>(c)]
                : p_series[static_cast<std::size_t>(c)];
            const bool allow_fallback_teq =
                (stop_config.hard_max_steps > 0) ||
                use_front_fraction_teq ||
                (!stop_config.dynamic_height ||
                 max_heights[static_cast<std::size_t>(c)] >= lenght_network);
            if (allow_fallback_teq) {
                constexpr int teq_window_block = 10;
                const double teq_rel_tol = growth_test_effective_rel_tol(
                    stop_config.equilibrium_rel_tol, num_colors);
                const int teq_min_stable_steps =
                    growth_test_global_min_stable_steps(
                        stop_config.equilibrium_consecutive_steps,
                        teq_window_block);
                int teq_validation_window_steps =
                    growth_test_global_validation_window_steps(
                        stop_config.post_equilibrium_extra_steps,
                        teq_window_block);
                const int available_steps = static_cast<int>(t_list.size());
                if (available_steps > 0 &&
                    available_steps < 2 * teq_validation_window_steps) {
                    teq_validation_window_steps =
                        std::max(3 * teq_window_block, available_steps / 2);
                }
                const double t_eq_candidate = estimate_t_eq_from_series(
                    t_list,
                    series_to_check,
                    15,
                    teq_window_block,
                    teq_min_stable_steps,
                    teq_rel_tol,
                    stop_config.equilibrium_abs_tol,
                    1.0e-5,
                    false,
                    0.0,
                    teq_validation_window_steps,
                    0u);
                if (std::isfinite(t_eq_candidate)) {
                    species_equilibrated[static_cast<std::size_t>(c)] = true;
                    t_eq_online_by_species[static_cast<std::size_t>(c)] = t_eq_candidate;
                    z_stat_by_species[static_cast<std::size_t>(c)] =
                        max_heights[static_cast<std::size_t>(c)];
                }
            }
        }
    }

    ts_out.num_colors = num_colors;
    ts_out.p_t = std::move(p_series);
    ts_out.f_t = std::move(f_series);
    ts_out.y_mean_t = std::move(y_mean_series);
    ts_out.y_width_t = std::move(y_width_series);
    ts_out.y_max_t = std::move(y_max_series);
    ts_out.y_front_mean_t = std::move(y_front_mean_series);
    ts_out.y_front_width_t = std::move(y_front_width_series);
    ts_out.y_front_count_t = std::move(y_front_count_series);
    ts_out.t   = std::move(t_list);

    if (!global_metrics_finalized) {
        if (calculate_detailed_properties) {
            finalize_global_metrics();
        } else {
            finalize_time_series_only();
        }
    }

    if (stop_config.stop_at_equilibrium && !stop_config.stop_at_percolation) {
        ps_out.t_eq_by_species = t_eq_online_by_species;
        for (int c = 0; c < num_colors; ++c) {
            if (died[static_cast<std::size_t>(c)] ||
                !species_equilibrated[static_cast<std::size_t>(c)]) {
                ps_out.t_eq_by_species[static_cast<std::size_t>(c)] =
                    std::numeric_limits<double>::quiet_NaN();
                ps_out.z_stat_by_species[static_cast<std::size_t>(c)] = -1;
            }
        }
        ts_out.t_eq = any_value_finite(ps_out.t_eq_by_species)
            ? mean_finite_values(ps_out.t_eq_by_species)
            : std::numeric_limits<double>::quiet_NaN();
    } else {
        ps_out.t_eq_by_species.clear();
        ts_out.t_eq = estimate_t_eq_from_timeseries(
            ts_out,
            15,      // window_roll
            10,      // window_block
            15,      // min stable steps
            2.5e-2,  // relative block-change tolerance
            1.0e-6,  // absolute block-change tolerance
            1.0e-5   // |s_prime| threshold
        );
    }
    ps_out.t_eq = ts_out.t_eq;

    if (stop_config.stop_at_equilibrium && !stop_config.stop_at_percolation) {
        set_species_order_from_t_eq(
            ps_out,
            ps_out.t_eq_by_species,
            growth_test_stop_reason == "hard_max_steps");
    }

    if (stop_config.stop_at_equilibrium && stop_config.save_surface_observables) {
        ps_out.f_sur_by_species = std::move(f_sur_by_species);
        ps_out.t_sur_by_species = std::move(t_sur_by_species);
        ps_out.volume_sur_by_species = std::move(volume_sur_by_species);
        ps_out.t_volume_sur_by_species = std::move(t_volume_sur_by_species);
        ps_out.h_sur_by_species = std::move(h_sur_by_species);
        ps_out.w_sur_by_species = std::move(w_sur_by_species);
        ps_out.grad_sur_by_species = std::move(grad_sur_by_species);
        ps_out.M_L_by_species.assign(
            static_cast<std::size_t>(num_colors),
            std::numeric_limits<double>::quiet_NaN());
        ps_out.M_cluster_sizes_by_species.assign(
            static_cast<std::size_t>(num_colors),
            std::vector<std::int64_t>{});
        for (int c = 0; c < num_colors; ++c) {
            const int z_stat = z_stat_by_species[static_cast<std::size_t>(c)];
            if (z_stat >= 0) {
                const int analysis_top = z_stat + post_equilibrium_sampling_height_increment;
                const int analysis_bottom = z_stat;
                SlabClusterMassResult cluster_masses =
                    compute_slab_cluster_masses(
                        grid,
                        num_colors,
                        c,
                        site_state,
                        analysis_bottom,
                        analysis_top);
                ps_out.M_L_by_species[static_cast<std::size_t>(c)] =
                    cluster_masses.largest_spanning_mass;
                ps_out.M_cluster_sizes_by_species[static_cast<std::size_t>(c)] =
                    std::move(cluster_masses.cluster_sizes);
            }
        }
        ps_out.S_sur_by_species = std::move(S_sur_by_species);
        ps_out.surface_deltaT = surface_deltaT;
        ps_out.surface_observables_enabled = true;
    } else {
        ps_out.f_sur_by_species.clear();
        ps_out.t_sur_by_species.clear();
        ps_out.volume_sur_by_species.clear();
        ps_out.t_volume_sur_by_species.clear();
        ps_out.h_sur_by_species.clear();
        ps_out.w_sur_by_species.clear();
        ps_out.grad_sur_by_species.clear();
        ps_out.S_sur_by_species.clear();
        ps_out.M_L_by_species.clear();
        ps_out.M_cluster_sizes_by_species.clear();
        ps_out.surface_deltaT = -1;
        ps_out.surface_observables_enabled = false;
    }

    if (calculate_detailed_properties) {
        if (!std::isfinite(ps_out.t_eq)) {
            for (int c = 0; c < num_colors; ++c) {
                ps_out.sp_lin_preteq[c] = -1;
                ps_out.sp_path_lin_preteq[c].clear();
                ps_out.sp_lin_posteq[c] = -1;
                ps_out.sp_path_lin_posteq[c].clear();
                ps_out.M_size_preteq[c] = 0;
                ps_out.M_size_posteq[c] = 0;
            }
        } else {
        if (stop_config.stop_at_equilibrium && !stop_config.stop_at_percolation) {
            ps_out.M_size_at_perc.clear();
            for (const int color_1b : ps_out.color_percolation) {
                const int c = color_1b - 1;
                if (c < 0 || c >= static_cast<int>(largest_comp_cache.size())) {
                    ps_out.M_size_at_perc.push_back(-1);
                    continue;
                }
                ps_out.M_size_at_perc.push_back(largest_comp_cache[c].size);
            }
        }

        OpenBondGraph open_bond_graph_for_splits;
        if (!is_node) {
            open_bond_graph_for_splits.build(grid.total_size, edge_pairs);
        }

        for (int c = 0; c < num_colors; ++c) {
            if (ps_out.sp_len[c] < 0 || ps_out.sp_path_lin[c].empty()) {
                ps_out.sp_lin_preteq[c] = -1;
                ps_out.sp_path_lin_preteq[c].clear();
                ps_out.sp_lin_posteq[c] = -1;
                ps_out.sp_path_lin_posteq[c].clear();
                ps_out.M_size_preteq[c] = 0;
                ps_out.M_size_posteq[c] = 0;
                continue;
            }

            // ------------------------------------------------------------
            // Decomposição temporal do shortest path global
            // ------------------------------------------------------------
            int sp_pre = 0;
            int sp_post = 0;

            ps_out.sp_path_lin_preteq[c].clear();
            ps_out.sp_path_lin_posteq[c].clear();

            const std::vector<std::int64_t>& path = ps_out.sp_path_lin[c];
            if (!path.empty()) {
                // mantém o nó inicial da base em ambos os caminhos, se você quiser
                // preservar a referência completa do caminho original
                ps_out.sp_path_lin_preteq[c].push_back(path.front());
                ps_out.sp_path_lin_posteq[c].push_back(path.front());
            }

            for (std::size_t k = 1; k < path.size(); ++k) {
                const std::int64_t idx = path[k];

                int t_site = -1;
                const bool ok = is_active_color_site_encoded(
                    activation_code, idx, c, SPECIES_FACTOR, &t_site);

                if (!ok) {
                    throw std::runtime_error(
                        "animate_network: shortest path contém nó inválido no encoded");
                }

                if (t_site <= ps_out.t_eq) {
                    ++sp_pre;
                    ps_out.sp_path_lin_preteq[c].push_back(idx);
                } else {
                    ++sp_post;
                    ps_out.sp_path_lin_posteq[c].push_back(idx);
                }
            }

            ps_out.sp_lin_preteq[c] = sp_pre;
            ps_out.sp_lin_posteq[c] = sp_post;

            // ------------------------------------------------------------
            // Decomposição temporal do maior componente global
            // ------------------------------------------------------------
            const TimeSplit comp_split = is_node
                ? count_component_time_split_single_color(largest_comp_cache[c].seed, c)
                : count_open_component_time_split_single_color(
                    largest_comp_cache[c].seed, c, open_bond_graph_for_splits);

            ps_out.M_size_preteq[c] = comp_split.pre;
            ps_out.M_size_posteq[c] = comp_split.post;
        }
        }
    }

    ps_out.rho.clear();
    for (int i = 0; i < num_colors; ++i) {
        if (i < static_cast<int>(rho.size())) {
            ps_out.rho.push_back(rho[i]);
        }
    }
    ps_out.feedback_control_param = c_value;

    if (stop_config.stop_at_equilibrium) {
        if (stop_config.stop_at_percolation) {
            ps_out.z_max_at_perc = std::move(z_max_at_perc);
        } else {
            ps_out.z_max_at_perc.clear();
        }
        ps_out.z_max_final = max_heights;
        ps_out.z_stat_by_species = z_stat_by_species;
        ps_out.species_final_status.assign(
            static_cast<std::size_t>(num_colors), 0);
        for (int c = 0; c < num_colors; ++c) {
            if (species_equilibrated[static_cast<std::size_t>(c)]) {
                ps_out.species_final_status[static_cast<std::size_t>(c)] = 1;
            } else if (died[static_cast<std::size_t>(c)]) {
                ps_out.species_final_status[static_cast<std::size_t>(c)] = -1;
            }
        }
        ps_out.growth_test_stop_reason = growth_test_stop_reason;
        ps_out.growth_test_stop_time = growth_test_stop_time;
        ps_out.configured_hard_max_steps =
            (stop_config.hard_max_steps > 0) ? hard_max_steps : 0;
        ps_out.equilibrium_consecutive_steps =
            stop_config.equilibrium_consecutive_steps;
        ps_out.dynamics_window_steps = stop_config.dynamics_window_steps;
        ps_out.post_equilibrium_extra_steps =
            stop_config.post_equilibrium_extra_steps;
        ps_out.dynamic_min_stop_height = dynamic_min_stop_height;
        ps_out.dynamic_max_stop_height = dynamic_max_stop_height;
        ps_out.equilibrium_rel_tol = stop_config.equilibrium_rel_tol;
        ps_out.equilibrium_abs_tol = stop_config.equilibrium_abs_tol;
    } else {
        ps_out.z_max_at_perc.clear();
        ps_out.z_max_final.clear();
        ps_out.z_stat_by_species.clear();
        ps_out.species_final_status.clear();
        ps_out.growth_test_stop_reason.clear();
        ps_out.growth_test_stop_time = -1;
        ps_out.configured_hard_max_steps = -1;
        ps_out.equilibrium_consecutive_steps = -1;
        ps_out.dynamics_window_steps = -1;
        ps_out.post_equilibrium_extra_steps = -1;
        ps_out.dynamic_min_stop_height = -1;
        ps_out.dynamic_max_stop_height = -1;
        ps_out.equilibrium_rel_tol = std::numeric_limits<double>::quiet_NaN();
        ps_out.equilibrium_abs_tol = std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<std::int8_t>().swap(site_state);
    std::vector<std::int64_t>().swap(frontier);
    std::vector<std::int64_t>().swap(next_frontier);
    std::vector<ComponentSummary>().swap(largest_comp_cache);
    SparseFrontCandidates empty_front_candidates;
    std::swap(front_candidates, empty_front_candidates);

    const std::vector<int> final_shape = (dim == 2)
        ? std::vector<int>{grid.SX, grid.SY}
        : std::vector<int>{grid.SX, grid.SY, grid.SZ};
    NetworkPattern net_animation(dim, final_shape, num_colors, rho, false);
    net_animation.data = std::move(activation_code);
    net_animation.edge_pairs = std::move(edge_pairs);
    return net_animation;
}  

NetworkPattern network::filter_percolating_clusters_from_encoded(
    const NetworkPattern& encoded_net) const
{
    if (encoded_net.dim != 2 && encoded_net.dim != 3) {
        throw std::invalid_argument(
            "[filter_percolating_clusters_from_encoded] dim deve ser 2 ou 3");
    }

    if (static_cast<int>(encoded_net.shape.size()) != encoded_net.dim) {
        throw std::invalid_argument(
            "[filter_percolating_clusters_from_encoded] shape incompatível com dim");
    }

    const int L = encoded_net.shape[0];
    if (L <= 0) {
        throw std::invalid_argument(
            "[filter_percolating_clusters_from_encoded] L inválido");
    }

    if (encoded_net.dim == 2) {
        if (encoded_net.shape[1] != L) {
            throw std::invalid_argument(
                "[filter_percolating_clusters_from_encoded] rede 2D deve ter shape {L,L}");
        }
    } else {
        if (encoded_net.shape[1] != L || encoded_net.shape[2] != L) {
            throw std::invalid_argument(
                "[filter_percolating_clusters_from_encoded] rede 3D deve ter shape {L,L,L}");
        }
    }

    const GridRegular grid(encoded_net.dim, L);

    if (static_cast<std::int64_t>(encoded_net.data.size()) != grid.total_size) {
        throw std::runtime_error(
            "[filter_percolating_clusters_from_encoded] tamanho de data inconsistente com shape");
    }

    NetworkPattern out(encoded_net.dim, encoded_net.shape,
                       encoded_net.num_colors, encoded_net.rho);
    out.seed = encoded_net.seed;
    std::fill(out.data.begin(), out.data.end(), static_cast<NetworkPattern::state_t>(-1));

    const int num_colors = encoded_net.num_colors;
    const int top_coord = (encoded_net.dim == 2) ? (grid.SY - 1) : (grid.SZ - 1);

    auto color_idx_from_encoded = [&](const std::int64_t idx) -> int
    {
        const long long code =
            static_cast<long long>(encoded_net.data[static_cast<std::size_t>(idx)]);

        const DecodedValue dv = decode_animation_value(code, ANIMATION_SPECIES_FACTOR);
        if (dv.never_activated || dv.blocked) return -1;
        if (dv.color_idx < 0 || dv.color_idx >= num_colors) return -1;
        return dv.color_idx;
    };

    std::vector<char> visited(static_cast<std::size_t>(grid.total_size), 0);
    std::vector<std::int64_t> stack;
    std::vector<std::int64_t> component;

    for (std::int64_t start = 0; start < grid.total_size; ++start) {
        if (visited[static_cast<std::size_t>(start)]) continue;

        const int color_idx = color_idx_from_encoded(start);
        if (color_idx < 0) continue;

        bool touches_base = false;
        bool touches_top = false;

        stack.clear();
        component.clear();

        stack.push_back(start);
        visited[static_cast<std::size_t>(start)] = 1;

        while (!stack.empty()) {
            const std::int64_t u = stack.back();
            stack.pop_back();

            component.push_back(u);

            const int h = grid.grow_coord(u);
            if (h == 0) touches_base = true;
            if (h == top_coord) touches_top = true;

            grid.for_each_neighbor(u, [&](const std::int64_t v) {
                if (v < 0) return;
                if (visited[static_cast<std::size_t>(v)]) return;
                if (color_idx_from_encoded(v) != color_idx) return;

                visited[static_cast<std::size_t>(v)] = 1;
                stack.push_back(v);
            });
        }

        if (!touches_base || !touches_top) {
            continue;
        }

        for (const std::int64_t idx : component) {
            out.data[static_cast<std::size_t>(idx)] =
                encoded_net.data[static_cast<std::size_t>(idx)];
        }
    }

    out.edge_pairs.reserve(encoded_net.edge_pairs.size());
    for (const auto& edge : encoded_net.edge_pairs) {
        const std::size_t u = static_cast<std::size_t>(edge.first);
        const std::size_t v = static_cast<std::size_t>(edge.second);
        if (u >= out.data.size() || v >= out.data.size()) continue;
        if (out.data[u] <= 0 || out.data[v] <= 0) continue;
        out.edge_pairs.push_back(edge);
    }

    return out;
}

// NetworkPattern network::create_shortest_paths_map(const NetworkPattern& net,
//                                                   const PercolationSeries& ps_out)
// {
//     NetworkPattern sp_net(net.dim, net.shape, net.num_colors, net.rho);

//     if (sp_net.data.size() != net.data.size()) {
//         throw std::runtime_error("[create_shortest_paths_map] tamanho de data inconsistente");
//     }

//     std::fill(sp_net.data.begin(), sp_net.data.end(), 0);

//     const int num_colors = net.num_colors;
//     if (static_cast<int>(ps_out.sp_path_lin.size()) < num_colors ||
//         static_cast<int>(ps_out.sp_len.size())      < num_colors) {
//         throw std::runtime_error("[create_shortest_paths_map] PercolationSeries inconsistente");
//     }

//     const std::size_t N = sp_net.data.size();

//     for (int c = 0; c < num_colors; ++c) {
//         if (ps_out.sp_len[c] <= 0) continue;

//         const std::vector<int>& path = ps_out.sp_path_lin[c];
//         if (path.empty()) continue;

//         const int color_label = (num_colors == 1 ? 1 : (c + 2));

//         for (int idx : path) {
//             if (idx < 0 || static_cast<std::size_t>(idx) >= N) {
//                 continue;
//             }
//             sp_net.data[idx] = color_label;
//         }
//     }

//     return sp_net;
// }
