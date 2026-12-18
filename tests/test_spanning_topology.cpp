// Compile with -std=c++17 -O2 -Isrc tests/test_spanning_topology.cpp src/write_save.cpp ...
// Includes src/network.cpp directly to unit-test internal SlidingSlabGrid + compute_slab_stabilized.
#include "../src/network.cpp"
#include "write_save.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

int main(int argc, char** argv) {
    constexpr int L = 32;
    constexpr int bottom = 7;
    constexpr int top = bottom + L - 1;

    RawFractionsSeries output;
    output.L = L;
    output.dim = 2;
    output.num_colors = 1;
    output.collected_samples = 0;

    // 1. Single-species tests in 2D and 3D, node and bond modes + dynamic discard_below.
    for (int dim : {2, 3}) {
        for (bool is_node : {true, false}) {
            SlidingSlabGrid grid(dim, L, is_node);

            // Populate dummy discarded history layers [0, bottom - 1] and free them dynamically.
            for (int h = 0; h < bottom; ++h) {
                grid.set_site(h, grid.lat_index(0, 0), 1);
            }
            grid.discard_below(bottom, true);
            assert(grid.min_retained_h == bottom);
            assert(grid.get_site(bottom - 1, grid.lat_index(0, 0)) == 0);

            auto add_site = [&](int x, int y_lat, int h, int val = 1) {
                grid.set_site(h, grid.lat_index(x, (dim == 3) ? y_lat : 0), val);
            };
            auto connect_all_monochromatic = [&]() {
                if (is_node) return;
                for (int h = bottom; h <= top; ++h) {
                    for (std::size_t lat = 0; lat < grid.layer_sites; ++lat) {
                        const int v = grid.get_site(h, lat);
                        if (v <= 0) continue;
                        int x = 0, y_lat = 0;
                        grid.decode_lat(lat, x, y_lat);
                        const std::size_t lxp = grid.lat_index((x + 1) % L, y_lat);
                        if (grid.get_site(h, lxp) == v) grid.set_open_bond_dir(h, lat, 0);
                        if (dim == 3) {
                            const std::size_t lyp = grid.lat_index(x, (y_lat + 1) % L);
                            if (grid.get_site(h, lyp) == v) grid.set_open_bond_dir(h, lat, 1);
                        }
                        if (h < top && grid.get_site(h + 1, lat) == v) {
                            grid.set_open_bond_dir(h, lat, 2);
                        }
                    }
                }
            };

            // Two separate vertical spanning clusters:
            // - Cluster A at x=8 (plus (9,0,bottom)) -> mass L + 1 = 33
            // - Cluster B at x=0 -> mass L = 32
            for (int h = bottom; h <= top; ++h) {
                add_site(0, 0, h, 1);
                add_site(8, 0, h, 1);
            }
            add_site(9, 0, bottom, 1);

            // A much larger interior component touching neither bottom nor top -> MUST be excluded.
            for (int x = 15; x <= 20; ++x) {
                for (int h = bottom + 2; h <= top - 2; ++h) {
                    add_site(x, 0, h, 1);
                }
            }
            connect_all_monochromatic();

            auto res = compute_slab_stabilized(grid, 1, bottom, top, output.collected_samples++, 100);
            assert(res.num_spanning_clusters == 2);
            assert(res.largest_spanning_sites == L + 1);
            assert(res.largest_spanning_bonds == L);
            assert(res.largest_spanning_sp == L - 1);
            assert(res.largest_spanning_species == 1);
            assert(res.other_spanning_sites.size() == 1 && res.other_spanning_sites[0] == L);
            assert(res.other_spanning_bonds.size() == 1 && res.other_spanning_bonds[0] == L - 1);
            assert(res.other_spanning_sp.size() == 1 && res.other_spanning_sp[0] == L - 1);
            assert(res.largest_spanning_hull == L + 1);
            assert(res.largest_spanning_hull == res.largest_spanning_full_boundary);
            assert(res.other_spanning_hull.size() == 1 && res.other_spanning_hull[0] == L);
            assert(res.interspecies_contact_bonds == 0);
            assert(res.interspecies_contact_sites == 0);
            assert(res.spanning_interspecies_bonds == 0);
            assert(res.spanning_interspecies_sites == 0);
            assert(res.largest_spanning_interspecies_bonds == 0);
            assert(res.other_spanning_interspecies_bonds.size() == 1 &&
                   res.other_spanning_interspecies_bonds[0] == 0);

            // Box counting and sphere yardstick counts must be OFF for all sizes.
            const auto& clusters = res.fractal_counts.spanning_clusters;
            assert(clusters.size() == 2);
            assert(clusters[0].largest_component_sites == L + 1);
            assert(clusters[1].largest_component_sites == L);
            for (const auto& c : clusters) {
                assert(c.component_box_counts.empty());
                assert(c.minimum_path_yardstick.defined);
                assert(c.minimum_path_yardstick.path_length == L - 1);
                assert(c.minimum_path_yardstick.counts.empty());
                assert(c.anchor_z == bottom);
                assert(c.slab_top_z == top);
            }
            output.fractal_counts.push_back(res.fractal_counts);

            // Break every spanning path at the top -> 0 spanning clusters.
            SlidingSlabGrid broken_grid(dim, L, is_node);
            for (int h = bottom; h <= (is_node ? top - 1 : top); ++h) {
                broken_grid.set_site(h, broken_grid.lat_index(0, 0), 1);
                broken_grid.set_site(h, broken_grid.lat_index(8, 0), 1);
            }
            if (!is_node) {
                for (int h = bottom; h < top - 1; ++h) {
                    broken_grid.set_open_bond_dir(h, broken_grid.lat_index(0, 0), 2);
                    broken_grid.set_open_bond_dir(h, broken_grid.lat_index(8, 0), 2);
                }
            }
            auto broken_res = compute_slab_stabilized(
                broken_grid, 1, bottom, top, output.collected_samples++, 101);
            assert(broken_res.num_spanning_clusters == 0);
            assert(broken_res.largest_spanning_sites == 0);
            assert(broken_res.largest_spanning_sp == -1);
            assert(broken_res.fractal_counts.spanning_clusters.empty());
            output.fractal_counts.push_back(broken_res.fractal_counts);
        }
    }

    // 2. Site-based Exterior Hull vs Full Boundary check with a thick enclosed cavity:
    //    Build a 5x5 block in 2D (and 5x5x5 cube in 3D) around a 1-site enclosed cavity
    //    so inner-ring sites adjacent ONLY to the cavity belong to full_boundary_sites
    //    but NOT to exterior hull_sites!
    {
        SlidingSlabGrid hole_grid(2, L, true);
        for (int h = bottom; h <= top; ++h) {
            hole_grid.set_site(h, hole_grid.lat_index(5, 0), 1);
        }
        const int hc = bottom + 6;
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dh = -2; dh <= 2; ++dh) {
                if (dx == 0 && dh == 0) continue; // enclosed 1-site cavity at (8, hc)
                hole_grid.set_site(hc + dh, hole_grid.lat_index(8 + dx, 0), 1);
            }
        }
        // Connect column x=5 to 5x5 block (x=6..10)
        auto hole_res = compute_slab_stabilized(hole_grid, 1, bottom, top, 99, 200);
        assert(hole_res.num_spanning_clusters == 1);
        // The 4 inner sites (8+-1, hc) and (8, hc+-1) touch ONLY the enclosed cavity (not exterior):
        assert(hole_res.largest_spanning_full_boundary == hole_res.largest_spanning_hull + 4);
        assert(hole_res.largest_spanning_hull < hole_res.largest_spanning_sites);

        SlidingSlabGrid hole_grid_3d(3, L, true);
        for (int h = bottom; h <= top; ++h) {
            hole_grid_3d.set_site(h, hole_grid_3d.lat_index(5, 6), 1);
        }
        // 5x5x5 cube centered at (8, 6, hc) touching column x=5 at x=6, with 1-site enclosed cavity at center
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dh = -2; dh <= 2; ++dh) {
                    if (dx == 0 && dy == 0 && dh == 0) continue;
                    hole_grid_3d.set_site(hc + dh, hole_grid_3d.lat_index(8 + dx, 6 + dy), 1);
                }
            }
        }
        auto hole_res_3d = compute_slab_stabilized(hole_grid_3d, 1, bottom, top, 100, 200);
        assert(hole_res_3d.num_spanning_clusters == 1);
        // The 6 face-adjacent inner sites around (8,6,hc) touch ONLY the enclosed cavity:
        assert(hole_res_3d.largest_spanning_full_boundary == hole_res_3d.largest_spanning_hull + 6);
        assert(hole_res_3d.largest_spanning_hull < hole_res_3d.largest_spanning_sites);

        // Non-power-of-2 L = 65 (crosses 64-bit word boundary: words_per_row = 2, last_top_bit = 0)
        constexpr int L65 = 65;
        SlidingSlabGrid grid65(2, L65, true);
        for (int h = 0; h < L65; ++h) {
            grid65.set_site(h, grid65.lat_index(0, 0), 1);
            grid65.set_site(h, grid65.lat_index(64, 0), 1); // periodic neighbor of x=0!
        }
        auto res65 = compute_slab_stabilized(grid65, 1, 0, L65 - 1, 101, 200);
        assert(res65.num_spanning_clusters == 1);
        assert(res65.largest_spanning_sites == 2 * L65);
        assert(res65.largest_spanning_hull == 2 * L65);
        assert(res65.largest_spanning_full_boundary == 2 * L65);
    }

    // 3. Two-species (num_colors == 2) strict monochromatic separation in 2D and 3D, node and bond.
    for (int dim : {2, 3}) {
        for (bool is_node : {true, false}) {
            SlidingSlabGrid grid2(dim, L, is_node);
            // Species 1 uses active_val = 2; Species 2 uses active_val = 3 (per color_to_active_value).
            const int val_sp1 = color_to_active_value(2, 0);
            const int val_sp2 = color_to_active_value(2, 1);
            assert(val_sp1 == 2 && val_sp2 == 3);

            // Place Species 1 column at x = 0 (mass L + 1 with extra site at x = L - 1, bottom)
            // and Species 2 column IMMEDIATELY ADJACENT at x = 1 (mass L).
            for (int h = bottom; h <= top; ++h) {
                grid2.set_site(h, grid2.lat_index(0, 0), val_sp1);
                grid2.set_site(h, grid2.lat_index(1, 0), val_sp2);
                if (!is_node && h < top) {
                    grid2.set_open_bond_dir(h, grid2.lat_index(0, 0), 2);
                    grid2.set_open_bond_dir(h, grid2.lat_index(1, 0), 2);
                }
            }
            grid2.set_site(bottom, grid2.lat_index(L - 1, 0), val_sp1);
            // Isolated non-spanning Species 2 site touching Species 1 column at (0, 0, bottom + 2):
            grid2.set_site(bottom + 2, grid2.lat_index(L - 1, 0), val_sp2);
            if (!is_node) {
                grid2.set_open_bond_dir(bottom, grid2.lat_index(L - 1, 0), 0);
                // Even if bond bit 0 at x=0 were set, different species must NEVER connect!
                grid2.set_open_bond_dir(bottom + 3, grid2.lat_index(0, 0), 0);
            }

            auto res2 = compute_slab_stabilized(grid2, 2, bottom, top, 200, 300);
            assert(res2.num_spanning_clusters == 2);
            assert(res2.largest_spanning_sites == L + 1);
            assert(res2.largest_spanning_species == 1);
            assert(res2.largest_spanning_sp == L - 1);
            assert(res2.other_spanning_sites.size() == 1 && res2.other_spanning_sites[0] == L);
            assert(res2.other_spanning_species.size() == 1 && res2.other_spanning_species[0] == 2);
            assert(res2.other_spanning_sp.size() == 1 && res2.other_spanning_sp[0] == L - 1);
            // Inter-species intersections:
            // - Spanning-to-spanning: L contacts between x=0 and x=1; 2*L touching spanning sites.
            assert(res2.spanning_interspecies_bonds == L);
            assert(res2.spanning_interspecies_sites == 2 * L);
            // - Total slab inter-species: L + 1 contacts (includes isolated (L-1, 0, bottom+2) <-> (0, 0, bottom+2))
            //   plus vertical contact (L-1, 0, bottom+1)? No, bottom and bottom+2 are 2 apart! So exact L + 1!
            assert(res2.interspecies_contact_bonds == L + 1);
            assert(res2.interspecies_contact_sites == 2 * L + 1);
            assert(res2.largest_spanning_interspecies_bonds == L + 1);
            assert(res2.other_spanning_interspecies_bonds.size() == 1 &&
                   res2.other_spanning_interspecies_bonds[0] == L);
            assert(res2.p_node_by_species.size() == 2);
            // Both species have L+1 sites total in the slab (Sp1: L+1 spanning; Sp2: L spanning + 1 isolated).
            assert(std::abs(res2.p_node_by_species[0] - res2.p_node_by_species[1]) < 1e-12);
            // Per-species largest spanning cluster arrays: index 0 = Species 1, index 1 = Species 2.
            assert(res2.largest_spanning_sites_by_species.size() == 2);
            assert(res2.largest_spanning_sites_by_species[0] == L + 1);
            assert(res2.largest_spanning_sites_by_species[1] == L);
            assert(res2.largest_spanning_sp_by_species[0] == L - 1);
            assert(res2.largest_spanning_sp_by_species[1] == L - 1);
            assert(res2.largest_spanning_hull_by_species[0] == L + 1);
            assert(res2.largest_spanning_hull_by_species[1] == L);
            assert(res2.largest_spanning_interspecies_bonds_by_species[0] == L + 1);
            assert(res2.largest_spanning_interspecies_bonds_by_species[1] == L);
            assert(res2.spanning_interspecies_sites_by_species.size() == 2);
            assert(res2.spanning_interspecies_sites_by_species[0] == L);
            assert(res2.spanning_interspecies_sites_by_species[1] == L);
            assert(res2.spanning_interspecies_sites_by_species[0] +
                       res2.spanning_interspecies_sites_by_species[1] ==
                   res2.spanning_interspecies_sites);

            // Add a SECOND (smaller) spanning cluster of Species 1 at x = 10 -> must be excluded so
            // only 1 largest percolating cluster per species is kept when num_colors > 1!
            for (int h = bottom; h <= top; ++h) {
                grid2.set_site(h, grid2.lat_index(10, 0), val_sp1);
                if (!is_node && h < top) {
                    grid2.set_open_bond_dir(h, grid2.lat_index(10, 0), 2);
                }
            }
            auto res2_dedup = compute_slab_stabilized(grid2, 2, bottom, top, 201, 301);
            assert(res2_dedup.num_spanning_clusters == 2);
            assert(res2_dedup.largest_spanning_sites_by_species[0] == L + 1);
            assert(res2_dedup.largest_spanning_sites_by_species[1] == L);
            assert(res2_dedup.fractal_counts.spanning_clusters.size() == 2);
            assert(res2_dedup.spanning_interface_sites_by_pair.size() == 1);
            assert(res2_dedup.spanning_interface_sites_by_pair[0].first == "1-2");
            assert(res2_dedup.spanning_interface_sites_by_pair[0].second == 2 * L);
            assert(res2_dedup.spanning_interface_bonds_by_pair[0].first == "1-2");
            assert(res2_dedup.spanning_interface_bonds_by_pair[0].second == L);

            // Compact ALL layers in grid2 (0.5 B/site node, 1 B/site bond) and verify identical topology!
            grid2.compact_below(top + 1, 2, true);
            auto res2_packed = compute_slab_stabilized(grid2, 2, bottom, top, 202, 302);
            assert(res2_packed.num_spanning_clusters == res2_dedup.num_spanning_clusters);
            assert(res2_packed.largest_spanning_sites_by_species == res2_dedup.largest_spanning_sites_by_species);
            assert(res2_packed.largest_spanning_bonds_by_species == res2_dedup.largest_spanning_bonds_by_species);
            assert(res2_packed.largest_spanning_hull_by_species == res2_dedup.largest_spanning_hull_by_species);
            assert(res2_packed.spanning_interface_sites_by_pair == res2_dedup.spanning_interface_sites_by_pair);
            assert(res2_packed.spanning_interface_bonds_by_pair == res2_dedup.spanning_interface_bonds_by_pair);
            // Also verify transparent unpack via ensure_layer:
            grid2.ensure_layer(bottom);
            assert(grid2.get_site(bottom, grid2.lat_index(0, 0)) == val_sp1);
            assert(grid2.get_site(bottom, grid2.lat_index(1, 0)) == val_sp2);
        }
    }

    // 4. Three-species (num_colors == 3) pairwise interface cataloging with triple-junction sites.
    //    Place Sp1 at x=0, Sp2 at x=1, Sp3 at x=2 (2D):
    //    - Interface (1,2): L bonds, 2*L sites (all of Sp1 + all of Sp2)
    //    - Interface (2,3): L bonds, 2*L sites (all of Sp2 + all of Sp3)
    //    - Interface (1,3): 0 bonds, 0 sites (separated by Sp2)
    //    - Note: every Sp2 site touches BOTH Sp1 and Sp3, so:
    //      * spanning_interspecies_sites_by_species = [L, L, L] -> sum = 3*L = spanning_interspecies_sites
    //      * spanning_interface_sites_by_pair = {"1-2": 2*L, "1-3": 0, "2-3": 2*L} -> sum = 4*L > 3*L!
    //      * spanning_interface_bonds_by_pair = {"1-2": L, "1-3": 0, "2-3": L} -> sum = 2*L == spanning_interspecies_bonds!
    {
        SlidingSlabGrid grid3(2, L, true);
        const int v1 = color_to_active_value(3, 0);
        const int v2 = color_to_active_value(3, 1);
        const int v3 = color_to_active_value(3, 2);
        for (int h = bottom; h <= top; ++h) {
            grid3.set_site(h, grid3.lat_index(0, 0), v1);
            grid3.set_site(h, grid3.lat_index(1, 0), v2);
            grid3.set_site(h, grid3.lat_index(2, 0), v3);
        }
        auto res3 = compute_slab_stabilized(grid3, 3, bottom, top, 300, 400);
        assert(res3.num_spanning_clusters == 3);
        assert(res3.spanning_interspecies_bonds == 2 * L);
        assert(res3.spanning_interspecies_sites == 3 * L);
        assert(res3.spanning_interspecies_sites_by_species == (std::vector<long long>{L, L, L}));
        assert(res3.spanning_interface_sites_by_pair.size() == 3);
        assert(res3.spanning_interface_sites_by_pair[0].first == "1-2" &&
               res3.spanning_interface_sites_by_pair[0].second == 2 * L);
        assert(res3.spanning_interface_sites_by_pair[1].first == "1-3" &&
               res3.spanning_interface_sites_by_pair[1].second == 0);
        assert(res3.spanning_interface_sites_by_pair[2].first == "2-3" &&
               res3.spanning_interface_sites_by_pair[2].second == 2 * L);
        assert(res3.spanning_interface_bonds_by_pair[0].first == "1-2" &&
               res3.spanning_interface_bonds_by_pair[0].second == L);
        assert(res3.spanning_interface_bonds_by_pair[1].first == "1-3" &&
               res3.spanning_interface_bonds_by_pair[1].second == 0);
        assert(res3.spanning_interface_bonds_by_pair[2].first == "2-3" &&
               res3.spanning_interface_bonds_by_pair[2].second == L);
    }

    if (argc > 1) {
        save_data().save_fractal_counts_json(output, argv[1]);
    }
    std::cout << "All spanning topology tests (1/2 species, 2D/3D, node/bond, hull, SP) passed!\n";
    return 0;
}
