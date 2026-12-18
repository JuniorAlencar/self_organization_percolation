#include "write_save.hpp"
#include "equilibration_partition.hpp"
#include <algorithm>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace fs = std::filesystem;

namespace {

// NPZ helpers removed. JSON/binary output is used instead.

template <typename T>
void write_json_array(std::ostream& os, const std::vector<T>& v)
{
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if constexpr (std::is_floating_point<T>::value) {
            os << std::setprecision(17) << v[i];
        } else {
            os << v[i];
        }
        if (i + 1 < v.size()) os << ", ";
    }
    os << "]";
}

void write_json_nullable_double(std::ostream& os, const double value)
{
    if (std::isfinite(value)) {
        os << std::setprecision(17) << value;
    } else {
        os << "null";
    }
}

void write_json_nullable_double_array(std::ostream& os,
                                      const std::vector<double>& v)
{
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        write_json_nullable_double(os, v[i]);
        if (i + 1 < v.size()) os << ", ";
    }
    os << "]";
}

template <typename T>
void write_json_nested_array(std::ostream& os,
                             const std::vector<std::vector<T>>& rows)
{
    os << "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        write_json_array(os, rows[i]);
        if (i + 1 < rows.size()) os << ", ";
    }
    os << "]";
}

void write_json_int_matrix(std::ostream& os,
                           const std::vector<std::vector<int>>& rows)
{
    write_json_nested_array(os, rows);
}

void write_json_int_matrix(std::ostream& os,
                           const std::vector<std::vector<long long>>& rows)
{
    write_json_nested_array(os, rows);
}

void write_json_count_maps(std::ostream& os,
                           const std::vector<std::map<long long, long long>>& rows)
{
    os << "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        os << "{";
        size_t j = 0;
        for (const auto& kv : rows[i]) {
            os << "\"" << kv.first << "\": " << kv.second;
            if (++j < rows[i].size()) os << ", ";
        }
        os << "}";
        if (i + 1 < rows.size()) os << ", ";
    }
    os << "]";
}

void write_json_nullable_int_array(std::ostream& os,
                                   const std::vector<int>& v)
{
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i] >= 0) {
            os << v[i];
        } else {
            os << "null";
        }
        if (i + 1 < v.size()) os << ", ";
    }
    os << "]";
}

template <typename T>
void write_json_path_edge_pairs(std::ostream& os, const std::vector<T>& path)
{
    os << "[";
    if (path.size() >= 2) {
        for (size_t i = 1; i < path.size(); ++i) {
            os << "[" << path[i - 1] << ", " << path[i] << "]";
            if (i + 1 < path.size()) os << ", ";
        }
    }
    os << "]";
}

template <typename T>
void write_json_row(std::ostream& os,
                    const std::vector<std::vector<T>>& m,
                    const int row)
{
    if (row < 0 || row >= static_cast<int>(m.size())) {
        os << "[]";
        return;
    }
    write_json_array(os, m[static_cast<size_t>(row)]);
}

void write_subgraph_json(std::ostream& ofs,
                         const std::string& key,
                         const SubgraphAnalysis& sg,
                         const bool add_comma)
{
    ofs << "  \"" << key << "\": {\n";

    ofs << "    \"color_percolation\": ";
    write_json_array(ofs, sg.color_percolation);
    ofs << ",\n";

    ofs << "    \"percolation_order\": ";
    write_json_array(ofs, sg.percolation_order);
    ofs << ",\n";

    ofs << "    \"largest_component\": ";
    write_json_array(ofs, sg.largest_component);
    ofs << ",\n";

    ofs << "    \"sp_len\": ";
    write_json_array(ofs, sg.sp_len);
    ofs << ",\n";

    ofs << "    \"sp_path_lin\": [";
    for (size_t i = 0; i < sg.sp_path_lin.size(); ++i) {
        write_json_array(ofs, sg.sp_path_lin[i]);
        if (i + 1 < sg.sp_path_lin.size()) ofs << ", ";
    }
    ofs << "],\n";

    ofs << "    \"net_info\": {\n";
    ofs << "      \"dim\": " << sg.net.dim << ",\n";
    ofs << "      \"shape\": ";
    write_json_array(ofs, sg.net.shape);
    ofs << ",\n";
    ofs << "      \"num_colors\": " << sg.net.num_colors << ",\n";
    ofs << "      \"rho\": ";
    write_json_array(ofs, sg.net.rho);
    ofs << ",\n";
    ofs << "      \"num_active\": " << sg.net.active_idx.size() << "\n";
    ofs << "    }\n";

    ofs << "  }";
    if (add_comma) ofs << ",";
    ofs << "\n";
}

// NPZ payload writer removed. Use compact binary (`save_network_compact_bin`) or
// JSON outputs instead. Older API calls were migrated to compact/bin equivalents.

std::vector<int32_t> flatten_points4(const std::vector<Point3D>& pts)
{
    std::vector<int32_t> out;
    out.reserve(pts.size() * 4);

    for (const auto& p : pts) {
        out.push_back(static_cast<int32_t>(p.x));
        out.push_back(static_cast<int32_t>(p.y));
        out.push_back(static_cast<int32_t>(p.z));
        out.push_back(static_cast<int32_t>(p.color_index));
    }

    return out;
}

} // namespace

void save_data::save_network_as_npz(const NetworkPattern& net,
                                    const std::string& filename) const
{
    std::vector<int32_t> active_idx;
    std::vector<int32_t> active_val;

    active_idx.reserve(net.data.size() / 16);
    active_val.reserve(net.data.size() / 16);

    for (std::size_t i = 0; i < net.data.size(); ++i) {
        const int v = static_cast<int>(net.data[i]);

        if (v <= 0) continue;

        if (i > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error(
                "save_network_as_npz(NetworkPattern): índice linear excede int32");
        }

        active_idx.push_back(static_cast<int32_t>(i));
        active_val.push_back(static_cast<int32_t>(v));
    }

    // Convert to compact binary and save as .bin next to requested filename.
    NetworkCompact cnet;
    cnet.N = static_cast<NetworkCompact::index_t>(net.data.size());
    cnet.pos_flat.resize(cnet.N);
    cnet.species.resize(cnet.N);
    cnet.activation_time.resize(cnet.N);

    // Fill pos_flat and decode encoded values into species/time using
    // ANIMATION_SPECIES_FACTOR convention.
    const int species_factor = 10000000;
    for (NetworkCompact::index_t i = 0; i < cnet.N; ++i) {
        cnet.pos_flat[i] = i;
        const long long v = static_cast<long long>(net.data[i]);
        if (v <= 0) {
            cnet.species[i] = 0;
            cnet.activation_time[i] = 0;
        } else {
            const int color = static_cast<int>(v / species_factor);
            const int time = static_cast<int>(v % species_factor);
            cnet.species[i] = static_cast<uint8_t>(color > 255 ? 255 : color);
            cnet.activation_time[i] = static_cast<uint32_t>(time);
        }
    }

    std::string out = filename;
    if (out.size() >= 4 && out.substr(out.size()-4) == ".npz") {
        out = out.substr(0, out.size()-4) + ".bin";
    } else {
        out += ".bin";
    }
    save_network_compact_bin(cnet, out);
}

void save_data::save_network_as_npz(const SparseSubgraph& net,
                                    const std::string& filename) const
{
    if (net.active_idx.size() != net.active_val.size()) {
        throw std::runtime_error(
            "save_network_as_npz(SparseSubgraph): active_idx.size != active_val.size");
    }

    std::vector<int32_t> active_idx;
    std::vector<int32_t> active_val;

    active_idx.reserve(net.active_idx.size());
    active_val.reserve(net.active_val.size());

    for (std::size_t k = 0; k < net.active_idx.size(); ++k) {
        const int lin = net.active_idx[k];
        const int val = net.active_val[k];

        if (lin < 0) {
            throw std::runtime_error(
                "save_network_as_npz(SparseSubgraph): índice linear negativo");
        }
        if (val <= 0) {
            throw std::runtime_error(
                "save_network_as_npz(SparseSubgraph): active_val deve ser > 0");
        }

        active_idx.push_back(static_cast<int32_t>(lin));
        active_val.push_back(static_cast<int32_t>(val));
    }

    // Convert sparse subgraph to compact binary representation and save.
    NetworkCompact cnet;
    cnet.N = static_cast<NetworkCompact::index_t>(net.total_size);
    cnet.pos_flat.resize(cnet.N);
    cnet.species.assign(cnet.N, 0);
    cnet.activation_time.assign(cnet.N, 0);

    for (NetworkCompact::index_t i = 0; i < cnet.N; ++i) cnet.pos_flat[i] = i;
    for (size_t k = 0; k < static_cast<size_t>(net.active_idx.size()); ++k) {
        const int lin = net.active_idx[k];
        const int val = net.active_val[k];
        if (lin < 0 || lin >= static_cast<int>(cnet.N)) continue;
        const int color = val;
        cnet.species[static_cast<size_t>(lin)] = static_cast<uint8_t>(
            color > 255 ? 255 : (color < 0 ? 0 : color));
    }

    std::string out = filename;
    if (out.size() >= 4 && out.substr(out.size()-4) == ".npz") {
        out = out.substr(0, out.size()-4) + ".bin";
    } else {
        out += ".bin";
    }
    save_network_compact_bin(cnet, out);
}

void save_data::save_percolation_json(const PercolationSeries& ps,
                                      const TimeSeries& ts,
                                      const std::string& filename_json,
                                      const bool sort_by_order) const
{
    if (!ps.percolation_order.empty()) {
        const size_t m = ps.percolation_order.size();
        if (ps.color_percolation.size() != m) {
            throw std::runtime_error(
                "[save_percolation_json] vetores de eventos com tamanhos diferentes.");
        }
        if (!ps.M_size_at_perc.empty() && ps.M_size_at_perc.size() != m) {
            throw std::runtime_error(
                "[save_percolation_json] M_size_at_perc.size != #events.");
        }
    }

    std::ofstream ofs(filename_json);
    if (!ofs) {
        throw std::runtime_error(
            std::string("[save_percolation_json] não abriu: ") + filename_json);
    }

    std::vector<size_t> idx(ps.percolation_order.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;

    if (sort_by_order) {
        std::sort(idx.begin(), idx.end(), [&](const size_t a, const size_t b) {
            return ps.percolation_order[a] < ps.percolation_order[b];
        });
    }

    const bool growth_test_order_mode =
        !ps.t_eq_by_species.empty() &&
        !ps.z_max_final.empty() &&
        ps.z_max_at_perc.empty();

    std::vector<double> t_eq_ordered_for_json;
    std::vector<int> z_max_ordered_for_json;
    std::vector<int> z_stat_ordered_for_json;
    if (growth_test_order_mode) {
        t_eq_ordered_for_json.reserve(static_cast<size_t>(ts.num_colors));
        z_max_ordered_for_json.reserve(idx.size());
        z_stat_ordered_for_json.reserve(static_cast<size_t>(ts.num_colors));

        for (const size_t i : idx) {
            const int color_1b = ps.color_percolation[i];
            const int crow = color_1b - 1;
            if (crow < 0 || crow >= static_cast<int>(ps.t_eq_by_species.size())) {
                continue;
            }
            const double t_eq_species =
                ps.t_eq_by_species[static_cast<size_t>(crow)];
            if (!std::isfinite(t_eq_species)) {
                continue;
            }

            t_eq_ordered_for_json.push_back(t_eq_species);
            if (crow < static_cast<int>(ps.z_max_final.size())) {
                z_max_ordered_for_json.push_back(
                    ps.z_max_final[static_cast<size_t>(crow)]);
            }
            if (crow < static_cast<int>(ps.z_stat_by_species.size())) {
                z_stat_ordered_for_json.push_back(
                    ps.z_stat_by_species[static_cast<size_t>(crow)]);
            }
        }

        while (static_cast<int>(t_eq_ordered_for_json.size()) < ts.num_colors) {
            t_eq_ordered_for_json.push_back(
                std::numeric_limits<double>::quiet_NaN());
        }
        while (static_cast<int>(z_stat_ordered_for_json.size()) < ts.num_colors) {
            z_stat_ordered_for_json.push_back(-1);
        }
    }

    ofs << "{\n";
    ofs << "  \"meta\": {\n";
    ofs << "    \"num_colors\": " << ts.num_colors << ",\n";
    ofs << "    \"rho\": ";
    write_json_array(ofs, ps.rho);
    ofs << ",\n";
    ofs << "    \"t_eq\": ";
    write_json_nullable_double(ofs, ps.t_eq);
    ofs << ",\n";
    if (!ps.t_eq_by_species.empty()) {
        ofs << "    \"t_eq_by_species\": ";
        if (growth_test_order_mode) {
            write_json_nullable_double_array(ofs, t_eq_ordered_for_json);
        } else {
            write_json_nullable_double_array(ofs, ps.t_eq_by_species);
        }
        ofs << ",\n";
        if (growth_test_order_mode) {
            ofs << "    \"growth_test_t_eq_by_species_by_color\": ";
            write_json_nullable_double_array(ofs, ps.t_eq_by_species);
            ofs << ",\n";
        }
    }
    if (!ps.z_max_final.empty()) {
        ofs << "    \"z_max\": ";
        if (growth_test_order_mode) {
            write_json_nullable_int_array(ofs, z_max_ordered_for_json);
        } else {
            write_json_array(ofs, ps.z_max_final);
        }
        ofs << ",\n";
        if (growth_test_order_mode) {
            ofs << "    \"growth_test_z_max_by_color\": ";
            write_json_array(ofs, ps.z_max_final);
            ofs << ",\n";
        }
        if (!growth_test_order_mode) {
            ofs << "    \"z_max_final\": ";
            write_json_array(ofs, ps.z_max_final);
            ofs << ",\n";
        }
        if (!ps.z_stat_by_species.empty()) {
            ofs << "    \"z_stat\": ";
            if (growth_test_order_mode) {
                write_json_nullable_int_array(ofs, z_stat_ordered_for_json);
            } else {
                write_json_nullable_int_array(ofs, ps.z_stat_by_species);
            }
            ofs << ",\n";
            if (growth_test_order_mode) {
                ofs << "    \"growth_test_z_stat_by_color\": ";
                write_json_nullable_int_array(ofs, ps.z_stat_by_species);
                ofs << ",\n";
            }
        }
        if (ps.dynamics_window_steps > 0) {
            ofs << "    \"growth_test_dynamics_window_steps\": "
                << ps.dynamics_window_steps << ",\n";
        }
        ofs << "    \"feedback_control_rule\": \"" << ps.feedback_control_rule << "\",\n";
        ofs << "    \"feedback_control_param\": " << ps.feedback_control_param << ",\n";
        ofs << "    \"feedback_log_epsilon\": " << ps.feedback_log_epsilon << ",\n";
        if (!ps.species_final_status.empty()) {
            ofs << "    \"growth_test_species_final_status_by_color\": ";
            write_json_array(ofs, ps.species_final_status);
            ofs << ",\n";
            ofs << "    \"growth_test_species_final_status_legend\": "
                << "\"1=stabilized,-1=died,0=not_stabilized_at_stop\",\n";
            if (ps.species_final_status.size() >= 4) {
                ofs << "    \"growth_test_species_4_died_marker\": "
                    << (ps.species_final_status[3] == -1 ? "true" : "false")
                    << ",\n";
            }
        }
        if (!ps.growth_test_stop_reason.empty()) {
            ofs << "    \"growth_test_stop_reason_actual\": \""
                << ps.growth_test_stop_reason << "\",\n";
        }
        if (ps.growth_test_stop_time >= 0) {
            ofs << "    \"growth_test_stop_time\": "
                << ps.growth_test_stop_time << ",\n";
        }
        if (ps.configured_hard_max_steps > 0) {
            ofs << "    \"TMAX\": "
                << ps.configured_hard_max_steps << ",\n";
        } else if (ps.configured_hard_max_steps == 0) {
            ofs << "    \"TMAX\": \"free\",\n";
        }
        if (ps.equilibrium_consecutive_steps > 0) {
            ofs << "    \"growth_test_stop_criterion\": \"alive_species_pt_derivative_stability_or_death\",\n";
            ofs << "    \"growth_test_equilibrium_consecutive_steps\": "
                << ps.equilibrium_consecutive_steps << ",\n";
            if (ps.post_equilibrium_extra_steps >= 0) {
                ofs << "    \"growth_test_post_equilibrium_extra_steps\": "
                    << ps.post_equilibrium_extra_steps << ",\n";
            }
            if (ps.surface_observables_enabled && ps.surface_deltaT > 0) {
                ofs << "    \"growth_test_surface_deltaT\": "
                    << ps.surface_deltaT << ",\n";
                ofs << "    \"f_sur_convention\": \"upper_exterior_exposed_species_surface_sites_inside_post_equilibrium_slab_z_stat_to_z_stat_plus_L_over_lateral_area_sampled_every_deltaT_sur_steps\",\n";
                ofs << "    \"t_sur_convention\": \"linear_surface_sample_index_1_based; physical_samples_are_spaced_by_deltaT_sur_steps\",\n";
                ofs << "    \"f_vol_convention\": \"occupied_fraction_between_consecutive_upper_surface_height_profiles_inside_post_equilibrium_slab_z_stat_to_z_stat_plus_L_denominator_full_slab_volume\",\n";
                ofs << "    \"t_vol_convention\": \"linear_interval_index_between_consecutive_surface_samples_1_based\",\n";
                ofs << "    \"h_sur_convention\": \"upper_surface_height_profile_per_sample_restricted_to_post_equilibrium_slab_z_stat_to_z_stat_plus_L; 2D_index_x; 3D_flat_index_x_plus_L_times_y; -1_when_no_active_site_in_slab_column\",\n";
                ofs << "    \"w_sur_convention\": \"standard_deviation_of_valid_h_sur_heights_per_surface_sample_inside_post_equilibrium_slab_z_stat_to_z_stat_plus_L\",\n";
                ofs << "    \"grad_sur_convention\": \"mean_absolute_periodic_lateral_height_difference_of_valid_h_sur_inside_post_equilibrium_slab_z_stat_to_z_stat_plus_L\",\n";
                ofs << "    \"S_sur_convention\": \"surface_site_count_per_sample_inside_post_equilibrium_slab_z_stat_to_z_stat_plus_L_equal_f_sur_times_lateral_area\",\n";
                ofs << "    \"M_L_convention\": \"largest_connected_cluster_mass_spanning_from_z_stat_to_z_stat_plus_L_inside_post_equilibrium_slab_for_fractal_dimension\",\n";
                ofs << "    \"M_cluster_sizes_convention\": \"all_connected_cluster_sizes_inside_post_equilibrium_slab_z_stat_to_z_stat_plus_L_sorted_descending\",\n";
                ofs << "    \"growth_test_surface_sampling_height_increment\": \"L\",\n";
                ofs << "    \"growth_test_post_equilibrium_stop_height_increment\": \"ceil(2.5L)\",\n";
            }
            if (ps.dynamic_min_stop_height >= 0) {
                ofs << "    \"growth_test_dynamic_min_stop_height\": "
                    << ps.dynamic_min_stop_height << ",\n";
            }
            if (ps.dynamic_max_stop_height >= 0) {
                ofs << "    \"growth_test_dynamic_max_stop_height\": "
                    << ps.dynamic_max_stop_height << ",\n";
            }
            ofs << "    \"growth_test_t_eq_smoothing_window\": 15,\n";
            ofs << "    \"growth_test_t_eq_window_block\": 10,\n";
            ofs << "    \"growth_test_t_eq_min_stable_steps\": "
                << std::max(ps.equilibrium_consecutive_steps, 100) << ",\n";
            ofs << "    \"growth_test_t_eq_validation_window_steps\": "
                << std::max(std::max(0, ps.post_equilibrium_extra_steps), 200)
                << ",\n";
            const bool is_c_zero = (std::abs(ps.feedback_control_param) <= 1e-12);
            ofs << "    \"growth_test_t_eq_validation\": \""
                << (is_c_zero ? "global_tail_drift_validation_of_blocked_nt_variation"
                              : "global_tail_drift_validation_of_blocked_pt_variation")
                << "\",\n";
            ofs << "    \"growth_test_t_eq_s_prime_threshold\": 0.00001,\n";
            ofs << "    \"growth_test_t_eq_series\": \""
                << (is_c_zero ? "nt" : "pt") << "\",\n";
            ofs << "    \"growth_test_t_eq_requires_target\": false,\n";
            ofs << "    \"growth_test_t_eq_requires_global_height\": "
                << (is_c_zero ? "false" : "true") << ",\n";
        }
        if (std::isfinite(ps.equilibrium_rel_tol)) {
            ofs << "    \"growth_test_equilibrium_rel_tol\": "
                << ps.equilibrium_rel_tol << ",\n";
            const double effective_rel_tol =
                ps.equilibrium_rel_tol;
            ofs << "    \"growth_test_equilibrium_effective_rel_tol\": "
                << effective_rel_tol << ",\n";
            ofs << "    \"growth_test_equilibrium_rel_tol_scaling\": "
                << "\"fixed_base_tol\",\n";
        }
        if (std::isfinite(ps.equilibrium_abs_tol)) {
            ofs << "    \"growth_test_equilibrium_abs_tol\": "
                << ps.equilibrium_abs_tol << ",\n";
        }
        if (ps.z_max_at_perc.empty()) {
            ofs << "    \"results_convention\": \"growth_test_order_percolation_is_species_temporal_equilibration_order\",\n";
        }
    }
    if (!ps.z_max_at_perc.empty()) {
        ofs << "    \"z_max_at_perc\": ";
        write_json_array(ofs, ps.z_max_at_perc);
        ofs << ",\n";
    }
    if (!ps.initial_base_layout.empty()) {
        ofs << "    \"initial_base_layout\": \"" << ps.initial_base_layout << "\",\n";
    }
    ofs << "    \"pt_convention\": \"p_used_to_generate_same_time_step\",\n";
    ofs << "    \"nt_convention\": \"new_active_front_fraction_same_time_step\"\n";
    ofs << "  },\n";

    ofs << "  \"results\": {\n";
    for (size_t k = 0; k < idx.size(); ++k) {
        const size_t i = idx[k];
        const int order_i = ps.percolation_order[i];
        const int color_1b = ps.color_percolation[i];
        const int crow = std::max(0, color_1b - 1);

        const std::int64_t M_size =
            ps.M_size_at_perc.empty() ? -1 : ps.M_size_at_perc[i];

        int shortest_path_lin_value = -1;
        if (crow < static_cast<int>(ps.sp_len.size()) && ps.sp_len[crow] >= 0) {
            shortest_path_lin_value = ps.sp_len[crow];
        }

        const int sp_lin_preteq =
            (crow < static_cast<int>(ps.sp_lin_preteq.size()))
                ? ps.sp_lin_preteq[crow]
                : -1;

        const int sp_lin_posteq =
            (crow < static_cast<int>(ps.sp_lin_posteq.size()))
                ? ps.sp_lin_posteq[crow]
                : -1;

        const std::int64_t M_size_preteq =
            (crow < static_cast<int>(ps.M_size_preteq.size()))
                ? ps.M_size_preteq[crow]
                : -1;

        const std::int64_t M_size_posteq =
            (crow < static_cast<int>(ps.M_size_posteq.size()))
                ? ps.M_size_posteq[crow]
                : -1;

        const double t_eq_species =
            (crow < static_cast<int>(ps.t_eq_by_species.size()))
                ? ps.t_eq_by_species[static_cast<std::size_t>(crow)]
                : std::numeric_limits<double>::quiet_NaN();

        const std::vector<double>* f_sur_ptr = nullptr;
        if (crow >= 0 && crow < static_cast<int>(ps.f_sur_by_species.size())) {
            const auto& row = ps.f_sur_by_species[static_cast<std::size_t>(crow)];
            if (!row.empty()) {
                f_sur_ptr = &row;
            }
        }

        const std::vector<int>* t_sur_ptr = nullptr;
        if (crow >= 0 && crow < static_cast<int>(ps.t_sur_by_species.size())) {
            const auto& row = ps.t_sur_by_species[static_cast<std::size_t>(crow)];
            if (!row.empty()) {
                t_sur_ptr = &row;
            }
        }

        const std::vector<double>* volume_sur_ptr = nullptr;
        if (crow >= 0 && crow < static_cast<int>(ps.volume_sur_by_species.size())) {
            const auto& row = ps.volume_sur_by_species[static_cast<std::size_t>(crow)];
            if (!row.empty()) {
                volume_sur_ptr = &row;
            }
        }

        const std::vector<int>* t_volume_sur_ptr = nullptr;
        if (crow >= 0 && crow < static_cast<int>(ps.t_volume_sur_by_species.size())) {
            const auto& row = ps.t_volume_sur_by_species[static_cast<std::size_t>(crow)];
            if (!row.empty()) {
                t_volume_sur_ptr = &row;
            }
        }

        const std::vector<std::vector<int>>* h_sur_ptr = nullptr;
        if (crow >= 0 && crow < static_cast<int>(ps.h_sur_by_species.size())) {
            const auto& row = ps.h_sur_by_species[static_cast<std::size_t>(crow)];
            if (!row.empty()) {
                h_sur_ptr = &row;
            }
        }

        const std::vector<double>* w_sur_ptr = nullptr;
        if (crow >= 0 && crow < static_cast<int>(ps.w_sur_by_species.size())) {
            const auto& row = ps.w_sur_by_species[static_cast<std::size_t>(crow)];
            if (!row.empty()) {
                w_sur_ptr = &row;
            }
        }

        const std::vector<double>* grad_sur_ptr = nullptr;
        if (crow >= 0 && crow < static_cast<int>(ps.grad_sur_by_species.size())) {
            const auto& row = ps.grad_sur_by_species[static_cast<std::size_t>(crow)];
            if (!row.empty()) {
                grad_sur_ptr = &row;
            }
        }

        const std::vector<double>* S_sur_ptr = nullptr;
        if (crow >= 0 && crow < static_cast<int>(ps.S_sur_by_species.size())) {
            const auto& row = ps.S_sur_by_species[static_cast<std::size_t>(crow)];
            if (!row.empty()) {
                S_sur_ptr = &row;
            }
        }

        const double M_L_value =
            (crow >= 0 && crow < static_cast<int>(ps.M_L_by_species.size()))
                ? ps.M_L_by_species[static_cast<std::size_t>(crow)]
                : std::numeric_limits<double>::quiet_NaN();

        const std::vector<std::int64_t>* M_cluster_sizes_ptr = nullptr;
        if (crow >= 0 && crow < static_cast<int>(ps.M_cluster_sizes_by_species.size())) {
            const auto& row = ps.M_cluster_sizes_by_species[static_cast<std::size_t>(crow)];
            if (!row.empty()) {
                M_cluster_sizes_ptr = &row;
            }
        }

        const std::vector<std::int64_t>* sp_path_lin_ptr = nullptr;
        if (crow < static_cast<int>(ps.sp_path_lin.size())) {
            sp_path_lin_ptr = &ps.sp_path_lin[crow];
        }
        
        const std::vector<std::int64_t>* sp_path_lin_preteq_ptr = nullptr;
        if (crow < static_cast<int>(ps.sp_path_lin_preteq.size())) {
            sp_path_lin_preteq_ptr = &ps.sp_path_lin_preteq[crow];
        }

        const std::vector<std::int64_t>* sp_path_lin_posteq_ptr = nullptr;
        if (crow < static_cast<int>(ps.sp_path_lin_posteq.size())) {
            sp_path_lin_posteq_ptr = &ps.sp_path_lin_posteq[crow];
        }

        ofs << "    \"order_percolation " << order_i << "\": {\n";
        ofs << "      \"data\": {\n";
        ofs << "        \"color\": " << color_1b << ",\n";
        ofs << "        \"time\": ";
        write_json_array(ofs, ts.t);
        ofs << ",\n";
        ofs << "        \"pt\": ";
        write_json_row(ofs, ts.p_t, crow);
        ofs << ",\n";
        ofs << "        \"nt\": ";
        write_json_row(ofs, ts.f_t, crow);
        ofs << ",\n";
        if (t_sur_ptr != nullptr) {
            ofs << "        \"t_sur\": ";
            write_json_array(ofs, *t_sur_ptr);
            ofs << ",\n";
        }
        if (f_sur_ptr != nullptr) {
            ofs << "        \"f_sur\": ";
            write_json_array(ofs, *f_sur_ptr);
            ofs << ",\n";
        }
        if (h_sur_ptr != nullptr) {
            ofs << "        \"h_sur\": ";
            write_json_int_matrix(ofs, *h_sur_ptr);
            ofs << ",\n";
        }
        if (w_sur_ptr != nullptr) {
            ofs << "        \"w_sur\": ";
            write_json_array(ofs, *w_sur_ptr);
            ofs << ",\n";
        }
        if (grad_sur_ptr != nullptr) {
            ofs << "        \"grad_sur\": ";
            write_json_array(ofs, *grad_sur_ptr);
            ofs << ",\n";
        }
        if (S_sur_ptr != nullptr) {
            ofs << "        \"S_sur\": ";
            write_json_array(ofs, *S_sur_ptr);
            ofs << ",\n";
        }
        if (std::isfinite(M_L_value)) {
            ofs << "        \"M_L\": ";
            write_json_nullable_double(ofs, M_L_value);
            ofs << ",\n";
        }
        if (M_cluster_sizes_ptr != nullptr) {
            ofs << "        \"M_cluster_sizes\": ";
            write_json_array(ofs, *M_cluster_sizes_ptr);
            ofs << ",\n";
        }
        if (t_volume_sur_ptr != nullptr) {
            ofs << "        \"t_vol\": ";
            write_json_array(ofs, *t_volume_sur_ptr);
            ofs << ",\n";
        }
        if (volume_sur_ptr != nullptr) {
            ofs << "        \"f_vol\": ";
            write_json_array(ofs, *volume_sur_ptr);
            ofs << ",\n";
        }
        if (ps.surface_observables_enabled && ps.surface_deltaT > 0) {
            ofs << "        \"deltaT_sur\": " << ps.surface_deltaT;
            ofs << ",\n";
        }
        if (!ps.t_eq_by_species.empty()) {
            ofs << "        \"t_eq_species\": ";
            write_json_nullable_double(ofs, t_eq_species);
            ofs << ",\n";
        }
        ofs << "        \"shortest_path_lin\": " << shortest_path_lin_value << ",\n";
        ofs << "        \"sp_path_lin\": ";
        if (sp_path_lin_ptr) write_json_array(ofs, *sp_path_lin_ptr);
            else ofs << "[]";
            ofs << ",\n";
        ofs << "        \"sp_edge_pairs_lin\": ";
        if (sp_path_lin_ptr) write_json_path_edge_pairs(ofs, *sp_path_lin_ptr);
            else ofs << "[]";
            ofs << ",\n";

        ofs << "        \"M_size\": " << M_size << ",\n";
        ofs << "        \"sp_lin_preteq\": " << sp_lin_preteq << ",\n";
        ofs << "        \"sp_path_lin_preteq\": ";
        if (sp_path_lin_preteq_ptr) write_json_array(ofs, *sp_path_lin_preteq_ptr);
            else ofs << "[]";
            ofs << ",\n";

        ofs << "        \"sp_lin_posteq\": " << sp_lin_posteq << ",\n";
        ofs << "        \"sp_path_lin_posteq\": ";
        if (sp_path_lin_posteq_ptr) write_json_array(ofs, *sp_path_lin_posteq_ptr);
            else ofs << "[]";
            ofs << ",\n";

        ofs << "        \"M_size_preteq\": " << M_size_preteq << ",\n";
        ofs << "        \"M_size_posteq\": " << M_size_posteq << "\n";
        ofs << "      }\n";
        ofs << "    }";
        if (k + 1 < idx.size()) ofs << ",";
        ofs << "\n";
    }

    ofs << "  }\n";
    ofs << "}\n";
}

void save_data::save_height_timeseries_bin(const TimeSeries& ts,
                                           const std::string& filename_yts) const
{
    if (ts.t.empty() || ts.num_colors <= 0 || ts.y_mean_t.empty()) {
        return;
    }

    const std::size_t n_times = ts.t.size();
    auto validate_double_matrix = [&](const std::vector<std::vector<double>>& rows,
                                      const char* name) {
        if (static_cast<int>(rows.size()) != ts.num_colors) {
            throw std::runtime_error(std::string("[save_height_timeseries_bin] ") +
                                     name + ".size != num_colors");
        }
        for (const auto& row : rows) {
            if (row.size() != n_times) {
                throw std::runtime_error(std::string("[save_height_timeseries_bin] ") +
                                         name + " row size != time size");
            }
        }
    };
    auto validate_int_matrix = [&](const std::vector<std::vector<int>>& rows,
                                   const char* name) {
        if (static_cast<int>(rows.size()) != ts.num_colors) {
            throw std::runtime_error(std::string("[save_height_timeseries_bin] ") +
                                     name + ".size != num_colors");
        }
        for (const auto& row : rows) {
            if (row.size() != n_times) {
                throw std::runtime_error(std::string("[save_height_timeseries_bin] ") +
                                         name + " row size != time size");
            }
        }
    };
    auto validate_u32_matrix = [&](const std::vector<std::vector<uint32_t>>& rows,
                                   const char* name) {
        if (static_cast<int>(rows.size()) != ts.num_colors) {
            throw std::runtime_error(std::string("[save_height_timeseries_bin] ") +
                                     name + ".size != num_colors");
        }
        for (const auto& row : rows) {
            if (row.size() != n_times) {
                throw std::runtime_error(std::string("[save_height_timeseries_bin] ") +
                                         name + " row size != time size");
            }
        }
    };

    validate_double_matrix(ts.y_mean_t, "y_mean_t");
    validate_double_matrix(ts.y_width_t, "y_width_t");
    validate_int_matrix(ts.y_max_t, "y_max_t");
    validate_double_matrix(ts.y_front_mean_t, "y_front_mean_t");
    validate_double_matrix(ts.y_front_width_t, "y_front_width_t");
    validate_u32_matrix(ts.y_front_count_t, "y_front_count_t");

    const std::filesystem::path out_path(filename_yts);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream out(filename_yts, std::ios::binary);
    if (!out) {
        throw std::runtime_error(
            std::string("[save_height_timeseries_bin] nao abriu: ") + filename_yts);
    }

    const uint32_t magic = 0x53545059; // 'YPTS' on little-endian files
    const uint32_t version = 1;
    const uint32_t num_colors = static_cast<uint32_t>(ts.num_colors);
    const uint64_t nt = static_cast<uint64_t>(n_times);

    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&num_colors), sizeof(num_colors));
    out.write(reinterpret_cast<const char*>(&nt), sizeof(nt));
    out.write(reinterpret_cast<const char*>(ts.t.data()),
              n_times * sizeof(ts.t.front()));

    for (int c = 0; c < ts.num_colors; ++c) {
        const std::size_t row = static_cast<std::size_t>(c);
        out.write(reinterpret_cast<const char*>(ts.y_mean_t[row].data()),
                  n_times * sizeof(double));
        out.write(reinterpret_cast<const char*>(ts.y_width_t[row].data()),
                  n_times * sizeof(double));
        out.write(reinterpret_cast<const char*>(ts.y_max_t[row].data()),
                  n_times * sizeof(int));
        out.write(reinterpret_cast<const char*>(ts.y_front_mean_t[row].data()),
                  n_times * sizeof(double));
        out.write(reinterpret_cast<const char*>(ts.y_front_width_t[row].data()),
                  n_times * sizeof(double));
        out.write(reinterpret_cast<const char*>(ts.y_front_count_t[row].data()),
                  n_times * sizeof(uint32_t));
    }

    if (!out.good()) {
        throw std::runtime_error(
            std::string("[save_height_timeseries_bin] falha escrevendo: ") + filename_yts);
    }
    out.close();
    if (!out) {
        throw std::runtime_error(
            std::string("[save_height_timeseries_bin] falha fechando: ") + filename_yts);
    }

    for (fs::path cursor = out_path.parent_path(); !cursor.empty();) {
        if (cursor.filename() == "SOP_data") {
            std::ofstream dirty_marker(cursor / ".height_yts_dirty", std::ios::app);
            if (dirty_marker) {
                dirty_marker.put('\n');
            }
            break;
        }
        const fs::path parent = cursor.parent_path();
        if (parent == cursor) break;
        cursor = parent;
    }
}

void save_data::save_raw_fractions_json(const RawFractionsSeries& fractions,
                                        const std::string& filename_json) const
{
    const std::filesystem::path out_path(filename_json);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream ofs(filename_json);
    if (!ofs) {
        throw std::runtime_error(
            std::string("[save_raw_fractions_json] nao abriu: ") + filename_json);
    }

    ofs << "{\n";
    ofs << "  \"meta\": {\n";
    ofs << "    \"mode\": \"raw_fractions\",\n";
    ofs << "    \"dim\": " << fractions.dim << ",\n";
    ofs << "    \"L\": " << fractions.L << ",\n";
    ofs << "    \"seed\": " << fractions.seed << ",\n";
    ofs << "    \"num_colors\": " << fractions.num_colors << ",\n";
    ofs << "    \"type_percolation\": \"" << fractions.type_percolation << "\",\n";
    ofs << "    \"requested_samples\": " << fractions.requested_samples << ",\n";
    ofs << "    \"collected_samples\": " << fractions.collected_samples << ",\n";
    ofs << "    \"N_total\": " << fractions.N_total << ",\n";
    ofs << "    \"E_total\": " << fractions.E_total << ",\n";
    ofs << "    \"sample_stability_layers\": " << fractions.sample_stability_layers << ",\n";
    ofs << "    \"sample_stability_over_L\": ";
    write_json_nullable_double(ofs, fractions.sample_stability_over_L);
    ofs << ",\n";
    ofs << "    \"sample_gap_layers\": " << fractions.sample_gap_layers << ",\n";
    ofs << "    \"sample_gap_over_L\": ";
    write_json_nullable_double(ofs, fractions.sample_gap_over_L);
    ofs << ",\n";
    ofs << "    \"z_stab\": " << fractions.z_stab << ",\n";
    ofs << "    \"stop_time\": " << fractions.stop_time << ",\n";
    ofs << "    \"stop_reason\": \"" << fractions.stop_reason << "\",\n";
    ofs << "    \"rho\": ";
    write_json_array(ofs, fractions.rho);
    ofs << ",\n";
    ofs << "    \"t_eq_by_species\": ";
    write_json_nullable_double_array(ofs, fractions.t_eq_by_species);
    ofs << ",\n";
    ofs << "    \"z_stat_by_species\": ";
    write_json_nullable_int_array(ofs, fractions.z_stat_by_species);
    ofs << ",\n";
    ofs << "    \"box_counting_enabled\": false,\n";
    ofs << "    \"window_convention\": \"sample k uses slab [anchor_z[k], anchor_z[k]+L-1] (slab_top_z[k] = anchor_z[k]+L-1), exactly L layers; stab is measured after sample_stability_layers extra layers when all alive species reach anchor_z+L+sample_stability_layers; next anchor advances by L+sample_gap_layers\",\n";
    ofs << "    \"spanning_convention\": \"monochromatic clusters strictly separated by species touching both anchor_z and anchor_z+L-1; for num_colors > 1, strictly the single largest spanning cluster per species (at most 1 per species) is kept and stored explicitly in *_by_species arrays (0 / -1 if a species does not span); S_stab, E_stab, SP_stab and hull_length describe the globally largest spanning cluster and other_spanning_* list the remaining spanning clusters in descending site order\",\n";
    ofs << "    \"hull_convention\": \"hull_length counts the number of cluster sites belonging to the accessible exterior hull (spanning cluster sites adjacent to the exterior accessible complement or to the open bottom/top slab boundaries, excluding sites only bordering enclosed cavities); full_boundary_length counts all cluster boundary sites adjacent to any non-cluster site or open boundary; box counting is disabled\",\n";
    ofs << "    \"interspecies_convention\": \"interspecies_contact_bonds/sites count lattice contacts (edges in 2D, faces in 3D) and touching sites between any occupied sites of different species inside the slab; spanning_interspecies_bonds/sites count direct lattice contacts and touching sites strictly between spanning clusters of different species; spanning_interspecies_sites_by_species counts per-species sites of each species largest spanning cluster touching another species largest spanning cluster (sum equals spanning_interspecies_sites); spanning_interface_sites_by_pair and spanning_interface_bonds_by_pair catalog every unordered species pair 'i-j' (1 <= i < j <= num_colors) with the number of interface sites and contact bonds between the largest spanning clusters of species i and j; interspecies_bonds_by_species counts boundary elements of each species largest spanning cluster touching any occupied site of another species (0 when num_colors == 1)\",\n";
    ofs << "    \"memory_convention\": \"dynamic per-layer allocation; layers below the active sliding window are immediately deallocated\"\n";
    ofs << "  },\n";
    ofs << "  \"data\": {\n";
    ofs << "    \"anchor_z\": ";
    write_json_array(ofs, fractions.anchor_z);
    ofs << ",\n";
    ofs << "    \"slab_top_z\": ";
    write_json_array(ofs, fractions.slab_top_z);
    ofs << ",\n";
    ofs << "    \"t_stab\": ";
    write_json_array(ofs, fractions.t_stab);
    ofs << ",\n";
    ofs << "    \"p_stab_bond\": ";
    write_json_array(ofs, fractions.p_stab_bond);
    ofs << ",\n";
    ofs << "    \"p_stab_node\": ";
    write_json_array(ofs, fractions.p_stab_node);
    ofs << ",\n";
    ofs << "    \"p_stab_bond_by_species\": ";
    write_json_nested_array(ofs, fractions.p_stab_bond_by_species);
    ofs << ",\n";
    ofs << "    \"p_stab_node_by_species\": ";
    write_json_nested_array(ofs, fractions.p_stab_node_by_species);
    ofs << ",\n";
    ofs << "    \"num_spanning_clusters\": ";
    write_json_array(ofs, fractions.num_spanning_clusters);
    ofs << ",\n";
    ofs << "    \"S_stab\": ";
    write_json_array(ofs, fractions.S_stab);
    ofs << ",\n";
    ofs << "    \"E_stab\": ";
    write_json_array(ofs, fractions.E_stab);
    ofs << ",\n";
    ofs << "    \"SP_stab\": ";
    write_json_array(ofs, fractions.SP_stab);
    ofs << ",\n";
    ofs << "    \"hull_length\": ";
    write_json_array(ofs, fractions.hull_length);
    ofs << ",\n";
    ofs << "    \"full_boundary_length\": ";
    write_json_array(ofs, fractions.full_boundary_length);
    ofs << ",\n";
    ofs << "    \"largest_spanning_species\": ";
    write_json_array(ofs, fractions.largest_spanning_species);
    ofs << ",\n";
    ofs << "    \"largest_spanning_interspecies_bonds\": ";
    write_json_array(ofs, fractions.largest_spanning_interspecies_bonds);
    ofs << ",\n";
    ofs << "    \"S_stab_by_species\": ";
    write_json_nested_array(ofs, fractions.S_stab_by_species);
    ofs << ",\n";
    ofs << "    \"E_stab_by_species\": ";
    write_json_nested_array(ofs, fractions.E_stab_by_species);
    ofs << ",\n";
    ofs << "    \"SP_stab_by_species\": ";
    write_json_nested_array(ofs, fractions.SP_stab_by_species);
    ofs << ",\n";
    ofs << "    \"hull_length_by_species\": ";
    write_json_nested_array(ofs, fractions.hull_length_by_species);
    ofs << ",\n";
    ofs << "    \"full_boundary_length_by_species\": ";
    write_json_nested_array(ofs, fractions.full_boundary_length_by_species);
    ofs << ",\n";
    ofs << "    \"interspecies_bonds_by_species\": ";
    write_json_nested_array(ofs, fractions.interspecies_bonds_by_species);
    ofs << ",\n";
    auto write_pair_map_array = [&](const std::vector<std::vector<std::pair<std::string, long long>>>& vec) {
        ofs << "[";
        for (std::size_t i = 0; i < vec.size(); ++i) {
            if (i > 0) ofs << ", ";
            ofs << "{";
            for (std::size_t j = 0; j < vec[i].size(); ++j) {
                if (j > 0) ofs << ", ";
                ofs << "\"" << vec[i][j].first << "\": " << vec[i][j].second;
            }
            ofs << "}";
        }
        ofs << "]";
    };
    ofs << "    \"spanning_interspecies_sites_by_species\": ";
    write_json_nested_array(ofs, fractions.spanning_interspecies_sites_by_species);
    ofs << ",\n";
    ofs << "    \"spanning_interface_sites_by_pair\": ";
    write_pair_map_array(fractions.spanning_interface_sites_by_pair);
    ofs << ",\n";
    ofs << "    \"spanning_interface_bonds_by_pair\": ";
    write_pair_map_array(fractions.spanning_interface_bonds_by_pair);
    ofs << ",\n";
    ofs << "    \"other_spanning_sites\": ";
    write_json_nested_array(ofs, fractions.other_spanning_sites);
    ofs << ",\n";
    ofs << "    \"other_spanning_bonds\": ";
    write_json_nested_array(ofs, fractions.other_spanning_bonds);
    ofs << ",\n";
    ofs << "    \"other_spanning_sp\": ";
    write_json_nested_array(ofs, fractions.other_spanning_sp);
    ofs << ",\n";
    ofs << "    \"other_spanning_hull\": ";
    write_json_nested_array(ofs, fractions.other_spanning_hull);
    ofs << ",\n";
    ofs << "    \"other_spanning_species\": ";
    write_json_nested_array(ofs, fractions.other_spanning_species);
    ofs << ",\n";
    ofs << "    \"other_spanning_interspecies_bonds\": ";
    write_json_nested_array(ofs, fractions.other_spanning_interspecies_bonds);
    ofs << ",\n";
    ofs << "    \"interspecies_contact_bonds\": ";
    write_json_array(ofs, fractions.interspecies_contact_bonds);
    ofs << ",\n";
    ofs << "    \"interspecies_contact_sites\": ";
    write_json_array(ofs, fractions.interspecies_contact_sites);
    ofs << ",\n";
    ofs << "    \"spanning_interspecies_bonds\": ";
    write_json_array(ofs, fractions.spanning_interspecies_bonds);
    ofs << ",\n";
    ofs << "    \"spanning_interspecies_sites\": ";
    write_json_array(ofs, fractions.spanning_interspecies_sites);
    ofs << "\n";
    ofs << "  }\n";
    ofs << "}\n";
}

namespace {

void write_json_string_array(std::ostream& os, const std::vector<std::string>& v)
{
    os << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        os << "\"" << v[i] << "\"";
        if (i + 1 < v.size()) os << ", ";
    }
    os << "]";
}

// Equal weight per scale; average box counts over offsets before taking logs.
void write_dimension_fit(std::ostream& os, const std::map<int, double>& counts, int L)
{
    std::vector<std::pair<double, double>> points;
    int min_scale = 0, max_scale = 0;
    for (const auto& row : counts) {
        if (row.first < 2 || row.first > L / 4 || row.second <= 1.0) continue;
        if (min_scale == 0) min_scale = row.first;
        max_scale = row.first;
        points.emplace_back(std::log(static_cast<double>(L) / row.first), std::log(row.second));
    }
    os << "{\"value\": ";
    double xx = 0, xy = 0, yy = 0;
    if (points.size() >= 3) {
        double mx = 0, my = 0;
        for (const auto& p : points) { mx += p.first; my += p.second; }
        mx /= points.size(); my /= points.size();
        for (const auto& p : points) {
            xx += (p.first - mx) * (p.first - mx);
            xy += (p.first - mx) * (p.second - my);
            yy += (p.second - my) * (p.second - my);
        }
    }
    if (xx > 0) os << std::setprecision(17) << xy / xx;
    else os << "null";
    os << ", \"r_squared\": ";
    if (xx > 0 && yy > 0) os << std::min(1.0, xy * xy / (xx * yy));
    else os << "null";
    os << ", \"num_scales\": " << points.size()
       << ", \"min_scale\": " << min_scale << ", \"max_scale\": " << max_scale
       << ", \"reason_if_undefined\": \""
       << (xx > 0 ? "" : "fewer_than_three_valid_scales") << "\"}";
}

void write_cluster_dimensions(std::ostream& os, const FractalClusterCounts& cluster)
{
    std::map<int, std::pair<double, int>> sums;
    for (const auto& row : cluster.component_box_counts) {
        sums[row.epsilon].first += row.num_boxes;
        ++sums[row.epsilon].second;
    }
    std::map<int, double> bulk, path;
    for (const auto& row : sums) bulk[row.first] = row.second.first / row.second.second;
    for (const auto& row : cluster.minimum_path_yardstick.counts) path[row.R] = row.num_spheres;
    os << "      \"d_bulk\": ";
    write_dimension_fit(os, bulk, cluster.L);
    os << ",\n      \"d_min\": ";
    write_dimension_fit(os, path, cluster.L);
    os << ",\n";
}

void write_fractal_box_rows(std::ostream& os,
                            const std::vector<FractalBoxCountRow>& rows,
                            const int indent)
{
    const std::string pad(static_cast<std::size_t>(indent), ' ');
    os << "[";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        os << "\n" << pad << "{";
        os << "\"epsilon\": " << row.epsilon << ", ";
        os << "\"offset_id\": " << row.offset_id << ", ";
        os << "\"offset\": ";
        write_json_array(os, row.offset);
        os << ", \"num_boxes\": " << row.num_boxes << "}";
        if (i + 1 < rows.size()) os << ",";
    }
    if (!rows.empty()) os << "\n" << std::string(static_cast<std::size_t>(std::max(0, indent - 2)), ' ');
    os << "]";
}

void write_fractal_yardstick_rows(std::ostream& os,
                                  const std::vector<FractalYardstickRow>& rows,
                                  const int indent)
{
    const std::string pad(static_cast<std::size_t>(indent), ' ');
    os << "[";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        os << "\n" << pad << "{";
        os << "\"R\": " << row.R << ", ";
        os << "\"num_spheres\": " << row.num_spheres << "}";
        if (i + 1 < rows.size()) os << ",";
    }
    if (!rows.empty()) os << "\n" << std::string(static_cast<std::size_t>(std::max(0, indent - 2)), ' ');
    os << "]";
}

void write_fractal_minimum_path_yardstick(std::ostream& os,
                                          const FractalMinimumPathYardstick& path,
                                          const int indent)
{
    const std::string pad(static_cast<std::size_t>(indent), ' ');
    os << "{\n";
    os << pad << "\"defined\": " << (path.defined ? "true" : "false") << ",\n";
    os << pad << "\"reason_if_undefined\": \"" << path.reason_if_undefined << "\",\n";
    os << pad << "\"path_length\": " << path.path_length << ",\n";
    os << pad << "\"base_site\": " << path.base_site << ",\n";
    os << pad << "\"top_site\": " << path.top_site << ",\n";
    os << pad << "\"base_coordinates\": ";
    write_json_array(os, path.base_coordinates);
    os << ",\n";
    os << pad << "\"top_coordinates\": ";
    write_json_array(os, path.top_coordinates);
    os << ",\n";
    os << pad << "\"counts\": ";
    write_fractal_yardstick_rows(os, path.counts, indent + 2);
    os << "\n" << std::string(static_cast<std::size_t>(std::max(0, indent - 2)), ' ') << "}";
}

void write_fractal_distance_bins(std::ostream& os,
                                 const std::vector<FractalDistanceBin>& bins,
                                 const int indent)
{
    const std::string pad(static_cast<std::size_t>(indent), ' ');
    os << "[";
    for (std::size_t i = 0; i < bins.size(); ++i) {
        const auto& bin = bins[i];
        os << "\n" << pad << "{";
        os << "\"r_lower\": " << std::setprecision(17) << bin.r_lower << ", ";
        os << "\"r_upper\": " << std::setprecision(17) << bin.r_upper << ", ";
        os << "\"r_center\": " << std::setprecision(17) << bin.r_center << ", ";
        os << "\"count\": " << bin.count << ", ";
        os << "\"sum_r\": " << std::setprecision(17) << bin.sum_r << ", ";
        os << "\"sum_r2\": " << std::setprecision(17) << bin.sum_r2 << ", ";
        os << "\"sum_ell\": " << std::setprecision(17) << bin.sum_ell << ", ";
        os << "\"sum_ell2\": " << std::setprecision(17) << bin.sum_ell2 << ", ";
        os << "\"sum_r_ell\": " << std::setprecision(17) << bin.sum_r_ell << ", ";
        os << "\"min_r\": ";
        if (bin.count > 0) os << std::setprecision(17) << bin.min_r; else os << "null";
        os << ", \"max_r\": ";
        if (bin.count > 0) os << std::setprecision(17) << bin.max_r; else os << "null";
        os << ", \"min_ell\": ";
        if (bin.count > 0) os << bin.min_ell; else os << "null";
        os << ", \"r_at_min_ell\": ";
        if (bin.count > 0 && std::isfinite(bin.r_at_min_ell)) {
            os << std::setprecision(17) << bin.r_at_min_ell;
        } else {
            os << "null";
        }
        os << ", \"max_ell\": ";
        if (bin.count > 0) os << bin.max_ell; else os << "null";
        os << "}";
        if (i + 1 < bins.size()) os << ",";
    }
    if (!bins.empty()) os << "\n" << std::string(static_cast<std::size_t>(std::max(0, indent - 2)), ' ');
    os << "]";
}

void write_fractal_radial_min_path(std::ostream& os,
                                   const std::vector<FractalOriginDistances>& origins,
                                   const int max_chemical_distance,
                                   const int indent)
{
    const std::string pad(static_cast<std::size_t>(indent), ' ');
    std::size_t n_bins = 0;
    for (const auto& origin : origins) {
        n_bins = std::max(n_bins, origin.bins.size());
    }

    os << "[";
    bool first = true;
    for (std::size_t bi = 0; bi < n_bins; ++bi) {
        long long count = 0;
        double sum_r = 0.0;
        int min_ell = std::numeric_limits<int>::max();
        double r_at_min_ell = std::numeric_limits<double>::quiet_NaN();
        int max_ell = 0;
        double r_lower = std::numeric_limits<double>::quiet_NaN();
        double r_upper = std::numeric_limits<double>::quiet_NaN();
        double r_center = std::numeric_limits<double>::quiet_NaN();

        for (const auto& origin : origins) {
            if (bi >= origin.bins.size()) continue;
            const auto& bin = origin.bins[bi];
            if (bin.count <= 0) continue;
            if (!std::isfinite(r_lower)) {
                r_lower = bin.r_lower;
                r_upper = bin.r_upper;
                r_center = bin.r_center;
            }
            count += bin.count;
            sum_r += bin.sum_r;
            max_ell = std::max(max_ell, bin.max_ell);
            if (bin.min_ell < min_ell ||
                (bin.min_ell == min_ell &&
                 std::isfinite(bin.r_at_min_ell) &&
                 (!std::isfinite(r_at_min_ell) || bin.r_at_min_ell < r_at_min_ell))) {
                min_ell = bin.min_ell;
                r_at_min_ell = bin.r_at_min_ell;
            }
        }

        if (count <= 0) continue;
        if (!first) os << ",";
        first = false;
        os << "\n" << pad << "{";
        os << "\"bin_index\": " << bi << ", ";
        os << "\"r_lower\": ";
        write_json_nullable_double(os, r_lower);
        os << ", \"r_upper\": ";
        write_json_nullable_double(os, r_upper);
        os << ", \"r_center\": ";
        write_json_nullable_double(os, r_center);
        os << ", \"r_mean\": " << std::setprecision(17) << (sum_r / static_cast<double>(count));
        os << ", \"r_at_min_ell\": ";
        write_json_nullable_double(os, r_at_min_ell);
        os << ", \"ell_min\": " << min_ell;
        os << ", \"ell_max\": " << max_ell;
        os << ", \"truncated\": "
           << ((max_chemical_distance > 0 && max_ell >= max_chemical_distance) ? "true" : "false");
        os << ", \"pairs\": " << count;
        os << "}";
    }
    if (!first) os << "\n" << std::string(static_cast<std::size_t>(std::max(0, indent - 2)), ' ');
    os << "]";
}

} // namespace

void save_data::save_fractal_counts_json(const RawFractionsSeries& fractions,
                                         const std::string& filename_json) const
{
    if (fractions.fractal_counts.empty()) return;

    const std::filesystem::path out_path(filename_json);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream ofs(filename_json);
    if (!ofs) {
        throw std::runtime_error(
            std::string("[save_fractal_counts_json] nao abriu: ") + filename_json);
    }

    ofs << "{\n";
    ofs << "  \"meta\": {\n";
    ofs << "    \"mode\": \"fractal_counts\",\n";
    ofs << "    \"source_mode\": \"raw_fractions\",\n";
    ofs << "    \"dim\": " << fractions.dim << ",\n";
    ofs << "    \"L\": " << fractions.L << ",\n";
    ofs << "    \"seed\": " << fractions.seed << ",\n";
    ofs << "    \"num_colors\": " << fractions.num_colors << ",\n";
    ofs << "    \"type_percolation\": \"" << fractions.type_percolation << "\",\n";
    ofs << "    \"num_samples\": " << fractions.fractal_counts.size() << ",\n";
    ofs << "    \"schema_version\": 3,\n";
    ofs << "    \"box_counting_enabled\": false,\n";
    ofs << "    \"spanning_definition\": \"monochromatic_connected_inside_slab_touching_bottom_and_top\",\n";
    ofs << "    \"cluster_order\": \"num_sites_descending_then_num_bonds_descending_then_component_seed_ascending\"\n";
    ofs << "  },\n";
    ofs << "  \"samples\": [";
    for (std::size_t si = 0; si < fractions.fractal_counts.size(); ++si) {
        const auto& collected = fractions.fractal_counts[si];
        ofs << "\n    {\n      \"sample_index\": " << collected.sample_index
            << ",\n      \"anchor_z\": " << collected.anchor_z
            << ",\n      \"slab_top_z\": " << collected.slab_top_z
            << ",\n      \"t_stab\": " << collected.t_stab
            << ",\n      \"num_spanning_clusters\": " << collected.spanning_clusters.size()
            << ",\n      \"largest_spanning_cluster_index\": "
            << (collected.spanning_clusters.empty() ? "null" : "0")
            << ",\n      \"interspecies_contact_bonds\": " << collected.interspecies_contact_bonds
            << ",\n      \"interspecies_contact_sites\": " << collected.interspecies_contact_sites
            << ",\n      \"spanning_interspecies_bonds\": " << collected.spanning_interspecies_bonds
            << ",\n      \"spanning_interspecies_sites\": " << collected.spanning_interspecies_sites
            << ",\n      \"spanning_clusters\": [";
        for (std::size_t ci = 0; ci < collected.spanning_clusters.size(); ++ci) {
            const auto& sample = collected.spanning_clusters[ci];
            ofs << "\n    {\n";
            ofs << "      \"eligible\": " << (sample.eligible ? "true" : "false") << ",\n";
            ofs << "      \"sample_index\": " << sample.sample_index << ",\n";
            ofs << "      \"species\": " << sample.species << ",\n";
            ofs << "      \"dim\": " << sample.dim << ",\n";
            ofs << "      \"L\": " << sample.L << ",\n";
            ofs << "      \"anchor_z\": " << sample.anchor_z << ",\n";
            ofs << "      \"slab_top_z\": " << sample.slab_top_z << ",\n";
            ofs << "      \"t_stab\": " << sample.t_stab << ",\n";
            ofs << "      \"type_percolation\": \"" << sample.type_percolation << "\",\n";
            ofs << "      \"boundary_conditions\": ";
            write_json_string_array(ofs, sample.boundary_conditions);
            ofs << ",\n";
            ofs << "      \"cluster_index\": " << ci << ",\n";
            ofs << "      \"component\": {\n";
            ofs << "        \"num_sites\": " << sample.largest_component_sites << ",\n";
            ofs << "        \"num_bonds\": " << sample.largest_component_bonds << ",\n";
            ofs << "        \"component_seed\": " << sample.largest_component_seed << ",\n";
            ofs << "        \"total_occupied_sites\": " << sample.total_occupied_sites << ",\n";
            ofs << "        \"total_active_bonds\": " << sample.total_active_bonds << "\n";
            ofs << "      },\n";
            ofs << "      \"hull_length\": " << sample.hull_length << ",\n";
            ofs << "      \"full_boundary_length\": " << sample.full_boundary_length << ",\n";
            ofs << "      \"interspecies_boundary_length\": " << sample.interspecies_boundary_length << ",\n";
            ofs << "      \"shortest_path_edges\": " << sample.shortest_path_edges << ",\n";
            ofs << "      \"minimum_path_yardstick\": ";
            write_fractal_minimum_path_yardstick(ofs, sample.minimum_path_yardstick, 8);
            ofs << "\n    }";
            if (ci + 1 < collected.spanning_clusters.size()) ofs << ",";
        }
        ofs << "\n      ]\n    }";
        if (si + 1 < fractions.fractal_counts.size()) ofs << ",";
    }
    if (!fractions.fractal_counts.empty()) ofs << "\n  ";
    ofs << "]\n";
    ofs << "}\n";
}

void save_data::save_network_compact_bin(const NetworkCompact& net,
                                        const std::string& filename) const
{
    const std::filesystem::path out_path(filename);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    if (!net.write_binary(filename)) {
        throw std::runtime_error("save_network_compact_bin: falha ao gravar " + filename);
    }
}

void save_data::save_animation_overlay_json(const NetworkCompact& net,
                                            const PercolationSeries& ps,
                                            const int dim,
                                            const int L,
                                            const std::string& filename) const
{
    if (L <= 0) {
        throw std::runtime_error("save_animation_overlay_json: L invalido");
    }
    if (dim != 2 && dim != 3) {
        throw std::runtime_error("save_animation_overlay_json: dim deve ser 2 ou 3");
    }

    const fs::path out_path(filename);
    if (!out_path.parent_path().empty()) {
        fs::create_directories(out_path.parent_path());
    }

    const std::size_t n_colors = std::max<std::size_t>(
        ps.z_stat_by_species.size(),
        ps.species_final_status.size());
    const int layer_size = dim == 3 ? L * L : L;

    auto z_of_pos = [layer_size](const NetworkCompact::index_t pos_flat) -> int {
        return static_cast<int>(pos_flat / static_cast<NetworkCompact::index_t>(layer_size));
    };

    auto compute_for_color = [&](const int color_idx,
                                 std::vector<NetworkCompact::index_t>& component_positions,
                                 std::vector<NetworkCompact::index_t>& path_positions,
                                 bool& spans_window) {
        component_positions.clear();
        path_positions.clear();
        spans_window = false;

        if (color_idx < 0 ||
            color_idx >= static_cast<int>(ps.z_stat_by_species.size())) {
            return;
        }

        const int z_bottom = ps.z_stat_by_species[static_cast<std::size_t>(color_idx)];
        if (z_bottom < 0) return;
        const int z_top = z_bottom + L;
        const uint8_t species_value = static_cast<uint8_t>(color_idx + 1);

        std::vector<uint8_t> in_slab(static_cast<std::size_t>(net.N), 0);
        std::vector<uint8_t> visited(static_cast<std::size_t>(net.N), 0);
        std::vector<NetworkCompact::index_t> slab_nodes;

        for (NetworkCompact::index_t node = 0; node < net.N; ++node) {
            if (net.species[static_cast<std::size_t>(node)] != species_value) continue;
            const int z = z_of_pos(net.pos_flat[static_cast<std::size_t>(node)]);
            if (z < z_bottom || z > z_top) continue;
            in_slab[static_cast<std::size_t>(node)] = 1;
            slab_nodes.push_back(node);
        }

        std::vector<NetworkCompact::index_t> best_nodes;
        bool best_spans = false;
        std::deque<NetworkCompact::index_t> queue;
        std::vector<NetworkCompact::index_t> current;

        for (const NetworkCompact::index_t seed : slab_nodes) {
            if (visited[static_cast<std::size_t>(seed)]) continue;

            current.clear();
            bool touches_bottom = false;
            bool touches_top = false;
            visited[static_cast<std::size_t>(seed)] = 1;
            queue.push_back(seed);

            while (!queue.empty()) {
                const NetworkCompact::index_t u = queue.front();
                queue.pop_front();
                current.push_back(u);

                const int z = z_of_pos(net.pos_flat[static_cast<std::size_t>(u)]);
                touches_bottom = touches_bottom || (z == z_bottom);
                touches_top = touches_top || (z == z_top);

                const NetworkCompact::index_t nb = net.neighbors_start(u);
                const NetworkCompact::index_t ne = net.neighbors_end(u);
                for (NetworkCompact::index_t ei = nb; ei < ne; ++ei) {
                    const NetworkCompact::index_t v =
                        net.edges[static_cast<std::size_t>(ei)];
                    if (v >= net.N) continue;
                    if (!in_slab[static_cast<std::size_t>(v)] ||
                        visited[static_cast<std::size_t>(v)]) {
                        continue;
                    }
                    visited[static_cast<std::size_t>(v)] = 1;
                    queue.push_back(v);
                }
            }

            const bool current_spans = touches_bottom && touches_top;
            if ((current_spans && !best_spans) ||
                (current_spans == best_spans && current.size() > best_nodes.size())) {
                best_spans = current_spans;
                best_nodes = current;
            }
        }

        if (best_nodes.empty()) return;
        spans_window = best_spans;
        component_positions.reserve(best_nodes.size());
        std::vector<uint8_t> in_best(static_cast<std::size_t>(net.N), 0);
        for (const NetworkCompact::index_t node : best_nodes) {
            in_best[static_cast<std::size_t>(node)] = 1;
            component_positions.push_back(net.pos_flat[static_cast<std::size_t>(node)]);
        }
        std::sort(component_positions.begin(), component_positions.end());

        std::vector<NetworkCompact::index_t> parent(
            static_cast<std::size_t>(net.N),
            std::numeric_limits<NetworkCompact::index_t>::max());
        std::deque<NetworkCompact::index_t> bfs;
        NetworkCompact::index_t target =
            std::numeric_limits<NetworkCompact::index_t>::max();

        for (const NetworkCompact::index_t node : best_nodes) {
            const int z = z_of_pos(net.pos_flat[static_cast<std::size_t>(node)]);
            if (z != z_bottom) continue;
            parent[static_cast<std::size_t>(node)] = node;
            bfs.push_back(node);
        }

        while (!bfs.empty() &&
               target == std::numeric_limits<NetworkCompact::index_t>::max()) {
            const NetworkCompact::index_t u = bfs.front();
            bfs.pop_front();
            const int z = z_of_pos(net.pos_flat[static_cast<std::size_t>(u)]);
            if (z == z_top) {
                target = u;
                break;
            }

            const NetworkCompact::index_t nb = net.neighbors_start(u);
            const NetworkCompact::index_t ne = net.neighbors_end(u);
            for (NetworkCompact::index_t ei = nb; ei < ne; ++ei) {
                const NetworkCompact::index_t v =
                    net.edges[static_cast<std::size_t>(ei)];
                if (v >= net.N) continue;
                if (!in_best[static_cast<std::size_t>(v)] ||
                    parent[static_cast<std::size_t>(v)] !=
                        std::numeric_limits<NetworkCompact::index_t>::max()) {
                    continue;
                }
                parent[static_cast<std::size_t>(v)] = u;
                bfs.push_back(v);
            }
        }

        if (target == std::numeric_limits<NetworkCompact::index_t>::max()) return;

        std::vector<NetworkCompact::index_t> path_nodes;
        for (NetworkCompact::index_t cur = target;; cur = parent[static_cast<std::size_t>(cur)]) {
            path_nodes.push_back(cur);
            if (parent[static_cast<std::size_t>(cur)] == cur) break;
        }
        std::reverse(path_nodes.begin(), path_nodes.end());
        path_positions.reserve(path_nodes.size());
        for (const NetworkCompact::index_t node : path_nodes) {
            path_positions.push_back(net.pos_flat[static_cast<std::size_t>(node)]);
        }
    };

    std::ofstream ofs(out_path);
    if (!ofs) {
        throw std::runtime_error("save_animation_overlay_json: falha ao abrir " + filename);
    }

    ofs << "{\n";
    ofs << "  \"format\": \"sop_animation_overlay_v1\",\n";
    ofs << "  \"dim\": " << dim << ",\n";
    ofs << "  \"L\": " << L << ",\n";
    ofs << "  \"layers\": \"z_stab,z_stab_plus_L,z_stab_plus_2_5L\",\n";
    ofs << "  \"by_color\": [\n";

    for (std::size_t c = 0; c < n_colors; ++c) {
        std::vector<NetworkCompact::index_t> component_positions;
        std::vector<NetworkCompact::index_t> path_positions;
        bool spans_window = false;
        compute_for_color(static_cast<int>(c), component_positions, path_positions, spans_window);

        const int z_stat = c < ps.z_stat_by_species.size()
            ? ps.z_stat_by_species[c]
            : -1;
        ofs << "    {\n";
        ofs << "      \"color_index\": " << c << ",\n";
        ofs << "      \"species_value\": " << (c + 1) << ",\n";
        ofs << "      \"z_stab\": " << z_stat << ",\n";
        ofs << "      \"z_stab_plus_L\": " << (z_stat >= 0 ? z_stat + L : -1) << ",\n";
        ofs << "      \"z_stab_plus_2_5L\": " << (z_stat >= 0 ? z_stat + (5 * L + 1) / 2 : -1) << ",\n";
        ofs << "      \"spans_window\": " << (spans_window ? "true" : "false") << ",\n";
        ofs << "      \"giant_component_pos_flat\": ";
        write_json_array(ofs, component_positions);
        ofs << ",\n";
        ofs << "      \"shortest_path_pos_flat\": ";
        write_json_array(ofs, path_positions);
        ofs << "\n";
        ofs << "    }";
        if (c + 1 < n_colors) ofs << ",";
        ofs << "\n";
    }

    ofs << "  ]\n";
    ofs << "}\n";
}

void save_data::save_lateral_observables_csv(
    const std::string& output_dir,
    const std::string& sample_id,
    const LateralObservablesSeries& observables) const
{
    const fs::path out_dir(output_dir);
    if (!out_dir.empty()) {
        fs::create_directories(out_dir);
    }

    const fs::path legacy_corr_path = out_dir / "lateral_correlation_time.csv";
    const fs::path legacy_sus_path = out_dir / "lateral_susceptibility_time.csv";
    std::error_code ec;
    fs::remove(legacy_corr_path, ec);
    fs::remove(legacy_sus_path, ec);

    const fs::path corr_path = out_dir / (sample_id + "_lateral_correlation_time.csv");
    std::ofstream corr(corr_path);
    if (!corr) {
        throw std::runtime_error("save_lateral_observables_csv: falha ao abrir " + corr_path.string());
    }

    corr << "sample_id,dim,L,t,f_t,r_max,n_rows,C_norm_mean,C_norm_std,C_norm_absmax,r_at_absmax,valid_norm_mean,pair_count_mean,boundary_mode";
    if (std::isfinite(observables.f_T)) corr << ",f_T";
    if (std::isfinite(observables.p0)) corr << ",p0";
    if (std::isfinite(observables.P0)) corr << ",P0";
    if (std::isfinite(observables.c)) corr << ",c";
    if (!observables.type_percolation.empty()) corr << ",type_perc";
    if (observables.seed >= 0) corr << ",seed";
    if (std::isfinite(observables.t_stat)) corr << ",t_stat";
    corr << "\n";

    if (!observables.correlation_summary_rows.empty()) {
        for (const auto& row : observables.correlation_summary_rows) {
            corr << sample_id << ',' << observables.dim << ',' << observables.L << ',' << row.t << ',';
            corr << std::setprecision(17) << row.f_t << ',' << row.r_max << ',' << row.n_rows << ','
                 << row.C_norm_mean << ',' << row.C_norm_std << ',' << row.C_norm_absmax << ','
                 << row.r_at_absmax << ',' << row.valid_norm_mean << ',' << row.pair_count_mean << ','
                 << observables.boundary_mode;
            if (std::isfinite(observables.f_T)) corr << ',' << observables.f_T;
            if (std::isfinite(observables.p0)) corr << ',' << observables.p0;
            if (std::isfinite(observables.P0)) corr << ',' << observables.P0;
            if (std::isfinite(observables.c)) corr << ',' << observables.c;
            if (!observables.type_percolation.empty()) corr << ',' << observables.type_percolation;
            if (observables.seed >= 0) corr << ',' << observables.seed;
            if (std::isfinite(observables.t_stat)) corr << ',' << observables.t_stat;
            corr << '\n';
        }
    } else {
        int current_t = std::numeric_limits<int>::min();
        int n_rows = 0;
        double c_sum = 0.0;
        double c_sumsq = 0.0;
        double c_absmax = 0.0;
        int r_at_absmax = 0;
        double valid_sum = 0.0;
        double pair_count_sum = 0.0;
        double f_t = 0.0;

        auto flush_summary = [&]() {
            if (n_rows <= 0) return;
            const double mean = c_sum / static_cast<double>(n_rows);
            const double variance = (n_rows > 1)
                ? std::max(0.0, (c_sumsq - static_cast<double>(n_rows) * mean * mean) /
                                  static_cast<double>(n_rows - 1))
                : 0.0;
            corr << sample_id << ',' << observables.dim << ',' << observables.L << ',' << current_t << ',';
            corr << std::setprecision(17) << f_t << ',' << observables.r_max << ',' << n_rows << ','
                 << mean << ',' << std::sqrt(variance) << ',' << c_absmax << ','
                 << r_at_absmax << ',' << (valid_sum / static_cast<double>(n_rows)) << ','
                 << (pair_count_sum / static_cast<double>(n_rows)) << ',' << observables.boundary_mode;
            if (std::isfinite(observables.f_T)) corr << ',' << observables.f_T;
            if (std::isfinite(observables.p0)) corr << ',' << observables.p0;
            if (std::isfinite(observables.P0)) corr << ',' << observables.P0;
            if (std::isfinite(observables.c)) corr << ',' << observables.c;
            if (!observables.type_percolation.empty()) corr << ',' << observables.type_percolation;
            if (observables.seed >= 0) corr << ',' << observables.seed;
            if (std::isfinite(observables.t_stat)) corr << ',' << observables.t_stat;
            corr << '\n';
        };

        for (const auto& row : observables.correlation_rows) {
            if (current_t != row.t) {
                flush_summary();
                current_t = row.t;
                n_rows = 0;
                c_sum = 0.0;
                c_sumsq = 0.0;
                c_absmax = 0.0;
                r_at_absmax = 0;
                valid_sum = 0.0;
                pair_count_sum = 0.0;
                f_t = row.f_t;
            }
            c_sum += row.C_norm;
            c_sumsq += row.C_norm * row.C_norm;
            if (std::fabs(row.C_norm) > c_absmax) {
                c_absmax = std::fabs(row.C_norm);
                r_at_absmax = row.r;
            }
            valid_sum += static_cast<double>(row.valid_norm);
            pair_count_sum += static_cast<double>(row.pair_count);
            ++n_rows;
        }
        flush_summary();
    }

    const fs::path sus_path = out_dir / (sample_id + "_lateral_susceptibility_time.csv");
    std::ofstream sus(sus_path);
    if (!sus) {
        throw std::runtime_error("save_lateral_observables_csv: falha ao abrir " + sus_path.string());
    }

    sus << "sample_id,dim,L,t,f_t,r_max,chi_raw_incl0,chi_raw_excl0,chi_norm_incl0,chi_norm_excl0,n_valid_norm,boundary_mode";
    if (std::isfinite(observables.f_T)) sus << ",f_T";
    if (std::isfinite(observables.p0)) sus << ",p0";
    if (std::isfinite(observables.P0)) sus << ",P0";
    if (std::isfinite(observables.c)) sus << ",c";
    if (!observables.type_percolation.empty()) sus << ",type_perc";
    if (observables.seed >= 0) sus << ",seed";
    if (std::isfinite(observables.t_stat)) sus << ",t_stat";
    sus << "\n";

    for (const auto& row : observables.susceptibility_rows) {
        sus << sample_id << ',' << observables.dim << ',' << observables.L << ',' << row.t << ',';
        sus << std::setprecision(17) << row.f_t << ',' << row.r_max << ',' << row.chi_raw_incl0 << ','
            << row.chi_raw_excl0 << ',' << row.chi_norm_incl0 << ',' << row.chi_norm_excl0 << ','
            << row.n_valid_norm << ',' << observables.boundary_mode;
        if (std::isfinite(observables.f_T)) sus << ',' << observables.f_T;
        if (std::isfinite(observables.p0)) sus << ',' << observables.p0;
        if (std::isfinite(observables.P0)) sus << ',' << observables.P0;
        if (std::isfinite(observables.c)) sus << ',' << observables.c;
        if (!observables.type_percolation.empty()) sus << ',' << observables.type_percolation;
        if (observables.seed >= 0) sus << ',' << observables.seed;
        if (std::isfinite(observables.t_stat)) sus << ',' << observables.t_stat;
        sus << '\n';
    }
}

void save_data::save_reanalysis_json(const ReanalysisResult& result,
                                     const std::string& filename_json) const
{
    std::ofstream ofs(filename_json);
    if (!ofs) {
        throw std::runtime_error(
            std::string("[save_reanalysis_json] não abriu: ") + filename_json);
    }

    ofs << "{\n";
    ofs << "  \"t_eq\": ";
    write_json_nullable_double(ofs, result.t_eq);
    ofs << ",\n";

    write_subgraph_json(ofs, "pre_teq", result.pre_teq, true);
    write_subgraph_json(ofs, "post_teq", result.post_teq, false);

    ofs << "}\n";
}

void save_data::save_reanalysis_networks(const ReanalysisResult& result,
                                         const std::string& filename_preteq_npz,
                                         const std::string& filename_posteq_npz) const
{
    // Save reanalysis networks as compact binaries (.bin)
    std::string pre = filename_preteq_npz;
    std::string post = filename_posteq_npz;
    if (pre.size() >= 4 && pre.substr(pre.size()-4) == ".npz") pre = pre.substr(0, pre.size()-4) + ".bin";
    if (post.size() >= 4 && post.substr(post.size()-4) == ".npz") post = post.substr(0, post.size()-4) + ".bin";
    save_network_as_npz(result.pre_teq.net, pre);
    save_network_as_npz(result.post_teq.net, post);
}

void save_data::save_surfaces_as_npz(const SurfacesCuts& surfaces,
                                     const std::string& filename) const
{
    // Save surfaces as JSON file instead of NPZ.
    std::string out = filename;
    if (out.size() >= 4 && out.substr(out.size()-4) == ".npz") {
        out = out.substr(0, out.size()-4) + ".json";
    } else if (out.size() >= 5 && out.substr(out.size()-5) == ".json") {
        // ok
    } else {
        out += ".json";
    }

    const fs::path out_path(out);
    if (!out_path.parent_path().empty()) fs::create_directories(out_path.parent_path());

    std::ofstream ofs(out);
    if (!ofs) throw std::runtime_error("save_surfaces_as_npz: falha abrindo " + out);

    ofs << "{\n";
    ofs << "  \"surface_preteq\": [\n";
    for (size_t i = 0; i < surfaces.surface_preteq.size(); ++i) {
        const auto &p = surfaces.surface_preteq[i];
        ofs << "    [" << p.x << ", " << p.y << ", " << p.z << ", " << p.color_index << "]";
        if (i + 1 < surfaces.surface_preteq.size()) ofs << ",\n";
        else ofs << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"surface_posteq\": [\n";
    for (size_t i = 0; i < surfaces.surface_posteq.size(); ++i) {
        const auto &p = surfaces.surface_posteq[i];
        ofs << "    [" << p.x << ", " << p.y << ", " << p.z << ", " << p.color_index << "]";
        if (i + 1 < surfaces.surface_posteq.size()) ofs << ",\n";
        else ofs << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
}
