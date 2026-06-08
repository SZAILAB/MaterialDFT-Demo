#include "symmetry.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>

namespace materialdft {

namespace {

// Wrap to [0, 1)
double wrap01(double x) {
    double y = std::fmod(x, 1.0);
    if (y < 0.0) y += 1.0;
    return y;
}

// Periodic distance
double periodic_delta(double a, double b) {
    double d = a - b;
    return d - std::round(d);
}

bool periodic_close(const Vec3d& a, const Vec3d& b, double tol) {
    return std::abs(periodic_delta(a[0], b[0])) <= tol
        && std::abs(periodic_delta(a[1], b[1])) <= tol
        && std::abs(periodic_delta(a[2], b[2])) <= tol;
}

double canonicalize_bz_component(double x) {
    double y = x - std::floor(x + 0.5);
    if (std::abs(y) < 1e-12) {
        return 0.0;
    }
    if (std::abs(y + 0.5) < 1e-12) {
        return 0.5;
    }
    return y;
}

Vec3d canonicalize_kpoint(Vec3d k) {
    for (int d = 0; d < 3; ++d) {
        k[d] = canonicalize_bz_component(k[d]);
    }
    return k;
}

int negative_component_count(const Vec3d& v) {
    int n = 0;
    for (int d = 0; d < 3; ++d) {
        if (v[d] < -1e-12) {
            ++n;
        }
    }
    return n;
}

// Wrap k to [-0.5, 0.5)
double wrap_to_first_bz(double x) {
    return x - std::floor(x + 0.5);
}

// Generate all 3x3 integer matrices with entries in {-1,0,1} and |det|=1.
// Returns column-major Mat3i (exactly 386 candidates).
//
// CONVENTION: We enumerate a_{row,col} values (matching Python's row-major
// iteration order). Then store in column-major: M[col][row] = a_{row,col}.
std::vector<Mat3i> candidate_integer_rotations() {
    std::vector<Mat3i> out;
    out.reserve(386);

    const int vals[] = {-1, 0, 1};
    for (int a00 : vals) for (int a01 : vals) for (int a02 : vals)
    for (int a10 : vals) for (int a11 : vals) for (int a12 : vals)
    for (int a20 : vals) for (int a21 : vals) for (int a22 : vals) {
        // Determinant in row-major convention:
        int det = a00*(a11*a22 - a12*a21)
                - a01*(a10*a22 - a12*a20)
                + a02*(a10*a21 - a11*a20);
        if (det != 1 && det != -1) continue;

        // Store column-major: M[col][row] = a_{row,col}
        Mat3i m{};
        m[0][0] = a00; m[0][1] = a10; m[0][2] = a20;
        m[1][0] = a01; m[1][1] = a11; m[1][2] = a21;
        m[2][0] = a02; m[2][1] = a12; m[2][2] = a22;
        out.push_back(m);
    }
    return out;
}

// Try to find translation + permutation for a given rotation.
bool find_atomic_permutation(
    const Mat3d& rot_d,
    const std::vector<std::string>& elements,
    const std::vector<Vec3d>& frac_positions,
    double tol_frac,
    Vec3d& t_out,
    std::vector<int>& perm_out
) {
    const int n = static_cast<int>(frac_positions.size());
    if (n == 0) return false;

    const int ref = 0;
    const Vec3d rot_ref = matvec(rot_d, frac_positions[ref]);

    for (int j_ref = 0; j_ref < n; ++j_ref) {
        if (elements[j_ref] != elements[ref]) continue;

        Vec3d t;
        for (int d = 0; d < 3; ++d) {
            t[d] = wrap01(frac_positions[j_ref][d] - rot_ref[d]);
        }

        std::vector<bool> used(n, false);
        std::vector<int> perm(n, -1);
        bool ok = true;

        for (int i = 0; i < n; ++i) {
            Vec3d rotated = matvec(rot_d, frac_positions[i]);
            Vec3d mapped;
            for (int d = 0; d < 3; ++d) {
                mapped[d] = wrap01(rotated[d] + t[d]);
            }

            int match = -1;
            for (int j = 0; j < n; ++j) {
                if (used[j] || elements[j] != elements[i]) continue;
                if (periodic_close(mapped, frac_positions[j], tol_frac)) {
                    match = j;
                    break;
                }
            }
            if (match < 0) { ok = false; break; }
            used[match] = true;
            perm[i] = match;
        }

        if (ok) {
            t_out = t;
            perm_out = std::move(perm);
            return true;
        }
    }
    return false;
}

// Union-find for equivalent groups
std::vector<std::vector<int>> build_equivalent_groups(
    const std::vector<std::vector<int>>& all_perms,
    int n_atoms
) {
    std::vector<int> parent(n_atoms);
    std::iota(parent.begin(), parent.end(), 0);

    std::function<int(int)> find = [&](int x) -> int {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };

    auto unite = [&](int a, int b) {
        int ra = find(a), rb = find(b);
        if (ra != rb) parent[rb] = ra;
    };

    for (const auto& perm : all_perms) {
        for (int i = 0; i < static_cast<int>(perm.size()); ++i) {
            unite(i, perm[i]);
        }
    }

    std::map<int, std::vector<int>> groups;
    for (int i = 0; i < n_atoms; ++i) {
        groups[find(i)].push_back(i);
    }

    std::vector<std::vector<int>> result;
    result.reserve(groups.size());
    for (auto& [_, g] : groups) {
        std::sort(g.begin(), g.end());
        result.push_back(std::move(g));
    }
    return result;
}

// Positive modulo: ((x % n) + n) % n — always returns [0, n)
int posmod(int x, int n) {
    return ((x % n) + n) % n;
}

Mat3i reciprocal_rotation(const Mat3i& direct_rotation) {
    const Mat3d reciprocal = transpose3(inv3(to_mat3d(direct_rotation)));
    Mat3i out{};
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            const double value = reciprocal[c][r];
            const int rounded = static_cast<int>(std::llround(value));
            if (std::abs(value - static_cast<double>(rounded)) > 1.0e-10) {
                throw std::runtime_error("reciprocal_rotation: non-integer reciprocal rotation");
            }
            out[c][r] = rounded;
        }
    }
    return out;
}

bool better_representative(const Vec3d& candidate, const Vec3d& current) {
    const Vec3d cand = canonicalize_kpoint(candidate);
    const Vec3d cur = canonicalize_kpoint(current);

    int neg_c = negative_component_count(cand);
    int neg_r = negative_component_count(cur);
    if (neg_c != neg_r) return neg_c < neg_r;

    for (int d = 0; d < 3; ++d) {
        if (std::abs(cand[d] - cur[d]) > 1e-12) {
            return cand[d] > cur[d];
        }
    }
    return false;
}

bool canonical_less(const Vec3d& lhs, const Vec3d& rhs) {
    const Vec3d lhs_k = canonicalize_kpoint(lhs);
    const Vec3d rhs_k = canonicalize_kpoint(rhs);

    const int lhs_neg = negative_component_count(lhs_k);
    const int rhs_neg = negative_component_count(rhs_k);
    if (lhs_neg != rhs_neg) {
        return lhs_neg < rhs_neg;
    }

    for (int d = 2; d >= 0; --d) {
        const double diff = lhs_k[d] - rhs_k[d];
        if (std::abs(diff) > 1e-12) {
            return diff < 0.0;
        }
    }
    return false;
}

void sort_ibz_points_canonical(IbzMap& ibz) {
    const int n_ibz = static_cast<int>(ibz.ibz_points.size());
    if (n_ibz <= 1) {
        return;
    }

    std::vector<int> perm(static_cast<std::size_t>(n_ibz));
    std::iota(perm.begin(), perm.end(), 0);
    std::stable_sort(
        perm.begin(),
        perm.end(),
        [&](int a, int b) {
            return canonical_less(
                ibz.ibz_points[static_cast<std::size_t>(a)].frac,
                ibz.ibz_points[static_cast<std::size_t>(b)].frac);
        });

    std::vector<int> old_to_new(static_cast<std::size_t>(n_ibz), -1);
    std::vector<KPoint> sorted_points;
    sorted_points.reserve(static_cast<std::size_t>(n_ibz));
    for (int new_idx = 0; new_idx < n_ibz; ++new_idx) {
        const int old_idx = perm[static_cast<std::size_t>(new_idx)];
        old_to_new[static_cast<std::size_t>(old_idx)] = new_idx;
        sorted_points.push_back(ibz.ibz_points[static_cast<std::size_t>(old_idx)]);
    }

    for (int& idx : ibz.full_to_ibz) {
        if (idx >= 0 && idx < n_ibz) {
            idx = old_to_new[static_cast<std::size_t>(idx)];
        }
    }
    ibz.ibz_points = std::move(sorted_points);
}

// Convert integer grid index (p,q,r) to fractional k-point coordinate.
// s2[d] is twice the KPOINTS user shift in numerator units.
Vec3d index_to_frac(int p, int q, int r,
                    const std::array<int, 3>& grid,
                    const std::string& scheme,
                    const int s2[3]) {
    Vec3d frac;
    int idx[3] = {p, q, r};
    for (int d = 0; d < 3; ++d) {
        if (scheme == "Gamma") {
            frac[d] = static_cast<double>(2 * idx[d] + s2[d]) /
                       (2.0 * static_cast<double>(grid[d]));
        } else {
            frac[d] = static_cast<double>(2 * idx[d] + s2[d] + 1 - grid[d]) /
                       (2.0 * static_cast<double>(grid[d]));
        }
        frac[d] = wrap_to_first_bz(frac[d]);
        if (std::abs(frac[d] + 0.5) < 1e-12) {
            frac[d] = 0.5;
        }
    }
    return frac;
}

} // anonymous namespace

SymmetryInfo detect_symmetry_operations(
    const Mat3d& lattice_ang,
    const std::vector<std::string>& elements,
    const std::vector<Vec3d>& frac_positions,
    double tol_metric,
    double tol_frac
) {
    if (elements.size() != frac_positions.size()) {
        throw std::invalid_argument(
            "detect_symmetry_operations: elements and frac_positions size mismatch");
    }

    if (std::abs(det3(lattice_ang)) < 1e-30) {
        throw std::invalid_argument(
            "detect_symmetry_operations: degenerate lattice (det ~ 0)");
    }

    // POSCAR row i is stored as internal lattice vector column i.
    // Direct fractional column coordinates preserve the metric A^T A.
    const Mat3d G = matmul(transpose3(lattice_ang), lattice_ang);
    const Mat3d A_col_inv = inv3(lattice_ang);

    static const std::vector<Mat3i> candidates = candidate_integer_rotations();

    std::vector<SymmetryOperation> operations;
    using RotKey = std::array<int, 9>;
    std::set<RotKey> seen_keys;

    for (const auto& rot : candidates) {
        const Mat3d rot_d = to_mat3d(rot);

        // Metric preservation: R^T G R == G
        const Mat3d check = matmul(matmul(transpose3(rot_d), G), rot_d);
        if (max_abs_diff(check, G) > tol_metric) continue;

        Vec3d t;
        std::vector<int> perm;
        if (!find_atomic_permutation(rot_d, elements, frac_positions, tol_frac, t, perm))
            continue;

        // Dedup by rotation key
        RotKey key;
        for (int c = 0; c < 3; ++c)
            for (int r = 0; r < 3; ++r)
                key[c * 3 + r] = rot[c][r];
        if (seen_keys.count(key)) continue;
        seen_keys.insert(key);

        // Cartesian rotation in column-vector convention: C = A * R * A^{-1}.
        const Mat3d cart_rot = matmul(matmul(lattice_ang, rot_d), A_col_inv);

        operations.push_back(SymmetryOperation{rot, t, cart_rot, std::move(perm)});
    }

    // Fallback: identity
    if (operations.empty()) {
        Mat3i identity{};
        identity[0][0] = 1; identity[1][1] = 1; identity[2][2] = 1;
        Mat3d identity_d{};
        identity_d[0][0] = 1.0; identity_d[1][1] = 1.0; identity_d[2][2] = 1.0;
        std::vector<int> id_perm(frac_positions.size());
        std::iota(id_perm.begin(), id_perm.end(), 0);
        operations.push_back(SymmetryOperation{
            identity, Vec3d{0.0, 0.0, 0.0}, identity_d, std::move(id_perm)});
    }

    // Build equivalent groups
    std::vector<std::vector<int>> all_perms;
    all_perms.reserve(operations.size());
    for (const auto& op : operations) {
        all_perms.push_back(op.permutation);
    }
    auto groups = build_equivalent_groups(all_perms, static_cast<int>(frac_positions.size()));

    return SymmetryInfo{std::move(operations), std::move(groups)};
}

void check_klattice_basic(
    const Mat3d& lattice_ang,
    const std::array<int, 3>& grid
) {
    Mat3d G_inv = inv3(matmul(transpose3(lattice_ang), lattice_ang));
    double len2[3] = {G_inv[0][0], G_inv[1][1], G_inv[2][2]};

    auto eq = [](double a, double b) {
        return std::abs(a - b) < 1e-4 * std::max(std::abs(a), std::abs(b));
    };

    if (eq(len2[0], len2[1]) && grid[0] != grid[1])
        throw std::invalid_argument(
            "k-lattice incompatible: |b1| ~ |b2| but N1 != N2. "
            "Use equal subdivisions for equivalent reciprocal axes, or set ISYM=0.");
    if (eq(len2[0], len2[2]) && grid[0] != grid[2])
        throw std::invalid_argument(
            "k-lattice incompatible: |b1| ~ |b3| but N1 != N3. "
            "Use equal subdivisions for equivalent reciprocal axes, or set ISYM=0.");
    if (eq(len2[1], len2[2]) && grid[1] != grid[2])
        throw std::invalid_argument(
            "k-lattice incompatible: |b2| ~ |b3| but N2 != N3. "
            "Use equal subdivisions for equivalent reciprocal axes, or set ISYM=0.");
}

void check_grid_rotation_compatibility(
    const std::array<int, 3>& grid,
    const std::string& scheme,
    const Vec3d& shift,
    const std::vector<SymmetryOperation>& operations
) {
    (void)grid;
    (void)operations;
    if (scheme == "Gamma") return;

    for (int d = 0; d < 3; ++d) {
        double s = shift[d];
        if (std::abs(s) > 1e-12 && std::abs(s - 0.5) > 1e-12
            && std::abs(s + 0.5) > 1e-12 && std::abs(s - 1.0) > 1e-12) {
            throw std::invalid_argument(
                "non-standard shift not supported with symmetry. "
                "Use shift = 0 or 0.5, or set ISYM=0.");
        }
    }
}

namespace {

IbzMap reduce_kmesh_to_ibz_integer(
    const std::vector<KPoint>& kpoints,
    const std::array<int, 3>& grid,
    const std::string& scheme,
    const Vec3d& shift,
    const std::vector<SymmetryOperation>& operations,
    bool include_time_reversal
) {
    const int n1 = grid[0], n2 = grid[1], n3 = grid[2];
    const int n_total = n1 * n2 * n3;
    if (n_total == 0) return IbzMap{{}, {}};

    int s2[3];
    for (int d = 0; d < 3; ++d) s2[d] = static_cast<int>(std::round(2.0 * shift[d]));

    std::vector<int> hash_table(n_total, 0);
    std::vector<KPoint> ibz_points;
    std::vector<int> full_to_ibz(n_total, -1);

    auto hash_idx = [&](int p, int q, int r) -> int {
        return p * n2 * n3 + q * n3 + r;
    };

    auto apply_rot = [&](const Mat3i& R, int p, int q, int r) -> Vec3i {
        const Mat3i Rk = reciprocal_rotation(R);
        if (scheme == "Gamma") {
            Vec3i pv = {2*p + s2[0], 2*q + s2[1], 2*r + s2[2]};
            Vec3i rotated = matvec(Rk, pv);
            return {posmod((rotated[0] - s2[0]) / 2, n1),
                    posmod((rotated[1] - s2[1]) / 2, n2),
                    posmod((rotated[2] - s2[2]) / 2, n3)};
        } else {
            Vec3i m = {2*p + s2[0] + 1 - n1,
                       2*q + s2[1] + 1 - n2,
                       2*r + s2[2] + 1 - n3};
            Vec3i m_rot = matvec(Rk, m);
            return {posmod((m_rot[0] + n1 - 1 - s2[0]) / 2, n1),
                    posmod((m_rot[1] + n2 - 1 - s2[1]) / 2, n2),
                    posmod((m_rot[2] + n3 - 1 - s2[2]) / 2, n3)};
        }
    };

    auto apply_rot_tr = [&](const Mat3i& R, int p, int q, int r) -> Vec3i {
        const Mat3i Rk = reciprocal_rotation(R);
        if (scheme == "Gamma") {
            Vec3i pv = {2*p + s2[0], 2*q + s2[1], 2*r + s2[2]};
            Vec3i rotated = matvec(Rk, pv);
            return {posmod((-rotated[0] - s2[0]) / 2, n1),
                    posmod((-rotated[1] - s2[1]) / 2, n2),
                    posmod((-rotated[2] - s2[2]) / 2, n3)};
        } else {
            Vec3i m = {2*p + s2[0] + 1 - n1,
                       2*q + s2[1] + 1 - n2,
                       2*r + s2[2] + 1 - n3};
            Vec3i m_rot = matvec(Rk, m);
            return {posmod((-m_rot[0] + n1 - 1 - s2[0]) / 2, n1),
                    posmod((-m_rot[1] + n2 - 1 - s2[1]) / 2, n2),
                    posmod((-m_rot[2] + n3 - 1 - s2[2]) / 2, n3)};
        }
    };

    int unique_count = 0;

    for (int p = 0; p < n1; ++p) {
        for (int q = 0; q < n2; ++q) {
            for (int r = 0; r < n3; ++r) {
                int idx = hash_idx(p, q, r);
                if (hash_table[idx] != 0) continue;

                unique_count++;
                hash_table[idx] = unique_count;
                int weight = 1;
                Vec3d best_frac = canonicalize_kpoint(
                    index_to_frac(p, q, r, grid, scheme, s2));

                for (const auto& op : operations) {
                    Vec3i rot_idx = apply_rot(op.rot_frac, p, q, r);
                    int h_rot = hash_idx(rot_idx[0], rot_idx[1], rot_idx[2]);
                    if (hash_table[h_rot] == 0) {
                        hash_table[h_rot] = unique_count;
                        weight++;
                    }
                    Vec3d cand = canonicalize_kpoint(
                        index_to_frac(rot_idx[0], rot_idx[1], rot_idx[2], grid, scheme, s2));
                    if (better_representative(cand, best_frac)) best_frac = cand;

                    if (include_time_reversal) {
                        Vec3i tr_idx = apply_rot_tr(op.rot_frac, p, q, r);
                        int h_tr = hash_idx(tr_idx[0], tr_idx[1], tr_idx[2]);
                        if (hash_table[h_tr] == 0) {
                            hash_table[h_tr] = unique_count;
                            weight++;
                        }
                        Vec3d cand_tr = canonicalize_kpoint(
                            index_to_frac(tr_idx[0], tr_idx[1], tr_idx[2], grid, scheme, s2));
                        if (better_representative(cand_tr, best_frac)) best_frac = cand_tr;
                    }
                }

                ibz_points.push_back(KPoint{canonicalize_kpoint(best_frac),
                    static_cast<double>(weight) / static_cast<double>(n_total)});
            }
        }
    }

    for (int i = 0; i < n_total; ++i) {
        full_to_ibz[i] = hash_table[i] - 1;
    }

    IbzMap result{std::move(ibz_points), std::move(full_to_ibz)};
    sort_ibz_points_canonical(result);
    return result;
}

IbzMap reduce_kmesh_to_ibz_float(
    const std::vector<KPoint>& kpoints,
    const std::vector<SymmetryOperation>& operations,
    bool include_time_reversal,
    double tol
) {
    const int n_k = static_cast<int>(kpoints.size());
    if (n_k == 0) return IbzMap{{}, {}};

    std::vector<bool> assigned(n_k, false);
    std::vector<int> full_to_ibz(n_k, -1);
    std::vector<KPoint> ibz_points;

    auto equivalent = [&](int i, int j) -> bool {
        const Vec3d& ki = kpoints[i].frac;
        const Vec3d& kj = kpoints[j].frac;
        for (const auto& op : operations) {
            Mat3d rot_d = transpose3(inv3(to_mat3d(op.rot_frac)));
            Vec3d k_rot = matvec(rot_d, ki);
            for (int d = 0; d < 3; ++d) k_rot[d] = wrap_to_first_bz(k_rot[d]);
            if (periodic_close(k_rot, kj, tol)) return true;
            if (include_time_reversal) {
                Vec3d k_tr;
                for (int d = 0; d < 3; ++d)
                    k_tr[d] = wrap_to_first_bz(-k_rot[d]);
                if (periodic_close(k_tr, kj, tol)) return true;
            }
        }
        return false;
    };

    int remaining = n_k;
    int search_start = 0;
    while (remaining > 0) {
        while (search_start < n_k && assigned[search_start]) ++search_start;
        if (search_start >= n_k) break;

        int i0 = search_start;
        double w_sum = 0.0;
        int ibz_idx = static_cast<int>(ibz_points.size());
        Vec3d best_frac = canonicalize_kpoint(kpoints[i0].frac);

        for (int j = i0; j < n_k; ++j) {
            if (assigned[j]) continue;
            if (equivalent(i0, j)) {
                full_to_ibz[j] = ibz_idx;
                assigned[j] = true;
                w_sum += kpoints[j].weight;
                --remaining;
                const Vec3d cand = canonicalize_kpoint(kpoints[j].frac);
                if (better_representative(cand, best_frac)) {
                    best_frac = cand;
                }
            }
        }

        ibz_points.push_back(KPoint{canonicalize_kpoint(best_frac), w_sum});
    }

    double total = 0.0;
    for (const auto& kp : ibz_points) total += kp.weight;
    if (total > 0.0) {
        for (auto& kp : ibz_points) kp.weight /= total;
    }

    IbzMap result{std::move(ibz_points), std::move(full_to_ibz)};
    sort_ibz_points_canonical(result);
    return result;
}

} // anonymous namespace

IbzMap reduce_kmesh_to_ibz(
    const std::vector<KPoint>& kpoints,
    const std::array<int, 3>& grid,
    const std::string& scheme,
    const Vec3d& shift,
    const std::vector<SymmetryOperation>& operations,
    bool include_time_reversal,
    double tol
) {
    if (scheme == "Explicit") {
        return reduce_kmesh_to_ibz_float(kpoints, operations, include_time_reversal, tol);
    }
    bool mixed_shift = false;
    bool has_shift = false;
    bool has_unshifted_axis = false;
    for (double s : shift) {
        const double s_mod = s - std::floor(s);
        if (std::abs(s_mod) > 1e-12) {
            has_shift = true;
        } else {
            has_unshifted_axis = true;
        }
    }
    mixed_shift = has_shift && has_unshifted_axis;
    if (mixed_shift) {
        return reduce_kmesh_to_ibz_float(kpoints, operations, include_time_reversal, tol);
    }
    return reduce_kmesh_to_ibz_integer(kpoints, grid, scheme, shift, operations, include_time_reversal);
}

} // namespace materialdft
