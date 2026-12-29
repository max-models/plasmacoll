// The implicit Landau step of every cell, solved cell by cell; the threads share the cells.
//
// The C++ version (CPU); landau_step_numpy.py next to this file has the same arguments and
// documents them. The algorithm is that of plasmacoll.landau (`_implicit`, `_iterate`, `_Blocks`,
// `_anderson`, `_gonzalez`), which runs all cells together: here a cell takes its iterations and
// half steps on its own, with its arrays in the cache.

#include "plasmacoll/kernels/landau_cell.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <vector>

namespace {

using plasmacoll::Vectors;
using Array = std::vector<double>;

constexpr double INFINITE = std::numeric_limits<double>::infinity();
// Most pairs of a species in a cell whose Gaussians are kept between the density and the score
// (4 MB, about 1000 markers): beyond the cache, evaluating them again is as fast.
constexpr int64_t MAX_KEPT_PAIRS = 512 * 1024;

struct Limits {
    double softening, tolerance, round_off, min_determinant;
    int64_t max_iterations, acceleration, halvings, stall;
    bool same, discrete_gradient;
};

// The species of a cell: its markers are `count` from `first` of the arrays of the cell.
struct Species {
    int64_t first, count;
    double mass, width, alpha;
};

// The markers of one cell, those of the first species first: arrays of vectors are three rows
// of `size` values.
class Cell {
public:
    Cell(const Limits& limits, std::map<int64_t, int64_t>& evaluations)
        : limits_(limits), evaluations_(evaluations) {}

    void set(const Species* species, double coef) {
        num_species_ = limits_.same ? 1 : 2;
        size_ = 0;
        for (int s = 0; s < num_species_; ++s) {
            species_[s] = species[s];
            size_ += species[s].count;
        }
        coef_ = coef;
        const double narrow =
            limits_.same ? species[0].width : std::min(species[0].width, species[1].width);
        delta2_ = limits_.softening * narrow * (limits_.softening * narrow);
        weights.resize(static_cast<size_t>(size_));
        const size_t vectors = static_cast<size_t>(3 * size_);
        for (Array* array : {&score_, &scaled_, &drift_, &middle_, &current_, &image_, &raw_,
                             &residual_, &last_residual_, &last_image_, &plain_score_, &scored_at_,
                             &ended_at_})
            array->resize(vectors);
        density_.resize(weights.size());
        end_density_.resize(weights.size());
        inverse_.resize(weights.size());
        int64_t pairs = 0;
        for (int s = 0; s < num_species_; ++s)
            pairs = std::max(pairs, species_[s].count * (species_[s].count - 1) / 2);
        keep_ = pairs <= MAX_KEPT_PAIRS;
        if (keep_ && static_cast<int64_t>(kept_.size()) < pairs)
            kept_.resize(static_cast<size_t>(pairs));
    }

    // Step from `start` to `end`; returns the last change of a step that did not converge.
    // `node` numbers the steps: 2 node and 2 node + 1 are the halves of step `node`.
    double step(int64_t node, double dt, int64_t halvings, const Array& start, Array& end) {
        moments(start);
        start_density_.resize(weights.size());
        scores(start, start_density_, false);
        move(dt, start, start, end);
        bool lost = false;
        for (const double value : end) lost |= !(std::abs(value) <= std::numeric_limits<double>::max());
        for (size_t n = 0; n < end.size(); ++n) raw_[n] = end[n] - start[n];
        precondition(dt, start, raw_, residual_);
        for (size_t n = 0; n < end.size(); ++n) current_[n] = start[n] + residual_[n];
        int64_t taken = 0;
        const double failure = iterate(dt, start, end, taken);
        int64_t& most = evaluations_[node];
        most = std::max(most, taken + 1);
        if (halvings == 0) return failure;
        // shorter steps do not help a cell whose rates are not numbers from the start
        if (lost) return INFINITE;
        if (!(failure > 0.0)) return 0.0;
        Array half(end.size());
        const double first = step(2 * node, 0.5 * dt, halvings - 1, start, half);
        const double second = step(2 * node + 1, 0.5 * dt, halvings - 1, half, end);
        return std::max(first, second);
    }

    Array weights;

private:
    Vectors rows(Array& array, int64_t first) const {
        return Vectors(array.data(), array.data() + size_, array.data() + 2 * size_).from(first);
    }
    Vectors rows(const Array& array, int64_t first) const {
        return rows(const_cast<Array&>(array), first);
    }

    // The weight, mean velocity and squared spread of every species.
    void moments(const Array& start) {
        for (int s = 0; s < num_species_; ++s) {
            const double* const w = weights.data() + species_[s].first;
            const Vectors v = rows(start, species_[s].first);
            double total = 0.0, x = 0.0, y = 0.0, z = 0.0, spread = 0.0;
            for (int64_t p = 0; p < species_[s].count; ++p) {
                total += w[p];
                x += w[p] * v.x[p];
                y += w[p] * v.y[p];
                z += w[p] * v.z[p];
            }
            const double safe = total > 0.0 ? total : 1.0;
            x /= safe;
            y /= safe;
            z /= safe;
            for (int64_t p = 0; p < species_[s].count; ++p) {
                const double ux = v.x[p] - x, uy = v.y[p] - y, uz = v.z[p] - z;
                spread += w[p] * (ux * ux + uy * uy + uz * uz);
            }
            moments_[s] = {total, x, y, z, spread / safe};
        }
    }

    // Whether the velocities of a species are within the tolerance of `last`, where its sums were
    // taken (now noted in `last` if not): then the sums hold. Cold ions settle iterations before
    // the electrons they collide with. The drift is always evaluated, so momentum and energy do
    // not depend on this.
    bool settled(const Species& own, const Array& velocities, Array& last, bool known) const {
        const double most = limits_.tolerance * own.width;
        bool near = known;
        for (int d = 0; near && d < 3; ++d)
            for (int64_t p = d * size_ + own.first; near && p < d * size_ + own.first + own.count; ++p)
                near = std::abs(velocities[p] - last[p]) <= most;
        if (!near) copy(own, velocities, last);
        return near;
    }

    void copy(const Species& own, const Array& from, Array& to) const {
        for (int d = 0; d < 3; ++d)
            std::copy_n(from.data() + d * size_ + own.first, own.count,
                        to.data() + d * size_ + own.first);
    }

    void density(const Species& own, const Array& velocities, Array& out, double* kept) {
        const double* const w = weights.data() + own.first;
        double* const f = out.data() + own.first;
        plasmacoll::cell_density(rows(velocities, own.first), w, own.count,
                                 0.5 / (own.width * own.width), f, kept);
        for (int64_t p = 0; p < own.count; ++p) {
            const double value = f[p] - (1.0 - own.alpha) * w[p];
            // a cell whose markers all have no weight: any density gives a score of 0
            f[p] = value > 0.0 ? value : 1.0;
        }
    }

    // The densities (to `out`) and scores at `velocities`; `known`: this step has taken some.
    void scores(const Array& velocities, Array& out, bool known) {
        for (int s = 0; s < num_species_; ++s) {
            const Species& own = species_[s];
            if (!settled(own, velocities, scored_at_, known)) {
                double* const kept = keep_ ? kept_.data() : nullptr;
                density(own, velocities, out, kept);
                plasmacoll::cell_score(rows(velocities, own.first), weights.data() + own.first,
                                       own.count, 0.5 / (own.width * own.width),
                                       out.data() + own.first, rows(plain_score_, own.first),
                                       inverse_.data(), kept);
            }
            copy(own, plain_score_, score_);
        }
    }

    // `start` moved by dt at the rate of `velocities` and the scores, to `out`.
    void move(double dt, const Array& start, const Array& velocities, Array& out) {
        for (int s = 0; s < num_species_; ++s) {
            const Species& own = species_[s];
            for (int d = 0; d < 3; ++d)
                for (int64_t p = d * size_ + own.first; p < d * size_ + own.first + own.count; ++p)
                    scaled_[p] = score_[p] / own.mass;
        }
        const Species &a = species_[0], &b = species_[num_species_ - 1];
        plasmacoll::cell_drift(rows(velocities, a.first), rows(scaled_, a.first),
                               weights.data() + a.first, a.count, rows(velocities, b.first),
                               rows(scaled_, b.first), weights.data() + b.first, b.count, delta2_,
                               limits_.same, rows(drift_, a.first), rows(drift_, b.first));
        for (int s = 0; s < num_species_; ++s) {
            const Species& own = species_[s];
            const double rate = dt / own.mass * coef_;
            for (int d = 0; d < 3; ++d)
                for (int64_t p = d * size_ + own.first; p < d * size_ + own.first + own.count; ++p)
                    out[p] = start[p] - rate * drift_[p];
        }
    }

    // Gonzalez's correction of the scores at the middle of `start` and `end`.
    void discrete_gradient(const Array& start, const Array& end, bool known) {
        for (int s = 0; s < num_species_; ++s)
            if (!settled(species_[s], end, ended_at_, known))
                density(species_[s], end, end_density_, nullptr);
        const Vectors v0 = rows(start, 0), v1 = rows(end, 0), g = rows(score_, 0);
        double excess = 0.0, norm = 0.0;
        for (int64_t p = 0; p < size_; ++p) {
            const double x = v1.x[p] - v0.x[p], y = v1.y[p] - v0.y[p], z = v1.z[p] - v0.z[p];
            excess += weights[p] * (g.x[p] * x + g.y[p] * y + g.z[p] * z -
                                    std::log(end_density_[p] / start_density_[p]));
            norm += weights[p] * (x * x + y * y + z * z);
        }
        const double lambda = norm > 0.0 ? excess / norm : 0.0;
        for (size_t n = 0; n < score_.size(); ++n) score_[n] -= lambda * (end[n] - start[n]);
    }

    // `residual` divided by the 3 x 3 block of every marker (`_Blocks` in landau.py), to `out`.
    void precondition(double dt, const Array& velocities, const Array& residual, Array& out) {
        if (limits_.same) {
            out = residual;
            return;
        }
        for (int i = 0; i < 2; ++i) {
            const Species& own = species_[i];
            const Moments& other = moments_[1 - i];
            const Vectors v = rows(velocities, own.first), g = rows(score_, own.first);
            const Vectors f = rows(residual, own.first), o = rows(out, own.first);
            const double soft = delta2_ + other.spread;
            const double rate = 0.5 * dt / own.mass * coef_ * other.weight;
#pragma omp simd
            for (int64_t p = 0; p < own.count; ++p) {
                const double ux = v.x[p] - other.x, uy = v.y[p] - other.y, uz = v.z[p] - other.z;
                const double gx = g.x[p] / own.mass, gy = g.y[p] / own.mass, gz = g.z[p] / own.mass;
                const double uu = ux * ux + uy * uy + uz * uz;
                const double ug = ux * gx + uy * gy + uz * gz;
                const double gg = gx * gx + gy * gy + gz * gz;
                double r2 = uu + soft;
                r2 = r2 > 0.0 ? r2 : 1.0;  // at the mean of a single marker
                const double k = rate / (r2 * std::sqrt(r2));
                // the block is alpha I + g (c u)^T + u (d u - k g)^T
                const double alpha = 1.0 - k * ug;
                const double c = k * (2.0 - 3.0 * uu / r2);
                const double d = 3.0 * k * ug / r2;
                const double k00 = alpha + c * ug, k01 = c * uu;
                const double k10 = d * ug - k * gg, k11 = alpha + d * uu - k * ug;
                const double det = alpha * (k00 * k11 - k01 * k10);
                const bool safe = std::abs(det) > limits_.min_determinant;
                const double inverse = safe ? 1.0 / (safe ? det : 1.0) : 0.0;
                const double scale = safe ? 1.0 / (safe ? alpha : 1.0) : 1.0;
                const double uf = ux * f.x[p] + uy * f.y[p] + uz * f.z[p];
                const double gf = gx * f.x[p] + gy * f.y[p] + gz * f.z[p];
                const double along_g = inverse * ((k01 * d - k11 * c) * uf - k01 * k * gf);
                const double along_u = inverse * ((k10 * c - k00 * d) * uf + k00 * k * gf);
                o.x[p] = scale * f.x[p] + gx * along_g + ux * along_u;
                o.y[p] = scale * f.y[p] + gy * along_g + uy * along_u;
                o.z[p] = scale * f.z[p] + gz * along_g + uz * along_u;
            }
        }
    }

    // The largest component of raw_ in Gaussian widths, infinite if one is not a number.
    double largest_change() const {
        double largest = 0.0;
        int64_t lost = 0;
        for (int s = 0; s < num_species_; ++s) {
            const Species& own = species_[s];
            double most = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double* const f = raw_.data() + d * size_ + own.first;
#pragma omp simd reduction(max : most) reduction(+ : lost)
                for (int64_t p = 0; p < own.count; ++p) {
                    const double value = std::abs(f[p]);
                    most = value > most ? value : most;
                    lost += value == value ? 0 : 1;
                }
            }
            largest = std::max(largest, most / own.width);
        }
        return lost > 0 ? INFINITE : largest;
    }

    // Solve the step by fixed-point iteration from current_; `end` gets the last image.
    double iterate(double dt, const Array& start, Array& end, int64_t& taken) {
        double previous = INFINITE, best = INFINITE;
        int64_t best_at = 0;
        depth_ = 0;
        newest_ = -1;
        while (true) {
            for (size_t n = 0; n < middle_.size(); ++n) middle_[n] = 0.5 * (start[n] + current_[n]);
            scores(middle_, density_, taken > 0);
            if (limits_.discrete_gradient) discrete_gradient(start, current_, taken > 0);
            move(dt, start, middle_, end);
            taken += 1;
            for (size_t n = 0; n < raw_.size(); ++n) raw_[n] = end[n] - current_[n];
            const double change = largest_change();
            const bool converged = change <= limits_.tolerance ||
                                   (change < limits_.round_off && change >= 0.5 * previous);
            if (change < best) {
                best = change;
                best_at = taken;
            }
            // the image, not the iterate: only the map keeps momentum to round-off
            if (converged) return 0.0;
            if (taken - best_at >= limits_.stall || taken >= limits_.max_iterations - 1)
                return change;
            previous = change;
            precondition(dt, middle_, raw_, residual_);
            for (size_t n = 0; n < raw_.size(); ++n) image_[n] = current_[n] + residual_[n];
            for (int s = 0; s < num_species_; ++s) {
                const Species& own = species_[s];
                for (int d = 0; d < 3; ++d)
                    for (int64_t p = d * size_ + own.first; p < d * size_ + own.first + own.count; ++p)
                        residual_[p] /= own.width;
            }
            if (taken > 1 && limits_.acceleration > 0) remember();
            std::swap(last_residual_, residual_);
            std::swap(last_image_, image_);
            current_ = last_image_;
            if (depth_ > 0) mix();
        }
    }

    // Keep the differences of the residual and the image from the last ones, at most
    // `acceleration` of them, and their products.
    void remember() {
        const int64_t most = limits_.acceleration;
        newest_ = (newest_ + 1) % most;
        if (static_cast<int64_t>(residuals_.size()) <= newest_) {
            residuals_.emplace_back();
            images_.emplace_back();
        }
        depth_ = std::min(depth_ + 1, most);
        Array &f = residuals_[newest_], &g = images_[newest_];
        f.resize(raw_.size());
        g.resize(raw_.size());
        for (size_t n = 0; n < f.size(); ++n) f[n] = residual_[n] - last_residual_[n];
        for (size_t n = 0; n < g.size(); ++n) g[n] = image_[n] - last_image_[n];
        if (static_cast<int64_t>(products_.size()) < depth_) products_.resize(depth_);
        for (Array& row : products_) row.resize(products_.size());
        for (int64_t i = 0; i < depth_; ++i)
            products_[i][newest_] = products_[newest_][i] = dot(residuals_[i], f);
    }

    static double dot(const Array& a, const Array& b) {
        double sum = 0.0;
        const double *const x = a.data(), *const y = b.data();
        const int64_t count = static_cast<int64_t>(a.size());
#pragma omp simd reduction(+ : sum)
        for (int64_t n = 0; n < count; ++n) sum += x[n] * y[n];
        return sum;
    }

    // Anderson's acceleration (type II): current_ less the combination of the last changes of
    // the image that would cancel most of the last residual.
    void mix() {
        const int64_t m = depth_;
        double trace = 0.0;
        for (int64_t i = 0; i < m; ++i) trace += products_[i][i];
        // a small Tikhonov term keeps a (nearly) degenerate history solvable
        const double regular = 1e-10 * trace + 1e-300;
        matrix_.resize(static_cast<size_t>(m * (m + 1)));
        const auto at = [&](int64_t i, int64_t j) -> double& { return matrix_[i * (m + 1) + j]; };
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < m; ++j) at(i, j) = products_[i][j] + (i == j ? regular : 0.0);
            at(i, m) = dot(residuals_[i], last_residual_);
        }
        // Gaussian elimination with row pivoting
        for (int64_t k = 0; k < m; ++k) {
            int64_t pivot = k;
            for (int64_t i = k + 1; i < m; ++i)
                if (std::abs(at(i, k)) > std::abs(at(pivot, k))) pivot = i;
            if (pivot != k)
                for (int64_t j = k; j <= m; ++j) std::swap(at(k, j), at(pivot, j));
            for (int64_t i = k + 1; i < m; ++i) {
                const double factor = at(i, k) / at(k, k);
                for (int64_t j = k; j <= m; ++j) at(i, j) -= factor * at(k, j);
            }
        }
        for (int64_t i = m - 1; i >= 0; --i) {
            for (int64_t j = i + 1; j < m; ++j) at(i, m) -= at(i, j) * at(j, m);
            at(i, m) /= at(i, i);
            const double gamma = at(i, m);
            const Array& g = images_[i];
            for (size_t n = 0; n < current_.size(); ++n) current_[n] -= gamma * g[n];
        }
    }

    struct Moments {
        double weight, x, y, z, spread;
    };

    const Limits& limits_;
    std::map<int64_t, int64_t>& evaluations_;
    int num_species_ = 0;
    int64_t size_ = 0;
    Species species_[2] = {};
    Moments moments_[2] = {};
    double coef_ = 0.0, delta2_ = 0.0;
    Array start_density_, density_, end_density_, score_, scaled_, drift_, inverse_, kept_;
    // the scores before Gonzalez's correction, and the velocities of the last sums of each species
    Array plain_score_, scored_at_, ended_at_;
    bool keep_ = false;
    Array middle_, current_, image_, raw_, residual_, last_residual_, last_image_;
    // the history of the acceleration, a ring of `depth_` entries
    std::vector<Array> residuals_, images_, products_;
    Array matrix_;
    int64_t depth_ = 0, newest_ = -1;
};

}  // namespace

template <typename S, typename W>
void landau_step(
    int64_t* start_a, const int64_t* start_a_shape,
    int64_t* start_b, const int64_t*,
    S* velocities_a, const int64_t* velocities_a_shape,
    S* velocities_b, const int64_t* velocities_b_shape,
    W* weights_a, const int64_t*,
    W* weights_b, const int64_t*,
    double* coef, const int64_t*,
    double* widths, const int64_t*,
    double* alphas, const int64_t*,
    double* constants, const int64_t*,
    int64_t* limits, const int64_t*,
    int64_t same,
    int64_t discrete_gradient,
    double* result, const int64_t*) {
    const int64_t num_cells = start_a_shape[0] - 1;
    const Limits all{constants[3], constants[4], constants[5], constants[6], limits[0], limits[1],
                     limits[2],    limits[3],    same != 0,    discrete_gradient != 0};
    const int64_t* const starts[2] = {start_a, start_b};
    S* const velocities[2] = {velocities_a, velocities_b};
    const int64_t lengths[2] = {velocities_a_shape[1], velocities_b_shape[1]};
    const W* const weights[2] = {weights_a, weights_b};
    std::map<int64_t, int64_t> evaluations;
    double worst = 0.0;
#pragma omp parallel reduction(max : worst)
    {
        std::map<int64_t, int64_t> own;
        Cell cell(all, own);
        Array start, end;
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < num_cells; ++c) {
            Species species[2];
            int64_t size = 0;
            for (int s = 0; s < (all.same ? 1 : 2); ++s) {
                const int64_t count = starts[s][c + 1] - starts[s][c];
                species[s] = {size, count, constants[s], widths[s * num_cells + c],
                              alphas[s * num_cells + c]};
                size += count;
            }
            cell.set(species, coef[c]);
            start.resize(static_cast<size_t>(3 * size));
            end.resize(start.size());
            // copy the markers of the cell in, step and copy them back
            const auto each = [&](const auto& visit) {
                for (int s = 0; s < (all.same ? 1 : 2); ++s)
                    for (int64_t p = 0; p < species[s].count; ++p)
                        for (int d = 0; d < 3; ++d)
                            visit(velocities[s][d * lengths[s] + starts[s][c] + p],
                                  d * size + species[s].first + p);
            };
            for (int s = 0; s < (all.same ? 1 : 2); ++s)
                for (int64_t p = 0; p < species[s].count; ++p)
                    cell.weights[species[s].first + p] =
                        static_cast<double>(weights[s][starts[s][c] + p]);
            each([&](const S& value, int64_t n) { start[n] = static_cast<double>(value); });
            const double change = cell.step(1, constants[2], all.halvings, start, end);
            worst = change > worst ? change : worst;
            each([&](S& value, int64_t n) { value = static_cast<S>(end[n]); });
        }
#pragma omp critical
        for (const auto& [node, taken] : own) evaluations[node] = std::max(evaluations[node], taken);
    }
    int64_t total = 0;
    for (const auto& [node, taken] : evaluations) total += taken;
    result[0] = static_cast<double>(total);
    result[1] = worst;
}
