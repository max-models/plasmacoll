// The implicit Landau step of every cell: the solver loop of plasmacoll.landau in C++.
//
// The C++ version (CPU); landau_step_numpy.py next to this file has the same arguments and
// documents them, and runs the array operations of plasmacoll.landau (_implicit, _iterate,
// _Blocks, _anderson), which this file follows step by step. A thread takes a cell from its
// start to its converged end, so its markers stay in the cache, a converged cell costs nothing
// more, and every pair is evaluated once. See fast_math.hpp for the vectorised sums.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "plasmacoll/kernels/fast_math.hpp"
#include "plasmacoll/kernels/marker_rows.hpp"

namespace {

using Vectors = plasmacoll::Rows<double>;

constexpr double INFINITE = std::numeric_limits<double>::infinity();
// Most pairs of a cell whose Gaussians are kept between the density and the score (4 MB, about
// 1000 markers): beyond the cache, evaluating them again is as fast.
constexpr int64_t MAX_KEPT_PAIRS = 512 * 1024;

// The numbers that hold for all cells (landau_step_numpy.py describes them).
struct Settings {
    double dt, softening, tolerance;
    int64_t discrete_gradient, max_iterations, depth, halvings, stall;
    double round_off, min_determinant;
};

// One species in one cell, its vectors packed as x, y, z rows of `count`.
struct Species {
    int64_t count, offset;  // offset: of its vectors in the state of the cell
    const double* weights;
    double mass, inv, alpha, width;
    double weight, mean[3], spread;  // the moments at the start of the step
};

Vectors rows(double* data, int64_t count) {
    const int64_t shape[2] = {3, count};
    return Vectors(data, shape);
}

// f_p = alpha w_p + sum_{q != p} w_q exp(-a |v_p - v_q|^2), the Gaussians kept in `kept`
// (pair after pair) if it is not null.
void density_of(const Species& s, double* velocities, double* __restrict__ f, double* kept) {
    const Vectors v = rows(velocities, s.count);
    const double* const w = s.weights;
    const int64_t n = s.count;
    const double a = s.inv;
    for (int64_t p = 0; p < n; ++p) f[p] = s.alpha * w[p];
    for (int64_t p = 0; p < n; ++p) {
        const double vx = v.x[p], vy = v.y[p], vz = v.z[p], wp = w[p];
        double total = 0.0;
        if (kept != nullptr) {
            double* __restrict__ const row = kept - (p + 1);
#pragma omp simd reduction(+ : total)
            for (int64_t q = p + 1; q < n; ++q) {
                const double ux = vx - v.x[q], uy = vy - v.y[q], uz = vz - v.z[q];
                const double g = plasmacoll::exp_negative(-a * (ux * ux + uy * uy + uz * uz));
                row[q] = g;
                total += w[q] * g;
                f[q] += wp * g;
            }
            kept += n - p - 1;
        } else {
#pragma omp simd reduction(+ : total)
            for (int64_t q = p + 1; q < n; ++q) {
                const double ux = vx - v.x[q], uy = vy - v.y[q], uz = vz - v.z[q];
                const double g = plasmacoll::exp_negative(-a * (ux * ux + uy * uy + uz * uz));
                total += w[q] * g;
                f[q] += wp * g;
            }
        }
        f[p] += total;
    }
    // a cell whose markers all have no weight: any density gives a score of 0
    for (int64_t p = 0; p < n; ++p)
        if (!(f[p] > 0.0)) f[p] = 1.0;
}

// The score G_p = sum_q w_q grad psi(v_p - v_q) (1 / f_p + 1 / f_q), odd in the pair, from the
// Gaussians of density_of if they were kept. `inverse` is 1 / f.
void score_of(const Species& s, double* velocities, const double* __restrict__ inverse,
              const double* kept, double* score) {
    const Vectors v = rows(velocities, s.count), g = rows(score, s.count);
    double* __restrict__ const gx = g.x;
    double* __restrict__ const gy = g.y;
    double* __restrict__ const gz = g.z;
    const double* const w = s.weights;
    const int64_t n = s.count;
    const double a = s.inv;
    std::fill(score, score + 3 * n, 0.0);
    for (int64_t p = 0; p < n; ++p) {
        const double vx = v.x[p], vy = v.y[p], vz = v.z[p], wp = w[p], inv_fp = inverse[p];
        double sx = 0.0, sy = 0.0, sz = 0.0;
        const auto add = [&](int64_t q, double gauss, double ux, double uy, double uz)
            __attribute__((always_inline)) {
            const double factor = -2.0 * a * gauss * (inv_fp + inverse[q]);
            const double mine = w[q] * factor, others = wp * factor;
            sx += mine * ux;
            sy += mine * uy;
            sz += mine * uz;
            gx[q] -= others * ux;
            gy[q] -= others * uy;
            gz[q] -= others * uz;
        };
        if (kept != nullptr) {
            const double* __restrict__ const row = kept - (p + 1);
#pragma omp simd reduction(+ : sx, sy, sz)
            for (int64_t q = p + 1; q < n; ++q)
                add(q, row[q], vx - v.x[q], vy - v.y[q], vz - v.z[q]);
            kept += n - p - 1;
        } else {
#pragma omp simd reduction(+ : sx, sy, sz)
            for (int64_t q = p + 1; q < n; ++q) {
                const double ux = vx - v.x[q], uy = vy - v.y[q], uz = vz - v.z[q];
                add(q, plasmacoll::exp_negative(-a * (ux * ux + uy * uy + uz * uz)), ux, uy, uz);
            }
        }
        gx[p] += sx;
        gy[p] += sy;
        gz[p] += sz;
    }
}

// Adds sum_q w_q Q(v_p - v_q) (g_p - g_q) to the drifts of a and, odd in the pair, of b. The
// species may be one (the same pointers): then every pair counts once.
void drift_of(const Species& a, const Species& b, double* va, double* vb, double* ga, double* gb,
              double delta2, double* da, double* db) {
    const Vectors v = rows(va, a.count), u = rows(vb, b.count);
    const Vectors g = rows(ga, a.count), h = rows(gb, b.count);
    const Vectors mine = rows(da, a.count), others = rows(db, b.count);
    const double* const wb = b.weights;
    const bool same = va == vb;
    for (int64_t p = 0; p < a.count; ++p) {
        const double vx = v.x[p], vy = v.y[p], vz = v.z[p];
        const double gx = g.x[p], gy = g.y[p], gz = g.z[p], wp = a.weights[p];
        double dx = 0.0, dy = 0.0, dz = 0.0;
        {
            // no alias within the loop: with one species, p itself is not among the q
            double* __restrict__ const ox = others.x;
            double* __restrict__ const oy = others.y;
            double* __restrict__ const oz = others.z;
#pragma omp simd reduction(+ : dx, dy, dz)
            for (int64_t q = same ? p + 1 : 0; q < b.count; ++q) {
                const double ux = vx - u.x[q], uy = vy - u.y[q], uz = vz - u.z[q];
                const double u2 = ux * ux + uy * uy + uz * uz;
                const double ex = gx - h.x[q], ey = gy - h.y[q], ez = gz - h.z[q];
                const double proj = ux * ex + uy * ey + uz * ez;
                // a pair at zero relative velocity adds nothing (1: any number with a root)
                const double soft = u2 > 0.0 ? u2 + delta2 : 1.0;
                const double root = plasmacoll::inverse_root(soft);
                const double scale = u2 > 0.0 ? root * root * root : 0.0;
                const double x = scale * (u2 * ex - proj * ux);
                const double y = scale * (u2 * ey - proj * uy);
                const double z = scale * (u2 * ez - proj * uz);
                dx += wb[q] * x;
                dy += wb[q] * y;
                dz += wb[q] * z;
                ox[q] -= wp * x;
                oy[q] -= wp * y;
                oz[q] -= wp * z;
            }
        }
        mine.x[p] += dx;
        mine.y[p] += dy;
        mine.z[p] += dz;
    }
}

double dot(const double* __restrict__ a, const double* __restrict__ b, int64_t n) {
    double sum = 0.0;
#pragma omp simd reduction(+ : sum)
    for (int64_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

// Solves the m x m system in place by elimination with row exchanges; x holds the right-hand
// side, then the solution. `matrix` has rows of length `stride`.
void solve_dense(double* matrix, double* x, int64_t m, int64_t stride) {
    for (int64_t k = 0; k < m; ++k) {
        int64_t pivot = k;
        for (int64_t i = k + 1; i < m; ++i)
            if (std::fabs(matrix[i * stride + k]) > std::fabs(matrix[pivot * stride + k]))
                pivot = i;
        if (pivot != k) {
            for (int64_t j = k; j < m; ++j)
                std::swap(matrix[k * stride + j], matrix[pivot * stride + j]);
            std::swap(x[k], x[pivot]);
        }
        for (int64_t i = k + 1; i < m; ++i) {
            const double factor = matrix[i * stride + k] / matrix[k * stride + k];
            for (int64_t j = k + 1; j < m; ++j)
                matrix[i * stride + j] -= factor * matrix[k * stride + j];
            x[i] -= factor * x[k];
        }
    }
    for (int64_t k = m - 1; k >= 0; --k) {
        for (int64_t j = k + 1; j < m; ++j) x[k] -= matrix[k * stride + j] * x[j];
        x[k] /= matrix[k * stride + k];
    }
}

// One cell: its species, the work arrays of a thread, and the step.
class Cell {
public:
    explicit Cell(const Settings& settings) : set_(settings) {}

    int64_t species_count = 0;
    Species species[2];
    double coef = 0.0;

    // Makes room for the cell, of `size` numbers of state (3 per marker).
    void resize(int64_t size) {
        size_ = size;
        const size_t n = static_cast<size_t>(size), depth = static_cast<size_t>(set_.depth);
        for (auto* array : {&current_, &middle_, &score_, &drift_, &image_, &residual_, &last_f_,
                            &last_g_, &scaled_, &plain_score_, &scored_at_, &ended_at_})
            array->resize(n);
        for (auto* array : {&start_density_, &density_, &end_density_, &inverse_})
            array->resize(n / 3);
        history_f_.resize(n * depth);
        history_g_.resize(n * depth);
        gram_.resize(depth * depth);
        matrix_.resize(depth * depth);
        gamma_.resize(depth);
        int64_t pairs = 0;
        for (int64_t k = 0; k < species_count; ++k)
            pairs = std::max(pairs, species[k].count * (species[k].count - 1) / 2);
        keep_ = pairs <= MAX_KEPT_PAIRS;
        if (keep_ && static_cast<size_t>(pairs) > kept_.size())
            kept_.resize(static_cast<size_t>(pairs));
    }

    // Moves `velocities` by one step of `dt`; adds its evaluations and returns the last change,
    // 0 if the step converged, infinite if its rates are not numbers.
    double advance(std::vector<double>& velocities, double dt, int64_t halvings,
                   int64_t& evaluations) {
        const std::vector<double> start(velocities);
        dt_ = dt;
        moments(velocities.data());
        scores(velocities.data(), start_density_.data(), false);
        move(start.data(), velocities.data(), image_.data());
        ++evaluations;
        bool finite = true;
        for (int64_t i = 0; i < size_; ++i) finite = finite && std::isfinite(image_[i]);
        for (int64_t i = 0; i < size_; ++i) residual_[i] = image_[i] - start[i];
        divide_by_blocks(velocities.data());
        for (int64_t i = 0; i < size_; ++i) current_[i] = start[i] + residual_[i];
        const double change = iterate(start.data(), evaluations);
        velocities = image_;
        if (halvings == 0) return change;
        // shorter steps do not help a cell whose rates are not numbers from the start
        if (!finite) return INFINITE;
        if (change == 0.0) return change;
        velocities = start;
        const double first = advance(velocities, 0.5 * dt, halvings - 1, evaluations);
        return std::max(first, advance(velocities, 0.5 * dt, halvings - 1, evaluations));
    }

private:
    const Settings& set_;
    int64_t size_ = 0;
    double dt_ = 0.0;
    bool keep_ = false;
    std::vector<double> current_, middle_, score_, drift_, image_, residual_, last_f_, last_g_;
    std::vector<double> start_density_, density_, history_f_, history_g_;
    std::vector<double> gram_, matrix_, gamma_, kept_, inverse_, end_density_, scaled_;
    std::vector<double> plain_score_, scored_at_, ended_at_;

    // The weight, mean velocity and squared spread (of the three components) of each species.
    void moments(double* velocities) {
        for (int64_t k = 0; k < species_count; ++k) {
            Species& s = species[k];
            const double* const w = s.weights;
            s.weight = 0.0;
            for (int64_t p = 0; p < s.count; ++p) s.weight += w[p];
            const double safe = s.weight > 0.0 ? s.weight : 1.0;
            s.spread = 0.0;
            for (int64_t d = 0; d < 3; ++d) {
                const double* const v = velocities + s.offset + d * s.count;
                const double mean = dot(w, v, s.count) / safe;
                double square = 0.0;
                for (int64_t p = 0; p < s.count; ++p)
                    square += w[p] * (v[p] - mean) * (v[p] - mean);
                s.mean[d] = mean;
                s.spread += square / safe;
            }
        }
    }

    // Whether `values` of a species are within the tolerance of `last`, those its sums were last
    // taken at (kept in `last` if not): then the sums hold. Cold ions settle iterations before
    // the electrons they collide with. The drift is always evaluated, so momentum and energy
    // do not depend on this.
    bool settled(const Species& s, const double* values, std::vector<double>& last, bool known) {
        const double* const now = values + s.offset;
        double* const then = last.data() + s.offset;
        const int64_t n = 3 * s.count;
        const double most = set_.tolerance * s.width;
        bool near = known;
        for (int64_t i = 0; near && i < n; ++i) near = std::fabs(now[i] - then[i]) <= most;
        if (!near) std::copy(now, now + n, then);
        return near;
    }

    // The densities (to `density`) and scores (to score_) at `velocities`.
    void scores(double* velocities, double* density, bool known) {
        for (int64_t k = 0; k < species_count; ++k) {
            const Species& s = species[k];
            if (settled(s, velocities, scored_at_, known)) {
                std::copy_n(plain_score_.data() + s.offset, 3 * s.count, score_.data() + s.offset);
                continue;
            }
            double* const f = density + s.offset / 3;
            double* const kept = keep_ ? kept_.data() : nullptr;
            density_of(s, velocities + s.offset, f, kept);
            for (int64_t p = 0; p < s.count; ++p) inverse_[p] = 1.0 / f[p];
            score_of(s, velocities + s.offset, inverse_.data(), kept,
                     plain_score_.data() + s.offset);
            std::copy_n(plain_score_.data() + s.offset, 3 * s.count, score_.data() + s.offset);
        }
    }

    // `start` moved by dt at the rate of `velocities` and score_, to `moved`.
    void move(const double* start, double* velocities, double* moved) {
        const int64_t last = species_count - 1;
        const Species &a = species[0], &b = species[last];
        for (int64_t k = 0; k < species_count; ++k)
            for (int64_t i = species[k].offset; i < species[k].offset + 3 * species[k].count; ++i)
                scaled_[i] = score_[i] / species[k].mass;
        const double delta = set_.softening * std::min(a.width, b.width);
        std::fill(drift_.begin(), drift_.end(), 0.0);
        drift_of(a, b, velocities, velocities + b.offset, scaled_.data(), scaled_.data() + b.offset,
                 delta * delta, drift_.data(), drift_.data() + b.offset);
        for (int64_t k = 0; k < species_count; ++k) {
            const double rate = dt_ / species[k].mass * coef;
            for (int64_t i = species[k].offset; i < species[k].offset + 3 * species[k].count; ++i)
                moved[i] = start[i] - rate * drift_[i];
        }
    }

    // Gonzalez's correction of score_: S(current) - S(start) = -sum_p w_p G_p . (current_p -
    // start_p) exactly, with one lambda for the cell.
    void correct(const double* start, bool known) {
        double excess = 0.0, norm = 0.0;
        for (int64_t k = 0; k < species_count; ++k) {
            const Species& s = species[k];
            const int64_t n = s.count;
            double* const f1 = end_density_.data() + s.offset / 3;
            if (!settled(s, current_.data(), ended_at_, known))
                density_of(s, current_.data() + s.offset, f1, nullptr);
            const double* const f0 = start_density_.data() + s.offset / 3;
            for (int64_t p = 0; p < n; ++p) {
                double along = 0.0, square = 0.0;
                for (int64_t i = s.offset + p; i < s.offset + 3 * n; i += n) {
                    const double delta = current_[i] - start[i];
                    along += score_[i] * delta;
                    square += delta * delta;
                }
                excess += s.weights[p] * (along - std::log(f1[p] / f0[p]));
                norm += s.weights[p] * square;
            }
        }
        const double lambda = norm > 0.0 ? excess / norm : 0.0;
        for (int64_t i = 0; i < size_; ++i) score_[i] -= lambda * (current_[i] - start[i]);
    }

    // Divides residual_ by the 3 x 3 block of every marker (`_Blocks` of plasmacoll.landau).
    void divide_by_blocks(const double* velocities) {
        if (species_count < 2) return;
        for (int64_t k = 0; k < 2; ++k) {
            const Species &a = species[k], &b = species[1 - k];
            const double delta = set_.softening * std::min(a.width, b.width);
            const double add = delta * delta + b.spread;
            const double rate = 0.5 * dt_ / a.mass * coef * b.weight;
            const int64_t n = a.count;
            const double* const v = velocities + a.offset;
            const double* const score = score_.data() + a.offset;
            double* __restrict__ const f = residual_.data() + a.offset;
#pragma omp simd
            for (int64_t p = 0; p < n; ++p) {
                const double ux = v[p] - b.mean[0], uy = v[p + n] - b.mean[1],
                             uz = v[p + 2 * n] - b.mean[2];
                const double gx = score[p] / a.mass, gy = score[p + n] / a.mass,
                             gz = score[p + 2 * n] / a.mass;
                const double uu = ux * ux + uy * uy + uz * uz;
                const double ug = ux * gx + uy * gy + uz * gz;
                const double gg = gx * gx + gy * gy + gz * gz;
                const double sum = uu + add;
                const double r2 = sum > 0.0 ? sum : 1.0;  // at the mean of a single marker
                const double s = rate / (r2 * std::sqrt(r2));
                // the block is alpha I + g (c u)^T + u (d u - s g)^T
                const double alpha = 1.0 - s * ug;
                const double c = s * (2.0 - 3.0 * uu / r2), d = 3.0 * s * ug / r2;
                const double k00 = alpha + c * ug, k01 = c * uu;
                const double k10 = d * ug - s * gg, k11 = alpha + d * uu - s * ug;
                const double det = alpha * (k00 * k11 - k01 * k10);
                const bool safe = std::fabs(det) > set_.min_determinant;
                const double inverse = safe ? 1.0 / (safe ? det : 1.0) : 0.0;
                const double scale = safe ? 1.0 / (safe ? alpha : 1.0) : 1.0;
                const double fx = f[p], fy = f[p + n], fz = f[p + 2 * n];
                const double uf = ux * fx + uy * fy + uz * fz, gf = gx * fx + gy * fy + gz * fz;
                const double on_g = inverse * ((k01 * d - k11 * c) * uf - k01 * s * gf);
                const double on_u = inverse * ((k10 * c - k00 * d) * uf + k00 * s * gf);
                f[p] = scale * fx + gx * on_g + ux * on_u;
                f[p + n] = scale * fy + gy * on_g + uy * on_u;
                f[p + 2 * n] = scale * fz + gz * on_g + uz * on_u;
            }
        }
    }

    // The fixed-point iteration from current_; the end velocities are the last image_. Returns
    // the last change in Gaussian widths, 0 if it converged.
    double iterate(const double* start, int64_t& evaluations) {
        double previous = INFINITE, best = INFINITE;
        int64_t best_at = 0, stored = 0;
        for (int64_t iteration = 1;; ++iteration) {
            for (int64_t i = 0; i < size_; ++i) middle_[i] = 0.5 * (start[i] + current_[i]);
            scores(middle_.data(), density_.data(), iteration > 1);
            if (set_.discrete_gradient != 0) correct(start, iteration > 1);
            move(start, middle_.data(), image_.data());
            ++evaluations;
            double change = 0.0;
            for (int64_t i = 0; i < size_; ++i) residual_[i] = image_[i] - current_[i];
            for (int64_t k = 0; k < species_count; ++k) {
                double largest = 0.0;
                for (int64_t i = species[k].offset; i < species[k].offset + 3 * species[k].count;
                     ++i) {
                    const double size = std::fabs(residual_[i]);
                    // not a number counts as infinite
                    largest = size <= largest ? largest : (size == size ? size : INFINITE);
                }
                change = std::max(change, largest / species[k].width);
            }
            const bool converged =
                change <= set_.tolerance || (change < set_.round_off && change >= 0.5 * previous);
            if (converged) return 0.0;
            if (change < best) {
                best = change;
                best_at = iteration;
            }
            if (iteration - best_at >= set_.stall || iteration >= set_.max_iterations - 1)
                return change;
            previous = change;
            divide_by_blocks(middle_.data());
            accelerate(iteration, stored);
        }
    }

    // The next current_: Anderson's acceleration (type II) of the image current_ + residual_,
    // over the last `depth` iterates.
    void accelerate(int64_t iteration, int64_t& stored) {
        const int64_t depth = set_.depth, n = size_;
        for (int64_t i = 0; i < n; ++i) current_[i] += residual_[i];
        // the residual in Gaussian widths
        for (int64_t k = 0; k < species_count; ++k)
            for (int64_t i = species[k].offset; i < species[k].offset + 3 * species[k].count; ++i)
                residual_[i] /= species[k].width;
        if (depth > 0 && iteration > 1) {
            // the oldest differences make room, and only the new row of the products is summed
            const int64_t slot = stored % depth;
            double* const f = history_f_.data() + slot * n;
            double* const g = history_g_.data() + slot * n;
            for (int64_t i = 0; i < n; ++i) f[i] = residual_[i] - last_f_[i];
            for (int64_t i = 0; i < n; ++i) g[i] = current_[i] - last_g_[i];
            ++stored;
            const int64_t used = std::min(stored, depth);
            for (int64_t j = 0; j < used; ++j)
                gram_[slot * depth + j] = gram_[j * depth + slot] =
                    dot(f, history_f_.data() + j * n, n);
            double trace = 0.0;
            for (int64_t j = 0; j < used; ++j) trace += gram_[j * depth + j];
            matrix_ = gram_;
            for (int64_t j = 0; j < used; ++j) {
                // a small Tikhonov term keeps a (nearly) degenerate history solvable
                matrix_[j * depth + j] += 1e-10 * trace + 1e-300;
                gamma_[j] = dot(history_f_.data() + j * n, residual_.data(), n);
            }
            solve_dense(matrix_.data(), gamma_.data(), used, depth);
            last_f_ = residual_;
            last_g_ = current_;
            for (int64_t j = 0; j < used; ++j) {
                const double gamma = gamma_[j];
                const double* const past = history_g_.data() + j * n;
                for (int64_t i = 0; i < n; ++i) current_[i] -= gamma * past[i];
            }
        } else {
            last_f_ = residual_;
            last_g_ = current_;
        }
    }
};

}  // namespace

extern "C" void landau_step(int64_t* start_a, const int64_t* start_a_shape, int64_t* start_b,
                            const int64_t*, double* velocities_a, const int64_t* velocities_a_shape,
                            double* velocities_b, const int64_t* velocities_b_shape,
                            double* weights_a, const int64_t*, double* weights_b, const int64_t*,
                            double* masses, const int64_t* masses_shape, double* coef,
                            const int64_t*, double* widths, const int64_t* widths_shape,
                            double* self_weights, const int64_t* self_weights_shape,
                            double* numbers, const int64_t*, int64_t* limits, const int64_t*,
                            double* changes, const int64_t*, int64_t* evaluations, const int64_t*) {
    const Settings settings = {numbers[0], numbers[1], numbers[2], limits[0],  limits[1],
                               limits[2],  limits[3],  limits[4],  numbers[3], numbers[4]};
    const int64_t count = masses_shape[0];
    const int64_t* const starts[2] = {start_a, start_b};
    double* const velocities[2] = {velocities_a, velocities_b};
    const int64_t lengths[2] = {velocities_a_shape[1], velocities_b_shape[1]};
    const double* const weights[2] = {weights_a, weights_b};
#pragma omp parallel
    {
        Cell cell(settings);
        std::vector<double> state;
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < start_a_shape[0] - 1; ++c) {
            int64_t size = 0;
            bool empty = false;
            for (int64_t k = 0; k < count; ++k) {
                Species& s = cell.species[k];
                s.count = starts[k][c + 1] - starts[k][c];
                s.offset = size;
                s.weights = weights[k] + starts[k][c];
                s.mass = masses[k];
                s.width = widths[k * widths_shape[1] + c];
                s.inv = 0.5 / (s.width * s.width);
                s.alpha = self_weights[k * self_weights_shape[1] + c];
                size += 3 * s.count;
                empty = empty || s.count == 0;
            }
            changes[c] = 0.0;
            evaluations[c] = 0;
            if (empty) continue;  // nothing to collide with
            cell.species_count = count;
            cell.coef = coef[c];
            cell.resize(size);
            state.resize(static_cast<size_t>(size));
            const auto copy = [&](bool out) {
                for (int64_t k = 0; k < count; ++k) {
                    const Species& s = cell.species[k];
                    for (int64_t d = 0; d < 3; ++d) {
                        double* const whole = velocities[k] + d * lengths[k] + starts[k][c];
                        double* const own = state.data() + s.offset + d * s.count;
                        if (out)
                            std::copy(own, own + s.count, whole);
                        else
                            std::copy(whole, whole + s.count, own);
                    }
                }
            };
            copy(false);
            changes[c] = cell.advance(state, settings.dt, settings.halvings, evaluations[c]);
            copy(true);
        }
    }
}
