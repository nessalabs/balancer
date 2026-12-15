//! Online Proximal-Entropic Dual Field ($L_\tau(\pi)$) with $O(T \cdot U \log U)$
//! Fractional/Greedy Knapsack Pricing.
//!
//! Solves the smooth, strictly concave facility-simplex Lagrangian dual
//! `L_{tau,mu}(pi) = sum_j pi_j - tau * sum_i ln(1 + sum_{r in R_i} exp(-(C_r - sum_{j in S_r} pi_j)/tau)) - ||pi - pi_hat||^2 / (2*mu)`
//! via warm-started Barzilai-Borwein ascent in pure Rust (zero MIP dependency, zero
//! pseudo-polynomial DP). Works for continuous and multi-dimensional capacities, as well as
//! target-dependent demands (`CompiledModel::demand_on`), by ranking items in each target's
//! pricing knapsack by $(\pi_j - c_{ij}) / (\sum_k \alpha_k d_{ijk})$.
//!
//! Computes a mathematically sound Lagrangian dual lower bound on the **incremental** cost of
//! `movable` units (excluding sunk fixed costs and affinities of already-pinned/immutable units)
//! for all $D \ge 1$ constrained capacity resources: for each target $t$, the knapsack subproblem
//! is upper-bounded by the minimum of the exact surrogate-ray Lagrangian bound $U_t^{\text{ray}}$
//! and (for $D \ge 2$) every coordinate-axis Lagrangian bound $U_t^{(r)}$.
//!
//! Extracts an advisory **Dual External Field** $(y_i^*, \lambda_i^*, \text{aff\_weight}, \alpha)$:
//! - $y_i^* \in [0, 1]$: entropic facility-opening marginal probability for target $i$.
//! - $\lambda_i^* \ge 0$: capacity shadow price (break-item profit-to-weighted-demand ratio) for target $i$.
//! - `aff_weight` and `alpha`: exact scaling factors so downstream scoring in
//!   [`crate::solver::local_search`] matches dual units.
//!
//! All downstream moves in [`crate::solver::local_search`] enforce 100% hard feasibility via
//! [`AssignmentState`] invariants and strict `evaluate_dense` acceptance.

use crate::compiled::{AssignmentState, CompiledConstraint, CompiledGoalKind, CompiledModel};
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// Advisory dual external field extracted from the proximal-entropic Lagrangian relaxation.
#[derive(Clone, Debug)]
pub(crate) struct DualField {
    /// Per-target entropic opening marginal $y_i^* \in [0, 1]$ (length `model.num_targets()`).
    pub target_marginal: Vec<f64>,
    /// Per-target capacity shadow price $\lambda_i^* \ge 0$ (length `model.num_targets()`).
    pub target_shadow_price: Vec<f64>,
    /// Tier-0 `Affinity` weight used in the dual cost matrix (for consistent downstream units).
    pub aff_weight: f64,
    /// Per-resource surrogate demand weights $\alpha_r$ used to compute `target_shadow_price`.
    pub alpha: Vec<f64>,
    /// Total pricing + Barzilai-Borwein iterations performed (charged to solver evaluations).
    pub iterations: u64,
    /// Mathematically sound Lagrangian dual lower bound on the **incremental** cost of `movable`
    /// units (excluding sunk fixed costs and affinities of already-pinned/immutable units), valid
    /// for all $D \ge 1$ constrained capacity resources.
    #[allow(dead_code)]
    pub certified_lb: f64,
}

/// A single 0-1 feasible column $(i, S_r, C_r)$ in the restricted facility-simplex master.
struct Column {
    units: Vec<u32>,
    cost: f64,
}

/// Returns true iff `model` is a discrete tier-0 `FixedCost` / `Affinity` problem with only
/// simple unscoped non-transient `Capacity` and `Drain` constraints where the online
/// proximal-entropic dual field applies with negligible overhead.
pub(crate) fn is_eligible_for_dual_field(model: &CompiledModel, movable: &[usize]) -> bool {
    let t = model.num_targets();
    let u = movable.len();
    let nr = model.num_resources();
    if t < 2 || u < 2 || nr == 0 || nr > 16 || t.saturating_mul(u) > 500_000 {
        return false;
    }
    if model.has_splittable_units {
        return false;
    }
    let simple_constraints = !model.has_hard_quotas
        && !model.has_scoped_capacity
        && model.depend_table_sizes.is_empty()
        && model.distinct_group_table_sizes.is_empty()
        && model.colocate_table_sizes.is_empty()
        && model.churn_constraints.is_empty()
        && model.constraints.iter().all(|c| match c {
            CompiledConstraint::Capacity {
                scope_key,
                transient,
                ..
            } => scope_key.is_none() && !transient,
            CompiledConstraint::Drain { .. } => true,
            _ => false,
        });
    if !simple_constraints {
        return false;
    }

    let has_tier0_fc_or_aff = model.goals.iter().any(|g| {
        g.tier_idx == 0
            && g.weight > 0.0
            && matches!(
                g.kind,
                CompiledGoalKind::Affinity | CompiledGoalKind::FixedCost
            )
    });
    if !has_tier0_fc_or_aff {
        return false;
    }

    model.goals.iter().all(|g| {
        g.tier_idx != 0
            || g.weight <= 0.0
            || matches!(
                g.kind,
                CompiledGoalKind::Affinity | CompiledGoalKind::FixedCost
            )
    })
}

/// Computes the online Proximal-Entropic Dual Field in a few milliseconds (optionally capped by
/// `time_cap`; pass `None` for deterministic iteration-capped runs). Returns `None` if the problem
/// is ineligible or lacks usable capacity/cost signal.
pub(crate) fn compute_dual_field(
    model: &CompiledModel,
    state: &AssignmentState,
    movable: &[usize],
    time_cap: Option<Duration>,
) -> Option<DualField> {
    if !is_eligible_for_dual_field(model, movable) {
        return None;
    }

    let start = time_cap.map(|_| Instant::now());
    let num_t = model.num_targets();
    let num_u = movable.len();
    let nr = model.num_resources();

    // 1. Extract tier-0 FixedCost and Affinity weights.
    let mut fc_weight = 0.0_f64;
    let mut aff_weight = 0.0_f64;
    for g in &model.goals {
        if g.tier_idx == 0 && g.weight > 0.0 {
            match g.kind {
                CompiledGoalKind::FixedCost => fc_weight += g.weight,
                CompiledGoalKind::Affinity => aff_weight += g.weight,
                _ => {}
            }
        }
    }
    if fc_weight <= 0.0 && aff_weight <= 0.0 {
        return None;
    }

    // 2. Compute effective residual capacities ONLY for resources with unscoped Capacity constraints.
    let mut is_movable = vec![false; model.num_units()];
    for &u in movable {
        is_movable[u] = true;
    }

    let mut resource_constrained = vec![false; nr];
    let mut eff_cap = vec![f64::INFINITY; num_t * nr];
    for t in 0..num_t {
        if model.drained[t] {
            for r in 0..nr {
                eff_cap[t * nr + r] = 0.0;
            }
        }
    }
    for c in &model.constraints {
        if let CompiledConstraint::Capacity {
            resource_idx,
            scope_key: None,
            transient: false,
            target_limits,
            ..
        } = c
        {
            let r = *resource_idx;
            resource_constrained[r] = true;
            for (t, &lim) in target_limits.iter().enumerate() {
                if !model.drained[t] && lim.is_finite() {
                    let slot = t * nr + r;
                    eff_cap[slot] = eff_cap[slot].min(lim.max(0.0));
                }
            }
        }
    }

    // Subtract non-movable placed units from residual capacity and track targets already opened
    // by pinned/non-movable units (their fixed cost is already sunk).
    let mut target_has_non_movable = vec![false; num_t];
    for (u, &movable) in is_movable[..model.num_units()].iter().enumerate() {
        if movable {
            continue;
        }
        if let Some(t) = state.unit_to_target[u] {
            target_has_non_movable[t] = true;
            for r in 0..nr {
                let slot = t * nr + r;
                if eff_cap[slot].is_finite() {
                    eff_cap[slot] = (eff_cap[slot] - model.demand_on(u, t, r)).max(0.0);
                }
            }
        } else if let Some(parts) = state.unit_splits.get(&u) {
            for &(t, frac) in parts {
                target_has_non_movable[t] = true;
                for r in 0..nr {
                    let slot = t * nr + r;
                    if eff_cap[slot].is_finite() {
                        eff_cap[slot] = (eff_cap[slot] - model.demand_on(u, t, r) * frac).max(0.0);
                    }
                }
            }
        }
    }

    // Compute per-resource surrogate weights alpha_r for constrained resources only.
    let mut alpha = vec![0.0_f64; nr];
    let constrained_count = resource_constrained.iter().filter(|&&c| c).count();
    if constrained_count == 1 {
        for (a, &constrained) in alpha.iter_mut().zip(resource_constrained.iter()) {
            if constrained {
                *a = 1.0;
            }
        }
    } else if constrained_count > 1 {
        let mut sum_cap = vec![0.0_f64; nr];
        let mut sum_dem = vec![0.0_f64; nr];
        for t in 0..num_t {
            if !model.drained[t] {
                for r in 0..nr {
                    if resource_constrained[r] && eff_cap[t * nr + r].is_finite() {
                        sum_cap[r] += eff_cap[t * nr + r];
                    }
                }
            }
        }
        for &u in movable {
            let elig = if model.unit_target_demand.is_some() {
                Some(model.eligible_targets_for(u))
            } else {
                None
            };
            for (r, sd) in sum_dem.iter_mut().enumerate().take(nr) {
                if !resource_constrained[r] {
                    continue;
                }
                let base_d = model.demand(u, r).max(0.0);
                if base_d > 0.0 {
                    *sd += base_d;
                } else if let Some(elig_targets) = elig {
                    let mut acc = 0.0_f64;
                    let mut cnt = 0usize;
                    for &t in elig_targets {
                        if !model.drained[t] {
                            acc += model.demand_on(u, t, r).max(0.0);
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        *sd += acc / cnt as f64;
                    }
                }
            }
        }
        let active_t = (0..num_t).filter(|&t| !model.drained[t]).count().max(1) as f64;
        for r in 0..nr {
            if !resource_constrained[r] {
                continue;
            }
            let avg_cap = (sum_cap[r] / active_t).max(1e-9);
            let tightness = if sum_cap[r] > 1e-9 {
                (sum_dem[r] / sum_cap[r]).max(0.05)
            } else {
                0.0
            };
            alpha[r] = tightness / avg_cap;
        }
        let max_a = alpha.iter().copied().fold(0.0_f64, f64::max);
        if max_a > 1e-12 {
            for a in &mut alpha {
                *a /= max_a;
            }
        } else {
            for (a, &constrained) in alpha.iter_mut().zip(resource_constrained.iter()) {
                if constrained {
                    *a = 1.0;
                }
            }
        }
    }

    // 3. Build flat cost matrix c[t * num_u + j] and incremental fixed costs f[t] (signed: may be
    // negative for subsidized targets, zero, or positive).
    let mut fixed_cost = vec![0.0_f64; num_t];
    for t in 0..num_t {
        if !model.drained[t] && !target_has_non_movable[t] {
            fixed_cost[t] = model.target_fixed_cost[t] * fc_weight;
        }
    }

    let mut costs = vec![f64::INFINITY; num_t * num_u];
    let mut unit_min1 = vec![f64::INFINITY; num_u];
    let mut unit_min2 = vec![f64::INFINITY; num_u];
    let mut spread_sum = 0.0_f64;
    let mut min_abs_sum = 0.0_f64;

    for (j, &u) in movable.iter().enumerate() {
        let mut min1 = f64::INFINITY;
        let mut min2 = f64::INFINITY;
        for &t in model.eligible_targets_for(u) {
            if model.drained[t] {
                continue;
            }
            let cij = -model.affinity_for(u, t) * aff_weight;
            costs[t * num_u + j] = cij;
            if cij < min1 {
                min2 = min1;
                min1 = cij;
            } else if cij < min2 {
                min2 = cij;
            }
        }
        unit_min1[j] = min1;
        unit_min2[j] = min2;
        if min1.is_finite() {
            min_abs_sum += min1.abs();
            if min2.is_finite() {
                spread_sum += (min2 - min1).max(0.0);
            }
        }
    }

    let avg_spread = spread_sum / num_u as f64;
    let avg_min_abs = min_abs_sum / num_u as f64;
    let avg_fc_abs = fixed_cost.iter().map(|f| f.abs()).sum::<f64>() / num_t as f64;
    let est_units_per_fac = (num_u as f64 / (num_t as f64 * 0.25).max(1.0)).max(1.0);
    let cost_scale = (avg_spread * 4.0)
        .max(avg_min_abs * 0.25)
        .max(avg_fc_abs / est_units_per_fac)
        .max(1e-3);

    // Initialize pi_center strictly above min1 so the initial pricing oracle immediately generates
    // positive-profit columns (scale-invariant across uniform cost rescaling). Use only positive
    // fixed-cost share so negative fixed costs never drag pi_center below min1.
    let avg_pos_fc = fixed_cost.iter().map(|&f| f.max(0.0)).sum::<f64>() / num_t as f64;
    let fc_share = if fc_weight > 0.0 {
        avg_pos_fc / est_units_per_fac
    } else {
        0.0
    };
    let mut pi_center = vec![0.0_f64; num_u];
    for j in 0..num_u {
        if unit_min1[j].is_finite() {
            let gap = if unit_min2[j].is_finite() && unit_min2[j] > unit_min1[j] {
                unit_min2[j] - unit_min1[j]
            } else {
                0.25 * cost_scale
            };
            pi_center[j] = unit_min1[j] + gap.max(0.1 * cost_scale) + fc_share;
        }
    }

    // Scale-invariant smoothing and proximal hyperparameters.
    let tau_start = (0.14 * cost_scale).max(1e-4);
    let tau_end = (0.012 * cost_scale).max(1e-5);
    let mut mu = (0.75 * cost_scale).max(1e-3);
    let mu_min = (0.02 * cost_scale).max(1e-4);
    let mu_max = (3.5 * cost_scale).max(1e-2);

    // Reusable scratch buffers for the knapsack pricer and BB solver (zero inner-loop allocations).
    let mut pool: Vec<Column> = Vec::with_capacity(512);
    let mut fac_cols: Vec<Vec<usize>> = vec![Vec::new(); num_t];
    let mut seen_cols: HashSet<(usize, u64, usize)> = HashSet::with_capacity(1024);
    let mut cand_items: Vec<(f64, usize, f64, f64)> = Vec::with_capacity(num_u);
    let mut axis_items: Vec<(f64, f64, f64)> = Vec::with_capacity(if constrained_count >= 2 {
        num_u
    } else {
        0
    });
    let mut rem_cap = vec![0.0_f64; nr];
    let mut int_sel_buf: Vec<u32> = Vec::with_capacity(num_u.min(256));
    let mut z_buf: Vec<f64> = Vec::with_capacity(64);

    // Seed initial columns from pi_center.
    let mut dual_iters: u64 = 1;
    let mut lambda_best = vec![0.0_f64; num_t];
    let mut best_lb = price_knapsack_oracle(
        model,
        movable,
        &resource_constrained,
        &eff_cap,
        &alpha,
        &fixed_cost,
        &costs,
        &pi_center,
        true,
        &mut pool,
        &mut fac_cols,
        &mut seen_cols,
        &mut cand_items,
        &mut axis_items,
        &mut rem_cap,
        &mut int_sel_buf,
        &mut lambda_best,
    );

    let mut y_best = vec![0.0_f64; num_t];
    let mut pi = pi_center.clone();
    let mut pi_prev = vec![0.0_f64; num_u];
    let mut grad = vec![0.0_f64; num_u];
    let mut grad_prev = vec![0.0_f64; num_u];
    let mut y_marg = vec![0.0_f64; num_t];
    let mut lambda_cur = vec![0.0_f64; num_t];

    const MAX_OUTER_ITERS: usize = 20;
    const MAX_POOL_COLS: usize = 4096;

    for it in 1..=MAX_OUTER_ITERS {
        if let (Some(st), Some(cap)) = (start, time_cap)
            && st.elapsed() >= cap
        {
            break;
        }
        let tau = tau_end.max(tau_start * 0.85_f64.powi(it as i32));

        // Solve smooth strictly concave proximal-entropic dual via warm-started Barzilai-Borwein.
        dual_iters += solve_prox_entropic_bb(
            &pool,
            &fac_cols,
            &pi_center,
            mu,
            tau,
            cost_scale,
            &mut pi,
            &mut pi_prev,
            &mut grad,
            &mut grad_prev,
            &mut y_marg,
            &mut z_buf,
        );

        // Once the column pool hits MAX_POOL_COLS, keep refining dual prices via BB without
        // appending more columns to the pool.
        let allow_insert = pool.len() < MAX_POOL_COLS;
        dual_iters += 1;
        let glb = price_knapsack_oracle(
            model,
            movable,
            &resource_constrained,
            &eff_cap,
            &alpha,
            &fixed_cost,
            &costs,
            &pi,
            allow_insert,
            &mut pool,
            &mut fac_cols,
            &mut seen_cols,
            &mut cand_items,
            &mut axis_items,
            &mut rem_cap,
            &mut int_sel_buf,
            &mut lambda_cur,
        );

        if glb > best_lb + 1e-6 * cost_scale {
            best_lb = glb;
            pi_center.copy_from_slice(&pi);
            y_best.copy_from_slice(&y_marg);
            lambda_best.copy_from_slice(&lambda_cur);
            mu = (mu * 1.15).min(mu_max);
        } else {
            if glb > best_lb {
                best_lb = glb;
            }
            mu = (mu * 0.85).max(mu_min);
        }
    }

    // Ensure y_best is populated even if time_cap tripped on iteration 1 or pi_center already won.
    if y_best.iter().all(|&y| y == 0.0) && !pool.is_empty() {
        eval_prox_entropic_grad(
            &pool,
            &fac_cols,
            &pi_center,
            &pi_center,
            mu,
            tau_end,
            &mut grad,
            &mut y_best,
            &mut z_buf,
        );
    }

    Some(DualField {
        target_marginal: y_best,
        target_shadow_price: lambda_best,
        aff_weight,
        alpha,
        iterations: dual_iters,
        certified_lb: best_lb,
    })
}

/// $O(T \cdot U \log U)$ Lagrangian dual + greedy 0-1 knapsack pricer.
/// Returns a mathematically sound Lagrangian dual lower bound on the **incremental** cost of
/// `movable` units (excluding sunk fixed costs and affinities of already-pinned/immutable units)
/// valid for all $D \ge 1$ constrained capacity resources, optionally appends newly discovered
/// negative-reduced-cost 0-1 columns to `pool`, and writes per-target capacity shadow prices
/// $\lambda_i \ge 0$ (break-item profit-to-weighted-demand ratio).
#[allow(clippy::too_many_arguments)]
fn price_knapsack_oracle(
    model: &CompiledModel,
    movable: &[usize],
    resource_constrained: &[bool],
    eff_cap: &[f64],
    alpha: &[f64],
    fixed_cost: &[f64],
    costs: &[f64],
    pi: &[f64],
    allow_insert: bool,
    pool: &mut Vec<Column>,
    fac_cols: &mut [Vec<usize>],
    seen_cols: &mut HashSet<(usize, u64, usize)>,
    cand_items: &mut Vec<(f64, usize, f64, f64)>,
    axis_items: &mut Vec<(f64, f64, f64)>,
    rem_cap: &mut [f64],
    int_sel_buf: &mut Vec<u32>,
    lambda_out: &mut [f64],
) -> f64 {
    let num_t = model.num_targets();
    let num_u = movable.len();
    let nr = model.num_resources();

    let mut lb: f64 = pi.iter().sum();
    lambda_out.fill(0.0);

    for t in 0..num_t {
        if model.drained[t] {
            continue;
        }
        let cap_base = t * nr;
        let cost_base = t * num_u;

        // Aggregate surrogate capacity over finite constrained resources on target `t`.
        let mut w_t = 0.0_f64;
        let mut num_fin_constrained = 0usize;
        for r in 0..nr {
            if resource_constrained[r] && eff_cap[cap_base + r].is_finite() {
                w_t += alpha[r] * eff_cap[cap_base + r];
                num_fin_constrained += 1;
            }
        }

        cand_items.clear();
        for (j, &u) in movable.iter().enumerate() {
            let cij = costs[cost_base + j];
            if !cij.is_finite() {
                continue;
            }
            let profit = pi[j] - cij;
            if profit <= 0.0 {
                continue;
            }
            // Check individual feasibility across finite constrained resource dimensions only,
            // matching the exact predicate used to build `w_t`.
            let mut fits = true;
            let mut w_agg = 0.0_f64;
            let mut any_pos_dem = false;
            for r in 0..nr {
                if !resource_constrained[r] {
                    continue;
                }
                let cap_r = eff_cap[cap_base + r];
                if !cap_r.is_finite() {
                    continue;
                }
                let d = model.demand_on(u, t, r);
                if d > cap_r + 1e-9 {
                    fits = false;
                    break;
                }
                if d > 0.0 {
                    any_pos_dem = true;
                    w_agg += alpha[r] * d;
                }
            }
            if !fits {
                continue;
            }
            // Assign +INFINITY ratio ONLY when all finite constrained demands are strictly 0.0 (or
            // weighted demand is 0.0) so tiny positive demands (e.g. 1e-12) never consume
            // `rem_cap` ahead of higher-ratio items.
            let ratio = if !any_pos_dem || w_agg == 0.0 {
                f64::INFINITY
            } else {
                profit / w_agg
            };
            cand_items.push((ratio, j, profit, w_agg));
        }

        let mut upper_t = 0.0_f64;
        let mut int_val = 0.0_f64;
        int_sel_buf.clear();
        let mut break_ratio = 0.0_f64;

        if !cand_items.is_empty() {
            cand_items.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.1.cmp(&b.1))
            });

            // 1. Exact surrogate-ray Lagrangian upper bound U_t^ray = min_{s >= 0} U_t(s * alpha).
            //    For <= 1 finite constrained resource, this equals the exact 1D fractional knapsack.
            let mut ray_val = 0.0_f64;
            let mut used_w = 0.0_f64;
            for &(_ratio, _j, profit, w_agg) in cand_items.iter() {
                if w_agg <= 0.0 {
                    ray_val += profit;
                } else if used_w + w_agg <= w_t {
                    used_w += w_agg;
                    ray_val += profit;
                } else {
                    let rem_w = (w_t - used_w).max(0.0);
                    if rem_w > 0.0 {
                        ray_val += (profit / w_agg) * rem_w;
                    }
                    break;
                }
            }
            upper_t = ray_val;

            // 2. For multi-D (>= 2 finite constrained resources), tighten with exact coordinate-axis
            //    Lagrangian upper bounds U_t^{(r)} = min_{s >= 0} U_t(s * e_r).
            if num_fin_constrained >= 2 {
                for r in 0..nr {
                    if !resource_constrained[r] {
                        continue;
                    }
                    let cap_r = eff_cap[cap_base + r];
                    if !cap_r.is_finite() {
                        continue;
                    }
                    axis_items.clear();
                    let mut axis_val = 0.0_f64;
                    for &(_ratio, j, profit, _w_agg) in cand_items.iter() {
                        let d = model.demand_on(movable[j], t, r);
                        if d <= 0.0 {
                            axis_val += profit;
                        } else {
                            axis_items.push((profit / d, profit, d));
                        }
                    }
                    axis_items.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let mut used_r = 0.0_f64;
                    for &(r_ratio, profit, d) in axis_items.iter() {
                        if used_r + d <= cap_r {
                            used_r += d;
                            axis_val += profit;
                        } else {
                            let rem_r = (cap_r - used_r).max(0.0);
                            if rem_r > 0.0 {
                                axis_val += r_ratio * rem_r;
                            }
                            break;
                        }
                    }
                    if axis_val < upper_t {
                        upper_t = axis_val;
                    }
                }
            }

            // 3. Greedy 0-1 packing for column generation and capacity shadow price extraction.
            rem_cap[..nr].copy_from_slice(&eff_cap[cap_base..(cap_base + nr)]);
            let mut break_recorded = false;
            for &(ratio, j, profit, _w_agg) in cand_items.iter() {
                let u = movable[j];
                let mut fits_all = true;
                for (r, &rc) in rem_cap.iter().enumerate().take(nr) {
                    if !resource_constrained[r] || !rc.is_finite() {
                        continue;
                    }
                    let d = model.demand_on(u, t, r);
                    if d > rc + 1e-9 {
                        fits_all = false;
                        break;
                    }
                }
                if fits_all {
                    for (r, rc) in rem_cap.iter_mut().enumerate().take(nr) {
                        if resource_constrained[r] && rc.is_finite() {
                            *rc = (*rc - model.demand_on(u, t, r)).max(0.0);
                        }
                    }
                    int_val += profit;
                    int_sel_buf.push(j as u32);
                } else if !break_recorded {
                    // For 1D capacity, ratio == profit / demand is the exact capacity shadow price.
                    break_ratio = if ratio.is_finite() {
                        ratio.max(0.0)
                    } else {
                        0.0
                    };
                    break_recorded = true;
                    // Continue scanning to pack smaller positive-profit items into residual capacity.
                }
            }
        }

        lambda_out[t] = break_ratio;

        // Sound Lagrangian facility contribution min(0, fixed_cost[t] - upper_t), including
        // when `cand_items` is empty and `fixed_cost[t] < 0`.
        let fi = fixed_cost[t];
        let rc_bound = fi - upper_t;
        if rc_bound < 0.0 {
            lb += rc_bound;
        }

        if allow_insert {
            let rc_int = fi - int_val;
            if rc_int < -1e-9 && !int_sel_buf.is_empty() {
                int_sel_buf.sort_unstable();
                let h = hash_u32_slice(int_sel_buf);
                if seen_cols.insert((t, h, int_sel_buf.len())) {
                    let mut col_cost = fi;
                    for &ju in int_sel_buf.iter() {
                        col_cost += costs[cost_base + ju as usize];
                    }
                    let col_idx = pool.len();
                    pool.push(Column {
                        units: int_sel_buf.clone(),
                        cost: col_cost,
                    });
                    fac_cols[t].push(col_idx);
                }
            }
        }
    }

    lb
}

/// Evaluates $L_{\tau,\mu}(\pi)$, its exact gradient $\nabla_\pi L_{\tau,\mu}(\pi)$, and the
/// facility-simplex entropic marginals $y_i(\pi) \in [0, 1)$ using caller-owned `z_buf` scratch.
#[allow(clippy::too_many_arguments)]
fn eval_prox_entropic_grad(
    pool: &[Column],
    fac_cols: &[Vec<usize>],
    pi: &[f64],
    pi_center: &[f64],
    mu: f64,
    tau: f64,
    grad: &mut [f64],
    y_marg: &mut [f64],
    z_buf: &mut Vec<f64>,
) -> f64 {
    let inv_mu = 1.0 / mu;
    let inv_tau = 1.0 / tau;
    let mut val = 0.0_f64;
    for j in 0..pi.len() {
        let diff = pi[j] - pi_center[j];
        val += pi[j] - 0.5 * inv_mu * diff * diff;
        grad[j] = 1.0 - diff * inv_mu;
    }

    for (t, grp) in fac_cols.iter().enumerate() {
        if grp.is_empty() {
            y_marg[t] = 0.0;
            continue;
        }
        z_buf.clear();
        let mut mx = 0.0_f64;
        for &r_idx in grp {
            let col = &pool[r_idx];
            let mut sum_pi = 0.0_f64;
            for &ju in &col.units {
                sum_pi += pi[ju as usize];
            }
            let z = (sum_pi - col.cost) * inv_tau;
            if z > mx {
                mx = z;
            }
            z_buf.push(z);
        }
        let e0 = (-mx).exp();
        let mut sum_e = 0.0_f64;
        for z in z_buf.iter_mut() {
            let ez = (*z - mx).exp();
            *z = ez;
            sum_e += ez;
        }
        let denom = e0 + sum_e;
        val -= tau * (mx + denom.ln());
        y_marg[t] = sum_e / denom;

        let inv_denom = 1.0 / denom;
        for (k, &r_idx) in grp.iter().enumerate() {
            let xr = z_buf[k] * inv_denom;
            if xr > 1e-15 {
                for &ju in &pool[r_idx].units {
                    grad[ju as usize] -= xr;
                }
            }
        }
    }

    val
}

/// Warm-started Barzilai-Borwein ascent with non-monotone backtracking safeguard for the
/// strictly concave proximal-entropic dual $L_{\tau,\mu}(\pi)$. Returns the number of BB steps
/// executed.
#[allow(clippy::too_many_arguments)]
fn solve_prox_entropic_bb(
    pool: &[Column],
    fac_cols: &[Vec<usize>],
    pi_center: &[f64],
    mu: f64,
    tau: f64,
    cost_scale: f64,
    pi: &mut [f64],
    pi_prev: &mut [f64],
    grad: &mut [f64],
    grad_prev: &mut [f64],
    y_marg: &mut [f64],
    z_buf: &mut Vec<f64>,
) -> u64 {
    let n = pi.len();
    pi.copy_from_slice(pi_center);

    let mut cur_val =
        eval_prox_entropic_grad(pool, fac_cols, pi, pi_center, mu, tau, grad, y_marg, z_buf);
    if !cur_val.is_finite() {
        return 1;
    }
    let step_min = (1e-7 * cost_scale).max(1e-9);
    let step_max = (25.0 * cost_scale).max(1.0);
    let mut step = (0.25 * tau).clamp(step_min, step_max);
    let mut recent_vals = [cur_val; 4];
    let mut steps_done: u64 = 0;

    const MAX_BB_STEPS: usize = 30;
    for it in 0..MAX_BB_STEPS {
        let mut g_inf = 0.0_f64;
        for &gj in grad.iter() {
            g_inf = g_inf.max(gj.abs());
        }
        if !g_inf.is_finite() || g_inf < 1e-3 {
            break;
        }
        steps_done += 1;

        if it > 0 {
            let mut sty = 0.0_f64;
            let mut sts = 0.0_f64;
            let mut yty = 0.0_f64;
            for j in 0..n {
                let sj = pi[j] - pi_prev[j];
                let yj = grad_prev[j] - grad[j]; // maximizing L
                sty += sj * yj;
                sts += sj * sj;
                yty += yj * yj;
            }
            if sty > 1e-12 {
                let raw = if it.is_multiple_of(2) {
                    sts / sty
                } else {
                    sty / yty.max(1e-12)
                };
                step = raw.clamp(step_min, step_max);
            } else {
                step = (step * 0.5).max(step_min);
            }
        }

        pi_prev.copy_from_slice(pi);
        grad_prev.copy_from_slice(grad);

        // Non-monotone GLL maximization reference: accept any step staying at or above the
        // minimum over the recent history window.
        let ref_val = recent_vals
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);

        let mut trial_step = step;
        let mut accepted = false;
        for _bt in 0..10 {
            for j in 0..n {
                pi[j] = pi_prev[j] + trial_step * grad_prev[j];
            }
            let cand_val = eval_prox_entropic_grad(
                pool, fac_cols, pi, pi_center, mu, tau, grad, y_marg, z_buf,
            );
            if cand_val.is_finite() && cand_val >= ref_val - 1e-6 * cost_scale {
                cur_val = cand_val;
                step = trial_step;
                accepted = true;
                break;
            }
            trial_step *= 0.4;
        }
        if !accepted {
            pi.copy_from_slice(pi_prev);
            let _ = eval_prox_entropic_grad(
                pool, fac_cols, pi, pi_center, mu, tau, grad, y_marg, z_buf,
            );
            break;
        }
        recent_vals[it % 4] = cur_val;
    }
    steps_done.max(1)
}

#[inline]
fn hash_u32_slice(xs: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        ConstraintSpec, GoalKind, GoalSpec, PreferenceSpec, Problem, SolveMode, TargetSpec,
        UnitSpec,
    };
    use std::collections::BTreeMap;

    fn tiny_sscflp_problem(scale: f64) -> Problem {
        // 4 facilities, 6 customers. Facilities f0 and f2 are clearly optimal (low fixed cost & close).
        let caps = [10.0, 10.0, 10.0, 10.0];
        let fcosts = [100.0 * scale, 400.0 * scale, 100.0 * scale, 400.0 * scale];
        let dems = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0];
        // Costs: customers 0,1,2 love f0 (cost 10); customers 3,4,5 love f2 (cost 10).
        let cmat = [
            [10.0, 10.0, 10.0, 80.0, 80.0, 80.0],
            [20.0, 20.0, 20.0, 20.0, 20.0, 20.0],
            [80.0, 80.0, 80.0, 10.0, 10.0, 10.0],
            [50.0, 50.0, 50.0, 50.0, 50.0, 50.0],
        ];

        let mut targets = BTreeMap::new();
        for i in 0..4 {
            let mut capacity = BTreeMap::new();
            capacity.insert("demand".to_string(), caps[i]);
            targets.insert(
                format!("f{i}"),
                TargetSpec {
                    capacity,
                    fixed_cost: fcosts[i],
                    ..Default::default()
                },
            );
        }
        let mut units = BTreeMap::new();
        for j in 0..6 {
            let mut demand = BTreeMap::new();
            demand.insert("demand".to_string(), dems[j]);
            let prefer = (0..4)
                .map(|i| PreferenceSpec {
                    target: Some(format!("f{i}")),
                    scope: None,
                    scope_value: None,
                    score: -cmat[i][j] * scale,
                })
                .collect();
            units.insert(
                format!("c{j}"),
                UnitSpec {
                    demand,
                    prefer,
                    ..Default::default()
                },
            );
        }

        Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "demand".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::FixedCost,
                },
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::Affinity,
                },
            ],
            damping: None,
        }
    }

    #[test]
    fn dual_field_identifies_optimal_facilities_and_valid_lb() {
        let prob = tiny_sscflp_problem(1.0);
        let model = CompiledModel::compile(prob).expect("compile");
        let state = AssignmentState::new(&model);
        let movable = model.units_to_place();
        let df = compute_dual_field(&model, &state, &movable, Some(Duration::from_millis(50)))
            .expect("dual field");

        // Optimal cost is f0(100) + f2(100) + 6 * 10 = 260.0
        assert!(
            df.certified_lb <= 260.0 + 1e-6,
            "certified LB {} must not exceed optimal 260.0",
            df.certified_lb
        );
        assert!(
            df.certified_lb >= 200.0,
            "certified LB {} should be reasonably tight",
            df.certified_lb
        );
        assert!(
            df.target_marginal[0] > df.target_marginal[1]
                && df.target_marginal[2] > df.target_marginal[3],
            "optimal facilities f0,f2 should have higher marginals than f1,f3: {:?}",
            df.target_marginal
        );
    }

    #[test]
    fn dual_field_is_scale_invariant() {
        let m1 = CompiledModel::compile(tiny_sscflp_problem(1.0)).expect("compile 1x");
        let m2 = CompiledModel::compile(tiny_sscflp_problem(1000.0)).expect("compile 1000x");
        let df1 = compute_dual_field(
            &m1,
            &AssignmentState::new(&m1),
            &m1.units_to_place(),
            None,
        )
        .expect("df1");
        let df2 = compute_dual_field(
            &m2,
            &AssignmentState::new(&m2),
            &m2.units_to_place(),
            None,
        )
        .expect("df2");

        for i in 0..4 {
            assert!(
                (df1.target_marginal[i] - df2.target_marginal[i]).abs() < 0.15,
                "marginal[{i}] differed under 1000x scaling: {} vs {}",
                df1.target_marginal[i],
                df2.target_marginal[i]
            );
        }
    }

    #[test]
    fn dual_field_ineligible_with_complex_constraints_even_on_fixed_cost() {
        let mut prob = tiny_sscflp_problem(1.0);
        prob.constraints.push(ConstraintSpec::MaxChurn {
            max_total_moves: Some(2),
            max_moves_per_target: None,
            max_moved_resource: None,
        });
        let model = CompiledModel::compile(prob).expect("compile");
        let movable = model.units_to_place();
        assert!(
            !is_eligible_for_dual_field(&model, &movable),
            "FixedCost with MaxChurn must not bypass eligibility checks"
        );
    }

    #[test]
    fn dual_field_ignores_unconstrained_resources_and_handles_zero_weight_items() {
        let mut prob = tiny_sscflp_problem(1.0);
        // Add an unconstrained resource whose target capacity is tiny (0.1) while units demand 50.0.
        for t in prob.targets.values_mut() {
            t.capacity.insert("unconstrained_res".to_string(), 0.1);
        }
        for u in prob.units.values_mut() {
            u.demand.insert("unconstrained_res".to_string(), 50.0);
        }
        // Make c0 a zero-demand item on the constrained resource `demand`.
        if let Some(c0) = prob.units.get_mut("c0") {
            c0.demand.insert("demand".to_string(), 0.0);
        }
        let model = CompiledModel::compile(prob).expect("compile");
        let state = AssignmentState::new(&model);
        let movable = model.units_to_place();
        let df = compute_dual_field(&model, &state, &movable, None).expect("dual field");

        let unc_idx = model.resource_index["unconstrained_res"];
        assert_eq!(df.alpha[unc_idx], 0.0);
        // Optimal cost is still 260.0 (c0 still pays cost 10 on f0, 0 demand).
        assert!(
            df.certified_lb <= 260.0 + 1e-6,
            "certified LB {} must remain <= optimal 260.0 with zero-weight items",
            df.certified_lb
        );
    }

    #[test]
    fn dual_field_sinks_fixed_cost_of_pinned_occupied_targets() {
        let mut prob = tiny_sscflp_problem(1.0);
        // Pin an extra zero-demand unit on f1 (which has fixed_cost = 400).
        // With f1 already opened for free, placing all 6 customers on f1? f1 cap is 10 so at most 3 fit,
        // and f1 now has 0 incremental fixed cost!
        let mut pinned_dem = BTreeMap::new();
        pinned_dem.insert("demand".to_string(), 0.0);
        prob.units.insert(
            "pin_f1".to_string(),
            UnitSpec {
                demand: pinned_dem,
                assigned: Some("f1".to_string()),
                pinned: true,
                ..Default::default()
            },
        );
        let model = CompiledModel::compile(prob).expect("compile");
        let state = model.initial_state_for_solving();
        let movable = model.units_to_place();
        let df = compute_dual_field(&model, &state, &movable, None).expect("dual field");

        // Incremental optimum for the 6 movable customers: f1 (0 incremental fc, 3x20=60) + f0 or f2 (100 + 3x10=130) = 190.
        assert!(
            df.certified_lb <= 190.0 + 1e-6,
            "certified LB {} must reflect sunk fixed cost on f1 (<= 190.0)",
            df.certified_lb
        );
    }

    #[test]
    fn dual_field_negative_fixed_cost_produces_valid_certified_lb() {
        // Two facilities, each with negative fixed_cost = -100.0 (subsidy), and two movable units
        // with zero variable cost. Opening both facilities yields optimal cost -200.0, so any
        // certified 1D Lagrangian lower bound MUST satisfy `certified_lb <= -200.0`.
        let mut targets = BTreeMap::new();
        for name in ["f0", "f1"] {
            targets.insert(
                name.to_string(),
                TargetSpec {
                    capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                    fixed_cost: -100.0,
                    ..Default::default()
                },
            );
        }
        let mut units = BTreeMap::new();
        for name in ["u0", "u1"] {
            units.insert(
                name.to_string(),
                UnitSpec {
                    demand: BTreeMap::from([("cpu".to_string(), 3.0)]),
                    ..Default::default()
                },
            );
        }
        let prob = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::FixedCost,
            }],
            damping: None,
        };
        let model = CompiledModel::compile(prob).expect("compile");
        let state = AssignmentState::new(&model);
        let movable = model.units_to_place();
        let df = compute_dual_field(&model, &state, &movable, None).expect("dual field");

        assert!(
            df.certified_lb <= -200.0 + 1e-6,
            "certified LB {} must be <= optimal -200.0 under negative fixed_cost",
            df.certified_lb
        );
        assert!(
            df.certified_lb >= -250.0,
            "certified LB {} should stay tight near -200.0",
            df.certified_lb
        );
        assert!(df.iterations >= 1);
    }

    #[test]
    fn bb_line_search_rejects_non_finite_steps() {
        let pool = vec![Column {
            units: vec![0, 1],
            cost: 10.0,
        }];
        let fac_cols = vec![vec![0]];
        let pi_center = [5.0, 5.0];
        let mut pi = pi_center;
        let mut pi_prev = [0.0; 2];
        let mut grad = [0.0; 2];
        let mut grad_prev = [0.0; 2];
        let mut y_marg = [0.0; 1];
        let mut z_buf = Vec::new();

        // Extremely tiny tau with large cost_scale would cause overflow if line search accepted blindly.
        let steps = solve_prox_entropic_bb(
            &pool,
            &fac_cols,
            &pi_center,
            1e-9,
            1e-9,
            1e9,
            &mut pi,
            &mut pi_prev,
            &mut grad,
            &mut grad_prev,
            &mut y_marg,
            &mut z_buf,
        );
        assert!(steps >= 1);
        assert!(pi.iter().all(|v| v.is_finite()));
        assert!(y_marg.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dual_field_multi_resource_2d_counterexample_is_sound() {
        use crate::solver::{Budget, ExhaustiveEngine, Solver};

        // REVIEW.md §5 counterexample:
        // Target t0 has capacity (1, 1) and fixed_cost = 12.
        // Jobs have profits on t0 of 10 (demand 1,0), 9 (demand 1,0), and 8 (demand 0,1).
        // Backup target t1 has capacity (3, 3), fixed_cost = 0, and 0 affinity so all jobs fit.
        // On t0, optimal packing takes j0 + j2 (value 18), whereas the old greedy break-item
        // heuristic stopped at j1 and underestimated t0's packing value as 10.
        let mut targets = BTreeMap::new();
        targets.insert(
            "t0".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 1.0), ("mem".to_string(), 1.0)]),
                fixed_cost: 12.0,
                ..Default::default()
            },
        );
        targets.insert(
            "t1".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 3.0), ("mem".to_string(), 3.0)]),
                fixed_cost: 0.0,
                ..Default::default()
            },
        );

        let jobs = [
            ("j0", 1.0, 0.0, 10.0),
            ("j1", 1.0, 0.0, 9.0),
            ("j2", 0.0, 1.0, 8.0),
        ];
        let mut units = BTreeMap::new();
        for (name, cpu, mem, aff_t0) in jobs {
            units.insert(
                name.to_string(),
                UnitSpec {
                    demand: BTreeMap::from([("cpu".to_string(), cpu), ("mem".to_string(), mem)]),
                    prefer: vec![PreferenceSpec {
                        target: Some("t0".to_string()),
                        scope: None,
                        scope_value: None,
                        score: aff_t0,
                    }],
                    ..Default::default()
                },
            );
        }

        let prob = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::Capacity {
                    resource: "mem".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
            ],
            goals: vec![
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::FixedCost,
                },
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::Affinity,
                },
            ],
            damping: None,
        };

        let exact = ExhaustiveEngine
            .solve(&prob, Budget::default())
            .expect("exhaustive solve");
        let exact_opt = exact.objective.tiers[&0];
        let model = CompiledModel::compile(prob).expect("compile");
        // Optimal puts j0 + j2 on t0 (12 - 10 - 8 = -6) and j1 on t1 (0) => -6.0.
        assert!((exact_opt - (-6.0)).abs() < 1e-9, "exact_opt={exact_opt}");

        let state = AssignmentState::new(&model);
        let movable = model.units_to_place();
        let df = compute_dual_field(&model, &state, &movable, None).expect("dual field");
        assert!(
            df.certified_lb <= exact_opt + 1e-9,
            "2D certified_lb {} exceeded exact optimum {}",
            df.certified_lb,
            exact_opt
        );
    }

    #[test]
    fn dual_field_multi_resource_3d_non_collinear_matches_exact_bound() {
        use crate::solver::{Budget, ExhaustiveEngine, Solver};

        let mut targets = BTreeMap::new();
        targets.insert(
            "t0".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([
                    ("cpu".to_string(), 2.0),
                    ("mem".to_string(), 2.0),
                    ("gpu".to_string(), 1.0),
                ]),
                fixed_cost: 25.0,
                ..Default::default()
            },
        );
        targets.insert(
            "t1".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([
                    ("cpu".to_string(), 3.0),
                    ("mem".to_string(), 1.0),
                    ("gpu".to_string(), 2.0),
                ]),
                fixed_cost: 18.0,
                ..Default::default()
            },
        );
        targets.insert(
            "t2".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([
                    ("cpu".to_string(), 4.0),
                    ("mem".to_string(), 4.0),
                    ("gpu".to_string(), 3.0),
                ]),
                fixed_cost: 40.0,
                ..Default::default()
            },
        );

        let jobs = [
            ("u0", 2.0, 0.0, 0.0, 22.0, 5.0, 2.0),
            ("u1", 0.0, 2.0, 0.0, 20.0, 3.0, 1.0),
            ("u2", 0.0, 0.0, 1.0, 19.0, 17.0, 4.0),
            ("u3", 1.0, 1.0, 0.0, 14.0, 12.0, 6.0),
            ("u4", 1.0, 0.0, 1.0, 9.0, 16.0, 8.0),
        ];
        let mut units = BTreeMap::new();
        for (name, cpu, mem, gpu, a0, a1, a2) in jobs {
            units.insert(
                name.to_string(),
                UnitSpec {
                    demand: BTreeMap::from([
                        ("cpu".to_string(), cpu),
                        ("mem".to_string(), mem),
                        ("gpu".to_string(), gpu),
                    ]),
                    prefer: vec![
                        PreferenceSpec {
                            target: Some("t0".to_string()),
                            scope: None,
                            scope_value: None,
                            score: a0,
                        },
                        PreferenceSpec {
                            target: Some("t1".to_string()),
                            scope: None,
                            scope_value: None,
                            score: a1,
                        },
                        PreferenceSpec {
                            target: Some("t2".to_string()),
                            scope: None,
                            scope_value: None,
                            score: a2,
                        },
                    ],
                    ..Default::default()
                },
            );
        }

        let prob = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: ["cpu", "mem", "gpu"]
                .into_iter()
                .map(|r| ConstraintSpec::Capacity {
                    resource: r.to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                })
                .collect(),
            goals: vec![
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::FixedCost,
                },
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::Affinity,
                },
            ],
            damping: None,
        };

        let exact = ExhaustiveEngine
            .solve(&prob, Budget::default())
            .expect("exhaustive solve");
        let exact_opt = exact.objective.tiers[&0];
        let model = CompiledModel::compile(prob).expect("compile");

        let state = AssignmentState::new(&model);
        let movable = model.units_to_place();
        let df = compute_dual_field(&model, &state, &movable, None).expect("dual field");
        assert!(
            df.certified_lb <= exact_opt + 1e-9,
            "3D certified_lb {} exceeded exact optimum {}",
            df.certified_lb,
            exact_opt
        );
    }

    #[test]
    fn dual_field_infinite_capacity_and_zero_demand_edge_cases_are_sound() {
        use crate::solver::{Budget, ExhaustiveEngine, Solver};

        let mut targets = BTreeMap::new();
        targets.insert(
            "t0".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 1.0), ("mem".to_string(), 1.0)]),
                fixed_cost: 5.0,
                ..Default::default()
            },
        );
        targets.insert(
            "t1".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 10.0), ("mem".to_string(), 10.0)]),
                fixed_cost: 15.0,
                ..Default::default()
            },
        );

        let mut units = BTreeMap::new();
        // Zero-demand unit on both resources with high affinity to t0.
        units.insert(
            "u_zero".to_string(),
            UnitSpec {
                demand: BTreeMap::from([("cpu".to_string(), 0.0), ("mem".to_string(), 0.0)]),
                prefer: vec![PreferenceSpec {
                    target: Some("t0".to_string()),
                    scope: None,
                    scope_value: None,
                    score: 12.0,
                }],
                ..Default::default()
            },
        );
        units.insert(
            "u_cpu".to_string(),
            UnitSpec {
                demand: BTreeMap::from([("cpu".to_string(), 1.0), ("mem".to_string(), 0.0)]),
                prefer: vec![PreferenceSpec {
                    target: Some("t0".to_string()),
                    scope: None,
                    scope_value: None,
                    score: 9.0,
                }],
                ..Default::default()
            },
        );
        units.insert(
            "u_mem".to_string(),
            UnitSpec {
                demand: BTreeMap::from([("cpu".to_string(), 0.0), ("mem".to_string(), 1.0)]),
                prefer: vec![PreferenceSpec {
                    target: Some("t0".to_string()),
                    scope: None,
                    scope_value: None,
                    score: 8.0,
                }],
                ..Default::default()
            },
        );

        let prob = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::Capacity {
                    resource: "mem".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
            ],
            goals: vec![
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::FixedCost,
                },
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::Affinity,
                },
            ],
            damping: None,
        };

        let exact = ExhaustiveEngine
            .solve(&prob, Budget::default())
            .expect("exhaustive solve");
        let exact_opt = exact.objective.tiers[&0];
        let model = CompiledModel::compile(prob).expect("compile");
        let state = AssignmentState::new(&model);
        let movable = model.units_to_place();
        let df = compute_dual_field(&model, &state, &movable, None).expect("dual field");
        assert!(
            df.certified_lb <= exact_opt + 1e-9,
            "zero-demand certified_lb {} exceeded exact optimum {}",
            df.certified_lb,
            exact_opt
        );

        // Also directly test price_knapsack_oracle with an infinite-capacity constrained resource
        // on t0 (cpu = +inf, mem = 1.0) so w_agg and W_t must both skip infinite resources.
        let nr = model.num_resources();
        let num_t = model.num_targets();
        let num_u = movable.len();
        let resource_constrained = vec![true; nr];
        let mut eff_cap = vec![1.0; num_t * nr];
        let cpu_idx = model.resource_index["cpu"];
        eff_cap[cpu_idx] = f64::INFINITY; // t0 has infinite cpu, finite mem=1.0
        eff_cap[nr + cpu_idx] = 10.0;
        let mem_idx = model.resource_index["mem"];
        eff_cap[nr + mem_idx] = 10.0;
        let alpha = vec![1.0; nr];
        let fixed_cost = vec![5.0, 15.0];
        let mut costs = vec![0.0; num_t * num_u];
        for (j, &u) in movable.iter().enumerate() {
            costs[j] = -model.affinity_for(u, 0);
            costs[num_u + j] = -model.affinity_for(u, 1);
        }
        let pi = vec![10.0; num_u];
        let mut pool = Vec::new();
        let mut fac_cols = vec![Vec::new(); num_t];
        let mut seen_cols = HashSet::new();
        let mut cand_items = Vec::new();
        let mut axis_items = Vec::new();
        let mut rem_cap = vec![0.0; nr];
        let mut int_sel_buf = Vec::new();
        let mut lambda_out = vec![0.0; num_t];
        let lb = price_knapsack_oracle(
            &model,
            &movable,
            &resource_constrained,
            &eff_cap,
            &alpha,
            &fixed_cost,
            &costs,
            &pi,
            false,
            &mut pool,
            &mut fac_cols,
            &mut seen_cols,
            &mut cand_items,
            &mut axis_items,
            &mut rem_cap,
            &mut int_sel_buf,
            &mut lambda_out,
        );
        // All 3 units fit on t0 (cpu is infinite, total mem demand is 1.0 <= 1.0).
        // Exact cost of putting all 3 on t0 is 5 - (12 + 9 + 8) = -24.0.
        assert!(
            lb.is_finite() && lb <= -24.0 + 1e-9,
            "infinite-cap LB {lb} must be finite and <= -24.0"
        );
    }
}
