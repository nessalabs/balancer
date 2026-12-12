//! Online Proximal-Entropic Dual Field ($L_\tau(\pi)$) with $O(T \cdot U \log U)$
//! General Multi-Dimensional Fractional/Greedy Knapsack Pricing.
//!
//! Solves the smooth, strictly concave facility-simplex Lagrangian dual
//! `L_{tau,mu}(pi) = sum_j pi_j - tau * sum_i ln(1 + sum_{r in R_i} exp(-(C_r - sum_{j in S_r} pi_j)/tau)) - ||pi - pi_hat||^2 / (2*mu)`
//! via warm-started Barzilai-Borwein ascent in pure Rust (zero MIP dependency, zero
//! pseudo-polynomial DP). Works for continuous and multi-dimensional capacities, as well as
//! target-dependent demands (`CompiledModel::demand_on`), by ranking items in each target's
//! pricing knapsack by $(\pi_j - c_{ij}) / (\sum_k \alpha_k d_{ijk})$.
//!
//! Extracts an advisory **Dual External Field** $(y_i^*, \lambda_i^*, \pi_j^*)$:
//! - $y_i^* \in [0, 1]$: entropic facility-opening marginal probability for target $i$.
//! - $\lambda_i^* \ge 0$: capacity shadow price (break-item profit-to-weight ratio) for target $i$.
//! - $\pi_j^*$: unit dual price for movable unit $j$.
//!
//! All downstream moves in [`crate::solver::local_search`] enforce 100% hard feasibility via
//! [`AssignmentState`] invariants and strict `evaluate_dense` acceptance.

use crate::compiled::{AssignmentState, CompiledConstraint, CompiledGoalKind, CompiledModel};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// Advisory dual external field extracted from the proximal-entropic Lagrangian relaxation.
#[derive(Clone, Debug)]
pub(crate) struct DualField {
    /// Per-target entropic opening marginal $y_i^* \in [0, 1]$ (length `model.num_targets()`).
    pub target_marginal: Vec<f64>,
    /// Per-target capacity shadow price $\lambda_i^* \ge 0$ (length `model.num_targets()`).
    pub target_shadow_price: Vec<f64>,
    /// Tier weight applied to `Affinity` in the dual subproblem.
    pub aff_weight: f64,
    /// Per-resource surrogate weights $\alpha_k$ matching `target_shadow_price`'s denominator.
    pub resource_weights: Vec<f64>,
    /// Per-movable-unit dual price $\pi_j^*$ (indexed by `0..movable.len()`).
    #[allow(dead_code)]
    pub unit_dual: Vec<f64>,
    /// Certified unsmoothed fractional-knapsack Lagrangian lower bound.
    /// `Some(lb)` only for 1D capacity (`nr == 1`) where the 1-pass fractional knapsack is an
    /// exact LP relaxation upper bound; `None` for multi-dimensional (`nr > 1`) problems.
    #[allow(dead_code)]
    pub certified_lb: Option<f64>,
}

/// A single 0-1 feasible column $(i, S_r, C_r)$ in the restricted facility-simplex master.
struct Column {
    units: Vec<u32>,
    cost: f64,
}

/// Returns true iff `model` is a discrete `FixedCost` or pure-capacity `Affinity` problem
/// where the online proximal-entropic dual field applies with negligible overhead.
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
    // Tier 0 must contain at least one positive-weight FixedCost or Affinity goal, and no other
    // competing goal kinds in tier 0.
    let has_tier0_fc_or_aff = model.goals.iter().any(|g| {
        g.tier_idx == 0
            && g.weight > 0.0
            && matches!(
                g.kind,
                CompiledGoalKind::FixedCost | CompiledGoalKind::Affinity
            )
    });
    if !has_tier0_fc_or_aff {
        return false;
    }
    let only_fc_aff_tier0 = model.goals.iter().all(|g| {
        g.tier_idx != 0
            || g.weight <= 0.0
            || matches!(
                g.kind,
                CompiledGoalKind::Affinity | CompiledGoalKind::FixedCost
            )
    });
    if !only_fc_aff_tier0 {
        return false;
    }
    if model.has_fixed_cost_goal
        && (0..t).any(|i| !model.drained[i] && model.target_fixed_cost[i] < 0.0)
    {
        return false;
    }
    // Require simple unscoped, non-transient Capacity / Drain constraints only.
    !model.has_hard_quotas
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
        })
}

/// Computes the online Proximal-Entropic Dual Field in a few milliseconds (hard-capped by
/// `time_cap`). Returns `None` if the problem is ineligible or lacks usable capacity/cost signal.
pub(crate) fn compute_dual_field(
    model: &CompiledModel,
    state: &AssignmentState,
    movable: &[usize],
    time_cap: Duration,
) -> Option<DualField> {
    if !is_eligible_for_dual_field(model, movable) {
        return None;
    }

    let start = Instant::now();
    let num_t = model.num_targets();
    let num_u = movable.len();
    let nr = model.num_resources();

    // 1. Identify the highest-priority tier containing FixedCost or Affinity and extract weights.
    let target_tier = model
        .goals
        .iter()
        .filter(|g| {
            g.weight > 0.0
                && matches!(
                    g.kind,
                    CompiledGoalKind::FixedCost | CompiledGoalKind::Affinity
                )
        })
        .map(|g| g.tier_idx)
        .min()?;

    let mut fc_weight = 0.0_f64;
    let mut aff_weight = 0.0_f64;
    for g in &model.goals {
        if g.tier_idx == target_tier && g.weight > 0.0 {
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

    // 2. Compute effective residual capacities per (target, resource) after fixed/non-movable units.
    let mut is_movable = vec![false; model.num_units()];
    for &u in movable {
        is_movable[u] = true;
    }

    let mut eff_cap = vec![0.0_f64; num_t * nr];
    for t in 0..num_t {
        if model.drained[t] {
            continue;
        }
        for r in 0..nr {
            eff_cap[t * nr + r] = model.target_capacity[t * nr + r].max(0.0);
        }
    }
    for c in &model.constraints {
        if let CompiledConstraint::Capacity {
            resource_idx,
            scope_key: None,
            target_limits,
            ..
        } = c
        {
            let r = *resource_idx;
            for (t, &lim) in target_limits.iter().enumerate() {
                if !model.drained[t] {
                    let slot = t * nr + r;
                    eff_cap[slot] = eff_cap[slot].min(lim.max(0.0));
                }
            }
        }
    }
    // Subtract non-movable placed units from residual capacity and mark targets already opened
    // by non-movable/pinned units (their fixed cost is already sunk).
    let mut target_already_open = vec![false; num_t];
    let mut sunk_cost = 0.0_f64;
    for u in 0..model.num_units() {
        if is_movable[u] {
            continue;
        }
        if let Some(t) = state.unit_to_target[u] {
            if !target_already_open[t] {
                target_already_open[t] = true;
                if !model.drained[t] {
                    sunk_cost += (model.target_fixed_cost[t] * fc_weight).max(0.0);
                }
            }
            sunk_cost += -model.affinity_for(u, t) * aff_weight;
            for r in 0..nr {
                let slot = t * nr + r;
                eff_cap[slot] = (eff_cap[slot] - model.demand_on(u, t, r)).max(0.0);
            }
        }
    }

    // Compute per-resource surrogate weights alpha_k for multi-D knapsack scoring.
    let mut alpha = vec![1.0_f64; nr];
    if nr > 1 {
        let mut sum_cap = vec![0.0_f64; nr];
        let mut sum_dem = vec![0.0_f64; nr];
        for t in 0..num_t {
            if !model.drained[t] {
                for r in 0..nr {
                    sum_cap[r] += eff_cap[t * nr + r];
                }
            }
        }
        for &u in movable {
            for (r, sd) in sum_dem.iter_mut().enumerate().take(nr) {
                *sd += model.demand(u, r).max(0.0);
            }
        }
        let active_t = (0..num_t).filter(|&t| !model.drained[t]).count().max(1) as f64;
        for r in 0..nr {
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
            alpha.fill(1.0);
        }
    }

    // 3. Build flat cost matrix c[t * num_u + j] and incremental fixed costs f[t]
    //    (0.0 for targets already opened by non-movable units).
    let mut fixed_cost = vec![0.0_f64; num_t];
    for t in 0..num_t {
        if !model.drained[t] && !target_already_open[t] {
            fixed_cost[t] = (model.target_fixed_cost[t] * fc_weight).max(0.0);
        }
    }

    let mut costs = vec![f64::INFINITY; num_t * num_u];
    let mut pi_center = vec![0.0_f64; num_u];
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
        if min1.is_finite() {
            pi_center[j] = min1;
            min_abs_sum += min1.abs();
            if min2.is_finite() {
                spread_sum += (min2 - min1).max(0.0);
            }
        }
    }

    let avg_spread = spread_sum / num_u as f64;
    let avg_min_abs = min_abs_sum / num_u as f64;
    let avg_fc = fixed_cost.iter().sum::<f64>() / num_t as f64;
    let est_units_per_fac = (num_u as f64 / (num_t as f64 * 0.25).max(1.0)).max(1.0);
    let cost_scale = (avg_spread * 4.0)
        .max(avg_min_abs * 0.25)
        .max(avg_fc / est_units_per_fac)
        .max(1e-3);

    // Scale-invariant smoothing and proximal hyperparameters.
    let tau_start = (0.14 * cost_scale).max(1e-4);
    let tau_end = (0.012 * cost_scale).max(1e-5);
    let mut mu = (0.75 * cost_scale).max(1e-3);
    let mu_min = (0.02 * cost_scale).max(1e-4);
    let mu_max = (3.5 * cost_scale).max(1e-2);

    // Reusable scratch buffers for the knapsack pricer and BB solver.
    let mut pool: Vec<Column> = Vec::with_capacity(512);
    let mut fac_cols: Vec<Vec<usize>> = vec![Vec::new(); num_t];
    let mut seen_cols: HashSet<(usize, u64, usize)> = HashSet::with_capacity(1024);
    let mut cand_items: Vec<(f64, usize, f64, f64)> = Vec::with_capacity(num_u);
    let mut rem_cap = vec![0.0_f64; nr];

    // Seed initial columns from pi_center.
    let mut lambda_best = vec![0.0_f64; num_t];
    let mut best_lb = price_knapsack_oracle(
        model,
        movable,
        &eff_cap,
        &alpha,
        &fixed_cost,
        &costs,
        &pi_center,
        &mut pool,
        &mut fac_cols,
        &mut seen_cols,
        &mut cand_items,
        &mut rem_cap,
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
        if start.elapsed() >= time_cap {
            break;
        }
        let tau = tau_end.max(tau_start * 0.85_f64.powi(it as i32));

        // Solve smooth strictly concave proximal-entropic dual via warm-started Barzilai-Borwein.
        solve_prox_entropic_bb(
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
        );

        let glb = price_knapsack_oracle(
            model,
            movable,
            &eff_cap,
            &alpha,
            &fixed_cost,
            &costs,
            &pi,
            &mut pool,
            &mut fac_cols,
            &mut seen_cols,
            &mut cand_items,
            &mut rem_cap,
            &mut lambda_cur,
        );

        if glb.is_finite() && glb > best_lb + 1e-4 * cost_scale.max(1.0) {
            best_lb = glb;
            pi_center.copy_from_slice(&pi);
            y_best.copy_from_slice(&y_marg);
            lambda_best.copy_from_slice(&lambda_cur);
            mu = (mu * 1.15).min(mu_max);
        } else {
            mu = (mu * 0.85).max(mu_min);
        }

        if pool.len() >= MAX_POOL_COLS {
            // Keep running BB refinement on current pool without growing it unboundedly.
            break;
        }
    }

    // Ensure y_best is populated even if time_cap tripped on iteration 1 or initial pi_center was optimal.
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
        );
    }

    Some(DualField {
        target_marginal: y_best,
        target_shadow_price: lambda_best,
        aff_weight,
        resource_weights: alpha,
        unit_dual: pi_center,
        certified_lb: (nr == 1 && best_lb.is_finite()).then_some(sunk_cost + best_lb),
    })
}

/// $O(T \cdot U \log U)$ general fractional + greedy 0-1 multi-D knapsack pricer.
/// Returns the certified unsmoothed fractional Lagrangian lower bound $L_{\text{frac}}(\pi)$,
/// appends any newly discovered negative-reduced-cost 0-1 columns to `pool`, and writes
/// per-target capacity shadow prices $\lambda_i \ge 0$ (break-item profit-to-weight ratio).
#[allow(clippy::too_many_arguments)]
fn price_knapsack_oracle(
    model: &CompiledModel,
    movable: &[usize],
    eff_cap: &[f64],
    alpha: &[f64],
    fixed_cost: &[f64],
    costs: &[f64],
    pi: &[f64],
    pool: &mut Vec<Column>,
    fac_cols: &mut [Vec<usize>],
    seen_cols: &mut HashSet<(usize, u64, usize)>,
    cand_items: &mut Vec<(f64, usize, f64, f64)>,
    rem_cap: &mut [f64],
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

        cand_items.clear();
        rem_cap[..nr].copy_from_slice(&eff_cap[cap_base..(cap_base + nr)]);

        let mut frac_val = 0.0_f64;
        let mut frac_done = false;
        let mut int_val = 0.0_f64;
        let mut int_sel: Vec<u32> = Vec::new();
        let mut break_ratio = 0.0_f64;

        for (j, &u) in movable.iter().enumerate() {
            let cij = costs[cost_base + j];
            if !cij.is_finite() {
                continue;
            }
            let profit = pi[j] - cij;
            if profit <= 1e-12 {
                continue;
            }
            // Check individual feasibility across all resource dimensions.
            let mut fits = true;
            let mut w_agg = 0.0_f64;
            let mut max_d = 0.0_f64;
            for r in 0..nr {
                let d = model.demand_on(u, t, r);
                if d > eff_cap[cap_base + r] + 1e-9 {
                    fits = false;
                    break;
                }
                let d_pos = d.max(0.0);
                if d_pos > max_d {
                    max_d = d_pos;
                }
                w_agg += alpha[r] * d_pos;
            }
            if !fits {
                continue;
            }
            if w_agg <= 1e-12 && max_d <= 1e-12 {
                // Zero-weight positive-profit items always enter both the LP relaxation and the
                // 0-1 column unconditionally before any ratio-ordered capacity items.
                frac_val += profit;
                int_val += profit;
                int_sel.push(j as u32);
                continue;
            }
            let ratio = profit / w_agg.max(1e-12);
            cand_items.push((ratio, j, profit, w_agg));
        }

        if cand_items.is_empty() && int_sel.is_empty() {
            continue;
        }

        if !cand_items.is_empty() {
            cand_items.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

            for &(ratio, j, profit, _w_agg) in cand_items.iter() {
                let u = movable[j];
                let mut fits_all = true;
                for (r, &rc) in rem_cap.iter().enumerate().take(nr) {
                    let d = model.demand_on(u, t, r);
                    if d > rc + 1e-9 {
                        fits_all = false;
                        break;
                    }
                }
                if fits_all {
                    for (r, rc) in rem_cap.iter_mut().enumerate().take(nr) {
                        *rc = (*rc - model.demand_on(u, t, r)).max(0.0);
                    }
                    if !frac_done {
                        frac_val += profit;
                    }
                    int_val += profit;
                    int_sel.push(j as u32);
                } else if !frac_done {
                    // First break item: add fractional relaxation value and record capacity shadow price.
                    let mut frac_mult = 1.0_f64;
                    for (r, &rc) in rem_cap.iter().enumerate().take(nr) {
                        let d = model.demand_on(u, t, r);
                        if d > 1e-12 {
                            frac_mult = frac_mult.min((rc / d).clamp(0.0, 1.0));
                        }
                    }
                    if frac_mult > 0.0 {
                        frac_val += profit * frac_mult;
                    }
                    // For 1D capacity, ratio == profit / demand is exact capacity shadow price;
                    // for multi-D, ratio is profit / w_agg in the surrogate resource scale.
                    break_ratio = ratio.max(0.0);
                    frac_done = true;
                    // Continue scanning to pack smaller positive-profit items into residual capacity.
                }
            }
        }

        lambda_out[t] = break_ratio;

        let fi = fixed_cost[t];
        let rc_frac = fi - frac_val;
        if rc_frac < -1e-9 {
            lb += rc_frac;
        }

        let rc_int = fi - int_val;
        if rc_int < -1e-9 && !int_sel.is_empty() {
            int_sel.sort_unstable();
            let h = hash_u32_slice(&int_sel);
            if seen_cols.insert((t, h, int_sel.len())) {
                let mut col_cost = fi;
                for &ju in &int_sel {
                    col_cost += costs[cost_base + ju as usize];
                }
                let col_idx = pool.len();
                pool.push(Column {
                    units: int_sel,
                    cost: col_cost,
                });
                fac_cols[t].push(col_idx);
            }
        }
    }

    lb
}

/// Evaluates $L_{\tau,\mu}(\pi)$, its exact gradient $\nabla_\pi L_{\tau,\mu}(\pi)$, and the
/// facility-simplex entropic marginals $y_i(\pi) \in [0, 1)$.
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
) -> f64 {
    let inv_mu = 1.0 / mu;
    let inv_tau = 1.0 / tau;
    let mut val = 0.0_f64;
    for j in 0..pi.len() {
        let diff = pi[j] - pi_center[j];
        val += pi[j] - 0.5 * inv_mu * diff * diff;
        grad[j] = 1.0 - diff * inv_mu;
    }

    let mut z_buf: Vec<f64> = Vec::new();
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
        for z in &mut z_buf {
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
/// strictly concave proximal-entropic dual $L_{\tau,\mu}(\pi)$.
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
) {
    let n = pi.len();
    pi.copy_from_slice(pi_center);

    let mut cur_val =
        eval_prox_entropic_grad(pool, fac_cols, pi, pi_center, mu, tau, grad, y_marg);
    let step_min = (1e-4 * cost_scale).max(1e-6);
    let step_max = (25.0 * cost_scale).max(1.0);
    let mut step = (0.25 * tau).clamp(step_min, step_max);
    let mut recent_vals = [cur_val; 4];

    const MAX_BB_STEPS: usize = 30;
    for it in 0..MAX_BB_STEPS {
        let mut g_inf = 0.0_f64;
        for &gj in grad.iter() {
            g_inf = g_inf.max(gj.abs());
        }
        if g_inf < 1e-3 {
            break;
        }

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
                let raw = if it % 2 == 0 {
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

        // We are MAXIMIZING L_{tau,mu}(pi), so the GLL non-monotone reference is the minimum
        // value over the recent window (never max).
        let ref_val = recent_vals
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);

        // Non-monotone line-search safeguard (Grippo-Lampariello-Lucidi style).
        let mut trial_step = step;
        let mut accepted = false;
        for _bt in 0..4 {
            for j in 0..n {
                pi[j] = pi_prev[j] + trial_step * grad_prev[j];
            }
            let cand_val =
                eval_prox_entropic_grad(pool, fac_cols, pi, pi_center, mu, tau, grad, y_marg);
            if cand_val.is_finite() && cand_val >= ref_val - 1e-6 * cost_scale.max(1.0) {
                cur_val = cand_val;
                accepted = true;
                break;
            }
            trial_step *= 0.4;
        }
        if !accepted {
            pi.copy_from_slice(pi_prev);
            grad.copy_from_slice(grad_prev);
            eval_prox_entropic_grad(pool, fac_cols, pi, pi_center, mu, tau, grad, y_marg);
            break;
        }
        recent_vals[it % 4] = cur_val;
    }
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
        let df = compute_dual_field(&model, &state, &movable, Duration::from_millis(50))
            .expect("dual field");

        // Optimal cost is f0(100) + f2(100) + 6 * 10 = 260.0
        let lb = df
            .certified_lb
            .expect("1D capacity problem must produce certified_lb");
        assert!(
            lb <= 260.0 + 1e-6,
            "certified LB {lb} must not exceed optimal 260.0"
        );
        assert!(lb >= 200.0, "certified LB {lb} should be reasonably tight");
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
            Duration::from_millis(50),
        )
        .expect("df1");
        let df2 = compute_dual_field(
            &m2,
            &AssignmentState::new(&m2),
            &m2.units_to_place(),
            Duration::from_millis(50),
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
    fn dual_field_multi_resource_sets_certified_lb_none_and_checks_eligibility() {
        let mut prob = tiny_sscflp_problem(1.0);
        for t in prob.targets.values_mut() {
            t.capacity.insert("mem".to_string(), 10.0);
        }
        for u in prob.units.values_mut() {
            u.demand.insert("mem".to_string(), 2.0);
        }
        let model = CompiledModel::compile(prob.clone()).expect("compile 2D");
        let df = compute_dual_field(
            &model,
            &AssignmentState::new(&model),
            &model.units_to_place(),
            Duration::from_millis(50),
        )
        .expect("2D dual field");
        assert!(
            df.certified_lb.is_none(),
            "nr > 1 must not claim a certified_lb"
        );

        // FixedCost + Spread must be rejected by is_eligible_for_dual_field.
        let mut prob_spread = tiny_sscflp_problem(1.0);
        prob_spread.constraints.push(ConstraintSpec::Spread {
            group: Some("app".to_string()),
            where_unit: Vec::new(),
            max_per_target: Some(1),
            max_per_scope: None,
            min_scopes: None,
            scope: None,
            on_target_label: None,
        });
        let m_spread = CompiledModel::compile(prob_spread).expect("compile spread");
        assert!(!is_eligible_for_dual_field(
            &m_spread,
            &m_spread.units_to_place()
        ));

        // Negative fixed cost must be rejected by is_eligible_for_dual_field.
        let mut prob_neg = tiny_sscflp_problem(1.0);
        prob_neg.targets.get_mut("f0").unwrap().fixed_cost = -10.0;
        let m_neg = CompiledModel::compile(prob_neg).expect("compile neg");
        assert!(!is_eligible_for_dual_field(
            &m_neg,
            &m_neg.units_to_place()
        ));
    }

    #[test]
    fn dual_field_handles_zero_weight_items_and_sunk_pinned_fixed_cost() {
        let mut prob = tiny_sscflp_problem(1.0);
        // Zero-weight customer c0 alongside tiny-weight customer c1.
        prob.units
            .get_mut("c0")
            .unwrap()
            .demand
            .insert("demand".to_string(), 0.0);
        prob.units
            .get_mut("c1")
            .unwrap()
            .demand
            .insert("demand".to_string(), 1e-11);
        // Pin c2 on f1 (fixed_cost 400 -> already sunk).
        let c2 = prob.units.get_mut("c2").unwrap();
        c2.assigned = Some("f1".to_string());
        c2.pinned = true;

        let model = CompiledModel::compile(prob).expect("compile");
        let state = model.initial_state_for_solving();
        let movable = model.units_to_place();
        let df = compute_dual_field(&model, &state, &movable, Duration::from_millis(50))
            .expect("dual field");
        let lb = df.certified_lb.expect("1D certified_lb");
        // Feasible primal solution: keep c2 on f1 (400 + 20 = 420), put c0,c1 on f1 (20+20=40)
        // and c3,c4,c5 on f2 (100 + 30 = 130) => total 590. Or all on f1 (cap 10, used 3+0+1e-11+9=12 -> no).
        // Put c0,c1,c3,c4 on f1 (used 3+0+1e-11+6=9 <= 10, cost 400 + 20*5 = 500) and c5 on f2 (100+10=110) => 610;
        // or c0,c1 on f1 (400+60=460), c3,c4,c5 on f2 (100+30=130) => 590;
        // or c0,c1 on f0 (100+20=120), c2 on f1 (420), c3,c4,c5 on f2 (130) => 670.
        // Best primal is 590.0 (using f1's already-sunk fixed cost!).
        assert!(
            lb <= 590.0 + 1e-6,
            "certified LB {lb} must not exceed primal optimum 590.0"
        );
    }
}
