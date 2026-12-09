use crate::compiled::CompiledModel;
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{
    verify_and_build_solution, CandidateReport, Explanation, Solution, SolveStats, UnitDecision,
};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::time::Instant;

/// Fast greedy placement engine with Minimum Remaining Values (MRV) ordering.
///
/// Places the most constrained units first (e.g., Windows-only or GPU-only tasks before
/// OS-agnostic tasks), evaluates every feasible target against all tiered goals, and records a
/// full candidate-by-candidate [`Explanation`].
#[derive(Clone, Debug, Default)]
pub struct GreedyEngine;

impl Solver for GreedyEngine {
    fn name(&self) -> &'static str {
        "greedy"
    }

    fn solve_compiled(&self, model: &CompiledModel, _budget: Budget) -> Result<Solution, SolveError> {
        let start = Instant::now();
        let mut state = model.initial_state_for_solving();
        let mut units = model.units_to_place();

        // MRV ordering: fewest statically eligible targets first, then highest total demand,
        // then deterministic unit name order.
        units.sort_by(|&a, &b| {
            let elig_a = model.eligible_targets[a].len();
            let elig_b = model.eligible_targets[b].len();
            elig_a
                .cmp(&elig_b)
                .then_with(|| {
                    let dem_a: f64 = model.unit_demand[a].iter().sum();
                    let dem_b: f64 = model.unit_demand[b].iter().sum();
                    dem_b.partial_cmp(&dem_a).unwrap_or(Ordering::Equal)
                })
                .then_with(|| model.unit_names[a].cmp(&model.unit_names[b]))
        });

        let mut evaluations: u64 = 0;
        let mut decisions = Vec::with_capacity(units.len());

        for u in units {
            let mut candidates = Vec::with_capacity(model.num_targets());
            let mut best: Option<(usize, crate::compiled::TieredScore)> = None;

            for t in 0..model.num_targets() {
                evaluations += 1;
                let reasons = state.check_place(model, u, t);
                if !reasons.is_empty() {
                    candidates.push(CandidateReport {
                        target: model.target_names[t].clone(),
                        feasible: false,
                        score: None,
                        rejection_reasons: reasons,
                    });
                    continue;
                }

                state.place(model, u, t);
                let score = state.evaluate_score(model);
                state.unplace(model, u);

                let is_better = match &best {
                    None => true,
                    Some((best_t, best_score)) => match score.cmp_lex(best_score) {
                        Ordering::Less => true,
                        Ordering::Greater => false,
                        Ordering::Equal => model.target_names[t] < model.target_names[*best_t],
                    },
                };
                if is_better {
                    best = Some((t, score.clone()));
                }

                candidates.push(CandidateReport {
                    target: model.target_names[t].clone(),
                    feasible: true,
                    score: Some(score),
                    rejection_reasons: Vec::new(),
                });
            }

            // Sort candidates in explanation: feasible ranked best-first, then rejected.
            candidates.sort_by(|a, b| match (&a.score, &b.score) {
                (Some(sa), Some(sb)) => sa
                    .cmp_lex(sb)
                    .then_with(|| a.target.cmp(&b.target)),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => a.target.cmp(&b.target),
            });

            let chosen = best.map(|(t, _)| {
                state.place(model, u, t);
                model.target_names[t].clone()
            });

            decisions.push(UnitDecision {
                unit: model.unit_names[u].clone(),
                chosen,
                candidates,
            });
        }

        let mut assignments = BTreeMap::new();
        for (u, assigned) in state.unit_to_target.iter().enumerate() {
            if let Some(t) = *assigned {
                assignments.insert(model.unit_names[u].clone(), model.target_names[t].clone());
            }
        }

        // Single-unit placement with GreedyEngine evaluates every target exhaustively, so it is
        // provably optimal whenever only 1 unit is being placed.
        let proved_optimal = decisions.len() <= 1;

        let stats = SolveStats {
            engine: self.name().to_string(),
            elapsed_micros: start.elapsed().as_micros(),
            evaluations,
        };

        Ok(verify_and_build_solution(
            model,
            assignments,
            proved_optimal,
            Explanation {
                decisions,
                damping_note: None,
            },
            stats,
        ))
    }
}
