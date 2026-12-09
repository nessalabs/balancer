use balancer::scenarios::{self, ScenarioKind};
use balancer::{
    Budget, CompiledModel, ExhaustiveEngine, GreedyEngine, LocalSearchEngine, PopEngine, Problem,
    Session, Solver, UnitSpec,
};
use clap::{Parser, Subcommand, ValueEnum};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "balancer",
    version,
    about = "Generic assignment and placement solver with YAML specs and pluggable engines"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum EngineArg {
    Greedy,
    LocalSearch,
    Pop,
    Exhaustive,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ScenarioArg {
    LastResortIdle,
    LastResortSpillover,
    OsSpecialization,
    BatteryAndAffinity,
    DeviceDrain,
    ConsistentDamped,
    Random,
}

impl From<ScenarioArg> for ScenarioKind {
    fn from(value: ScenarioArg) -> Self {
        match value {
            ScenarioArg::LastResortIdle => ScenarioKind::LastResortIdle,
            ScenarioArg::LastResortSpillover => ScenarioKind::LastResortSpillover,
            ScenarioArg::OsSpecialization => ScenarioKind::OsSpecialization,
            ScenarioArg::BatteryAndAffinity => ScenarioKind::BatteryAndAffinity,
            ScenarioArg::DeviceDrain => ScenarioKind::DeviceDrain,
            ScenarioArg::ConsistentDamped => ScenarioKind::ConsistentDamped,
            ScenarioArg::Random => ScenarioKind::Random,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Solve a YAML or JSON problem file.
    Solve {
        /// Path to the problem YAML/JSON file.
        file: PathBuf,
        /// Solver engine to use.
        #[arg(long, value_enum, default_value_t = EngineArg::Greedy)]
        engine: EngineArg,
        /// Time budget in milliseconds.
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
        /// Show candidate-by-candidate placement explanations.
        #[arg(long)]
        explain: bool,
        /// Output full machine-readable JSON instead of human summary.
        #[arg(long)]
        json: bool,
    },
    /// Validate a YAML or JSON problem file without solving it.
    Validate {
        /// Path to the problem YAML/JSON file.
        file: PathBuf,
    },
    /// Generate a synthetic scenario as YAML (and optionally solve it right away).
    Gen {
        /// Scenario preset to generate.
        #[arg(value_enum)]
        scenario: ScenarioArg,
        /// PRNG seed (used by `random`).
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of targets (used by `random`).
        #[arg(long, default_value_t = 5)]
        targets: usize,
        /// Number of units (used by `random`).
        #[arg(long, default_value_t = 8)]
        units: usize,
        /// Solve the generated scenario immediately instead of printing YAML.
        #[arg(long)]
        solve: bool,
        /// Engine to use when `--solve` is passed.
        #[arg(long, value_enum, default_value_t = EngineArg::Greedy)]
        engine: EngineArg,
        /// Include candidate explanations when `--solve` is passed.
        #[arg(long)]
        explain: bool,
    },
    /// Benchmark compile and solve throughput across Nessa-scale, 100k, and 500k fleets.
    Bench {
        /// PRNG seed for synthetic benchmark fleets.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Include 500,000 units x 5,000 targets + continual Session arrival benchmark.
        #[arg(long)]
        large: bool,
        /// Number of POP shards for parallel solving.
        #[arg(long, default_value_t = 8)]
        shards: usize,
    },
    /// Solve and evaluate a Google ROADEF/EURO Challenge 2012 Machine Reassignment instance.
    Roadef {
        /// Path to ROADEF model file (e.g. model_a1_1.txt).
        #[arg(long)]
        model: PathBuf,
        /// Path to ROADEF initial assignment file (e.g. assignment_a1_1.txt).
        #[arg(long)]
        init: PathBuf,
        /// Optional path to write the output assignment for Google's official solution_checker.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Solver engine to use.
        #[arg(long, value_enum, default_value_t = EngineArg::LocalSearch)]
        engine: EngineArg,
        /// Time budget in milliseconds.
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
    },
    /// Emit the JSON Schema for Problem specs (useful for agents and editors).
    Schema,
}

fn load_problem(path: &PathBuf) -> Result<Problem, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        Problem::from_json(&raw).map_err(|e| format!("invalid JSON problem: {e}"))
    } else {
        Problem::from_yaml(&raw).map_err(|e| format!("invalid YAML problem: {e}"))
    }
}

fn run_solver(
    problem: &Problem,
    engine: EngineArg,
    timeout_ms: u64,
    explain: bool,
) -> Result<balancer::Solution, String> {
    let budget = Budget::millis(timeout_ms).with_explanations(explain);
    let res = match engine {
        EngineArg::Greedy => GreedyEngine.solve(problem, budget),
        EngineArg::LocalSearch => LocalSearchEngine.solve(problem, budget),
        EngineArg::Pop => PopEngine::default().solve(problem, budget),
        EngineArg::Exhaustive => ExhaustiveEngine.solve(problem, budget),
    };
    res.map_err(|e| e.to_string())
}

fn print_human_solution(sol: &balancer::Solution, explain: bool) {
    println!(
        "status: {:?} | engine: {} | evals: {} | elapsed: {:.2} ms",
        sol.status,
        sol.stats.engine,
        sol.stats.evaluations,
        sol.stats.elapsed_micros as f64 / 1000.0
    );

    if !sol.objective.tiers.is_empty() {
        let tiers: Vec<String> = sol
            .objective
            .tiers
            .iter()
            .map(|(p, v)| format!("tier{p}={v:.3}"))
            .collect();
        println!("score:  {}", tiers.join(", "));
    }

    if let Some(ref note) = sol.explanation.damping_note {
        println!("damping: {note}");
    }

    println!("\nassignments ({}):", sol.assignments.len());
    for (unit, target) in &sol.assignments {
        println!("  {unit:<22} -> {target}");
    }

    if !sol.unassigned.is_empty() {
        println!("\nunassigned ({}): {:?}", sol.unassigned.len(), sol.unassigned);
    }

    if !sol.violations.is_empty() {
        println!("\nviolations ({}):", sol.violations.len());
        for v in &sol.violations {
            println!("  [{}] {}", v.kind, v.detail);
        }
    }

    if explain && !sol.explanation.decisions.is_empty() {
        println!("\nexplanations:");
        for d in &sol.explanation.decisions {
            println!(
                "  unit '{}' -> {}",
                d.unit,
                d.chosen.as_deref().unwrap_or("<unassigned>")
            );
            for c in &d.candidates {
                if c.feasible {
                    let score_str = c
                        .score
                        .as_ref()
                        .map(|s| {
                            s.tiers
                                .iter()
                                .map(|(p, v)| format!("t{p}={v:.2}"))
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .unwrap_or_default();
                    let marker = if d.chosen.as_deref() == Some(c.target.as_str()) {
                        "*"
                    } else {
                        " "
                    };
                    println!("    {marker} {:<18} OK       [{score_str}]", c.target);
                } else {
                    println!(
                        "      {:<18} REJECTED ({})",
                        c.target,
                        c.rejection_reasons.join("; ")
                    );
                }
            }
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Solve {
            file,
            engine,
            timeout_ms,
            explain,
            json,
        } => {
            let problem = match load_problem(&file) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match run_solver(&problem, engine, timeout_ms, explain) {
                Ok(sol) => {
                    if json {
                        println!("{}", serde_json::to_string_pretty(&sol).unwrap());
                    } else {
                        print_human_solution(&sol, explain);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Validate { file } => {
            let problem = match load_problem(&file) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match CompiledModel::compile(problem) {
                Ok(model) => {
                    println!(
                        "valid: {} targets, {} units, {} resources, {} constraints, {} goals",
                        model.num_targets(),
                        model.num_units(),
                        model.num_resources(),
                        model.constraints.len(),
                        model.goals.len()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("invalid: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Gen {
            scenario,
            seed,
            targets,
            units,
            solve,
            engine,
            explain,
        } => {
            let problem = scenarios::generate(scenario.into(), seed, targets, units);
            if solve {
                match run_solver(&problem, engine, 5000, explain) {
                    Ok(sol) => {
                        print_human_solution(&sol, explain);
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        ExitCode::FAILURE
                    }
                }
            } else {
                match problem.to_yaml() {
                    Ok(yaml) => {
                        print!("{yaml}");
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        ExitCode::FAILURE
                    }
                }
            }
        }
        Commands::Bench {
            seed,
            large,
            shards,
        } => {
            println!(
                "{:<16} {:<14} {:>10} {:>10} {:>10} {:>10} {:>8}",
                "scale (N x M)", "engine", "compile_ms", "solve_ms", "placed", "evals", "status"
            );
            let mut scales = vec![(500, 64), (10_000, 500), (100_000, 2_000)];
            if large {
                scales.push((500_000, 5_000));
            }
            for (n_units, n_targets) in scales {
                let problem = scenarios::random_fleet(seed, n_targets, n_units);
                let t0 = Instant::now();
                let model = match CompiledModel::compile(problem) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("compile error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let mut last_assignments = BTreeMap::new();
                for (name, engine) in [
                    ("greedy", EngineArg::Greedy),
                    ("local_search", EngineArg::LocalSearch),
                    ("pop", EngineArg::Pop),
                ] {
                    let budget = Budget::millis(5000).with_explanations(false);
                    let sol = match engine {
                        EngineArg::Greedy => GreedyEngine.solve_compiled(&model, budget).unwrap(),
                        EngineArg::LocalSearch => {
                            LocalSearchEngine.solve_compiled(&model, budget).unwrap()
                        }
                        EngineArg::Pop => PopEngine::with_shards(shards)
                            .solve_compiled(&model, budget)
                            .unwrap(),
                        EngineArg::Exhaustive => unreachable!(),
                    };
                    println!(
                        "{:<16} {:<14} {:>10.2} {:>10.2} {:>10} {:>10} {:>8}",
                        format!("{n_units} x {n_targets}"),
                        name,
                        compile_ms,
                        sol.stats.elapsed_micros as f64 / 1000.0,
                        sol.assignments.len(),
                        sol.stats.evaluations,
                        format!("{:?}", sol.status),
                    );
                    if name == "greedy" {
                        last_assignments = sol.assignments;
                    }
                }

                // Continual Session benchmark: place 100 newly arriving units live on top of the
                // already-populated fleet without recompiling!
                let mut session = Session::from_compiled(model, &last_assignments);
                let mut arrival_spec = UnitSpec::default();
                arrival_spec.demand.insert("cpu".to_string(), 1.0);
                arrival_spec.demand.insert("ram_gb".to_string(), 2.0);
                let t_live = Instant::now();
                let mut placed_live = 0usize;
                for i in 0..100 {
                    if session
                        .place_unit(format!("live-{i}"), &arrival_spec)
                        .is_some()
                    {
                        placed_live += 1;
                    }
                }
                let live_us = t_live.elapsed().as_micros();
                println!(
                    "{:<16} {:<14} {:>10} {:>10.3} {:>10} {:>10} {:>8}",
                    format!("{n_units} x {n_targets}"),
                    "session(+100)",
                    "-",
                    live_us as f64 / 1000.0,
                    placed_live,
                    100 * 128,
                    "Live"
                );
            }
            ExitCode::SUCCESS
        }
        Commands::Roadef {
            model,
            init,
            out,
            engine,
            timeout_ms,
        } => {
            let inst = match balancer::roadef::RoadefInstance::from_files(&model, &init) {
                Ok(i) => i,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let init_eval = inst.evaluate(&inst.initial_assignment);
            let problem = inst.to_balancer_problem();
            let t0 = Instant::now();
            let sol = match run_solver(&problem, engine, timeout_ms, false) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("solver error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let assigned = inst.extract_assignment(&sol);
            let eval = inst.evaluate(&assigned);
            if let Some(out_path) = out {
                let text = balancer::roadef::RoadefInstance::format_assignment(&assigned);
                if let Err(e) = fs::write(&out_path, text) {
                    eprintln!("failed to write {}: {e}", out_path.display());
                    return ExitCode::FAILURE;
                }
            }
            println!(
                "valid={} (cap={} tr={} conf={} spr={} dep={}) | init={} | cost={} (load={} bal={} pmc={} smc={} mmc={}) | moves={} | evals={} | time={:.2}ms",
                eval.is_valid(),
                eval.capacity_ok,
                eval.transient_ok,
                eval.conflict_ok,
                eval.spread_ok,
                eval.dependency_ok,
                init_eval.total_cost,
                eval.total_cost,
                eval.load_cost,
                eval.balance_cost,
                eval.process_move_cost,
                eval.service_move_cost,
                eval.machine_move_cost,
                eval.moved_processes,
                sol.stats.evaluations,
                elapsed_ms,
            );
            ExitCode::SUCCESS
        }
        Commands::Schema => {
            let schema = Problem::json_schema();
            println!("{}", serde_json::to_string_pretty(&schema).unwrap());
            ExitCode::SUCCESS
        }
    }
}
