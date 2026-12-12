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
    TightPack,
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
    Constrained,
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
            ScenarioArg::Constrained => ScenarioKind::Constrained,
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
        /// PRNG seed (used by `random` and `constrained`).
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of targets (used by `random` and `constrained`).
        #[arg(long, default_value_t = 5)]
        targets: usize,
        /// Number of units (used by `random` and `constrained`).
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
        /// Run all scales using the constrained 2D non-collinear generator (Affinity + Quota + Spread at ~90% util).
        #[arg(long)]
        constrained: bool,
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
    /// Benchmark against OR-Library Generalized Assignment Problem (GAP) instances.
    Gap {
        /// Directory containing gap1.txt .. gap12.txt and/or gapa.txt .. gapd.txt.
        #[arg(long)]
        dir: PathBuf,
        /// Run the harder Chu-Beasley minimization suites (gapa..gapd, up to 20x200).
        #[arg(long)]
        hard: bool,
        /// Solver engine to use.
        #[arg(long, value_enum, default_value_t = EngineArg::LocalSearch)]
        engine: EngineArg,
        /// Time budget in milliseconds per instance.
        #[arg(long, default_value_t = 1000)]
        timeout_ms: u64,
    },
    /// Benchmark against OR-Library Falkenauer Bin Packing instances (binpack1..binpack8).
    Binpack {
        /// Directory containing binpack1.txt .. binpack8.txt.
        #[arg(long)]
        dir: PathBuf,
        /// Optional filter: "uniform" (binpack1..4), "triplets" (binpack5..8), or "all".
        #[arg(long, default_value = "all")]
        suite: String,
        /// Solver engine to use.
        #[arg(long, value_enum, default_value_t = EngineArg::TightPack)]
        engine: EngineArg,
        /// Time budget in milliseconds per instance.
        #[arg(long, default_value_t = 500)]
        timeout_ms: u64,
    },
    /// Benchmark against Single-Source Capacitated Facility Location (SSCFLP) instances.
    Sscflp {
        /// Directory containing SSCFLP .dat instance files.
        #[arg(long)]
        dir: PathBuf,
        /// Solver engine to use.
        #[arg(long, value_enum, default_value_t = EngineArg::LocalSearch)]
        engine: EngineArg,
        /// Time budget in milliseconds per instance.
        #[arg(long, default_value_t = 1000)]
        timeout_ms: u64,
    },
    /// Benchmark continual online placement latency and utilization balance on a streaming trace.
    Stream {
        /// Number of heterogeneous devices in the fleet.
        #[arg(long, default_value_t = 500)]
        targets: usize,
        /// Number of streaming task arrivals to simulate.
        #[arg(long, default_value_t = 10000)]
        events: usize,
        /// PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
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
        EngineArg::TightPack => balancer::SolverPreset::TightPack.solve(problem, budget),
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
            constrained,
            shards,
        } => {
            println!(
                "{:<22} {:<14} {:>10} {:>10} {:>10} {:>8} {:>10} {:>8}  obj",
                "scale (N x M)",
                "engine",
                "compile_ms",
                "solver_ms",
                "wall_ms",
                "placed",
                "evals",
                "status"
            );
            let mut runs: Vec<(String, usize, usize, bool)> = if constrained {
                let mut v = vec![
                    ("500 x 64 [2d]".to_string(), 500, 64, true),
                    ("10000 x 500 [2d]".to_string(), 10_000, 500, true),
                    ("100000 x 2000 [2d]".to_string(), 100_000, 2_000, true),
                ];
                if large {
                    v.push(("500000 x 5000 [2d]".to_string(), 500_000, 5_000, true));
                }
                v
            } else {
                let mut v = vec![
                    ("500 x 64".to_string(), 500, 64, false),
                    ("500 x 64 [2d]".to_string(), 500, 64, true),
                    ("10000 x 500".to_string(), 10_000, 500, false),
                    ("100000 x 2000".to_string(), 100_000, 2_000, false),
                ];
                if large {
                    v.push(("500000 x 5000".to_string(), 500_000, 5_000, false));
                }
                v
            };

            let format_obj = |obj: &balancer::TieredScore| -> String {
                if obj.tiers.is_empty() {
                    "-".to_string()
                } else {
                    obj.tiers
                        .iter()
                        .map(|(p, v)| format!("t{p}={v:.1}"))
                        .collect::<Vec<_>>()
                        .join(",")
                }
            };

            for (label, n_units, n_targets, is_constrained) in runs.drain(..) {
                let problem = if is_constrained {
                    scenarios::constrained_fleet(seed, n_targets, n_units)
                } else {
                    scenarios::random_fleet(seed, n_targets, n_units)
                };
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
                    let t_wall = Instant::now();
                    let sol = match engine {
                        EngineArg::Greedy => GreedyEngine.solve_compiled(&model, budget).unwrap(),
                        EngineArg::LocalSearch => {
                            LocalSearchEngine.solve_compiled(&model, budget).unwrap()
                        }
                        EngineArg::TightPack => balancer::SolverPreset::TightPack
                            .solve_compiled(&model, budget)
                            .unwrap(),
                        EngineArg::Pop => PopEngine::with_shards(shards)
                            .solve_compiled(&model, budget)
                            .unwrap(),
                        EngineArg::Exhaustive => unreachable!(),
                    };
                    let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
                    println!(
                        "{:<22} {:<14} {:>10.2} {:>10.2} {:>10.2} {:>8} {:>10} {:>8}  {}",
                        label,
                        name,
                        compile_ms,
                        sol.stats.elapsed_micros as f64 / 1000.0,
                        wall_ms,
                        sol.assignments.len(),
                        sol.stats.evaluations,
                        format!("{:?}", sol.status),
                        format_obj(&sol.objective),
                    );
                    if sol.assignments.len() > last_assignments.len() {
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
                    "{:<22} {:<14} {:>10} {:>10} {:>10.3} {:>8} {:>10} {:>8}  -",
                    label,
                    "session(+100)",
                    "-",
                    "-",
                    live_us as f64 / 1000.0,
                    placed_live,
                    "-",
                    "Live",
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
        Commands::Gap {
            dir,
            hard,
            engine,
            timeout_ms,
        } => {
            println!(
                "{:<10} {:>7} {:>7} {:>7} {:>8} {:>9} {:>9}",
                "Instance", "Size", "Feas", "Our", "RefBKS", "Gap%", "Time(ms)"
            );
            let mut total_inst = 0usize;
            let mut feasible_count = 0usize;
            let mut known_bks_count = 0usize;
            let mut known_bks_feas = 0usize;
            let mut exact_hits = 0usize;
            let mut gap_sum = 0.0_f64;
            let mut total_ms = 0.0_f64;

            let files: Vec<(String, bool)> = if hard {
                ["gapa", "gapb", "gapc", "gapd"]
                    .iter()
                    .map(|s| (format!("{s}.txt"), false))
                    .collect()
            } else {
                (1..=12).map(|i| (format!("gap{i}.txt"), true)).collect()
            };

            for (fname, maximize) in files {
                let path = dir.join(&fname);
                let instances = match balancer::gap::parse_orlib_file(&path, maximize) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                for inst in instances {
                    total_inst += 1;
                    let problem = inst.to_balancer_problem();
                    let t0 = Instant::now();
                    let sol = match run_solver(&problem, engine, timeout_ms, false) {
                        Ok(s) => s,
                        Err(e) => {
                            eprintln!("solver error on {}: {e}", inst.name);
                            return ExitCode::FAILURE;
                        }
                    };
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    total_ms += ms;
                    let (feas, placed, obj) = inst.evaluate_solution(&sol);
                    if feas {
                        feasible_count += 1;
                    }
                    let (bks_str, gap_str) = match inst.exact_optimum {
                        Some(opt) => {
                            known_bks_count += 1;
                            if feas {
                                let gap_pct = if opt != 0 {
                                    if maximize {
                                        ((opt - obj) as f64 / opt.abs() as f64) * 100.0
                                    } else {
                                        ((obj - opt) as f64 / opt.abs() as f64) * 100.0
                                    }
                                } else if obj == 0 {
                                    0.0
                                } else {
                                    100.0
                                };
                                known_bks_feas += 1;
                                gap_sum += gap_pct;
                                if (maximize && obj >= opt) || (!maximize && obj <= opt) {
                                    exact_hits += 1;
                                }
                                (opt.to_string(), format!("{gap_pct:.2}%"))
                            } else {
                                (opt.to_string(), "infeas".to_string())
                            }
                        }
                        None => ("n/a".to_string(), "n/a".to_string()),
                    };
                    println!(
                        "{:<10} {:>3}x{:<3} {:>7} {:>7} {:>8} {:>9} {:>9.2}",
                        inst.name,
                        inst.num_agents,
                        inst.num_jobs,
                        if feas {
                            "OK".to_string()
                        } else {
                            format!("{placed}/{}", inst.num_jobs)
                        },
                        obj,
                        bks_str,
                        gap_str,
                        ms
                    );
                }
            }
            if known_bks_count > 0 {
                let avg_gap_str = if known_bks_feas > 0 {
                    format!("{:.3}%", gap_sum / known_bks_feas as f64)
                } else {
                    "n/a".to_string()
                };
                println!(
                    "\nSUMMARY: {feasible_count}/{total_inst} feasible | {exact_hits}/{known_bks_count} MATCHED/BEAT BKS | avg gap (feasible w/ BKS) = {avg_gap_str} | total time = {total_ms:.1} ms"
                );
            } else {
                println!(
                    "\nSUMMARY: {feasible_count}/{total_inst} feasible | BKS = n/a | avg gap = n/a | total time = {total_ms:.1} ms"
                );
            }
            ExitCode::SUCCESS
        }
        Commands::Binpack {
            dir,
            suite,
            engine,
            timeout_ms,
        } => {
            let mut file_paths: Vec<(String, PathBuf)> = match suite.as_str() {
                "uniform" => ["binpack1", "binpack2", "binpack3", "binpack4"]
                    .iter()
                    .map(|s| ((*s).to_string(), dir.join(format!("{s}.txt"))))
                    .collect(),
                "triplets" => ["binpack5", "binpack6", "binpack7", "binpack8"]
                    .iter()
                    .map(|s| ((*s).to_string(), dir.join(format!("{s}.txt"))))
                    .collect(),
                _ => {
                    let standard: Vec<(String, PathBuf)> = [
                        "binpack1", "binpack2", "binpack3", "binpack4", "binpack5", "binpack6",
                        "binpack7", "binpack8",
                    ]
                    .iter()
                    .map(|s| ((*s).to_string(), dir.join(format!("{s}.txt"))))
                    .collect();
                    if standard.iter().any(|(_, p)| p.exists()) {
                        standard
                    } else {
                        let mut scanned: Vec<PathBuf> = match fs::read_dir(&dir) {
                            Ok(entries) => entries
                                .filter_map(|e| e.ok().map(|x| x.path()))
                                .filter(|p| p.is_file())
                                .collect(),
                            Err(e) => {
                                eprintln!("failed to read {}: {e}", dir.display());
                                return ExitCode::FAILURE;
                            }
                        };
                        scanned.sort();
                        scanned
                            .into_iter()
                            .map(|p| {
                                let stem = p
                                    .file_stem()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("bpp")
                                    .to_string();
                                (stem, p)
                            })
                            .collect()
                    }
                }
            };
            println!(
                "{:<16} {:>6} {:>7} {:>7} {:>6} {:>7} {:>9}",
                "File", "Insts", "Feas", "<=BKS", "Avg+B", "Gap%", "Time(ms)"
            );
            let mut grand_total = 0usize;
            let mut grand_feas = 0usize;
            let mut grand_with_bks = 0usize;
            let mut grand_bks_hits = 0usize;
            let mut grand_extra_bins = 0usize;
            let mut grand_opt_bins = 0usize;
            let mut grand_ms = 0.0_f64;

            for (stem, path) in file_paths.drain(..) {
                let instances = match balancer::binpack::parse_binpack_file(&path) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("skipping {}: {e}", path.display());
                        continue;
                    }
                };
                let mut f_feas = 0usize;
                let mut f_with_bks = 0usize;
                let mut f_bks_hits = 0usize;
                let mut f_extra = 0usize;
                let mut f_opt = 0usize;
                let mut f_ms = 0.0_f64;

                for inst in &instances {
                    let problem = inst.to_balancer_problem();
                    let t0 = Instant::now();
                    let sol = match run_solver(&problem, engine, timeout_ms, false) {
                        Ok(s) => s,
                        Err(e) => {
                            eprintln!("solve error on {}: {e}", inst.name);
                            continue;
                        }
                    };
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    f_ms += ms;
                    let (ok, bins) = inst.evaluate_solution(&sol);
                    if ok {
                        f_feas += 1;
                        if inst.best_known_bins > 0 {
                            f_with_bks += 1;
                            f_opt += inst.best_known_bins;
                            if bins <= inst.best_known_bins {
                                f_bks_hits += 1;
                            } else {
                                f_extra += bins - inst.best_known_bins;
                            }
                        }
                    }
                }
                let n = instances.len();
                grand_total += n;
                grand_feas += f_feas;
                grand_with_bks += f_with_bks;
                grand_bks_hits += f_bks_hits;
                grand_extra_bins += f_extra;
                grand_opt_bins += f_opt;
                grand_ms += f_ms;
                let (bks_col, avg_col, gap_col) = if f_with_bks > 0 {
                    let avg_extra = f_extra as f64 / f_with_bks as f64;
                    let gap_pct = 100.0 * (f_extra as f64) / (f_opt as f64);
                    (
                        format!("{f_bks_hits}/{f_with_bks}"),
                        format!("{avg_extra:.2}"),
                        format!("{gap_pct:.2}%"),
                    )
                } else {
                    ("n/a".to_string(), "n/a".to_string(), "n/a".to_string())
                };
                println!(
                    "{:<16} {:>6} {:>4}/{:<2} {:>7} {:>6} {:>7} {:>9.1}",
                    stem, n, f_feas, n, bks_col, avg_col, gap_col, f_ms
                );
            }
            if grand_with_bks > 0 {
                let grand_gap = 100.0 * (grand_extra_bins as f64) / (grand_opt_bins as f64);
                println!(
                    "\nSUMMARY: {grand_feas}/{grand_total} feasible | {grand_bks_hits}/{grand_with_bks} MATCHED/BEAT BKS | total extra bins = +{grand_extra_bins} ({grand_gap:.3}% gap) | total time = {grand_ms:.1} ms"
                );
            } else {
                println!(
                    "\nSUMMARY: {grand_feas}/{grand_total} feasible | BKS = n/a | total time = {grand_ms:.1} ms"
                );
            }
            ExitCode::SUCCESS
        }
        Commands::Sscflp {
            dir,
            engine,
            timeout_ms,
        } => {
            let mut files: Vec<PathBuf> = match std::fs::read_dir(&dir) {
                Ok(entries) => entries
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .filter(|p| p.is_file())
                    .collect(),
                Err(e) => {
                    eprintln!("failed to read {}: {e}", dir.display());
                    return ExitCode::FAILURE;
                }
            };
            files.sort();
            println!(
                "{:<16} {:>4} {:>5} {:>12} {:>6} {:>9} {:>8}",
                "Instance", "Fac", "Cust", "Cost", "Open", "Time(ms)", "Status"
            );
            let mut total = 0usize;
            let mut feasible = 0usize;
            let mut total_cost = 0.0_f64;
            let mut total_ms = 0.0_f64;
            for path in files {
                let inst = match balancer::sscflp::parse_sscflp_file(&path) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("skipping {}: {e}", path.display());
                        continue;
                    }
                };
                total += 1;
                let problem = inst.to_problem();
                let t0 = Instant::now();
                let sol = match run_solver(&problem, engine, timeout_ms, false) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("solve error on {}: {e}", inst.name);
                        continue;
                    }
                };
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                total_ms += ms;
                match inst.verify_and_cost(&sol) {
                    Ok((cost, open)) => {
                        feasible += 1;
                        total_cost += cost;
                        println!(
                            "{:<16} {:>4} {:>5} {:>12.2} {:>6} {:>9.1} {:>8}",
                            inst.name,
                            inst.num_facilities,
                            inst.num_customers,
                            cost,
                            open,
                            ms,
                            "VALID"
                        );
                    }
                    Err(e) => {
                        println!(
                            "{:<16} {:>4} {:>5} {:>12} {:>6} {:>9.1} {:>8}",
                            inst.name,
                            inst.num_facilities,
                            inst.num_customers,
                            "-",
                            "-",
                            ms,
                            "INVALID"
                        );
                        eprintln!("  verify failed on {}: {e}", inst.name);
                    }
                }
            }
            println!(
                "\nSUMMARY: {feasible}/{total} VALID | total_cost = {total_cost:.2} | total time = {total_ms:.1} ms"
            );
            ExitCode::SUCCESS
        }
        Commands::Stream {
            targets,
            events,
            seed,
        } => {
            // Simulate a Borg/Alibaba-style continual cluster trace with heterogeneous devices
            // and rolling arrivals + completions (sliding window of active tasks).
            let problem = scenarios::random_fleet(seed, targets, 0);
            let model = CompiledModel::compile(problem).expect("compile stream fleet");
            let mut session = Session::from_compiled(model, &BTreeMap::new());

            let mut rng = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut next_u64 = || -> u64 {
                rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            };

            let mut latencies_ns: Vec<u128> = Vec::with_capacity(events);
            let mut active_queue: std::collections::VecDeque<String> =
                std::collections::VecDeque::new();
            let window = (targets * 3).max(64);
            let mut placed_total = 0usize;
            let mut rejected_total = 0usize;

            let t_wall = Instant::now();
            for i in 0..events {
                if active_queue.len() >= window
                    && let Some(old_id) = active_queue.pop_front()
                {
                    session.remove_dynamic_unit(&old_id);
                }
                let cpu = 1.0 + ((next_u64() % 4) as f64);
                let ram = cpu * 2.0;
                let mut spec = UnitSpec::default();
                spec.demand.insert("cpu".to_string(), cpu);
                spec.demand.insert("ram_gb".to_string(), ram);
                let id = format!("task-{i}");

                let t0 = Instant::now();
                let res = session.place_unit(id.clone(), &spec);
                latencies_ns.push(t0.elapsed().as_nanos());

                if res.is_some() {
                    placed_total += 1;
                    active_queue.push_back(id);
                } else {
                    rejected_total += 1;
                }
            }
            let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            latencies_ns.sort_unstable();
            let (p50_us, p99_us, max_us) = if latencies_ns.is_empty() {
                (0.0, 0.0, 0.0)
            } else {
                (
                    latencies_ns[latencies_ns.len() / 2] as f64 / 1000.0,
                    latencies_ns[(latencies_ns.len() * 99) / 100] as f64 / 1000.0,
                    *latencies_ns.last().unwrap_or(&0) as f64 / 1000.0,
                )
            };
            let throughput = if wall_ms > 0.0 {
                (events as f64) / (wall_ms / 1000.0)
            } else {
                0.0
            };

            println!(
                "STREAM TRACE ({events} arrivals across {targets} devices, window={window}):\n  placed={placed_total} | rejected={rejected_total} | wall={wall_ms:.1} ms | throughput={throughput:.0} placements/s\n  latency: p50={p50_us:.2} us | p99={p99_us:.2} us | max={max_us:.2} us"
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
