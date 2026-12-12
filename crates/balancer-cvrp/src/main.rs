use balancer_cvrp::{solve_cvrp, solve_vrptw, CvrpInstance, HgsConfig, VrptwConfig, VrptwInstance};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

fn run_vrptw_cli(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!(
            "Usage: balancer-cvrp --vrptw <file-or-dir> [timeout_ms=2000] [limit=10] [threads=1] [sol_out]"
        );
        return ExitCode::FAILURE;
    }
    let path = PathBuf::from(&args[0]);
    let timeout_ms: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let limit: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let sol_out: Option<PathBuf> = args.get(4).map(PathBuf::from);

    let mut files: Vec<PathBuf> = if path.is_file() {
        vec![path]
    } else {
        let dir = match std::fs::read_dir(&path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("failed to read {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        };
        let mut v: Vec<PathBuf> = dir
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.extension().and_then(|s| s.to_str()) == Some("txt")
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.starts_with("ORTEC-VRPTW"))
            })
            .collect();
        v.sort();
        v.truncate(limit);
        v
    };

    println!(
        "{:<42} {:>4} {:>4} {:>10} {:>6} {:>7} {:>7}",
        "Instance", "Cust", "Rts", "Cost", "Iters", "Time", "Status"
    );
    let mut valid = 0usize;
    let mut failed = false;
    let total = files.len();
    for f in files.drain(..) {
        let inst = match VrptwInstance::from_ortec_file(&f, 25) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("parse error on {}: {e}", f.display());
                failed = true;
                continue;
            }
        };
        let cfg = VrptwConfig {
            time_limit: Duration::from_millis(timeout_ms),
            seed: 1,
            threads,
            ..VrptwConfig::default()
        };
        let sol = solve_vrptw(&inst, &cfg);
        match inst.verify_routes(&sol.routes) {
            Ok(vc) if vc == sol.cost => {
                valid += 1;
                if let Some(ref out_p) = sol_out {
                    let mut buf = String::new();
                    for (idx, r) in sol.routes.iter().enumerate() {
                        buf.push_str(&format!("Route #{}:", idx + 1));
                        for &u in r {
                            buf.push_str(&format!(" {u}"));
                        }
                        buf.push('\n');
                    }
                    buf.push_str(&format!("Cost {vc}\n"));
                    let _ = std::fs::write(out_p, buf);
                }
                println!(
                    "{:<42} {:>4} {:>4} {:>10} {:>6} {:>6.0}ms {:>7}",
                    inst.name,
                    inst.num_customers(),
                    sol.routes.len(),
                    vc,
                    sol.iterations,
                    sol.elapsed_ms,
                    "VALID"
                );
            }
            Ok(vc) => {
                failed = true;
                println!(
                    "{:<42} {:>4} {:>4} {:>10} {:>6} {:>6.0}ms {:>7}",
                    inst.name,
                    inst.num_customers(),
                    sol.routes.len(),
                    sol.cost,
                    sol.iterations,
                    sol.elapsed_ms,
                    "INVALID"
                );
                eprintln!(
                    "  VRPTW cost mismatch on {}: solver={} vs verifier={}",
                    inst.name, sol.cost, vc
                );
            }
            Err(e) => {
                failed = true;
                println!(
                    "{:<42} {:>4} {:>4} {:>10} {:>6} {:>6.0}ms {:>7}",
                    inst.name,
                    inst.num_customers(),
                    sol.routes.len(),
                    sol.cost,
                    sol.iterations,
                    sol.elapsed_ms,
                    "INVALID"
                );
                eprintln!("  verify failed: {e}");
            }
        }
    }
    println!("\nSUMMARY: {valid}/{total} VALID");
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: balancer-cvrp [--vrptw] <file-or-dir> [timeout_ms=1000] [limit=25] [prefix=X-] [threads=1]");
        return ExitCode::FAILURE;
    }
    if args[1] == "--vrptw" {
        return run_vrptw_cli(&args[2..]);
    }
    let path = PathBuf::from(&args[1]);
    let timeout_ms: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let limit: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(25);
    let prefix = args.get(4).map(String::as_str).unwrap_or("X-");
    let threads: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);

    let mut files: Vec<PathBuf> = if path.is_file() {
        vec![path]
    } else {
        let dir = match std::fs::read_dir(&path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("failed to read {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        };
        let mut v: Vec<PathBuf> = dir
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.extension().and_then(|s| s.to_str()) == Some("vrp")
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.starts_with(prefix))
            })
            .collect();
        // Sort by customer count (numeric after X-n) then name.
        v.sort_by_key(|p| {
            let s = p.file_stem().and_then(|x| x.to_str()).unwrap_or("");
            let num: usize = s
                .strip_prefix("X-n")
                .and_then(|rest| rest.split('-').next())
                .and_then(|d| d.parse().ok())
                .unwrap_or(usize::MAX);
            (num, s.to_string())
        });
        v.truncate(limit);
        v
    };

    println!(
        "{:<16} {:>5} {:>6} {:>10} {:>6} {:>7} {:>8} {:>7}",
        "Instance", "Cust", "Routes", "Cost", "Iters", "Time", "Status", "Seed"
    );

    let mut valid = 0usize;
    let mut failed = false;
    let total = files.len();
    for f in files.drain(..) {
        let inst = match CvrpInstance::from_vrp_file(&f, 40) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("parse error on {}: {e}", f.display());
                failed = true;
                continue;
            }
        };
        let cfg = HgsConfig {
            time_limit: Duration::from_millis(timeout_ms),
            seed: 1,
            threads,
            ..HgsConfig::default()
        };
        let sol = solve_cvrp(&inst, &cfg);
        match inst.verify_routes(&sol.routes) {
            Ok(verified_cost) if verified_cost == sol.cost => {
                valid += 1;
                println!(
                    "{:<16} {:>5} {:>6} {:>10} {:>6} {:>6.0}ms {:>8} {:>7}",
                    inst.name,
                    inst.num_customers(),
                    sol.routes.len(),
                    verified_cost,
                    sol.iterations,
                    sol.elapsed_ms,
                    "VALID",
                    cfg.seed
                );
            }
            Ok(verified_cost) => {
                failed = true;
                println!(
                    "{:<16} {:>5} {:>6} {:>10} {:>6} {:>6.0}ms {:>8} {:>7}",
                    inst.name,
                    inst.num_customers(),
                    sol.routes.len(),
                    sol.cost,
                    sol.iterations,
                    sol.elapsed_ms,
                    "INVALID",
                    cfg.seed
                );
                eprintln!(
                    "  cost mismatch on {}: solver={} vs verifier={}",
                    inst.name, sol.cost, verified_cost
                );
            }
            Err(e) => {
                failed = true;
                println!(
                    "{:<16} {:>5} {:>6} {:>10} {:>6} {:>6.0}ms {:>8} {:>7}",
                    inst.name,
                    inst.num_customers(),
                    sol.routes.len(),
                    sol.cost,
                    sol.iterations,
                    sol.elapsed_ms,
                    "INVALID",
                    cfg.seed
                );
                eprintln!("  verify failed: {e}");
            }
        }
    }
    println!("\nSUMMARY: {valid}/{total} VALID");
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
