use balancer_cvrp::{solve_cvrp, solve_vrptw, CvrpInstance, HgsConfig, VrptwConfig, VrptwInstance};
use std::path::PathBuf;
use std::time::Duration;

fn run_vrptw_cli(args: &[String], seed_flag: Option<u64>) {
    let path = PathBuf::from(&args[0]);
    let timeout_ms: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let limit: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let (sol_out, pos_seed) = match (args.get(4), args.get(5)) {
        (Some(a4), Some(a5)) => (
            if a4 == "-" { None } else { Some(PathBuf::from(a4)) },
            a5.parse::<u64>().ok(),
        ),
        (Some(a4), None) => {
            if let Ok(s) = a4.parse::<u64>() {
                (None, Some(s))
            } else if a4 == "-" {
                (None, None)
            } else {
                (Some(PathBuf::from(a4)), None)
            }
        }
        _ => (None, None),
    };
    let seed: u64 = seed_flag.or(pos_seed).unwrap_or(1);

    let mut files: Vec<PathBuf> = if path.is_file() {
        vec![path]
    } else {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&path)
            .expect("read dir")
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
    let total = files.len();
    for f in files.drain(..) {
        let inst = match VrptwInstance::from_ortec_file(&f, 25) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("parse error on {}: {e}", f.display());
                continue;
            }
        };
        let cfg = VrptwConfig {
            time_limit: Duration::from_millis(timeout_ms),
            seed,
            threads,
            ..VrptwConfig::default()
        };
        let sol = solve_vrptw(&inst, &cfg);
        match inst.verify_routes(&sol.routes) {
            Ok(vc) => {
                assert_eq!(vc, sol.cost, "VRPTW cost mismatch on {}", inst.name);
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
            Err(e) => {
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
}

fn main() {
    let raw_args: Vec<String> = std::env::args().collect();
    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut seed_flag: Option<u64> = None;
    let mut i = 0usize;
    while i < raw_args.len() {
        if raw_args[i] == "--seed"
            && let Some(val) = raw_args.get(i + 1)
            && let Ok(parsed) = val.parse::<u64>()
        {
            seed_flag = Some(parsed);
            i += 2;
            continue;
        }
        args.push(raw_args[i].clone());
        i += 1;
    }

    if args.len() < 2 {
        eprintln!(
            "Usage: balancer-cvrp [--vrptw] <file-or-dir> [timeout_ms=1000] [limit=25] [prefix=X-] [threads=1] [seed=1] [--seed <N>]"
        );
        std::process::exit(1);
    }
    if args[1] == "--vrptw" {
        if args.len() < 3 {
            eprintln!(
                "Usage: balancer-cvrp --vrptw <file-or-dir> [timeout_ms=2000] [limit=10] [threads=1] [sol_out] [seed=1] [--seed <N>]"
            );
            std::process::exit(1);
        }
        run_vrptw_cli(&args[2..], seed_flag);
        return;
    }
    let path = PathBuf::from(&args[1]);
    let timeout_ms: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let limit: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(25);
    let single_file_seed = if path.is_file() && args.len() == 5 {
        args.get(4).and_then(|s| s.parse::<u64>().ok())
    } else {
        None
    };
    let prefix = args.get(4).map(String::as_str).unwrap_or("X-");
    let threads: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
    let seed: u64 = seed_flag
        .or_else(|| args.get(6).and_then(|s| s.parse().ok()))
        .or(single_file_seed)
        .unwrap_or(1);

    let mut files: Vec<PathBuf> = if path.is_file() {
        vec![path]
    } else {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&path)
            .expect("read dir")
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
    let total = files.len();
    for f in files.drain(..) {
        let inst = match CvrpInstance::from_vrp_file(&f, 40) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("parse error on {}: {e}", f.display());
                continue;
            }
        };
        let cfg = HgsConfig {
            time_limit: Duration::from_millis(timeout_ms),
            seed,
            threads,
            ..HgsConfig::default()
        };
        let sol = solve_cvrp(&inst, &cfg);
        match inst.verify_routes(&sol.routes) {
            Ok(verified_cost) => {
                assert_eq!(
                    verified_cost, sol.cost,
                    "cost mismatch on {}: solver={} vs verifier={}",
                    inst.name, sol.cost, verified_cost
                );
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
            Err(e) => {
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
}
