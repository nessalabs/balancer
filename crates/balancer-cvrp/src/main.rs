use balancer_cvrp::{solve_cvrp, CvrpInstance, HgsConfig};
use std::path::PathBuf;
use std::time::Duration;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: balancer-cvrp <file-or-dir> [timeout_ms=1000] [limit=25] [prefix=X-] [threads=1]");
        std::process::exit(1);
    }
    let path = PathBuf::from(&args[1]);
    let timeout_ms: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let limit: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(25);
    let prefix = args.get(4).map(String::as_str).unwrap_or("X-");
    let threads: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);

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
        let inst = match CvrpInstance::from_vrp_file(&f, 20) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("parse error on {}: {e}", f.display());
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
