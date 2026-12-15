//! Read one burst-aware traffic request per line and print a verified plan
//! or null. With history, supply the full window budget. Without history,
//! supply the remaining budget and set cooldown pins yourself.
use balancer::traffic::{Burst, MovementHistory, Queue, Snapshot};
use serde::Deserialize;
use std::io::{self, BufRead};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    snapshot: Snapshot,
    bursts: Vec<Burst>,
    inlet: Vec<u64>,
    queues: Vec<Queue>,
    requested: u64,
    history: Option<MovementHistory>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let rounds = args.next().map(|s| s.parse()).transpose()?.unwrap_or(2000);
    let (mut status, mut exchanges) = (false, false);
    for arg in args {
        match arg.as_str() {
            "--status" if !status => status = true,
            "--exchanges" if !exchanges => exchanges = true,
            _ => return Err("usage: traffic_safe [rounds [--status] [--exchanges]]".into()),
        }
    }
    for line in io::stdin().lock().lines() {
        let r: Request = serde_json::from_str(&line?)?;
        let snapshot = match r.history {
            Some(history) => history.prepare(r.snapshot)?,
            None => r.snapshot,
        };
        let solve = if exchanges {
            Snapshot::search_safe_with_exchanges
        } else {
            Snapshot::search_safe_outcome
        };
        let result = solve(
            &snapshot,
            &r.bursts,
            &r.inlet,
            &r.queues,
            r.requested,
            rounds,
        )?;
        if status {
            println!("{}", serde_json::to_string(&result)?);
        } else {
            println!("{}", serde_json::to_string(&result.into_plan())?);
        }
    }
    Ok(())
}
