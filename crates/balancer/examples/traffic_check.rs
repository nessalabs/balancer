//! Offline check of a proposed sticky map against the applied snapshot.
//! Read one JSON request per line. A shortfall is an explicit rejection.
use balancer::traffic::{Burst, Error, MovementHistory, Queue, Safety, Snapshot};
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    snapshot: Snapshot,
    history: Option<MovementHistory>,
    owners: Vec<usize>,
    bursts: Vec<Burst>,
    inlet: Vec<u64>,
    queues: Vec<Queue>,
    requested: u64,
}

fn check(r: Request) -> Result<serde_json::Value, Error> {
    let p = match r.history {
        Some(history) => history.prepare(r.snapshot)?,
        None => r.snapshot,
    };
    let moved = p.verify(&r.owners)?;
    let status = p.certify_map(
        &r.owners,
        &r.bursts,
        &r.inlet,
        &r.queues,
        r.requested,
        false,
    )?;
    Ok(match status {
        Safety::Through(x) if x == r.requested => json!({"status":"safe","moved":moved}),
        Safety::Through(x) => json!({"status":"shortfall","through":x}),
        Safety::NominalViolation => json!({"status":"nominal_violation"}),
        Safety::Unresolved => json!({"status":"unresolved"}),
    })
}

fn main() -> io::Result<()> {
    for line in io::stdin().lock().lines() {
        let result = match serde_json::from_str(&line?) {
            Ok(request) => check(request)
                .unwrap_or_else(|e| json!({"status":"rejected","reason":e.to_string()})),
            Err(e) => json!({"status":"invalid","reason":e.to_string()}),
        };
        println!("{result}");
    }
    Ok(())
}
