//! JSON lines in (one Snapshot per line), verified Plan or null out.
use balancer::traffic::Snapshot;
use std::io::{self, BufRead};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rounds = std::env::args()
        .nth(1)
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(0);
    for line in io::stdin().lock().lines() {
        let snapshot: Snapshot = serde_json::from_str(&line?)?;
        let plan = snapshot.search(rounds)?;
        println!("{}", serde_json::to_string(&plan)?);
    }
    Ok(())
}
