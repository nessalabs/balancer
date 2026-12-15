//! Optional, caller-supplied history. Only count committed changes.
use super::{Error, Snapshot};
use serde::{Deserialize, Serialize};

/// The mass at commit time, even if the key has since cooled down.
/// Key IDs are indices in the current snapshot. Remap IDs before replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppliedMove {
    pub key: usize,
    pub age: u64,
    pub charge: u32,
}

/// Durations and ages must use the same units. Report all events younger
/// than either duration. Multiple moves of one key are charged separately.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MovementHistory {
    pub window: u64,
    pub cooldown: u64,
    pub applied: Vec<AppliedMove>,
}

impl MovementHistory {
    /// Consume a fresh snapshot carrying the full window budget. Return
    /// a snapshot with remaining budget and cooldown pins. Do not pass
    /// an already debited snapshot back through this function.
    pub fn prepare(&self, mut snapshot: Snapshot) -> Result<Snapshot, Error> {
        snapshot.slots()?;
        if self.window == 0 {
            return Err(Error::Shape);
        }
        for event in &self.applied {
            let k = snapshot.keys.get_mut(event.key).ok_or(Error::Shape)?;
            if event.age < self.window {
                snapshot.budget = snapshot
                    .budget
                    .checked_sub(u64::from(event.charge))
                    .ok_or(Error::HistoryOverBudget)?;
            }
            k.pinned |= event.age < self.cooldown;
        }
        Ok(snapshot)
    }
}
