//! Scalar queue decisions and the interval witnessing a refusal.
use super::{BurstIndex, Error, Flow, Query, Queue, Safety};
use crate::traffic::bank::ScratchRow;

type Decision = (Safety, Option<(usize, usize)>);

impl BurstIndex {
    /// Largest safe budget up to `requested`, or a nominal violation.
    /// Unlike [Self::try_safe_through], this always resolves ambiguity.
    /// The bounds take O(slots²). In the worst case all intervals survive
    /// dominance, but only one O(keys × slots) graph is live at a time.
    pub fn safe_through(
        &self,
        inlet: &[u64],
        base: &[u64],
        q: &Queue,
        requested: u64,
    ) -> Result<Safety, Error> {
        self.limiting(inlet, base, q, requested)
            .map(|(result, _)| result)
    }

    /// The witness is inclusive. A partial budget r has an interval with
    /// slack r and attainable extra work strictly greater than r.
    pub(in crate::traffic) fn limiting(
        &self,
        inlet: &[u64],
        base: &[u64],
        q: &Queue,
        requested: u64,
    ) -> Result<Decision, Error> {
        let n = self.n;
        if inlet.len() != n || base.len() != n || q.service.len() != n {
            return Err(Error::Shape);
        }

        // Slack on [i,j] is L + P[j+1] - A[i], with A[0] = initial
        // and A[i] = P[i] elsewhere. Extending an interval cannot reduce
        // its burst maximum. Keep only strict prefix highs of A and strict
        // suffix lows of P, so ties favor the outer endpoint.
        let mut starts = vec![false; n];
        let mut ends = vec![false; n];
        let mut prefix = vec![0i128; n + 1];
        let mut highest = 0;
        let mut min_slack = i128::MAX;
        prefix[0] = i128::from(q.initial);
        starts[0] = true;
        let mut sum = 0i128;
        for t in 0..n {
            if prefix[t] > prefix[highest] {
                highest = t;
                starts[t] = true;
            }
            sum += i128::from(q.service[t]) - i128::from(base[t]);
            prefix[t + 1] = sum;
            let slack = i128::from(q.limit) + sum - prefix[highest];
            if slack < 0 {
                return Ok((Safety::NominalViolation, Some((highest, t))));
            }
            min_slack = min_slack.min(slack);
        }
        if min_slack >= i128::from(requested) {
            return Ok((Safety::Through(requested), None));
        }
        let mut lowest = i128::MAX;
        for t in (0..n).rev() {
            if prefix[t + 1] < lowest {
                lowest = prefix[t + 1];
                ends[t] = true;
            }
        }

        // First collect all cheap refusals. An unresolved interval only
        // needs further work if it can lower the best proven ceiling.
        let mut safe = requested;
        let mut witness = None;
        let mut pending = Vec::new();
        let mut singleton = vec![0; n];
        self.solve(inlet, Query::Queue, |i, j, lower, upper, rank| {
            if i == j {
                singleton[i] = rank;
            }
            if !starts[i] || !ends[j] {
                return;
            }
            let slack = i128::from(q.limit) + prefix[j + 1] - prefix[i];
            if slack >= i128::from(safe.min(upper)) {
                return;
            }
            let slack = slack as u64; // Nonnegative by the nominal pass.
            if lower > slack {
                safe = slack;
                witness = Some((i, j));
            } else {
                pending.push((i, j, slack));
            }
        })?;

        // The bounds scan groups by start and visits ends in increasing
        // order. On the surviving ends slack strictly increases, so stop a
        // row on its first failure or as soon as the ceiling is reached.
        let mut scratch = ScratchRow::new(n);
        for row in pending.chunk_by(|a, b| a.0 == b.0) {
            let mut flow = None;
            for &(i, j, slack) in row {
                if slack >= safe {
                    break;
                }
                let maximum = if let Some(f) = &mut flow {
                    Flow::extend(f, &self.keys, inlet, j)
                } else if let Some(value) = scratch.maximum(&self.keys, inlet, &singleton, i, j) {
                    value
                } else {
                    flow.insert(Flow::new(&self.keys, n, i))
                        .extend(&self.keys, inlet, j)
                };
                if maximum > slack {
                    safe = slack;
                    witness = Some((i, j));
                    break;
                }
            }
        }
        Ok((Safety::Through(safe), witness))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traffic::Burst;

    #[test]
    fn refusal_witness_and_key_order() {
        // The nominal failure starts strictly after slot zero. Removing
        // baseline work leaves the same interval vulnerable to four extra
        // units. A zero-budget key contributes no arc to the flow graph.
        let keys = [1, 0, 3].map(|total| Burst {
            total,
            peaks: vec![0, 3, 3],
        });
        let index = BurstIndex::new(3, keys.to_vec()).unwrap();
        let g = [0, 3, 1];
        let q = Queue {
            service: vec![50, 0, 0],
            initial: 2,
            limit: 3,
        };
        assert_eq!(
            index.limiting(&g, &[0, 2, 2], &q, 0),
            Ok((Safety::NominalViolation, Some((1, 2))))
        );
        assert_eq!(
            index.limiting(&g, &[0; 3], &q, 4),
            Ok((Safety::Through(3), Some((1, 2))))
        );
        assert_eq!(index.allocation(&g, 1, 2), [1, 0, 3]);
        assert_eq!(
            index.limiting(&g, &[0; 3], &q, 3),
            Ok((Safety::Through(3), None))
        );
    }

    #[test]
    fn mixed_inlets_and_strict_record_starts_agree_with_full_table() {
        let mut seed = 92123u32;
        let mut draw = |n| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % n
        };
        // Cross a compact row's block boundary. Strictly increasing service
        // surplus retains every endpoint, including non-prefix intervals.
        let mut ambiguous = 0;
        for _ in 0..40 {
            let keys = (0..69)
                .map(|_| Burst {
                    total: draw(40),
                    peaks: (0..8).map(|_| draw(21)).collect(),
                })
                .collect();
            let index = BurstIndex::new(8, keys).unwrap();
            let inlet: Vec<_> = (0..8).map(|_| u64::from(draw(550))).collect();
            let cert = index.certify(&inlet).unwrap();
            let base = [5; 8];
            let q = Queue {
                service: (0..8).map(|_| 6 + u64::from(draw(200))).collect(),
                initial: 0,
                limit: u64::from(draw(800)),
            };
            let request = 2000;
            if index.try_safe_through(&inlet, &base, &q, request) == Ok(Safety::Unresolved) {
                ambiguous += 1;
            }
            let expected = cert
                .safe_through(&base, &q.service, 0, q.limit, request)
                .unwrap()
                .unwrap();
            let (result, witness) = index.limiting(&inlet, &base, &q, request).unwrap();
            assert_eq!(result, Safety::Through(expected));
            if expected == request {
                assert_eq!(witness, None);
                continue;
            }
            let (i, j) = witness.unwrap();
            let slack = q.limit + (i..=j).map(|t| q.service[t] - base[t]).sum::<u64>();
            assert_eq!(slack, expected);
            let allocated = index.allocation(&inlet, i, j);
            let sum = allocated.iter().copied().map(u64::from).sum::<u64>();
            assert!(sum > slack);
            assert_eq!(cert.maximum(i, j), Some(sum));
        }
        assert!(ambiguous > 0);
    }
}
