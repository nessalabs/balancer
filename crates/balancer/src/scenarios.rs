use crate::model::{
    BalanceFormula, DampingSpec, GoalSpec, LabelExpr, Problem, SolveMode, TargetTier,
};

/// Built-in synthetic scenarios for experimentation, benchmarking, and testing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScenarioKind {
    /// 5 devices (4 local + 1 last-resort cloud VM), moderate load: 5th device stays idle.
    LastResortIdle,
    /// 5 devices (4 local + 1 last-resort cloud VM), heavy load: spillover uses 5th device.
    LastResortSpillover,
    /// Mixed Linux/macOS/Windows/GPU/last-resort fleet with OS-specific and OS-agnostic tasks.
    OsSpecialization,
    /// Battery protection + local repo affinity across Mac Studio, MacBook Air, and Linux box.
    BatteryAndAffinity,
    /// Draining a sleeping laptop while minimizing movement of unaffected threads.
    DeviceDrain,
    /// Consistent project placement (HRW hashing) + hysteresis damping + churn cap.
    ConsistentDamped,
    /// Seeded random heterogeneous fleet + tasks for stress testing and solver comparison.
    Random,
}

/// Generates a [`Problem`] for the chosen scenario.
pub fn generate(kind: ScenarioKind, seed: u64, targets: usize, units: usize) -> Problem {
    match kind {
        ScenarioKind::LastResortIdle => last_resort_fleet(false),
        ScenarioKind::LastResortSpillover => last_resort_fleet(true),
        ScenarioKind::OsSpecialization => os_specialization(),
        ScenarioKind::BatteryAndAffinity => battery_and_affinity(),
        ScenarioKind::DeviceDrain => device_drain(),
        ScenarioKind::ConsistentDamped => consistent_damped(),
        ScenarioKind::Random => random_fleet(seed, targets.max(2), units.max(1)),
    }
}

/// 5-device fleet where `cloud-overflow` is marked `last_resort`.
/// When `overflow == false`, local devices absorb all work and `cloud-overflow` remains unused.
/// When `overflow == true`, local capacity saturates and excess tasks spill onto `cloud-overflow`.
pub fn last_resort_fleet(overflow: bool) -> Problem {
    let mut b = Problem::builder()
        .target("pc-1")
        .capacity([("cpu", 8.0), ("ram_gb", 32.0), ("threads", 4.0)])
        .label("os", "linux")
        .done()
        .target("pc-2")
        .capacity([("cpu", 8.0), ("ram_gb", 32.0), ("threads", 4.0)])
        .label("os", "linux")
        .done()
        .target("pc-3")
        .capacity([("cpu", 8.0), ("ram_gb", 32.0), ("threads", 4.0)])
        .label("os", "macos")
        .done()
        .target("pc-4")
        .capacity([("cpu", 8.0), ("ram_gb", 32.0), ("threads", 4.0)])
        .label("os", "linux")
        .done()
        .target("cloud-overflow")
        .capacity([("cpu", 32.0), ("ram_gb", 128.0), ("threads", 16.0)])
        .label("os", "linux")
        .last_resort()
        .done()
        .capacity_limit("cpu", 1.0)
        .capacity_limit("ram_gb", 1.0)
        .capacity_limit("threads", 1.0)
        .goal(GoalSpec::last_resort().priority(0))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1));

    let task_count = if overflow { 10 } else { 6 };
    for i in 0..task_count {
        b = b
            .unit(format!("thread-{:02}", i + 1))
            .demand([("cpu", 4.0), ("ram_gb", 8.0), ("threads", 1.0)])
            .done();
    }

    b.build()
}

/// Heterogeneous 5-device fleet (2 Linux, 1 macOS, 1 Windows, 1 Cloud last-resort) with a mix of
/// Windows-only, macOS-only, GPU-only, and OS-agnostic tasks.
pub fn os_specialization() -> Problem {
    Problem::builder()
        .target("linux-a")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0), ("threads", 8.0)])
        .label("os", "linux")
        .label("gpu", false)
        .done()
        .target("linux-gpu")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0), ("threads", 8.0)])
        .label("os", "linux")
        .label("gpu", true)
        .done()
        .target("mac-studio")
        .capacity([("cpu", 12.0), ("ram_gb", 64.0), ("threads", 6.0)])
        .label("os", "macos")
        .label("gpu", true)
        .done()
        .target("win-box")
        .capacity([("cpu", 12.0), ("ram_gb", 32.0), ("threads", 4.0)])
        .label("os", "windows")
        .label("gpu", false)
        .done()
        .target("cloud-fallback")
        .capacity([("cpu", 32.0), ("ram_gb", 128.0), ("threads", 16.0)])
        .label("os", "linux")
        .label("gpu", true)
        .last_resort()
        .done()
        .unit("chat-generic-1")
        .demand([("cpu", 2.0), ("ram_gb", 4.0), ("threads", 1.0)])
        .done()
        .unit("chat-generic-2")
        .demand([("cpu", 2.0), ("ram_gb", 4.0), ("threads", 1.0)])
        .done()
        .unit("chat-generic-3")
        .demand([("cpu", 2.0), ("ram_gb", 4.0), ("threads", 1.0)])
        .done()
        .unit("win-driver-test")
        .demand([("cpu", 4.0), ("ram_gb", 8.0), ("threads", 1.0)])
        .require(LabelExpr::eq("os", "windows"))
        .done()
        .unit("win-ui-build")
        .demand([("cpu", 4.0), ("ram_gb", 8.0), ("threads", 1.0)])
        .require(LabelExpr::eq("os", "windows"))
        .done()
        .unit("xcode-archive")
        .demand([("cpu", 6.0), ("ram_gb", 16.0), ("threads", 1.0)])
        .require(LabelExpr::eq("os", "macos"))
        .done()
        .unit("local-embed-eval")
        .demand([("cpu", 4.0), ("ram_gb", 16.0), ("threads", 1.0)])
        .require(LabelExpr::eq("gpu", true))
        .done()
        .capacity_limit("cpu", 0.90)
        .capacity_limit("ram_gb", 0.90)
        .capacity_limit("threads", 1.0)
        .goal(GoalSpec::last_resort().priority(0))
        .goal(GoalSpec::reserve_specialized("os", "windows", 50.0).priority(1))
        .goal(GoalSpec::reserve_specialized("os", "macos", 40.0).priority(1))
        .goal(GoalSpec::reserve_specialized("gpu", true, 20.0).priority(1))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(2))
        .build()
}

/// Battery protection + local repository affinity across personal devices.
pub fn battery_and_affinity() -> Problem {
    Problem::builder()
        .target("mac-studio")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0), ("threads", 8.0)])
        .label("os", "macos")
        .label("gpu", true)
        .label("power", "ac")
        .label("battery_pct", 100_i64)
        .scope("network", "home-lan")
        .done()
        .target("macbook-air")
        .capacity([("cpu", 8.0), ("ram_gb", 16.0), ("threads", 4.0)])
        .label("os", "macos")
        .label("gpu", false)
        .label("power", "battery")
        .label("battery_pct", 22_i64)
        .scope("network", "home-lan")
        .done()
        .target("linux-devbox")
        .capacity([("cpu", 32.0), ("ram_gb", 128.0), ("threads", 16.0)])
        .label("os", "linux")
        .label("gpu", true)
        .label("power", "ac")
        .label("battery_pct", 100_i64)
        .scope("network", "cloud")
        .done()
        .unit("thread-101")
        .demand([("cpu", 4.0), ("ram_gb", 8.0), ("threads", 1.0)])
        .assigned("mac-studio")
        .pinned(true)
        .done()
        .unit("thread-102")
        .demand([("cpu", 2.0), ("ram_gb", 4.0), ("threads", 1.0)])
        .assigned("linux-devbox")
        .pinned(true)
        .done()
        .unit("thread-103")
        .demand([("cpu", 4.0), ("ram_gb", 12.0), ("threads", 1.0)])
        .require(LabelExpr::eq("gpu", true))
        .require(LabelExpr::gte("battery_pct", 30_i64))
        .prefer_target("mac-studio", 10.0)
        .done()
        .capacity_limit("cpu", 0.85)
        .capacity_limit("ram_gb", 0.90)
        .capacity_limit("threads", 1.0)
        .goal(GoalSpec::affinity().priority(0))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
        .build()
}

/// Draining a laptop that is about to sleep, evacuating its unpinned threads onto other devices
/// without disturbing threads already running on healthy devices.
pub fn device_drain() -> Problem {
    Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("laptop-sleeping")
        .capacity([("cpu", 8.0), ("ram_gb", 16.0)])
        .label("os", "macos")
        .done()
        .target("workstation-a")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0)])
        .label("os", "linux")
        .done()
        .target("workstation-b")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0)])
        .label("os", "macos")
        .done()
        .unit("t-stay-1")
        .demand([("cpu", 4.0), ("ram_gb", 8.0)])
        .assigned("workstation-a")
        .done()
        .unit("t-evac-1")
        .demand([("cpu", 4.0), ("ram_gb", 8.0)])
        .assigned("laptop-sleeping")
        .done()
        .unit("t-evac-2")
        .demand([("cpu", 4.0), ("ram_gb", 8.0)])
        .assigned("laptop-sleeping")
        .require(LabelExpr::eq("os", "macos"))
        .done()
        .drain(["laptop-sleeping"])
        .capacity_limit("cpu", 1.0)
        .capacity_limit("ram_gb", 1.0)
        .goal(GoalSpec::minimize_movement().priority(0))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
        .build()
}

/// Consistent project placement (Rendezvous HRW hashing) + hysteresis damping + churn cap.
pub fn consistent_damped() -> Problem {
    Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("dev-a")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0)])
        .done()
        .target("dev-b")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0)])
        .done()
        .target("dev-c")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0)])
        .done()
        .unit("nessa-t1")
        .demand([("cpu", 4.0), ("ram_gb", 16.0)])
        .label("project", "nessa-agent")
        .done()
        .unit("nessa-t2")
        .demand([("cpu", 4.0), ("ram_gb", 16.0)])
        .label("project", "nessa-agent")
        .done()
        .unit("nessa-t3")
        .demand([("cpu", 4.0), ("ram_gb", 16.0)])
        .label("project", "nessa-agent")
        .done()
        .unit("balancer-t1")
        .demand([("cpu", 4.0), ("ram_gb", 16.0)])
        .label("project", "balancer")
        .done()
        .unit("balancer-t2")
        .demand([("cpu", 4.0), ("ram_gb", 16.0)])
        .label("project", "balancer")
        .done()
        .capacity_limit("cpu", 0.75)
        .capacity_limit("ram_gb", 0.75)
        .max_churn(Some(2), Some(1))
        .goal(GoalSpec::consistent_hash("label.project").priority(0))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
        .damping(DampingSpec::new().move_penalty(0.5).min_improvement(0.15))
        .build()
}

/// Deterministic SplitMix64 PRNG for repeatable synthetic test generation without external crates.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

/// Generates a seeded random heterogeneous fleet with mixed OSes, GPU flags, a last-resort
/// target, specialized tasks, and OS-agnostic tasks.
pub fn random_fleet(seed: u64, num_targets: usize, num_units: usize) -> Problem {
    let mut rng = SplitMix64(seed.wrapping_add(1));
    let os_pool = ["linux", "macos", "windows"];

    let mut b = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .capacity_limit("ram_gb", 1.0)
        .goal(GoalSpec::last_resort().priority(0))
        .goal(GoalSpec::reserve_specialized("os", "windows", 40.0).priority(1))
        .goal(GoalSpec::reserve_specialized("os", "macos", 30.0).priority(1))
        .goal(GoalSpec::reserve_specialized("gpu", true, 15.0).priority(1))
        .goal(GoalSpec::affinity().priority(2))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(3));

    let mut target_oses = Vec::with_capacity(num_targets);
    let mut has_gpu = false;
    // Average unit CPU demand is 7/3 (~2.333) and average base target CPU is 15.0.
    // Scale target capacity proportionally when units/target is high so large benchmarks
    // stay ~80-85% utilized (feasible full placement + headroom for live session arrivals)
    // while keeping small-fleet unit tests identical (cap_scale == 1.0).
    let avg_units_per_target = (num_units as f64) / (num_targets.max(1) as f64);
    let cap_scale = ((avg_units_per_target * 2.8) / 15.0).max(1.0);

    for i in 0..num_targets {
        let os = if i < os_pool.len() {
            os_pool[i]
        } else {
            os_pool[rng.range(os_pool.len())]
        };
        let gpu = i == 0 || rng.range(3) == 0;
        if gpu {
            has_gpu = true;
        }
        let is_last_resort = num_targets >= 4 && i == num_targets - 1;
        let base_cpu = if is_last_resort {
            32.0
        } else {
            [8.0, 12.0, 16.0, 24.0][rng.range(4)]
        };
        let cpu = (base_cpu * cap_scale).ceil();
        let ram = cpu * 4.0;
        target_oses.push(os);

        b = b
            .target(format!("dev-{:02}-{}", i + 1, os))
            .capacity([("cpu", cpu), ("ram_gb", ram)])
            .label("os", os)
            .label("gpu", gpu)
            .tier(if is_last_resort {
                TargetTier::LastResort
            } else {
                TargetTier::Primary
            })
            .done();
    }

    for j in 0..num_units {
        let cpu = [1.0, 2.0, 4.0][rng.range(3)];
        let ram = cpu * 2.0;
        let mut ub = b
            .unit(format!("task-{:02}", j + 1))
            .demand([("cpu", cpu), ("ram_gb", ram)]);

        let roll = rng.range(10);
        if roll < 2 && target_oses.contains(&"windows") {
            ub = ub.require(LabelExpr::eq("os", "windows"));
        } else if roll < 4 && target_oses.contains(&"macos") {
            ub = ub.require(LabelExpr::eq("os", "macos"));
        } else if roll == 4 && has_gpu {
            ub = ub.require(LabelExpr::eq("gpu", true));
        }

        b = ub.done();
    }

    b.build()
}
