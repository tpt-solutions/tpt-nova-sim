// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic and manipulable simulation time (spec §4.1).
//!
//! Nothing in this crate reads the wall clock. Wall-clock deltas are supplied
//! by the caller to [`TimeStepDriver::advance`], which converts them into a
//! whole number of simulation ticks. Two runs that receive the same sequence of
//! tick counts produce identical state, regardless of how wall time was sliced.

use std::fmt;
use std::time::Duration;

/// Entity identifier used by [`TimeAnchor`]. Mirrors the tpt-nova entity handle as a plain integer
/// until the upstream ECS dependency is wired in.
pub type EntityId = u64;

/// Errors returned by time configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TimeError {
    /// `tick_duration` must be non-zero.
    ZeroTickDuration,
    /// Time scales must be finite and non-negative.
    InvalidScale(f32),
    /// Rates must be non-zero.
    ZeroRate,
}

impl fmt::Display for TimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TimeError::ZeroTickDuration => write!(f, "tick duration must be non-zero"),
            TimeError::InvalidScale(s) => {
                write!(f, "invalid time scale {s}: must be finite and >= 0")
            }
            TimeError::ZeroRate => write!(f, "rate must be non-zero"),
        }
    }
}

impl std::error::Error for TimeError {}

/// Global simulation clock.
#[derive(Debug, Clone, PartialEq)]
pub struct SimTime {
    pub current_tick: u64,
    /// Fixed length of one simulation tick, e.g. 10 ms for 100 Hz.
    pub tick_duration: Duration,
    /// 0.0 = pause, 1.0 = real-time, 10.0 = 10x speed.
    pub time_scale: f32,
    pub is_rewinding: bool,
    pub is_paused: bool,
}

impl SimTime {
    pub fn new(tick_duration: Duration) -> Result<Self, TimeError> {
        if tick_duration.is_zero() {
            return Err(TimeError::ZeroTickDuration);
        }
        Ok(Self {
            current_tick: 0,
            tick_duration,
            time_scale: 1.0,
            is_rewinding: false,
            is_paused: false,
        })
    }

    /// Elapsed simulation time: `current_tick * tick_duration`.
    pub fn sim_elapsed(&self) -> Duration {
        self.tick_duration
            .checked_mul(u32::try_from(self.current_tick).unwrap_or(u32::MAX))
            .unwrap_or(Duration::MAX)
    }

    /// Set the global time scale. Must be finite and >= 0.
    pub fn set_time_scale(&mut self, scale: f32) -> Result<(), TimeError> {
        if !scale.is_finite() || scale < 0.0 {
            return Err(TimeError::InvalidScale(scale));
        }
        self.time_scale = scale;
        Ok(())
    }

    pub fn pause(&mut self) {
        self.is_paused = true;
    }

    pub fn resume(&mut self) {
        self.is_paused = false;
    }

    /// Scale actually applied to wall-clock deltas (0 while paused).
    pub fn effective_scale(&self) -> f32 {
        if self.is_paused { 0.0 } else { self.time_scale }
    }
}

/// Per-entity time dilation (relativistic or localized effects).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeAnchor {
    pub entity: EntityId,
    pub local_time_scale: f32,
}

/// Effective time scale for an entity: global scale multiplied by its local anchor scale.
/// Entities without an anchor use the global scale unchanged.
pub fn time_scale_system(global: &SimTime, anchor: Option<&TimeAnchor>) -> f32 {
    let local = anchor.map_or(1.0, |a| a.local_time_scale);
    global.effective_scale() * local
}

/// Advance the global tick counter by `ticks`. When rewinding, the counter moves backwards
/// (saturating at tick 0). Returns the new tick.
pub fn sim_time_step_system(sim: &mut SimTime, ticks: u64) -> u64 {
    if sim.is_rewinding {
        sim.current_tick = sim.current_tick.saturating_sub(ticks);
    } else {
        sim.current_tick = sim.current_tick.saturating_add(ticks);
    }
    sim.current_tick
}

/// Fixed-rate event clock derived from simulation ticks. Produces exactly `rate_hz` events per
/// simulated second using integer arithmetic (no drift), and fires at most once per tick.
///
/// Event `k` occurs at `k / rate_hz` seconds. A tick `t` fires when an event lies in the
/// half-open interval `[t * D, (t + 1) * D)`, where `D` is the tick duration. A rate faster than
/// the tick rate therefore fires on every tick, never more than once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateClock {
    rate_hz: u32,
    tick_duration_ns: u64,
}

impl RateClock {
    pub fn new(rate_hz: u32, tick_duration: Duration) -> Result<Self, TimeError> {
        if rate_hz == 0 {
            return Err(TimeError::ZeroRate);
        }
        let tick_duration_ns = u64::try_from(tick_duration.as_nanos()).unwrap_or(u64::MAX);
        if tick_duration_ns == 0 {
            return Err(TimeError::ZeroTickDuration);
        }
        Ok(Self {
            rate_hz,
            tick_duration_ns,
        })
    }

    pub fn rate_hz(&self) -> u32 {
        self.rate_hz
    }

    /// Number of events at or after time zero and before simulated time `tick * D`, rounding up.
    fn events_before(&self, tick: u64) -> u128 {
        let num = u128::from(tick) * u128::from(self.tick_duration_ns) * u128::from(self.rate_hz);
        num.div_ceil(1_000_000_000)
    }

    /// Whether an event falls within tick `tick`.
    pub fn fires_at(&self, tick: u64) -> bool {
        self.events_before(tick + 1) > self.events_before(tick)
    }
}

/// Converts wall-clock deltas into a whole number of simulation ticks. Hot-swappable.
pub trait TimeStepDriver {
    /// Consume `wall_dt` of wall-clock time and return how many ticks to simulate now.
    fn advance(&mut self, sim: &SimTime, wall_dt: Duration) -> u64;
}

/// Always steps exactly one tick per call, ignoring wall-clock time. Fully deterministic.
#[derive(Debug, Default, Clone, Copy)]
pub struct FixedStep;

impl TimeStepDriver for FixedStep {
    fn advance(&mut self, sim: &SimTime, _wall_dt: Duration) -> u64 {
        u64::from(sim.effective_scale() > 0.0)
    }
}

/// Accumulates scaled wall time and emits whole ticks, carrying the remainder forward.
#[derive(Debug, Default, Clone, Copy)]
pub struct VariableStep {
    accumulator: Duration,
}

impl VariableStep {
    pub fn remainder(&self) -> Duration {
        self.accumulator
    }
}

impl TimeStepDriver for VariableStep {
    fn advance(&mut self, sim: &SimTime, wall_dt: Duration) -> u64 {
        let scale = f64::from(sim.effective_scale());
        if scale == 0.0 {
            return 0;
        }
        let scaled = wall_dt.mul_f64(scale);
        self.accumulator += scaled;
        let tick_ns = sim.tick_duration.as_nanos();
        let ticks = self.accumulator.as_nanos() / tick_ns;
        self.accumulator -= Duration::from_nanos((ticks * tick_ns) as u64);
        ticks as u64
    }
}

/// Like [`VariableStep`], but caps the number of ticks per call so a slow frame cannot
/// trigger a "spiral of death". Excess time is dropped rather than accumulated.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveStep {
    inner: VariableStep,
    max_ticks_per_call: u64,
}

impl AdaptiveStep {
    /// `max_ticks_per_call` must be at least 1.
    pub fn new(max_ticks_per_call: u64) -> Self {
        Self {
            inner: VariableStep::default(),
            max_ticks_per_call: max_ticks_per_call.max(1),
        }
    }
}

impl TimeStepDriver for AdaptiveStep {
    fn advance(&mut self, sim: &SimTime, wall_dt: Duration) -> u64 {
        let ticks = self
            .inner
            .advance(sim, wall_dt)
            .min(self.max_ticks_per_call);
        if ticks == self.max_ticks_per_call {
            // Drop any backlog beyond the cap.
            self.inner = VariableStep::default();
        }
        ticks
    }
}

/// Hot-swappable state restoration used to move the simulation backwards in time.
/// Implemented by `tpt-nova-sim-replay` using recorded snapshots.
pub trait RewindDriver {
    /// Restore world state to exactly `tick`. Returns an error string if the tick is unavailable.
    fn rewind_to(&mut self, tick: u64) -> Result<(), String>;
}

/// Seeded, platform-independent PRNG (SplitMix64). Same seed => same sequence on every platform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimRng {
    state: u64,
}

impl SimRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard normal sample (Box–Muller).
    pub fn next_gaussian(&mut self) -> f64 {
        let u1 = loop {
            let u = self.next_f64();
            if u > 0.0 {
                break u;
            }
        };
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TICK: Duration = Duration::from_millis(10);

    /// A toy world whose state evolves with the RNG once per tick.
    fn run(
        sim: &mut SimTime,
        driver: &mut dyn TimeStepDriver,
        rng: &mut SimRng,
        frames: u32,
        wall: Duration,
    ) -> u64 {
        let mut state = 0u64;
        for _ in 0..frames {
            let ticks = driver.advance(sim, wall);
            for _ in 0..ticks {
                state = state.rotate_left(7) ^ rng.next_u64();
                sim_time_step_system(sim, 1);
            }
        }
        state
    }

    #[test]
    fn rejects_zero_tick_duration() {
        assert_eq!(
            SimTime::new(Duration::ZERO),
            Err(TimeError::ZeroTickDuration)
        );
    }

    #[test]
    fn rejects_invalid_scale() {
        let mut t = SimTime::new(TICK).unwrap();
        assert!(t.set_time_scale(-1.0).is_err());
        assert!(t.set_time_scale(f32::NAN).is_err());
        assert!(t.set_time_scale(f32::INFINITY).is_err());
        assert!(t.set_time_scale(2.0).is_ok());
    }

    #[test]
    fn step_consistency_2x_equals_1x_final_state() {
        // 1x: 100 frames of 10 ms wall time = 100 ticks.
        let mut sim1 = SimTime::new(TICK).unwrap();
        let mut rng1 = SimRng::new(42);
        let s1 = run(
            &mut sim1,
            &mut VariableStep::default(),
            &mut rng1,
            100,
            TICK,
        );

        // 2x: same wall time, twice the scale = 200 ticks, so run only 100 ticks' worth
        // of scaled time by using half the frames.
        let mut sim2 = SimTime::new(TICK).unwrap();
        sim2.set_time_scale(2.0).unwrap();
        let mut rng2 = SimRng::new(42);
        let s2 = run(&mut sim2, &mut VariableStep::default(), &mut rng2, 50, TICK);

        assert_eq!(sim1.current_tick, 100);
        assert_eq!(sim2.current_tick, 100);
        assert_eq!(s1, s2, "2x speed must reach the same final state as 1x");
    }

    #[test]
    fn fixed_step_is_independent_of_wall_time() {
        let mut a = SimTime::new(TICK).unwrap();
        let mut b = SimTime::new(TICK).unwrap();
        let mut ra = SimRng::new(7);
        let mut rb = SimRng::new(7);
        let sa = run(
            &mut a,
            &mut FixedStep,
            &mut ra,
            30,
            Duration::from_millis(1),
        );
        let sb = run(&mut b, &mut FixedStep, &mut rb, 30, Duration::from_secs(5));
        assert_eq!(sa, sb);
        assert_eq!(a.current_tick, 30);
    }

    #[test]
    fn pause_stops_variable_stepping_and_resume_restarts_it() {
        let mut sim = SimTime::new(TICK).unwrap();
        let mut d = VariableStep::default();
        sim.pause();
        assert_eq!(d.advance(&sim, Duration::from_secs(1)), 0);
        sim.resume();
        assert_eq!(d.advance(&sim, Duration::from_millis(30)), 3);
    }

    #[test]
    fn variable_step_carries_remainder() {
        let sim = SimTime::new(TICK).unwrap();
        let mut d = VariableStep::default();
        assert_eq!(d.advance(&sim, Duration::from_millis(7)), 0);
        assert_eq!(d.advance(&sim, Duration::from_millis(7)), 1);
        assert_eq!(d.remainder(), Duration::from_millis(4));
    }

    #[test]
    fn adaptive_step_caps_ticks_and_drops_backlog() {
        let sim = SimTime::new(TICK).unwrap();
        let mut d = AdaptiveStep::new(5);
        assert_eq!(d.advance(&sim, Duration::from_secs(10)), 5);
        // Backlog was dropped, so a small frame yields only what it contains.
        assert_eq!(d.advance(&sim, Duration::from_millis(10)), 1);
    }

    #[test]
    fn rewind_moves_tick_backwards_and_saturates() {
        let mut sim = SimTime::new(TICK).unwrap();
        sim_time_step_system(&mut sim, 10);
        sim.is_rewinding = true;
        assert_eq!(sim_time_step_system(&mut sim, 4), 6);
        assert_eq!(sim_time_step_system(&mut sim, 100), 0);
    }

    #[test]
    fn time_anchor_dilates_entity_scale() {
        let mut sim = SimTime::new(TICK).unwrap();
        sim.set_time_scale(2.0).unwrap();
        let anchor = TimeAnchor {
            entity: 1,
            local_time_scale: 0.5,
        };
        assert_eq!(time_scale_system(&sim, Some(&anchor)), 1.0);
        assert_eq!(time_scale_system(&sim, None), 2.0);
        sim.pause();
        assert_eq!(time_scale_system(&sim, Some(&anchor)), 0.0);
    }

    #[test]
    fn rng_is_deterministic_and_gaussian_is_sane() {
        let mut a = SimRng::new(123);
        let mut b = SimRng::new(123);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut g = SimRng::new(9);
        let n = 20_000;
        let samples: Vec<f64> = (0..n).map(|_| g.next_gaussian()).collect();
        let mean = samples.iter().sum::<f64>() / n as f64;
        let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var - 1.0).abs() < 0.05, "variance {var}");
    }
}
