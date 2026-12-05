// SPDX-License-Identifier: MIT OR Apache-2.0
//! AI training and multi-agent coordination primitives (spec §4.4).
//!
//! * [`Space`] and [`Env`] mirror the Gymnasium `Space`/`Env` contract.
//! * [`RlAgent`] plus observe / act / reward systems connect an environment to a policy.
//! * [`PolicyInferenceDriver`] is the hot-swappable policy backend; [`PolicySlot`] swaps it at runtime.
//! * [`run_episode`] steps an environment at a fixed decision rate derived from simulation ticks,
//!   so agent cadence is independent of render frame rate.
//! * [`BehaviorTree`] and its evaluation driver live in the [`behavior`] module.

pub mod behavior;
#[cfg(feature = "onnx")]
pub mod onnx;

use std::fmt;

use tpt_nova_sim_time::{RateClock, SimRng, SimTime, sim_time_step_system};

pub use behavior::{
    BehaviorTree, BehaviorTreeEvalDriver, Blackboard, BtState, NodeId, RecursiveEval,
};

/// Identifier of the policy an agent is bound to.
pub type PolicyId = String;

/// Flat observation vector.
pub type Observation = Vec<f64>;

/// Errors from spaces, agents, and episode execution.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentError {
    InvalidSpace(&'static str),
    DimensionMismatch {
        expected: usize,
        got: usize,
    },
    ActionOutOfSpace,
    InvalidClock(&'static str),
    /// A policy model could not be loaded or run.
    Model(String),
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AgentError::InvalidSpace(why) => write!(f, "invalid space: {why}"),
            AgentError::DimensionMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {expected}, got {got}")
            }
            AgentError::ActionOutOfSpace => {
                write!(f, "action is not contained in the action space")
            }
            AgentError::InvalidClock(why) => write!(f, "invalid clock: {why}"),
            AgentError::Model(why) => write!(f, "policy model error: {why}"),
        }
    }
}

impl std::error::Error for AgentError {}

/// Gymnasium-shaped space.
#[derive(Debug, Clone, PartialEq)]
pub enum Space {
    /// Continuous box with per-dimension bounds. Infinite bounds are allowed.
    Box { low: Vec<f64>, high: Vec<f64> },
    /// Integers `0..n`.
    Discrete(u32),
}

/// Observation space specification.
pub type ObservationSpec = Space;
/// Action space specification.
pub type ActionSpec = Space;

/// An action chosen by a policy.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Discrete(u32),
    Continuous(Vec<f64>),
}

impl Space {
    /// Build a box space. Bounds must have equal length, be non-NaN, and satisfy `low <= high`.
    pub fn boxed(low: Vec<f64>, high: Vec<f64>) -> Result<Self, AgentError> {
        if low.len() != high.len() {
            return Err(AgentError::InvalidSpace("low and high differ in length"));
        }
        if low.iter().chain(&high).any(|v| v.is_nan()) {
            return Err(AgentError::InvalidSpace("bounds contain NaN"));
        }
        if low.iter().zip(&high).any(|(l, h)| l > h) {
            return Err(AgentError::InvalidSpace("low exceeds high"));
        }
        Ok(Space::Box { low, high })
    }

    pub fn discrete(n: u32) -> Result<Self, AgentError> {
        if n == 0 {
            return Err(AgentError::InvalidSpace("discrete space needs n >= 1"));
        }
        Ok(Space::Discrete(n))
    }

    /// Number of scalar dimensions (1 for discrete spaces).
    pub fn shape(&self) -> usize {
        match self {
            Space::Box { low, .. } => low.len(),
            Space::Discrete(_) => 1,
        }
    }

    /// Whether a flat vector lies inside this box space.
    pub fn contains(&self, v: &[f64]) -> bool {
        match self {
            Space::Box { low, high } => {
                v.len() == low.len()
                    && v.iter()
                        .zip(low.iter().zip(high))
                        .all(|(x, (l, h))| x >= l && x <= h)
            }
            Space::Discrete(_) => false,
        }
    }

    /// Whether an action is valid in this space.
    pub fn accepts(&self, action: &Action) -> bool {
        match (self, action) {
            (Space::Discrete(n), Action::Discrete(a)) => a < n,
            (Space::Box { .. }, Action::Continuous(v)) => self.contains(v),
            _ => false,
        }
    }

    /// Draw a uniform sample. Dimensions with infinite bounds are drawn from a standard normal.
    pub fn sample(&self, rng: &mut SimRng) -> Action {
        match self {
            Space::Discrete(n) => Action::Discrete((rng.next_u64() % u64::from(*n)) as u32),
            Space::Box { low, high } => Action::Continuous(
                low.iter()
                    .zip(high)
                    .map(|(&l, &h)| {
                        if l.is_finite() && h.is_finite() {
                            l + (h - l) * rng.next_f64()
                        } else {
                            rng.next_gaussian()
                        }
                    })
                    .collect(),
            ),
        }
    }
}

/// Result of one environment step.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub observation: Observation,
    pub reward: f64,
    pub terminated: bool,
    pub truncated: bool,
}

/// Gymnasium-compatible environment contract.
pub trait Env {
    fn observation_space(&self) -> &ObservationSpec;
    fn action_space(&self) -> &ActionSpec;
    fn reset(&mut self, seed: Option<u64>) -> Observation;
    fn step(&mut self, action: &Action) -> Step;
}

/// An RL agent bound to a policy, as an ECS component (spec §4.4).
#[derive(Debug, Clone, PartialEq)]
pub struct RlAgent {
    pub policy_id: PolicyId,
    pub observation_space: ObservationSpec,
    pub action_space: ActionSpec,
    pub cumulative_reward: f64,
    pub is_done: bool,
}

impl RlAgent {
    pub fn new(
        policy_id: impl Into<PolicyId>,
        observation_space: ObservationSpec,
        action_space: ActionSpec,
    ) -> Self {
        Self {
            policy_id: policy_id.into(),
            observation_space,
            action_space,
            cumulative_reward: 0.0,
            is_done: false,
        }
    }
}

/// Validate and store the latest observation. Returns the observation for the policy.
pub fn agent_observe_system(agent: &RlAgent, observation: &[f64]) -> Result<(), AgentError> {
    let expected = agent.observation_space.shape();
    if observation.len() != expected {
        return Err(AgentError::DimensionMismatch {
            expected,
            got: observation.len(),
        });
    }
    Ok(())
}

/// Hot-swappable policy backend. Implementations: [`RandomPolicy`] (mock), user-supplied
/// networks, or a future ONNX runtime (see TODO open items).
pub trait PolicyInferenceDriver {
    fn infer(&mut self, observation: &[f64], action_space: &ActionSpec) -> Action;
}

/// Uniform random policy for testing and baselines.
#[derive(Debug, Clone)]
pub struct RandomPolicy {
    rng: SimRng,
}

impl RandomPolicy {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SimRng::new(seed),
        }
    }
}

impl PolicyInferenceDriver for RandomPolicy {
    fn infer(&mut self, _observation: &[f64], action_space: &ActionSpec) -> Action {
        action_space.sample(&mut self.rng)
    }
}

/// Holds the active policy and allows replacing it while the simulation runs.
pub struct PolicySlot {
    policy_id: PolicyId,
    driver: Box<dyn PolicyInferenceDriver>,
}

impl PolicySlot {
    pub fn new(policy_id: impl Into<PolicyId>, driver: Box<dyn PolicyInferenceDriver>) -> Self {
        Self {
            policy_id: policy_id.into(),
            driver,
        }
    }

    pub fn policy_id(&self) -> &str {
        &self.policy_id
    }

    /// Replace the policy. Takes effect at the next decision; no restart needed.
    pub fn hot_swap(
        &mut self,
        policy_id: impl Into<PolicyId>,
        driver: Box<dyn PolicyInferenceDriver>,
    ) {
        self.policy_id = policy_id.into();
        self.driver = driver;
    }

    pub fn act(&mut self, agent: &RlAgent, observation: &[f64]) -> Result<Action, AgentError> {
        agent_observe_system(agent, observation)?;
        let action = self.driver.infer(observation, &agent.action_space);
        if !agent.action_space.accepts(&action) {
            return Err(AgentError::ActionOutOfSpace);
        }
        Ok(action)
    }
}

/// Multi-agent reward shaping: each agent receives its own reward plus `team_weight` times the
/// team mean. With `team_weight = 0` rewards are unchanged.
pub fn shape_team_rewards(individual: &[f64], team_weight: f64) -> Vec<f64> {
    if individual.is_empty() {
        return Vec::new();
    }
    let mean = individual.iter().sum::<f64>() / individual.len() as f64;
    individual.iter().map(|r| r + team_weight * mean).collect()
}

/// Accumulate a reward and mark the agent done on termination or truncation.
pub fn agent_reward_system(agent: &mut RlAgent, step: &Step) {
    agent.cumulative_reward += step.reward;
    if step.terminated || step.truncated {
        agent.is_done = true;
    }
}

/// Summary of one episode run.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeStats {
    /// Number of policy decisions made.
    pub decisions: u64,
    /// Total reward collected.
    pub total_reward: f64,
    /// Last simulation tick processed.
    pub final_tick: u64,
    pub terminated: bool,
    pub truncated: bool,
}

/// State of an episode in progress. Drive it with [`Episode::tick`] once per simulation tick, or
/// use [`run_episode`] to run to completion.
pub struct Episode {
    obs: Observation,
    pub stats: EpisodeStats,
}

impl Episode {
    /// Reset the environment and agent and start a new episode at the sim's current tick.
    pub fn begin<E: Env>(
        env: &mut E,
        agent: &mut RlAgent,
        sim: &SimTime,
        seed: Option<u64>,
    ) -> Self {
        let obs = env.reset(seed);
        agent.is_done = false;
        agent.cumulative_reward = 0.0;
        Self {
            obs,
            stats: EpisodeStats {
                decisions: 0,
                total_reward: 0.0,
                final_tick: sim.current_tick,
                terminated: false,
                truncated: false,
            },
        }
    }

    /// Process one simulation tick. Decides and steps only on ticks where `clock` fires, then
    /// advances the sim by one tick.
    pub fn tick<E: Env>(
        &mut self,
        env: &mut E,
        agent: &mut RlAgent,
        policy: &mut PolicySlot,
        clock: &RateClock,
        sim: &mut SimTime,
    ) -> Result<(), AgentError> {
        if clock.fires_at(sim.current_tick) {
            let action = policy.act(agent, &self.obs)?;
            let step = env.step(&action);
            agent_reward_system(agent, &step);
            self.stats.decisions += 1;
            self.stats.total_reward += step.reward;
            self.stats.terminated = step.terminated;
            self.stats.truncated = step.truncated;
            self.obs = step.observation;
        }
        sim_time_step_system(sim, 1);
        self.stats.final_tick = sim.current_tick;
        Ok(())
    }

    /// Whether the episode has terminated or been truncated.
    pub fn is_over(&self, agent: &RlAgent) -> bool {
        agent.is_done
    }
}

/// Run one episode to completion. The episode ends on termination, truncation, or after
/// `max_ticks` ticks. A decision happens on every tick where `clock` fires, so with a 100 Hz clock
/// on a 1 kHz simulation the agent acts exactly every tenth tick, whatever the render rate is.
pub fn run_episode<E: Env>(
    env: &mut E,
    agent: &mut RlAgent,
    policy: &mut PolicySlot,
    clock: &RateClock,
    sim: &mut SimTime,
    max_ticks: u64,
    seed: Option<u64>,
) -> Result<EpisodeStats, AgentError> {
    let start = sim.current_tick;
    let mut episode = Episode::begin(env, agent, sim, seed);
    while !episode.is_over(agent) && sim.current_tick - start < max_ticks {
        episode.tick(env, agent, policy, clock, sim)?;
    }
    Ok(episode.stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tpt_nova_sim_time::{TimeStepDriver, VariableStep};

    /// 1-D integrator: observation is position, action nudges it, reward is -|position|.
    struct Integrator {
        pos: f64,
        obs_space: ObservationSpec,
        act_space: ActionSpec,
        steps: u64,
    }

    impl Integrator {
        fn new() -> Self {
            Self {
                pos: 0.0,
                obs_space: Space::boxed(vec![-10.0], vec![10.0]).unwrap(),
                act_space: Space::boxed(vec![-1.0], vec![1.0]).unwrap(),
                steps: 0,
            }
        }
    }

    impl Env for Integrator {
        fn observation_space(&self) -> &ObservationSpec {
            &self.obs_space
        }
        fn action_space(&self) -> &ActionSpec {
            &self.act_space
        }
        fn reset(&mut self, _seed: Option<u64>) -> Observation {
            self.pos = 0.0;
            self.steps = 0;
            vec![self.pos]
        }
        fn step(&mut self, action: &Action) -> Step {
            let Action::Continuous(a) = action else {
                panic!("expected continuous action")
            };
            self.pos = (self.pos + 0.1 * a[0]).clamp(-10.0, 10.0);
            self.steps += 1;
            Step {
                observation: vec![self.pos],
                reward: -self.pos.abs(),
                terminated: false,
                truncated: self.steps >= 1_000_000,
            }
        }
    }

    /// Always pushes toward the origin.
    struct Stabiliser;
    impl PolicyInferenceDriver for Stabiliser {
        fn infer(&mut self, obs: &[f64], _space: &ActionSpec) -> Action {
            Action::Continuous(vec![-obs[0].signum()])
        }
    }

    fn sim_1khz() -> SimTime {
        SimTime::new(Duration::from_millis(1)).unwrap()
    }

    #[test]
    fn space_validation() {
        assert!(Space::boxed(vec![0.0], vec![1.0, 2.0]).is_err());
        assert!(Space::boxed(vec![2.0], vec![1.0]).is_err());
        assert!(Space::boxed(vec![f64::NAN], vec![1.0]).is_err());
        assert!(Space::discrete(0).is_err());
        let s = Space::boxed(vec![0.0, -1.0], vec![1.0, 1.0]).unwrap();
        assert!(s.contains(&[0.5, 0.0]));
        assert!(!s.contains(&[1.5, 0.0]));
        assert!(!s.contains(&[0.5]));
        let d = Space::discrete(3).unwrap();
        assert!(d.accepts(&Action::Discrete(2)));
        assert!(!d.accepts(&Action::Discrete(3)));
    }

    #[test]
    fn sampled_actions_are_always_in_space() {
        let mut rng = SimRng::new(3);
        let spaces = [
            Space::boxed(vec![-2.0, 0.0], vec![2.0, 0.5]).unwrap(),
            Space::boxed(vec![f64::NEG_INFINITY], vec![f64::INFINITY]).unwrap(),
            Space::discrete(5).unwrap(),
        ];
        for sp in &spaces {
            for _ in 0..200 {
                let a = sp.sample(&mut rng);
                assert!(sp.accepts(&a), "{a:?} not in {sp:?}");
            }
        }
    }

    #[test]
    fn observe_rejects_wrong_dimension() {
        let agent = RlAgent::new(
            "p",
            Space::boxed(vec![0.0; 3], vec![1.0; 3]).unwrap(),
            Space::discrete(2).unwrap(),
        );
        assert_eq!(
            agent_observe_system(&agent, &[0.0]),
            Err(AgentError::DimensionMismatch {
                expected: 3,
                got: 1
            })
        );
    }

    #[test]
    fn team_reward_shaping() {
        assert_eq!(shape_team_rewards(&[1.0, 3.0], 0.0), vec![1.0, 3.0]);
        assert_eq!(shape_team_rewards(&[1.0, 3.0], 0.5), vec![2.0, 4.0]);
        assert!(shape_team_rewards(&[], 1.0).is_empty());
    }

    #[test]
    fn agent_hits_fixed_100hz_decision_rate() {
        // 1 kHz sim, 100 Hz decisions: 1000 ticks must give exactly 100 decisions.
        let mut env = Integrator::new();
        let mut agent = RlAgent::new(
            "stab",
            env.observation_space().clone(),
            env.action_space().clone(),
        );
        let mut policy = PolicySlot::new("stab", Box::new(Stabiliser));
        let clock = RateClock::new(100, Duration::from_millis(1)).unwrap();
        let mut sim = sim_1khz();
        let stats = run_episode(
            &mut env,
            &mut agent,
            &mut policy,
            &clock,
            &mut sim,
            1000,
            Some(0),
        )
        .unwrap();
        assert_eq!(stats.decisions, 100);
    }

    #[test]
    fn decision_cadence_is_independent_of_render_rate() {
        // Drive the same episode with two different wall-clock slicings. Ticks are the only input
        // to the agent, so the outcome must be identical.
        fn run_with_frames(frame_ms: &[u64]) -> EpisodeStats {
            let mut env = Integrator::new();
            let mut agent = RlAgent::new(
                "stab",
                env.observation_space().clone(),
                env.action_space().clone(),
            );
            let mut policy = PolicySlot::new("stab", Box::new(Stabiliser));
            let clock = RateClock::new(100, Duration::from_millis(1)).unwrap();
            let mut sim = sim_1khz();
            let mut episode = Episode::begin(&mut env, &mut agent, &sim, Some(0));
            let mut driver = VariableStep::default();
            let mut frame = 0;
            while sim.current_tick < 2000 {
                let wall = Duration::from_millis(frame_ms[frame % frame_ms.len()]);
                frame += 1;
                for _ in 0..driver.advance(&sim, wall) {
                    if sim.current_tick >= 2000 {
                        break;
                    }
                    episode
                        .tick(&mut env, &mut agent, &mut policy, &clock, &mut sim)
                        .unwrap();
                }
            }
            episode.stats
        }
        let fast = run_with_frames(&[1]);
        let slow = run_with_frames(&[33, 7, 50]);
        assert_eq!(fast, slow);
        assert_eq!(fast.decisions, 200);
    }

    #[test]
    fn stabiliser_drives_state_to_origin() {
        let mut env = Integrator::new();
        let mut agent = RlAgent::new(
            "stab",
            env.observation_space().clone(),
            env.action_space().clone(),
        );
        let mut policy = PolicySlot::new("stab", Box::new(Stabiliser));
        let clock = RateClock::new(100, Duration::from_millis(1)).unwrap();
        let mut sim = sim_1khz();
        let stats = run_episode(
            &mut env,
            &mut agent,
            &mut policy,
            &clock,
            &mut sim,
            5000,
            Some(1),
        )
        .unwrap();
        assert!(stats.total_reward < 0.0);
        assert!(env.pos.abs() < 0.2, "final position {}", env.pos);
    }

    #[test]
    fn policy_hot_swap_takes_effect_immediately() {
        let mut env = Integrator::new();
        let mut agent = RlAgent::new(
            "rand",
            env.observation_space().clone(),
            env.action_space().clone(),
        );
        let mut policy = PolicySlot::new("rand", Box::new(RandomPolicy::new(1)));
        assert_eq!(policy.policy_id(), "rand");
        policy.hot_swap("stab", Box::new(Stabiliser));
        assert_eq!(policy.policy_id(), "stab");
        let clock = RateClock::new(100, Duration::from_millis(1)).unwrap();
        let mut sim = sim_1khz();
        let stats = run_episode(
            &mut env,
            &mut agent,
            &mut policy,
            &clock,
            &mut sim,
            3000,
            Some(2),
        )
        .unwrap();
        // 3000 ticks at 100 Hz decisions on a 1 kHz sim.
        assert_eq!(stats.decisions, 300);
        assert!(env.pos.abs() < 0.5);
    }

    #[test]
    fn out_of_space_action_is_rejected() {
        struct Bad;
        impl PolicyInferenceDriver for Bad {
            fn infer(&mut self, _o: &[f64], _s: &ActionSpec) -> Action {
                Action::Continuous(vec![5.0])
            }
        }
        let env = Integrator::new();
        let agent = RlAgent::new(
            "bad",
            env.observation_space().clone(),
            env.action_space().clone(),
        );
        let mut policy = PolicySlot::new("bad", Box::new(Bad));
        assert_eq!(
            policy.act(&agent, &[0.0]),
            Err(AgentError::ActionOutOfSpace)
        );
    }

    #[test]
    fn step_outputs_feed_reward_and_done_flags() {
        let mut agent = RlAgent::new(
            "x",
            Space::boxed(vec![0.0], vec![1.0]).unwrap(),
            Space::discrete(2).unwrap(),
        );
        agent_reward_system(
            &mut agent,
            &Step {
                observation: vec![0.0],
                reward: 1.5,
                terminated: false,
                truncated: false,
            },
        );
        assert!(!agent.is_done);
        agent_reward_system(
            &mut agent,
            &Step {
                observation: vec![0.0],
                reward: 0.5,
                terminated: true,
                truncated: false,
            },
        );
        assert!(agent.is_done);
        assert_eq!(agent.cumulative_reward, 2.0);
    }

    #[test]
    fn random_policy_respects_discrete_space() {
        let space = Space::discrete(4).unwrap();
        let mut p = RandomPolicy::new(8);
        for _ in 0..100 {
            assert!(space.accepts(&p.infer(&[], &space)));
        }
    }
}
