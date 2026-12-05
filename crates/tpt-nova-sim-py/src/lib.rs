// SPDX-License-Identifier: MIT OR Apache-2.0
//! Python bindings for tpt-nova-sim.
//!
//! * `SimClock`: a deterministic tick clock with pause, resume, and time scale.
//! * `run_episode(...)`: runs a Gymnasium-style Python environment at a fixed decision rate
//!   (default 100 Hz on a 1 kHz simulation) with a Python policy callable.
//!
//! Environments implement `reset(seed=None) -> (obs, info)` and
//! `step(action) -> (obs, reward, terminated, truncated, info)`, as in Gymnasium.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use tpt_nova_sim_agents::{
    Action, ActionSpec, AgentError, Env, Observation, PolicyInferenceDriver, PolicySlot, RlAgent,
    Space, Step, run_episode as run_episode_rs,
};
use tpt_nova_sim_time::{RateClock, SimTime, sim_time_step_system};

/// Deterministic simulation clock.
#[pyclass(name = "SimClock", module = "tpt_nova_sim_py")]
struct PySimClock {
    inner: SimTime,
}

#[pymethods]
impl PySimClock {
    /// `tick_ns`: length of one simulation tick in nanoseconds (1_000_000 for 1 kHz).
    #[new]
    fn new(tick_ns: u64) -> PyResult<Self> {
        let inner = SimTime::new(Duration::from_nanos(tick_ns))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn current_tick(&self) -> u64 {
        self.inner.current_tick
    }

    #[getter]
    fn time_scale(&self) -> f32 {
        self.inner.time_scale
    }

    #[getter]
    fn is_paused(&self) -> bool {
        self.inner.is_paused
    }

    fn set_time_scale(&mut self, scale: f32) -> PyResult<()> {
        self.inner
            .set_time_scale(scale)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn pause(&mut self) {
        self.inner.pause();
    }

    fn resume(&mut self) {
        self.inner.resume();
    }

    /// Advance by `ticks` ticks and return the new tick.
    fn advance(&mut self, ticks: u64) -> u64 {
        sim_time_step_system(&mut self.inner, ticks)
    }
}

/// Converts a Gymnasium-style Python environment into a Rust [`Env`]. The first Python error is
/// kept and raised once the episode ends.
struct PyEnv {
    env: Py<PyAny>,
    obs_space: Space,
    act_space: Space,
    error: Rc<RefCell<Option<PyErr>>>,
}

impl PyEnv {
    fn record(&self, err: PyErr) {
        let mut slot = self.error.borrow_mut();
        if slot.is_none() {
            *slot = Some(err);
        }
    }
}

fn action_to_py(py: Python<'_>, action: &Action) -> PyResult<Py<PyAny>> {
    Ok(match action {
        Action::Discrete(a) => a.into_pyobject(py)?.into_any().unbind(),
        Action::Continuous(v) => v.clone().into_pyobject(py)?.into_any().unbind(),
    })
}

impl Env for PyEnv {
    fn observation_space(&self) -> &Space {
        &self.obs_space
    }

    fn action_space(&self) -> &ActionSpec {
        &self.act_space
    }

    fn reset(&mut self, seed: Option<u64>) -> Observation {
        Python::attach(|py| {
            let result = self
                .env
                .call_method1(py, "reset", (seed,))
                .and_then(|r| r.extract::<(Vec<f64>, Py<PyAny>)>(py));
            match result {
                Ok((obs, _info)) => obs,
                Err(e) => {
                    self.record(e);
                    vec![0.0; self.obs_space.shape()]
                }
            }
        })
    }

    fn step(&mut self, action: &Action) -> Step {
        Python::attach(|py| {
            let result = action_to_py(py, action)
                .and_then(|a| self.env.call_method1(py, "step", (a,)))
                .and_then(|r| r.extract::<(Vec<f64>, f64, bool, bool, Py<PyAny>)>(py));
            match result {
                Ok((observation, reward, terminated, truncated, _info)) => Step {
                    observation,
                    reward,
                    terminated,
                    truncated,
                },
                Err(e) => {
                    self.record(e);
                    Step {
                        observation: vec![0.0; self.obs_space.shape()],
                        reward: 0.0,
                        terminated: true,
                        truncated: false,
                    }
                }
            }
        })
    }
}

/// Wraps a Python policy callable `obs -> action`. Errors are kept and raised after the episode.
struct PyPolicy {
    callable: Py<PyAny>,
    error: Rc<RefCell<Option<PyErr>>>,
}

fn fallback_action(space: &ActionSpec) -> Action {
    match space {
        Space::Discrete(_) => Action::Discrete(0),
        Space::Box { low, high } => Action::Continuous(
            low.iter()
                .zip(high)
                .map(|(&l, &h)| 0.0f64.clamp(l, h))
                .collect(),
        ),
    }
}

impl PolicyInferenceDriver for PyPolicy {
    fn infer(&mut self, observation: &[f64], action_space: &ActionSpec) -> Action {
        Python::attach(|py| {
            let result = self
                .callable
                .call1(py, (observation.to_vec(),))
                .and_then(|a| match action_space {
                    Space::Discrete(_) => a.extract::<u32>(py).map(Action::Discrete),
                    Space::Box { .. } => a.extract::<Vec<f64>>(py).map(Action::Continuous),
                });
            match result {
                Ok(a) => a,
                Err(e) => {
                    let mut slot = self.error.borrow_mut();
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                    fallback_action(action_space)
                }
            }
        })
    }
}

fn agent_err(e: AgentError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Run one Gymnasium-style episode with a Python policy at a fixed decision rate.
///
/// Spaces: give `obs_low`/`obs_high` for a box observation space; give either `act_low`/`act_high`
/// for a continuous action space or `act_n` for a discrete one.
///
/// Returns a dict with `decisions`, `total_reward`, `final_tick`, `terminated`, and `truncated`.
#[pyfunction]
#[pyo3(signature = (env, policy, obs_low, obs_high, act_low=None, act_high=None, act_n=None,
                    decision_hz=100, tick_hz=1000, max_ticks=10_000, seed=None))]
#[allow(clippy::too_many_arguments)]
fn run_episode<'py>(
    py: Python<'py>,
    env: Py<PyAny>,
    policy: Py<PyAny>,
    obs_low: Vec<f64>,
    obs_high: Vec<f64>,
    act_low: Option<Vec<f64>>,
    act_high: Option<Vec<f64>>,
    act_n: Option<u32>,
    decision_hz: u32,
    tick_hz: u32,
    max_ticks: u64,
    seed: Option<u64>,
) -> PyResult<Bound<'py, PyDict>> {
    let obs_space = Space::boxed(obs_low, obs_high).map_err(agent_err)?;
    let act_space = match (act_n, act_low, act_high) {
        (Some(n), None, None) => Space::discrete(n).map_err(agent_err)?,
        (None, Some(l), Some(h)) => Space::boxed(l, h).map_err(agent_err)?,
        _ => {
            return Err(PyValueError::new_err(
                "give either act_n, or both act_low and act_high",
            ));
        }
    };
    if tick_hz == 0 || 1_000_000_000 % u64::from(tick_hz) != 0 {
        return Err(PyValueError::new_err(
            "tick_hz must be positive and divide 1e9 exactly",
        ));
    }
    let tick = Duration::from_nanos(1_000_000_000 / u64::from(tick_hz));
    let clock =
        RateClock::new(decision_hz, tick).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut sim = SimTime::new(tick).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let error = Rc::new(RefCell::new(None));
    let mut env_adapter = PyEnv {
        env,
        obs_space: obs_space.clone(),
        act_space: act_space.clone(),
        error: Rc::clone(&error),
    };
    let mut agent = RlAgent::new("python-policy", obs_space, act_space);
    let mut slot = PolicySlot::new(
        "python-policy",
        Box::new(PyPolicy {
            callable: policy,
            error: Rc::clone(&error),
        }),
    );

    let stats = run_episode_rs(
        &mut env_adapter,
        &mut agent,
        &mut slot,
        &clock,
        &mut sim,
        max_ticks,
        seed,
    )
    .map_err(agent_err)?;
    if let Some(e) = error.borrow_mut().take() {
        return Err(e);
    }

    let d = PyDict::new(py);
    d.set_item("decisions", stats.decisions)?;
    d.set_item("total_reward", stats.total_reward)?;
    d.set_item("final_tick", stats.final_tick)?;
    d.set_item("terminated", stats.terminated)?;
    d.set_item("truncated", stats.truncated)?;
    Ok(d)
}

#[pymodule]
fn tpt_nova_sim_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySimClock>()?;
    m.add_function(wrap_pyfunction!(run_episode, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
