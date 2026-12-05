"""Python-side tests for tpt_nova_sim_py. Run after building the extension (maturin develop)."""

import tpt_nova_sim_py as sim


class Integrator:
    """Gymnasium-style 1-D environment: observation is position, action is velocity."""

    def __init__(self):
        self.pos = 0.0
        self.steps = 0

    def reset(self, seed=None):
        self.pos = 5.0
        self.steps = 0
        return [self.pos], {}

    def step(self, action):
        self.pos += 0.01 * action[0]
        self.steps += 1
        reward = -abs(self.pos)
        return [self.pos], reward, False, self.steps >= 100, {}


def test_clock_ticks_and_pauses():
    c = sim.SimClock(1_000_000)
    assert c.current_tick == 0
    assert c.advance(5) == 5
    c.pause()
    assert c.is_paused
    c.resume()
    c.set_time_scale(2.0)
    assert c.time_scale == 2.0


def test_clock_rejects_bad_scale():
    c = sim.SimClock(1_000_000)
    try:
        c.set_time_scale(-1.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_run_episode_at_100hz():
    env = Integrator()

    def policy(obs):
        return [-obs[0]]

    stats = sim.run_episode(
        env,
        policy,
        obs_low=[-100.0],
        obs_high=[100.0],
        act_low=[-10.0],
        act_high=[10.0],
        decision_hz=100,
        tick_hz=1000,
        max_ticks=1000,
        seed=0,
    )
    assert stats["decisions"] == 100
    assert stats["truncated"] is True
    assert env.steps == 100


def test_discrete_policy_errors_surface():
    class Env:
        def reset(self, seed=None):
            return [0.0], {}

        def step(self, action):
            return [0.0], 0.0, False, False, {}

    def bad_policy(obs):
        raise RuntimeError("boom")

    try:
        sim.run_episode(Env(), bad_policy, obs_low=[0.0], obs_high=[1.0], act_n=2, max_ticks=100)
    except RuntimeError as e:
        assert "boom" in str(e)
        return
    raise AssertionError("expected RuntimeError from policy")
