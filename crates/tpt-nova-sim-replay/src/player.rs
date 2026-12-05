// SPDX-License-Identifier: MIT OR Apache-2.0
//! Playback side of the replay system: stepping, seeking, injection, and ghost comparison.

use std::collections::BTreeSet;
use std::sync::Arc;

use tpt_nova_sim_time::RewindDriver;

use crate::codec;
use crate::{InputEvent, LogReader, ReplayError, TickFrame, WorldState};

/// Decides how a recorded frame is applied to the live world. Hot-swappable.
pub trait InjectionDriver {
    /// Apply `frame` to `world` as appropriate, pushing any inputs the live simulation should
    /// consume onto `inputs_out`.
    fn inject(
        &mut self,
        world: &mut WorldState,
        frame: &TickFrame,
        inputs_out: &mut Vec<InputEvent>,
    );
}

/// Recorded component values overwrite the world; recorded inputs are also emitted.
#[derive(Debug, Default, Clone, Copy)]
pub struct OverwriteInjection;

impl InjectionDriver for OverwriteInjection {
    fn inject(
        &mut self,
        world: &mut WorldState,
        frame: &TickFrame,
        inputs_out: &mut Vec<InputEvent>,
    ) {
        codec::apply_deltas(world, &frame.deltas);
        inputs_out.extend(frame.inputs.iter().cloned());
    }
}

/// Leaves the world untouched and only emits recorded inputs, for driving a live simulation
/// with recorded commands.
#[derive(Debug, Default, Clone, Copy)]
pub struct InputOnlyInjection;

impl InjectionDriver for InputOnlyInjection {
    fn inject(
        &mut self,
        _world: &mut WorldState,
        frame: &TickFrame,
        inputs_out: &mut Vec<InputEvent>,
    ) {
        inputs_out.extend(frame.inputs.iter().cloned());
    }
}

/// Steps through a [`LogReader`], maintaining the reconstructed world.
#[derive(Debug, Clone)]
pub struct ReplayPlayer {
    pub is_playing: bool,
    pub playback_speed: f32,
    /// Last applied tick (0 before any frame has been applied).
    pub current_tick: u64,
    /// One past the last tick in the log.
    pub total_ticks: u64,
    pub log_reader: Arc<LogReader>,
    world: WorldState,
    /// Tick of the next frame to apply.
    next_tick: u64,
    /// Fractional frames carried between `replay_playback_system` calls when speed is not integral.
    frame_accum: f64,
    pending_inputs: Vec<InputEvent>,
}

impl ReplayPlayer {
    pub fn new(log_reader: Arc<LogReader>) -> Self {
        let total_ticks = log_reader.total_ticks();
        let next_tick = log_reader.first_tick();
        Self {
            is_playing: false,
            playback_speed: 1.0,
            current_tick: 0,
            total_ticks,
            log_reader,
            world: WorldState::new(),
            next_tick,
            frame_accum: 0.0,
            pending_inputs: Vec::new(),
        }
    }

    pub fn play(&mut self) {
        self.is_playing = true;
    }

    pub fn pause(&mut self) {
        self.is_playing = false;
    }

    /// Set playback speed. Must be finite and > 0.
    pub fn set_speed(&mut self, speed: f32) -> Result<(), ReplayError> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(ReplayError::InvalidSpeed(speed));
        }
        self.playback_speed = speed;
        Ok(())
    }

    /// The world state as of the last applied frame.
    pub fn world(&self) -> &WorldState {
        &self.world
    }

    /// Jump so that the world reflects the state after `tick`. Always rebuilds from the log.
    pub fn seek(&mut self, tick: u64) -> Result<(), ReplayError> {
        self.world = self.log_reader.state_at(tick)?;
        self.current_tick = tick;
        self.next_tick = tick + 1;
        self.frame_accum = 0.0;
        Ok(())
    }

    /// Take the inputs emitted by playback since the last call.
    pub fn drain_inputs(&mut self) -> Vec<InputEvent> {
        std::mem::take(&mut self.pending_inputs)
    }

    /// Whether the player has reached the end of the log.
    pub fn at_end(&self) -> bool {
        self.next_tick >= self.total_ticks
    }
}

/// Lets a [`ReplayPlayer`] act as the rewind driver for `tpt-nova-sim-time`.
impl RewindDriver for ReplayPlayer {
    fn rewind_to(&mut self, tick: u64) -> Result<(), String> {
        self.seek(tick).map_err(|e| e.to_string())
    }
}

/// Advance playback by `ticks` simulation ticks scaled by the player's speed. Frames are applied
/// through `injector`; emitted inputs are available from [`ReplayPlayer::drain_inputs`].
/// Playback pauses automatically at the end of the log. Returns the number of frames applied.
pub fn replay_playback_system(
    player: &mut ReplayPlayer,
    ticks: u64,
    injector: &mut dyn InjectionDriver,
) -> Result<u64, ReplayError> {
    if !player.is_playing {
        return Ok(0);
    }
    player.frame_accum += ticks as f64 * f64::from(player.playback_speed);
    let due = player.frame_accum.floor();
    player.frame_accum -= due;
    let log = Arc::clone(&player.log_reader);

    let mut played = 0u64;
    while played < due as u64 {
        if player.at_end() {
            player.is_playing = false;
            break;
        }
        let tick = player.next_tick;
        let frame = log.frame(tick).ok_or(ReplayError::TickOutOfRange {
            tick,
            total: player.total_ticks,
        })?;
        let mut inputs = std::mem::take(&mut player.pending_inputs);
        injector.inject(&mut player.world, frame, &mut inputs);
        player.pending_inputs = inputs;
        player.current_tick = frame.tick;
        player.next_tick += 1;
        played += 1;
    }
    if player.at_end() {
        player.is_playing = false;
    }
    Ok(played)
}

/// One entry where a ghost (replayed) world disagrees with the live world.
#[derive(Debug, Clone, PartialEq)]
pub struct GhostDiff {
    pub entity: u64,
    pub component: u16,
    pub live: Option<Vec<f64>>,
    pub ghost: Option<Vec<f64>>,
}

/// Compare a live world with a ghost world bit-for-bit (A/B comparison). Returns every
/// `(entity, component)` present in either world whose values differ.
pub fn ghost_diff(live: &WorldState, ghost: &WorldState) -> Vec<GhostDiff> {
    let keys: BTreeSet<&(u64, u16)> = live.keys().chain(ghost.keys()).collect();
    keys.into_iter()
        .filter_map(|&(entity, component)| {
            let l = live.get(&(entity, component));
            let g = ghost.get(&(entity, component));
            let same = match (l, g) {
                (Some(a), Some(b)) => {
                    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
                }
                (None, None) => true,
                _ => false,
            };
            (!same).then(|| GhostDiff {
                entity,
                component,
                live: l.cloned(),
                ghost: g.cloned(),
            })
        })
        .collect()
}
