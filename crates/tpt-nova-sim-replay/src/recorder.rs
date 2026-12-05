// SPDX-License-Identifier: MIT OR Apache-2.0
//! Recording side of the replay system.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use crate::codec;
use crate::{
    ComponentDelta, CompressionLevel, FORMAT_VERSION, InputEvent, LogHeader, ReplayError,
    TickFrame, WorldState,
};

/// Captures per-tick state changes and inputs into a replay log.
///
/// Usage per tick: call [`observe`](Self::observe) for every component value written this tick,
/// [`record_input`](Self::record_input) for any inputs, then [`record_tick`](Self::record_tick).
/// Components that are not observed keep their previous value in the log.
#[derive(Debug)]
pub struct ReplayRecorder<S: Write> {
    pub is_recording: bool,
    pub output_path: PathBuf,
    pub compression: CompressionLevel,
    sink: Option<S>,
    tick_duration_ns: u64,
    seed: u64,
    /// State after the last recorded frame; the XOR base for the next frame.
    committed: WorldState,
    /// Values observed since the last `record_tick`.
    pending: WorldState,
    pending_inputs: Vec<InputEvent>,
    frames_written: u64,
    keyframe_interval: Option<u64>,
}

impl<S: Write> ReplayRecorder<S> {
    pub fn new(output_path: PathBuf, compression: CompressionLevel) -> Self {
        Self {
            is_recording: false,
            output_path,
            compression,
            sink: None,
            tick_duration_ns: 0,
            seed: 0,
            committed: WorldState::new(),
            pending: WorldState::new(),
            pending_inputs: Vec::new(),
            frames_written: 0,
            keyframe_interval: None,
        }
    }

    /// Write a keyframe (full state) every `interval` ticks, starting at tick 0. Required for a
    /// bounded [`FrameRing`] to evict old frames. Frame 0 is always a keyframe. `interval` of 0 is
    /// treated as 1.
    pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
        self.keyframe_interval = Some(interval.max(1));
        self
    }

    /// Begin recording into `sink`, writing the log header immediately.
    pub fn start(
        &mut self,
        mut sink: S,
        tick_duration_ns: u64,
        seed: u64,
    ) -> Result<(), ReplayError> {
        if self.is_recording {
            return Err(ReplayError::AlreadyRecording);
        }
        if self.compression != CompressionLevel::None {
            return Err(ReplayError::UnsupportedCompression(self.compression));
        }
        let header = LogHeader {
            format_version: FORMAT_VERSION,
            tick_duration_ns,
            seed,
            compression: self.compression,
        };
        sink.write_all(&codec::encode_header(&header))?;
        self.sink = Some(sink);
        self.tick_duration_ns = tick_duration_ns;
        self.seed = seed;
        self.committed.clear();
        self.pending.clear();
        self.pending_inputs.clear();
        self.frames_written = 0;
        self.is_recording = true;
        Ok(())
    }

    /// Record the value of a component for the tick currently being built.
    pub fn observe(&mut self, entity: u64, component: u16, value: &[f64]) {
        self.pending.insert((entity, component), value.to_vec());
    }

    /// Record an input event for the tick currently being built.
    pub fn record_input(&mut self, channel: u16, payload: Vec<f64>) {
        self.pending_inputs.push(InputEvent { channel, payload });
    }

    /// Close the current tick and write its frame. Ticks must be recorded contiguously from 0.
    pub fn record_tick(&mut self, tick: u64) -> Result<(), ReplayError> {
        if !self.is_recording {
            return Err(ReplayError::NotRecording);
        }
        if tick != self.frames_written {
            return Err(ReplayError::Corrupt(
                "ticks must be recorded contiguously from 0",
            ));
        }

        let keyframe = self.frames_written == 0
            || self
                .keyframe_interval
                .is_some_and(|k| tick.is_multiple_of(k));
        let pending = std::mem::take(&mut self.pending);
        let deltas: Vec<ComponentDelta> = if keyframe {
            // Keyframe: every known component, encoded against an empty base.
            let mut full = std::mem::take(&mut self.committed);
            full.extend(pending);
            full.into_iter()
                .map(|((entity, component), value)| ComponentDelta {
                    entity,
                    component,
                    value,
                })
                .collect()
        } else {
            pending
                .into_iter()
                .filter(|(key, value)| !same_bits(self.committed.get(key), value))
                .map(|((entity, component), value)| ComponentDelta {
                    entity,
                    component,
                    value,
                })
                .collect()
        };
        let frame = TickFrame {
            tick,
            keyframe,
            deltas,
            inputs: std::mem::take(&mut self.pending_inputs),
        };

        let payload = codec::encode_frame(&frame, &mut self.committed);
        let len = u32::try_from(payload.len())
            .map_err(|_| ReplayError::Corrupt("frame exceeds 4 GiB"))?;
        let sink = self.sink.as_mut().ok_or(ReplayError::NotRecording)?;
        sink.write_all(&len.to_le_bytes())?;
        sink.write_all(&payload)?;
        self.frames_written += 1;
        Ok(())
    }

    /// Number of frames written so far.
    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    /// Stop recording, flush, and return the sink (e.g. the `Vec<u8>` holding the log).
    pub fn finish(&mut self) -> Result<S, ReplayError> {
        if !self.is_recording {
            return Err(ReplayError::NotRecording);
        }
        self.is_recording = false;
        let mut sink = self.sink.take().ok_or(ReplayError::NotRecording)?;
        sink.flush()?;
        Ok(sink)
    }
}

impl ReplayRecorder<BufWriter<File>> {
    /// Begin recording to the file at `output_path`, truncating any existing file.
    pub fn start_file(&mut self, tick_duration_ns: u64, seed: u64) -> Result<(), ReplayError> {
        let file = File::create(&self.output_path)?;
        self.start(BufWriter::new(file), tick_duration_ns, seed)
    }
}

/// Record one tick's worth of component changes. Equivalent to calling
/// [`ReplayRecorder::observe`] for each change; call [`ReplayRecorder::record_tick`] afterwards.
pub fn replay_record_system<S: Write, I>(rec: &mut ReplayRecorder<S>, changes: I)
where
    I: IntoIterator<Item = (u64, u16, Vec<f64>)>,
{
    for (entity, component, value) in changes {
        rec.observe(entity, component, &value);
    }
}

/// True when `prev` exists and holds exactly the same bit patterns as `new`.
fn same_bits(prev: Option<&Vec<f64>>, new: &[f64]) -> bool {
    prev.is_some_and(|p| {
        p.len() == new.len() && p.iter().zip(new).all(|(a, b)| a.to_bits() == b.to_bits())
    })
}
