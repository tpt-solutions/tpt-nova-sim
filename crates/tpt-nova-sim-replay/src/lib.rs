// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic event logging and playback (spec §4.3).
//!
//! * [`ReplayRecorder`] captures per-tick component state changes and input events into a
//!   versioned, delta-encoded log.
//! * [`LogReader`] parses a log from bytes or a file and can reconstruct the world state at
//!   any tick.
//! * [`ReplayPlayer`] steps through a log, supports seek-to-tick and implements
//!   [`tpt_nova_sim_time::RewindDriver`] so replay can drive time reversal.
//! * Storage and injection are pluggable through [`ReplayStorage`] and [`InjectionDriver`].

mod codec;
mod player;
mod recorder;
mod ring;

pub use ring::FrameRing;

use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Read, Write};
use std::path::Path;

pub use player::{
    GhostDiff, InjectionDriver, InputOnlyInjection, OverwriteInjection, ReplayPlayer, ghost_diff,
    replay_playback_system,
};
pub use recorder::{ReplayRecorder, replay_record_system};

/// Current on-disk format version.
pub const FORMAT_VERSION: u16 = 1;
/// Magic bytes at the start of every replay log.
pub const MAGIC: [u8; 8] = *b"TPTNSIM\0";

/// Full world state: `(entity, component id) -> values`. Ordered so iteration is deterministic.
pub type WorldState = BTreeMap<(u64, u16), Vec<f64>>;

/// Requested compression. Only [`CompressionLevel::None`] is implemented; the others are reserved
/// and rejected when a recording starts, so no log is ever written with a misleading header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompressionLevel {
    #[default]
    None,
    Fast,
    Best,
}

impl CompressionLevel {
    pub(crate) fn as_byte(self) -> u8 {
        match self {
            CompressionLevel::None => 0,
            CompressionLevel::Fast => 1,
            CompressionLevel::Best => 2,
        }
    }

    pub(crate) fn from_byte(b: u8) -> Result<Self, ReplayError> {
        match b {
            0 => Ok(CompressionLevel::None),
            1 => Ok(CompressionLevel::Fast),
            2 => Ok(CompressionLevel::Best),
            _ => Err(ReplayError::Corrupt("unknown compression level")),
        }
    }
}

/// Log header describing how the recording was produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogHeader {
    pub format_version: u16,
    pub tick_duration_ns: u64,
    pub seed: u64,
    pub compression: CompressionLevel,
}

/// One component's full value after a tick (only components that changed are stored).
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentDelta {
    pub entity: u64,
    pub component: u16,
    pub value: Vec<f64>,
}

/// A recorded input event (controller, command, or external data injected into the sim).
#[derive(Debug, Clone, PartialEq)]
pub struct InputEvent {
    pub channel: u16,
    pub payload: Vec<f64>,
}

/// Everything recorded for one tick.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TickFrame {
    pub tick: u64,
    /// True when `deltas` holds the full state. Keyframes let a log start mid-recording.
    pub keyframe: bool,
    pub deltas: Vec<ComponentDelta>,
    pub inputs: Vec<InputEvent>,
}

/// Errors from recording, reading, and playback.
#[derive(Debug)]
pub enum ReplayError {
    Io(io::Error),
    BadMagic,
    UnsupportedVersion(u16),
    UnsupportedCompression(CompressionLevel),
    Truncated,
    Corrupt(&'static str),
    TickOutOfRange {
        tick: u64,
        total: u64,
    },
    NotRecording,
    AlreadyRecording,
    /// The first frame of a log must be a keyframe.
    MissingKeyframe,
    InvalidSpeed(f32),
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReplayError::Io(e) => write!(f, "replay I/O error: {e}"),
            ReplayError::BadMagic => write!(f, "not a tpt-nova-sim replay log (bad magic)"),
            ReplayError::UnsupportedVersion(v) => {
                write!(f, "unsupported replay format version {v}")
            }
            ReplayError::UnsupportedCompression(c) => {
                write!(f, "compression {c:?} is not implemented")
            }
            ReplayError::Truncated => write!(f, "replay log is truncated"),
            ReplayError::Corrupt(what) => write!(f, "replay log is corrupt: {what}"),
            ReplayError::TickOutOfRange { tick, total } => {
                write!(f, "tick {tick} is outside the log ({total} ticks)")
            }
            ReplayError::NotRecording => write!(f, "recorder is not recording"),
            ReplayError::AlreadyRecording => write!(f, "recorder is already recording"),
            ReplayError::MissingKeyframe => {
                write!(f, "the first frame of a log must be a keyframe")
            }
            ReplayError::InvalidSpeed(s) => {
                write!(f, "invalid playback speed {s}: must be finite and > 0")
            }
        }
    }
}

impl std::error::Error for ReplayError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ReplayError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for ReplayError {
    fn from(e: io::Error) -> Self {
        ReplayError::Io(e)
    }
}

/// Storage backend for a recording. Any `Write` works: `Vec<u8>` (in-memory), `BufWriter<File>`
/// (local file), or `TcpStream` / any other writer (network stream).
pub trait ReplayStorage: Write {}
impl<W: Write> ReplayStorage for W {}

/// Parsed replay log: header plus every frame, with state reconstruction.
///
/// Ticks are absolute. A log normally starts at tick 0, but a log cut from a [`FrameRing`] starts
/// at the keyframe it was cut from. `total_ticks` is one past the last tick.
#[derive(Debug, Clone)]
pub struct LogReader {
    header: LogHeader,
    frames: Vec<TickFrame>,
}

impl LogReader {
    /// Parse a complete log from memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ReplayError> {
        let mut r = codec::Reader::new(bytes);
        let header = codec::decode_header(&mut r)?;
        let mut state = WorldState::new();
        let mut frames: Vec<TickFrame> = Vec::new();
        while !r.is_empty() {
            let len = r.u32()? as usize;
            let payload = r.take(len)?;
            let frame = codec::decode_frame(payload, &mut state)?;
            match frames.last() {
                None if !frame.keyframe => return Err(ReplayError::MissingKeyframe),
                Some(prev) if frame.tick != prev.tick + 1 => {
                    return Err(ReplayError::Corrupt("frame ticks are not contiguous"));
                }
                _ => {}
            }
            frames.push(frame);
        }
        Ok(Self { header, frames })
    }

    /// Read and parse a log file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ReplayError> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    pub fn header(&self) -> &LogHeader {
        &self.header
    }

    /// First tick in the log.
    pub fn first_tick(&self) -> u64 {
        self.frames.first().map_or(0, |f| f.tick)
    }

    /// One past the last tick in the log.
    pub fn total_ticks(&self) -> u64 {
        self.frames.last().map_or(0, |f| f.tick + 1)
    }

    pub fn frame(&self, tick: u64) -> Option<&TickFrame> {
        let idx = tick.checked_sub(self.first_tick())?;
        self.frames.get(usize::try_from(idx).ok()?)
    }

    /// Reconstruct the world state after `tick` has been applied.
    pub fn state_at(&self, tick: u64) -> Result<WorldState, ReplayError> {
        let total = self.total_ticks();
        if tick < self.first_tick() || tick >= total {
            return Err(ReplayError::TickOutOfRange { tick, total });
        }
        let mut state = WorldState::new();
        let upto = (tick - self.first_tick()) as usize;
        for f in &self.frames[..=upto] {
            codec::apply_deltas(&mut state, &f.deltas);
        }
        Ok(state)
    }
}

/// Encode a header into bytes (exposed for tools that write logs by hand).
pub fn encode_header(header: &LogHeader) -> Vec<u8> {
    codec::encode_header(header)
}

/// Length of the fixed-size header, in bytes.
pub const HEADER_LEN: usize = codec::HEADER_LEN;

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tpt_nova_sim_time::{SimRng, SimTime, TimeStepDriver, VariableStep, sim_time_step_system};

    const TICK_NS: u64 = 10_000_000;

    /// Run a toy simulation for `ticks` ticks, recording every tick. Returns the log bytes and
    /// the live world state after each tick, tracked independently of the recorder.
    fn record_run(ticks: u64, seed: u64) -> (Vec<u8>, Vec<WorldState>) {
        let mut sim = SimTime::new(Duration::from_nanos(TICK_NS)).unwrap();
        let mut rng = SimRng::new(seed);
        let mut world = WorldState::new();
        let mut rec =
            ReplayRecorder::new(std::path::PathBuf::from("run.nrec"), CompressionLevel::None);
        rec.start(Vec::new(), TICK_NS, seed).unwrap();
        let mut live = Vec::new();
        let mut driver = VariableStep::default();
        while sim.current_tick < ticks {
            let n = driver.advance(&sim, Duration::from_millis(10));
            for _ in 0..n {
                // 10 entities; each tick about a third of them move (3-vector position).
                let mut changes = Vec::new();
                for e in 0..10u64 {
                    if rng.next_u64().is_multiple_of(3) {
                        let pos = vec![
                            rng.next_gaussian(),
                            rng.next_gaussian(),
                            rng.next_gaussian(),
                        ];
                        world.insert((e, 0), pos.clone());
                        changes.push((e, 0u16, pos));
                    }
                }
                replay_record_system(&mut rec, changes);
                let energy = vec![rng.next_f64()];
                world.insert((999, 1), energy.clone());
                rec.observe(999, 1, &energy);
                let input = vec![rng.next_f64(), -0.0];
                rec.record_input(0, input);
                rec.record_tick(sim.current_tick).unwrap();
                sim_time_step_system(&mut sim, 1);
                live.push(world.clone());
            }
        }
        let bytes = rec.finish().unwrap();
        (bytes, live)
    }

    fn assert_bits_eq(a: &WorldState, b: &WorldState) {
        assert_eq!(a.len(), b.len());
        for (k, va) in a {
            let vb = b.get(k).expect("missing key");
            assert_eq!(va.len(), vb.len());
            for (x, y) in va.iter().zip(vb) {
                assert_eq!(x.to_bits(), y.to_bits(), "bit mismatch at {k:?}");
            }
        }
    }

    #[test]
    fn header_roundtrip() {
        let h = LogHeader {
            format_version: FORMAT_VERSION,
            tick_duration_ns: TICK_NS,
            seed: 77,
            compression: CompressionLevel::None,
        };
        let bytes = encode_header(&h);
        assert_eq!(bytes.len(), HEADER_LEN);
        let mut r = codec::Reader::new(&bytes);
        assert_eq!(codec::decode_header(&mut r).unwrap(), h);
    }

    #[test]
    fn bad_magic_is_rejected() {
        let mut bytes = encode_header(&LogHeader {
            format_version: 1,
            tick_duration_ns: 1,
            seed: 0,
            compression: CompressionLevel::None,
        });
        bytes[0] = b'X';
        assert!(matches!(
            LogReader::from_bytes(&bytes),
            Err(ReplayError::BadMagic)
        ));
    }

    #[test]
    fn unsupported_version_is_rejected() {
        let mut bytes = encode_header(&LogHeader {
            format_version: 1,
            tick_duration_ns: 1,
            seed: 0,
            compression: CompressionLevel::None,
        });
        bytes[8] = 9;
        assert!(matches!(
            LogReader::from_bytes(&bytes),
            Err(ReplayError::UnsupportedVersion(9))
        ));
    }

    #[test]
    fn unimplemented_compression_is_rejected_at_start() {
        let mut rec = ReplayRecorder::new(std::path::PathBuf::from("x"), CompressionLevel::Best);
        assert!(matches!(
            rec.start(Vec::new(), TICK_NS, 0),
            Err(ReplayError::UnsupportedCompression(_))
        ));
    }

    #[test]
    fn truncated_log_is_detected() {
        let (bytes, _) = record_run(20, 1);
        let cut = &bytes[..bytes.len() - 3];
        assert!(LogReader::from_bytes(cut).is_err());
    }

    #[test]
    fn bit_for_bit_replay_matches_live_run() {
        let (bytes, live) = record_run(500, 2024);
        let log = LogReader::from_bytes(&bytes).unwrap();
        assert_eq!(log.total_ticks(), 500);
        assert_eq!(log.header().seed, 2024);
        for (tick, expected) in live.iter().enumerate() {
            let got = log.state_at(tick as u64).unwrap();
            assert_bits_eq(&got, expected);
        }
    }

    #[test]
    fn sixty_second_recording_plays_back_and_scrubs() {
        // 60 s at 100 Hz = 6000 ticks.
        let (bytes, live) = record_run(6000, 60);
        let log = Arc::new(LogReader::from_bytes(&bytes).unwrap());
        assert_eq!(log.total_ticks(), 6000);
        let mut player = ReplayPlayer::new(Arc::clone(&log));
        let mut driver = OverwriteInjection;
        // Play forward through the whole log.
        player.play();
        let played = replay_playback_system(&mut player, 6000, &mut driver).unwrap();
        assert_eq!(played, 6000);
        assert!(!player.is_playing);
        assert_bits_eq(player.world(), &live[5999]);
        // Scrub backwards and forwards.
        player.seek(1234).unwrap();
        assert_bits_eq(player.world(), &live[1234]);
        player.seek(5999).unwrap();
        assert_bits_eq(player.world(), &live[5999]);
        player.seek(0).unwrap();
        assert_bits_eq(player.world(), &live[0]);
    }

    #[test]
    fn file_roundtrip() {
        let (bytes, live) = record_run(100, 5);
        let dir =
            std::env::temp_dir().join(format!("tpt-nova-sim-replay-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("roundtrip.nrec");
        std::fs::write(&path, &bytes).unwrap();
        let log = LogReader::open(&path).unwrap();
        assert_bits_eq(&log.state_at(99).unwrap(), &live[99]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unchanged_state_costs_almost_nothing() {
        // Only the first frame carries state; 999 later frames change nothing.
        let mut rec = ReplayRecorder::new(std::path::PathBuf::from("x"), CompressionLevel::None);
        rec.start(Vec::new(), TICK_NS, 0).unwrap();
        for tick in 0..1000u64 {
            rec.observe(1, 0, &[1.5, -2.25, 1e300]);
            rec.record_tick(tick).unwrap();
        }
        let bytes = rec.finish().unwrap();
        assert!(
            bytes.len() < HEADER_LEN + 1000 * 10,
            "log is {} bytes",
            bytes.len()
        );
        let log = LogReader::from_bytes(&bytes).unwrap();
        assert_eq!(log.state_at(999).unwrap()[&(1, 0)], vec![1.5, -2.25, 1e300]);
    }

    #[test]
    fn ghost_diff_reports_divergence() {
        let (bytes, _) = record_run(50, 3);
        let log = Arc::new(LogReader::from_bytes(&bytes).unwrap());
        let a = log.state_at(49).unwrap();
        let mut b = a.clone();
        b.insert((0, 0), vec![1.0, 2.0, 3.0]);
        assert!(ghost_diff(&a, &a).is_empty());
        let d = ghost_diff(&a, &b);
        assert!(d.iter().any(|x| x.entity == 0 && x.component == 0));
    }

    #[test]
    fn player_is_a_rewind_driver() {
        use tpt_nova_sim_time::RewindDriver;
        let (bytes, live) = record_run(30, 11);
        let log = Arc::new(LogReader::from_bytes(&bytes).unwrap());
        let mut p = ReplayPlayer::new(log);
        p.rewind_to(10).unwrap();
        assert_bits_eq(p.world(), &live[10]);
        assert!(p.rewind_to(100).is_err());
    }

    use std::sync::Arc;
}

#[cfg(test)]
mod ring_tests {
    use super::*;
    use tpt_nova_sim_time::SimRng;

    /// Record `ticks` ticks into `sink`, returning the live state after each tick.
    fn record_into<S: std::io::Write>(
        rec: &mut ReplayRecorder<S>,
        ticks: u64,
        seed: u64,
    ) -> Vec<WorldState> {
        let mut rng = SimRng::new(seed);
        let mut world = WorldState::new();
        let mut live = Vec::new();
        for t in 0..ticks {
            let v = vec![t as f64 * 0.1, rng.next_gaussian()];
            world.insert((0, 0), v.clone());
            rec.observe(0, 0, &v);
            if t % 3 == 0 {
                let c = vec![rng.next_f64()];
                world.insert((1, 2), c.clone());
                rec.observe(1, 2, &c);
            }
            rec.record_tick(t).unwrap();
            live.push(world.clone());
        }
        live
    }

    #[test]
    fn ring_window_starts_at_keyframe_and_reconstructs_state() {
        let mut rec = ReplayRecorder::new(std::path::PathBuf::from("ring"), CompressionLevel::None)
            .with_keyframe_interval(50);
        rec.start(FrameRing::new(120), TICK_NS_RING, 7).unwrap();
        let live = record_into(&mut rec, 1000, 7);
        let ring = rec.finish().unwrap();
        assert!(ring.evicted_frames() > 0);
        assert!(ring.len() >= 120 && ring.len() < 120 + 50 + 1);

        let bytes = ring.to_log_bytes().unwrap();
        let log = LogReader::from_bytes(&bytes).unwrap();
        let first = log.first_tick();
        assert_eq!(first % 50, 0, "log must start on a keyframe");
        assert_eq!(log.total_ticks(), 1000);
        for t in first..1000 {
            let got = log.state_at(t).unwrap();
            assert_eq!(got.len(), live[t as usize].len());
            for (k, v) in &live[t as usize] {
                let g = &got[k];
                assert!(
                    g.iter().zip(v).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "tick {t} key {k:?}"
                );
            }
        }
    }

    #[test]
    fn no_keyframes_means_no_eviction() {
        let mut rec = ReplayRecorder::new(std::path::PathBuf::from("ring"), CompressionLevel::None);
        rec.start(FrameRing::new(10), TICK_NS_RING, 1).unwrap();
        record_into(&mut rec, 100, 1);
        let ring = rec.finish().unwrap();
        assert_eq!(ring.evicted_frames(), 0);
        assert_eq!(ring.first_tick(), Some(0));
        assert_eq!(ring.len(), 100);
    }

    #[test]
    fn log_must_start_with_keyframe() {
        let mut rec = ReplayRecorder::new(std::path::PathBuf::from("x"), CompressionLevel::None);
        rec.start(Vec::new(), TICK_NS_RING, 0).unwrap();
        record_into(&mut rec, 3, 0);
        let bytes = rec.finish().unwrap();
        // Skip the first record so the log starts on a delta frame.
        let len0 = u32::from_le_bytes([
            bytes[HEADER_LEN],
            bytes[HEADER_LEN + 1],
            bytes[HEADER_LEN + 2],
            bytes[HEADER_LEN + 3],
        ]) as usize;
        let off = HEADER_LEN + 4 + len0;
        let mut cut = bytes[..HEADER_LEN].to_vec();
        cut.extend_from_slice(&bytes[off..]);
        assert!(matches!(
            LogReader::from_bytes(&cut),
            Err(ReplayError::MissingKeyframe)
        ));
    }

    #[test]
    fn ring_snapshot_is_none_before_start() {
        let ring = FrameRing::new(4);
        assert!(ring.to_log_bytes().is_none());
        assert!(ring.is_empty());
    }

    const TICK_NS_RING: u64 = 10_000_000;
}
