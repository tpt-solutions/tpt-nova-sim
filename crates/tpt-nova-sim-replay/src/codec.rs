// SPDX-License-Identifier: MIT OR Apache-2.0
//! Binary wire format for replay logs.
//!
//! Layout (all integers little-endian unless stated otherwise):
//!
//! ```text
//! header:  magic[8] "TPTNSIM\0" | format_version u16 | compression u8
//!          | tick_duration_ns u64 | seed u64
//! frame*:  payload_len u32 | payload
//! payload: tick varint
//!          | n_deltas varint | (entity varint | component varint | len varint
//!                               | (bits XOR previous bits) varint * len)*
//!          | n_inputs varint | (channel varint | len varint | raw bits u64 LE * len)*
//! ```
//!
//! A keyframe carries the full state (its deltas are encoded against an empty base), so a log
//! can start at any keyframe. State values are stored as the XOR of their IEEE-754 bit patterns against the
//! previous value of the same `(entity, component, index)`. This is lossless (NaN payloads
//! and signed zeros survive) and produces small varints for slowly changing values.

use crate::{
    ComponentDelta, CompressionLevel, FORMAT_VERSION, InputEvent, LogHeader, MAGIC, ReplayError,
    TickFrame, WorldState,
};

pub(crate) const HEADER_LEN: usize = 8 + 2 + 1 + 8 + 8;

pub(crate) fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// Cursor over a byte slice with bounds-checked reads.
pub(crate) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], ReplayError> {
        let end = self.pos.checked_add(n).ok_or(ReplayError::Truncated)?;
        if end > self.buf.len() {
            return Err(ReplayError::Truncated);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, ReplayError> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn u16(&mut self) -> Result<u16, ReplayError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub(crate) fn u32(&mut self) -> Result<u32, ReplayError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn u64(&mut self) -> Result<u64, ReplayError> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    pub(crate) fn varint(&mut self) -> Result<u64, ReplayError> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = self.u8()?;
            v |= u64::from(byte & 0x7F) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(ReplayError::Corrupt("varint too long"))
    }

    pub(crate) fn varint_usize(&mut self) -> Result<usize, ReplayError> {
        usize::try_from(self.varint()?).map_err(|_| ReplayError::Corrupt("length overflows usize"))
    }
}

pub(crate) fn encode_header(h: &LogHeader) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&h.format_version.to_le_bytes());
    out.push(h.compression.as_byte());
    out.extend_from_slice(&h.tick_duration_ns.to_le_bytes());
    out.extend_from_slice(&h.seed.to_le_bytes());
    out
}

pub(crate) fn decode_header(r: &mut Reader<'_>) -> Result<LogHeader, ReplayError> {
    let magic = r.take(8)?;
    if magic != MAGIC {
        return Err(ReplayError::BadMagic);
    }
    let format_version = r.u16()?;
    if format_version != FORMAT_VERSION {
        return Err(ReplayError::UnsupportedVersion(format_version));
    }
    let compression = CompressionLevel::from_byte(r.u8()?)?;
    let tick_duration_ns = r.u64()?;
    let seed = r.u64()?;
    if tick_duration_ns == 0 {
        return Err(ReplayError::Corrupt("zero tick duration"));
    }
    Ok(LogHeader {
        format_version,
        tick_duration_ns,
        seed,
        compression,
    })
}

/// Encode one frame's payload (without the length prefix). `committed` holds the state
/// before this frame and is advanced to the state after it.
pub(crate) fn encode_frame(frame: &TickFrame, committed: &mut WorldState) -> Vec<u8> {
    let mut out = Vec::new();
    write_varint(&mut out, frame.tick);
    out.push(u8::from(frame.keyframe));

    write_varint(&mut out, frame.deltas.len() as u64);
    for d in &frame.deltas {
        write_varint(&mut out, d.entity);
        write_varint(&mut out, u64::from(d.component));
        write_varint(&mut out, d.value.len() as u64);
        let prev = committed.get(&(d.entity, d.component));
        for (i, v) in d.value.iter().enumerate() {
            let prev_bits = prev.and_then(|p| p.get(i)).map_or(0, |p| p.to_bits());
            write_varint(&mut out, v.to_bits() ^ prev_bits);
        }
        committed.insert((d.entity, d.component), d.value.clone());
    }

    write_varint(&mut out, frame.inputs.len() as u64);
    for ev in &frame.inputs {
        write_varint(&mut out, u64::from(ev.channel));
        write_varint(&mut out, ev.payload.len() as u64);
        for v in &ev.payload {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    out
}

/// Decode one frame payload, applying its deltas to `state`.
pub(crate) fn decode_frame(
    payload: &[u8],
    state: &mut WorldState,
) -> Result<TickFrame, ReplayError> {
    let mut r = Reader::new(payload);
    let tick = r.varint()?;
    let flags = r.u8()?;
    if flags & !1 != 0 {
        return Err(ReplayError::Corrupt("unknown frame flags"));
    }
    let keyframe = flags & 1 == 1;
    if keyframe {
        state.clear();
    }

    let n_deltas = r.varint_usize()?;
    let mut deltas = Vec::with_capacity(n_deltas.min(1 << 16));
    for _ in 0..n_deltas {
        let entity = r.varint()?;
        let component = u16::try_from(r.varint()?)
            .map_err(|_| ReplayError::Corrupt("component id overflow"))?;
        let len = r.varint_usize()?;
        let prev = state.get(&(entity, component)).cloned().unwrap_or_default();
        let mut value = Vec::with_capacity(len.min(1 << 16));
        for i in 0..len {
            let xor = r.varint()?;
            let prev_bits = prev.get(i).map_or(0, |p| p.to_bits());
            value.push(f64::from_bits(xor ^ prev_bits));
        }
        state.insert((entity, component), value.clone());
        deltas.push(ComponentDelta {
            entity,
            component,
            value,
        });
    }

    let n_inputs = r.varint_usize()?;
    let mut inputs = Vec::with_capacity(n_inputs.min(1 << 16));
    for _ in 0..n_inputs {
        let channel =
            u16::try_from(r.varint()?).map_err(|_| ReplayError::Corrupt("channel id overflow"))?;
        let len = r.varint_usize()?;
        let mut payload = Vec::with_capacity(len.min(1 << 16));
        for _ in 0..len {
            payload.push(f64::from_bits(r.u64()?));
        }
        inputs.push(InputEvent { channel, payload });
    }

    if !r.is_empty() {
        return Err(ReplayError::Corrupt("trailing bytes in frame"));
    }
    Ok(TickFrame {
        tick,
        keyframe,
        deltas,
        inputs,
    })
}

/// Apply a frame's deltas to a world state (used for seeking and ghost playback).
pub(crate) fn apply_deltas(state: &mut WorldState, deltas: &[ComponentDelta]) {
    for d in deltas {
        state.insert((d.entity, d.component), d.value.clone());
    }
}
