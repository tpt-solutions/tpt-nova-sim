// SPDX-License-Identifier: MIT OR Apache-2.0
//! In-memory bounded replay storage.
//!
//! [`FrameRing`] implements `Write`, so a [`crate::ReplayRecorder`] can write into it like any
//! other sink. It parses the byte stream into frames and keeps the most recent ones. Because
//! frames are delta-encoded, it only evicts up to a keyframe, so every retained log starts from
//! full state. Record with [`crate::ReplayRecorder::with_keyframe_interval`] to get useful
//! eviction points.

use std::collections::VecDeque;
use std::io::{self, Write};

use crate::codec::{self, HEADER_LEN, Reader};
use crate::{LogHeader, ReplayError};

struct Entry {
    tick: u64,
    keyframe: bool,
    /// Length-prefixed frame record, exactly as written to a log.
    record: Vec<u8>,
}

/// Bounded in-memory replay log.
pub struct FrameRing {
    capacity: usize,
    header: Option<(Vec<u8>, LogHeader)>,
    buf: Vec<u8>,
    frames: VecDeque<Entry>,
    /// Frames dropped so far, for diagnostics.
    evicted: u64,
}

impl FrameRing {
    /// Keep at least `capacity` of the most recent frames (more, when needed to start at a keyframe).
    /// A capacity of 0 is treated as 1.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            header: None,
            buf: Vec::new(),
            frames: VecDeque::new(),
            evicted: 0,
        }
    }

    /// Number of frames currently retained.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Tick of the oldest retained frame.
    pub fn first_tick(&self) -> Option<u64> {
        self.frames.front().map(|f| f.tick)
    }

    /// Frames dropped since creation.
    pub fn evicted_frames(&self) -> u64 {
        self.evicted
    }

    /// Serialise the retained window as a complete replay log. Returns `None` before the header
    /// has been written.
    pub fn to_log_bytes(&self) -> Option<Vec<u8>> {
        let (header_bytes, _) = self.header.as_ref()?;
        let mut out = header_bytes.clone();
        for f in &self.frames {
            out.extend_from_slice(&f.record);
        }
        Some(out)
    }

    fn ingest(&mut self) -> Result<(), ReplayError> {
        if self.header.is_none() {
            if self.buf.len() < HEADER_LEN {
                return Ok(());
            }
            let bytes: Vec<u8> = self.buf.drain(..HEADER_LEN).collect();
            let mut r = Reader::new(&bytes);
            let header = codec::decode_header(&mut r)?;
            self.header = Some((bytes, header));
        }
        loop {
            if self.buf.len() < 4 {
                break;
            }
            let len =
                u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]) as usize;
            if self.buf.len() < 4 + len {
                break;
            }
            let record: Vec<u8> = self.buf.drain(..4 + len).collect();
            let mut r = Reader::new(&record[4..]);
            let tick = r.varint()?;
            let flags = r.u8()?;
            self.frames.push_back(Entry {
                tick,
                keyframe: flags & 1 == 1,
                record,
            });
            self.evict();
        }
        Ok(())
    }

    /// Drop frames from the front while keeping at least `capacity` frames and starting at a
    /// keyframe. Finds the newest keyframe that still leaves `capacity` frames after it.
    fn evict(&mut self) {
        if self.frames.len() <= self.capacity {
            return;
        }
        let excess = self.frames.len() - self.capacity;
        let cut = (0..=excess).rev().find(|&i| self.frames[i].keyframe);
        if let Some(cut) = cut.filter(|&c| c > 0) {
            self.frames.drain(..cut);
            self.evicted += cut as u64;
        }
    }
}

impl Write for FrameRing {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(data);
        self.ingest()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
