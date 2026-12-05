// SPDX-License-Identifier: MIT OR Apache-2.0
//! Real-world time-series ingestion and binding (spec §4.5).
//!
//! * [`TimeSeriesSource`] and [`DataBinding`] are the ECS-facing components.
//! * [`DatasetReaderDriver`] is the hot-swappable file-format reader. CSV and tpt-strata tables
//!   are implemented; ROS bag streaming is not (see TODO).
//! * [`DatasetStream`] reads chunks on a background thread so the simulation never blocks on I/O.
//! * [`data_bind_system`] maps row values onto component fields.
//! * [`SyncPlayer`] plays several streams in lock-step on a shared time axis (HIL playback).

pub mod csv;
pub mod strata;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};

pub use csv::CsvReader;

/// One record: column name to numeric value.
pub type Row = BTreeMap<String, f64>;
/// Component identifier used by [`DataBinding`].
pub type ComponentId = String;
/// Component field store written by [`data_bind_system`]: `(entity, component) -> field -> value`.
pub type FieldStore = BTreeMap<(u64, ComponentId), BTreeMap<String, f64>>;

/// Errors from dataset access.
#[derive(Debug)]
pub enum DatasetError {
    Io(std::io::Error),
    Parse(String),
    RowOutOfRange { row: usize, total: usize },
    UnsupportedFormat(String),
    MissingColumn(String),
    MissingTimeColumn(String),
    UnsortedTime { stream: String, row: usize },
    TimeRegression { from: f64, to: f64 },
    StreamClosed,
}

impl fmt::Display for DatasetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DatasetError::Io(e) => write!(f, "dataset I/O error: {e}"),
            DatasetError::Parse(m) => write!(f, "dataset parse error: {m}"),
            DatasetError::RowOutOfRange { row, total } => {
                write!(f, "row {row} is outside the dataset ({total} rows)")
            }
            DatasetError::UnsupportedFormat(m) => write!(f, "unsupported dataset format: {m}"),
            DatasetError::MissingColumn(c) => write!(f, "column '{c}' not found"),
            DatasetError::MissingTimeColumn(c) => write!(f, "time column '{c}' not found"),
            DatasetError::UnsortedTime { stream, row } => {
                write!(f, "stream '{stream}': time decreases at row {row}")
            }
            DatasetError::TimeRegression { from, to } => {
                write!(f, "playback time moved backwards from {from} to {to}")
            }
            DatasetError::StreamClosed => write!(f, "dataset stream is closed"),
        }
    }
}

impl std::error::Error for DatasetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DatasetError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for DatasetError {
    fn from(e: std::io::Error) -> Self {
        DatasetError::Io(e)
    }
}

/// A dataset location and playback cursor (ECS component).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimeSeriesSource {
    /// e.g. `file:///data/run.csv`, `data/run.csv`, or `strata://local/data.telemetry`.
    pub uri: String,
    pub time_column: String,
    pub current_row: usize,
    pub is_streaming: bool,
}

/// Maps dataset columns to component fields (ECS component).
#[derive(Debug, Clone, PartialEq)]
pub struct DataBinding {
    pub source_entity: u64,
    pub target_component: ComponentId,
    /// Source column to target field.
    pub mapping: BTreeMap<String, String>,
}

/// Hot-swappable reader for one dataset format.
pub trait DatasetReaderDriver: Send {
    fn columns(&self) -> Vec<String>;
    /// Return up to `max` rows, advancing the cursor. An empty result means end of data.
    fn read_rows(&mut self, max: usize) -> Result<Vec<Row>, DatasetError>;
    /// Move the cursor to `row` (0-based; `row == total` is the end).
    fn seek_row(&mut self, row: usize) -> Result<(), DatasetError>;
}

/// Choose a reader for `source` from its URI scheme and extension.
pub fn open_source(
    source: &TimeSeriesSource,
) -> Result<Box<dyn DatasetReaderDriver>, DatasetError> {
    let uri = source.uri.as_str();
    if let Some(rest) = uri.strip_prefix("strata://") {
        // strata://<path>: the file is CSV text read through tpt-strata's parser.
        let path = rest.strip_prefix("local/").unwrap_or(rest);
        return Ok(Box::new(strata::StrataReader::parse_csv(
            &std::fs::read_to_string(path)?,
        )?));
    }
    let path = if let Some(p) = uri.strip_prefix("file://") {
        // file:///C:/x.csv -> C:/x.csv
        let bytes = p.as_bytes();
        if bytes.len() > 2 && bytes[0] == b'/' && bytes[2] == b':' {
            &p[1..]
        } else {
            p
        }
    } else if uri.contains("://") {
        return Err(DatasetError::UnsupportedFormat(format!(
            "unknown scheme in '{uri}'"
        )));
    } else {
        uri
    };
    if path.to_ascii_lowercase().ends_with(".csv") {
        Ok(Box::new(CsvReader::open(path)?))
    } else {
        Err(DatasetError::UnsupportedFormat(format!(
            "no reader for '{path}'"
        )))
    }
}

/// Write the values of one row into the field store according to every binding.
pub fn data_bind_system(
    bindings: &[DataBinding],
    row: &Row,
    store: &mut FieldStore,
) -> Result<(), DatasetError> {
    for b in bindings {
        for (column, field) in &b.mapping {
            let value = *row
                .get(column)
                .ok_or_else(|| DatasetError::MissingColumn(column.clone()))?;
            store
                .entry((b.source_entity, b.target_component.clone()))
                .or_default()
                .insert(field.clone(), value);
        }
    }
    Ok(())
}

/// Background chunk reader. The reader runs on its own thread and sends chunks over a channel.
pub struct DatasetStream {
    rx: Receiver<Result<Vec<Row>, DatasetError>>,
    handle: Option<JoinHandle<()>>,
    done: bool,
}

impl DatasetStream {
    /// Start reading `reader` in chunks of `chunk_size` rows (minimum 1).
    pub fn spawn(mut reader: Box<dyn DatasetReaderDriver>, chunk_size: usize) -> Self {
        let chunk = chunk_size.max(1);
        let (tx, rx) = mpsc::sync_channel(4);
        let handle = thread::spawn(move || {
            loop {
                match reader.read_rows(chunk) {
                    Ok(rows) if rows.is_empty() => break,
                    Ok(rows) => {
                        if tx.send(Ok(rows)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        });
        Self {
            rx,
            handle: Some(handle),
            done: false,
        }
    }

    /// Block until the next chunk is available. Returns `None` at end of data.
    pub fn next_chunk(&mut self) -> Option<Result<Vec<Row>, DatasetError>> {
        if self.done {
            return None;
        }
        match self.rx.recv() {
            Ok(r) => Some(r),
            Err(_) => {
                self.finish();
                None
            }
        }
    }

    fn finish(&mut self) {
        self.done = true;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for DatasetStream {
    fn drop(&mut self) {
        // Dropping the receiver makes the reader thread's next send fail, so it exits.
        let rx = std::mem::replace(&mut self.rx, mpsc::sync_channel(0).1);
        drop(rx);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Non-blocking system: collect every chunk that is ready right now, without waiting.
/// Errors from the reader are returned as they are encountered.
pub fn dataset_stream_system(stream: &mut DatasetStream) -> Result<Vec<Row>, DatasetError> {
    let mut out = Vec::new();
    loop {
        if stream.done {
            break;
        }
        match stream.rx.try_recv() {
            Ok(Ok(rows)) => out.extend(rows),
            Ok(Err(e)) => return Err(e),
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Disconnected) => {
                stream.finish();
                break;
            }
        }
    }
    Ok(out)
}

struct Track {
    name: String,
    time_column: String,
    rows: Vec<Row>,
    cursor: usize,
}

/// Plays several recorded streams in lock-step on a shared time axis. Each stream emits its rows
/// once the playback time reaches their timestamp. Output order is deterministic: streams in the
/// order they were added, rows in file order.
#[derive(Default)]
pub struct SyncPlayer {
    tracks: Vec<Track>,
    time: f64,
}

impl SyncPlayer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a stream. Its time column must exist and be non-decreasing.
    pub fn add_stream(
        &mut self,
        name: impl Into<String>,
        time_column: impl Into<String>,
        rows: Vec<Row>,
    ) -> Result<(), DatasetError> {
        let name = name.into();
        let time_column = time_column.into();
        let mut last = f64::NEG_INFINITY;
        for (i, r) in rows.iter().enumerate() {
            let t = *r
                .get(&time_column)
                .ok_or_else(|| DatasetError::MissingTimeColumn(time_column.clone()))?;
            if t < last {
                return Err(DatasetError::UnsortedTime {
                    stream: name,
                    row: i,
                });
            }
            last = t;
        }
        self.tracks.push(Track {
            name,
            time_column,
            rows,
            cursor: 0,
        });
        Ok(())
    }

    /// Current playback time in seconds.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Advance playback to `t` and return every newly due row as `(stream name, row)`.
    pub fn advance_to(&mut self, t: f64) -> Result<Vec<(String, Row)>, DatasetError> {
        if t < self.time {
            return Err(DatasetError::TimeRegression {
                from: self.time,
                to: t,
            });
        }
        self.time = t;
        let mut out = Vec::new();
        for tr in &mut self.tracks {
            while tr.cursor < tr.rows.len() && tr.rows[tr.cursor][&tr.time_column] <= t {
                out.push((tr.name.clone(), tr.rows[tr.cursor].clone()));
                tr.cursor += 1;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csv_with_rows(n: usize) -> String {
        let mut s = String::from("t,x,y\n");
        for i in 0..n {
            s.push_str(&format!("{},{},{}\n", i as f64 * 0.1, i, -(i as f64)));
        }
        s
    }

    #[test]
    fn binding_writes_mapped_fields() {
        let row: Row = [("speed".to_string(), 3.5), ("alt".to_string(), 120.0)]
            .into_iter()
            .collect();
        let bindings = vec![DataBinding {
            source_entity: 4,
            target_component: "Velocity".into(),
            mapping: [("speed".to_string(), "magnitude".to_string())]
                .into_iter()
                .collect(),
        }];
        let mut store = FieldStore::new();
        data_bind_system(&bindings, &row, &mut store).unwrap();
        assert_eq!(store[&(4, "Velocity".to_string())]["magnitude"], 3.5);

        let missing = vec![DataBinding {
            source_entity: 4,
            target_component: "Velocity".into(),
            mapping: [("nope".to_string(), "f".to_string())]
                .into_iter()
                .collect(),
        }];
        assert!(matches!(
            data_bind_system(&missing, &row, &mut store),
            Err(DatasetError::MissingColumn(_))
        ));
    }

    #[test]
    fn open_source_dispatch() {
        let src = |uri: &str| TimeSeriesSource {
            uri: uri.into(),
            time_column: "t".into(),
            current_row: 0,
            is_streaming: false,
        };
        // A missing strata:// file is an I/O error, not an unsupported format.
        assert!(matches!(
            open_source(&src("strata://local/no-such-file.telemetry")),
            Err(DatasetError::Io(_))
        ));
        assert!(matches!(
            open_source(&src("ftp://x/y.csv")),
            Err(DatasetError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            open_source(&src("data.parquet")),
            Err(DatasetError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn stream_delivers_all_rows_in_chunks() {
        let reader = CsvReader::parse(&csv_with_rows(25)).unwrap();
        let mut stream = DatasetStream::spawn(Box::new(reader), 10);
        let mut total = 0;
        let mut chunks = 0;
        while let Some(chunk) = stream.next_chunk() {
            let rows = chunk.unwrap();
            assert!(rows.len() <= 10);
            total += rows.len();
            chunks += 1;
        }
        assert_eq!(total, 25);
        assert_eq!(chunks, 3);
    }

    #[test]
    fn non_blocking_poll_eventually_drains_stream() {
        let reader = CsvReader::parse(&csv_with_rows(30)).unwrap();
        let mut stream = DatasetStream::spawn(Box::new(reader), 7);
        let mut total = 0;
        let start = std::time::Instant::now();
        while total < 30 && start.elapsed() < std::time::Duration::from_secs(5) {
            total += dataset_stream_system(&mut stream).unwrap().len();
            std::thread::yield_now();
        }
        assert_eq!(total, 30);
    }

    #[test]
    fn dropping_stream_early_does_not_hang() {
        let reader = CsvReader::parse(&csv_with_rows(10_000)).unwrap();
        let mut stream = DatasetStream::spawn(Box::new(reader), 1);
        let _ = stream.next_chunk();
        drop(stream);
    }

    #[test]
    fn sync_player_releases_rows_on_shared_clock() {
        let a = CsvReader::parse(&csv_with_rows(5)).unwrap(); // t = 0.0 .. 0.4
        let mut b_csv = String::from("t,z\n");
        for i in 0..3 {
            b_csv.push_str(&format!("{},{}\n", i as f64 * 0.25, i));
        }
        let b = CsvReader::parse(&b_csv).unwrap(); // t = 0.0, 0.25, 0.5

        let mut ra = a;
        let mut rb = b;
        let mut player = SyncPlayer::new();
        player
            .add_stream("imu", "t", ra.read_rows(100).unwrap())
            .unwrap();
        player
            .add_stream("gps", "t", rb.read_rows(100).unwrap())
            .unwrap();

        let first = player.advance_to(0.1).unwrap();
        let names: Vec<&str> = first.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, vec!["imu", "imu", "gps"]); // imu t=0.0,0.1; gps t=0.0
        let second = player.advance_to(0.3).unwrap();
        assert_eq!(second.len(), 2); // imu 0.2 and gps 0.25 (imu 0.3 is 0.30000000000000004 in f64)
        assert!(player.advance_to(0.2).is_err());
    }

    #[test]
    fn sync_player_rejects_unsorted_streams() {
        let rows: Vec<Row> = [2.0, 1.0]
            .into_iter()
            .map(|t| [("t".to_string(), t)].into_iter().collect())
            .collect();
        let mut p = SyncPlayer::new();
        assert!(matches!(
            p.add_stream("bad", "t", rows),
            Err(DatasetError::UnsortedTime { .. })
        ));
    }
}
