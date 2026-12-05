// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROS 1 bag importer (format version 2.0).
//!
//! Reads uncompressed bags (`compression=none`). Bags whose chunks use bz2 or lz4 are rejected
//! with [`ImportError::Unsupported`] rather than silently skipped. Message payloads are returned
//! as raw serialised bytes; decoding them needs the message definition, which is included in
//! [`Connection::definition`].

use std::collections::BTreeMap;

use crate::ImportError;

const MAGIC: &[u8] = b"#ROSBAG V2.0\n";

const OP_MSG_DATA: u8 = 0x02;
const OP_BAG_HEADER: u8 = 0x03;
const OP_CHUNK: u8 = 0x05;
const OP_CONNECTION: u8 = 0x07;

/// A topic's type information.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Connection {
    pub id: u32,
    pub topic: String,
    pub msg_type: String,
    pub md5sum: String,
    /// Message definition text (the `.msg` contents).
    pub definition: String,
}

/// One recorded message.
#[derive(Debug, Clone, PartialEq)]
pub struct BagMessage {
    pub connection_id: u32,
    /// Receive time in nanoseconds since the Unix epoch.
    pub time_ns: u64,
    pub data: Vec<u8>,
}

/// A parsed bag, with messages sorted by time (stable for equal stamps).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Bag {
    pub connections: Vec<Connection>,
    pub messages: Vec<BagMessage>,
}

impl Bag {
    pub fn connection(&self, id: u32) -> Option<&Connection> {
        self.connections.iter().find(|c| c.id == id)
    }

    /// Messages on `topic`, in time order.
    pub fn messages_on<'a>(&'a self, topic: &'a str) -> impl Iterator<Item = &'a BagMessage> + 'a {
        self.messages.iter().filter(move |m| {
            self.connection(m.connection_id)
                .is_some_and(|c| c.topic == topic)
        })
    }
}

/// A parsed record: header fields and the borrowed data payload.
type Record<'a> = (BTreeMap<String, Vec<u8>>, &'a [u8]);

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ImportError> {
        let end = self.pos.checked_add(n).ok_or_else(truncated)?;
        let s = self.buf.get(self.pos..end).ok_or_else(truncated)?;
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, ImportError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn at_end(&self) -> bool {
        self.pos >= self.buf.len()
    }

    /// One length-prefixed record: `header_len, header, data_len, data`.
    fn record(&mut self) -> Result<Record<'a>, ImportError> {
        let hlen = self.u32()? as usize;
        let header = self.take(hlen)?;
        let dlen = self.u32()? as usize;
        let data = self.take(dlen)?;
        Ok((parse_fields(header)?, data))
    }
}

fn truncated() -> ImportError {
    ImportError::Parse("bag is truncated".into())
}

/// Fields are `u32 length` followed by `name=value` bytes, repeated.
fn parse_fields(mut h: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, ImportError> {
    let mut out = BTreeMap::new();
    while !h.is_empty() {
        if h.len() < 4 {
            return Err(ImportError::Parse(
                "bag header field length is truncated".into(),
            ));
        }
        let n = u32::from_le_bytes([h[0], h[1], h[2], h[3]]) as usize;
        let field = h
            .get(4..4 + n)
            .ok_or_else(|| ImportError::Parse("bag header field overruns record".into()))?;
        h = &h[4 + n..];
        let eq = field
            .iter()
            .position(|&b| b == b'=')
            .ok_or_else(|| ImportError::Parse("bag header field without '='".into()))?;
        let name = String::from_utf8_lossy(&field[..eq]).into_owned();
        out.insert(name, field[eq + 1..].to_vec());
    }
    Ok(out)
}

fn field_str(fields: &BTreeMap<String, Vec<u8>>, name: &str) -> Result<String, ImportError> {
    let v = fields
        .get(name)
        .ok_or_else(|| ImportError::Parse(format!("record has no '{name}' field")))?;
    Ok(String::from_utf8_lossy(v).into_owned())
}

fn field_u32(fields: &BTreeMap<String, Vec<u8>>, name: &str) -> Result<u32, ImportError> {
    let v = fields
        .get(name)
        .ok_or_else(|| ImportError::Parse(format!("record has no '{name}' field")))?;
    let b: [u8; 4] = v
        .as_slice()
        .try_into()
        .map_err(|_| ImportError::Parse(format!("'{name}' is not a u32")))?;
    Ok(u32::from_le_bytes(b))
}

fn op_of(fields: &BTreeMap<String, Vec<u8>>) -> Result<u8, ImportError> {
    match fields.get("op").map(Vec::as_slice) {
        Some([op]) => Ok(*op),
        _ => Err(ImportError::Parse("record has no 'op' field".into())),
    }
}

fn parse_connection(
    fields: &BTreeMap<String, Vec<u8>>,
    data: &[u8],
) -> Result<Connection, ImportError> {
    let id = field_u32(fields, "conn")?;
    let topic = field_str(fields, "topic")?;
    let conn_fields = parse_fields(data)?;
    Ok(Connection {
        id,
        topic,
        msg_type: field_str(&conn_fields, "type")?,
        md5sum: field_str(&conn_fields, "md5sum")?,
        definition: field_str(&conn_fields, "message_definition").unwrap_or_default(),
    })
}

fn parse_message(
    fields: &BTreeMap<String, Vec<u8>>,
    data: &[u8],
) -> Result<BagMessage, ImportError> {
    let conn = field_u32(fields, "conn")?;
    let t = fields
        .get("time")
        .ok_or_else(|| ImportError::Parse("message has no 'time'".into()))?;
    if t.len() != 8 {
        return Err(ImportError::Parse("message 'time' must be 8 bytes".into()));
    }
    let secs = u32::from_le_bytes([t[0], t[1], t[2], t[3]]) as u64;
    let nsecs = u32::from_le_bytes([t[4], t[5], t[6], t[7]]) as u64;
    if nsecs >= 1_000_000_000 {
        return Err(ImportError::Invalid(
            "message nanoseconds out of range".into(),
        ));
    }
    Ok(BagMessage {
        connection_id: conn,
        time_ns: secs * 1_000_000_000 + nsecs,
        data: data.to_vec(),
    })
}

/// Parse a ROS 1 bag (version 2.0) from memory.
pub fn parse_bag(bytes: &[u8]) -> Result<Bag, ImportError> {
    if !bytes.starts_with(MAGIC) {
        return Err(ImportError::Parse(
            "not a ROS 1 bag (version 2.0 magic missing)".into(),
        ));
    }
    let mut bag = Bag::default();
    let mut top = Cursor {
        buf: bytes,
        pos: MAGIC.len(),
    };
    while !top.at_end() {
        let (fields, data) = top.record()?;
        match op_of(&fields)? {
            OP_BAG_HEADER => {}
            OP_CHUNK => {
                let compression = field_str(&fields, "compression")?;
                if compression != "none" {
                    return Err(ImportError::Unsupported(format!(
                        "chunk compression '{compression}' (only 'none' is supported)"
                    )));
                }
                let mut inner = Cursor { buf: data, pos: 0 };
                while !inner.at_end() {
                    let (f, d) = inner.record()?;
                    match op_of(&f)? {
                        OP_CONNECTION => push_connection(&mut bag, parse_connection(&f, d)?),
                        OP_MSG_DATA => bag.messages.push(parse_message(&f, d)?),
                        _ => {}
                    }
                }
            }
            OP_CONNECTION => push_connection(&mut bag, parse_connection(&fields, data)?),
            // Index data, chunk info and anything else are not needed to read messages.
            _ => {}
        }
    }
    bag.messages.sort_by_key(|m| m.time_ns);
    Ok(bag)
}

fn push_connection(bag: &mut Bag, c: Connection) {
    if !bag.connections.iter().any(|x| x.id == c.id) {
        bag.connections.push(c);
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    /// Encode a record: fields and data, each length-prefixed.
    pub fn record(fields: &[(&str, Vec<u8>)], data: &[u8]) -> Vec<u8> {
        let mut h = Vec::new();
        for (name, value) in fields {
            let mut f = name.as_bytes().to_vec();
            f.push(b'=');
            f.extend_from_slice(value);
            h.extend_from_slice(&(f.len() as u32).to_le_bytes());
            h.extend_from_slice(&f);
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(h.len() as u32).to_le_bytes());
        out.extend_from_slice(&h);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    pub fn conn_data(msg_type: &str, def: &str) -> Vec<u8> {
        let mut v = Vec::new();
        for (n, val) in [
            ("type", msg_type),
            ("md5sum", "0123456789abcdef0123456789abcdef"),
            ("message_definition", def),
        ] {
            let f = format!("{n}={val}").into_bytes();
            v.extend_from_slice(&(f.len() as u32).to_le_bytes());
            v.extend_from_slice(&f);
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{conn_data, record};
    use super::*;

    fn bag_with(chunk_compression: &str, chunk_records: Vec<u8>) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(record(&[("op", vec![OP_BAG_HEADER])], &[]));
        out.extend(record(
            &[
                ("op", vec![OP_CHUNK]),
                ("compression", chunk_compression.as_bytes().to_vec()),
                ("size", 0u32.to_le_bytes().to_vec()),
            ],
            &chunk_records,
        ));
        out
    }

    fn chunk_contents() -> Vec<u8> {
        let mut c = Vec::new();
        c.extend(record(
            &[
                ("op", vec![OP_CONNECTION]),
                ("conn", 0u32.to_le_bytes().to_vec()),
                ("topic", b"/imu".to_vec()),
            ],
            &conn_data("sensor_msgs/Imu", "float64 x"),
        ));
        c.extend(record(
            &[
                ("op", vec![OP_CONNECTION]),
                ("conn", 1u32.to_le_bytes().to_vec()),
                ("topic", b"/gps".to_vec()),
            ],
            &conn_data("sensor_msgs/NavSatFix", "float64 lat"),
        ));
        // Deliberately out of time order to check sorting.
        let stamp = |s: u32, ns: u32| [s.to_le_bytes(), ns.to_le_bytes()].concat();
        c.extend(record(
            &[
                ("op", vec![OP_MSG_DATA]),
                ("conn", 0u32.to_le_bytes().to_vec()),
                ("time", stamp(10, 500)),
            ],
            b"imu-late",
        ));
        c.extend(record(
            &[
                ("op", vec![OP_MSG_DATA]),
                ("conn", 1u32.to_le_bytes().to_vec()),
                ("time", stamp(9, 0)),
            ],
            b"gps-early",
        ));
        c
    }

    #[test]
    fn reads_connections_and_sorted_messages() {
        let bag = parse_bag(&bag_with("none", chunk_contents())).unwrap();
        assert_eq!(bag.connections.len(), 2);
        assert_eq!(bag.connection(0).unwrap().topic, "/imu");
        assert_eq!(bag.connection(1).unwrap().msg_type, "sensor_msgs/NavSatFix");
        assert_eq!(bag.connection(0).unwrap().definition, "float64 x");
        let times: Vec<u64> = bag.messages.iter().map(|m| m.time_ns).collect();
        assert_eq!(times, vec![9_000_000_000, 10_000_000_500]);
        let imu: Vec<&[u8]> = bag.messages_on("/imu").map(|m| m.data.as_slice()).collect();
        assert_eq!(imu, vec![b"imu-late".as_slice()]);
    }

    #[test]
    fn compressed_chunks_are_rejected_not_skipped() {
        let err = parse_bag(&bag_with("lz4", chunk_contents())).unwrap_err();
        assert!(matches!(err, ImportError::Unsupported(_)));
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert!(parse_bag(b"#ROSBAG V1.2\n").is_err());
        let mut bytes = bag_with("none", chunk_contents());
        bytes.truncate(bytes.len() - 5);
        assert!(parse_bag(&bytes).is_err());
    }
}
