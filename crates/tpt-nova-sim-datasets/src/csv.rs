// SPDX-License-Identifier: MIT OR Apache-2.0
//! Minimal RFC 4180 CSV reader for numeric time-series data. MIT-only, no third-party parser.

use std::path::Path;

use crate::{DatasetError, DatasetReaderDriver, Row};

/// Split one CSV record into fields, honouring double-quoted fields and `""` escapes.
/// Newlines inside quotes are not supported (records must be single lines).
pub fn split_record(line: &str) -> Result<Vec<String>, DatasetError> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    let mut field_started_quoted = false;
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else {
            match c {
                ',' => {
                    fields.push(std::mem::take(&mut cur));
                    field_started_quoted = false;
                }
                '"' if cur.is_empty() && !field_started_quoted => {
                    in_quotes = true;
                    field_started_quoted = true;
                }
                '"' => return Err(DatasetError::Parse("stray quote in unquoted field".into())),
                _ => cur.push(c),
            }
        }
    }
    if in_quotes {
        return Err(DatasetError::Parse("unterminated quoted field".into()));
    }
    fields.push(cur);
    Ok(fields)
}

/// Parsed CSV table where every data cell must be numeric.
#[derive(Debug, Clone, PartialEq)]
pub struct CsvReader {
    columns: Vec<String>,
    rows: Vec<Row>,
    cursor: usize,
}

impl CsvReader {
    /// Parse CSV text with a header row. Blank lines are skipped. Trailing `\r` is stripped.
    pub fn parse(text: &str) -> Result<Self, DatasetError> {
        let mut lines = text
            .lines()
            .map(|l| l.trim_end_matches('\r'))
            .filter(|l| !l.trim().is_empty());
        let header = lines
            .next()
            .ok_or(DatasetError::Parse("empty file: missing header".into()))?;
        let columns = split_record(header)?;
        if columns.iter().any(|c| c.is_empty()) {
            return Err(DatasetError::Parse("empty column name in header".into()));
        }
        let mut rows = Vec::new();
        for (i, line) in lines.enumerate() {
            let fields = split_record(line)?;
            if fields.len() != columns.len() {
                return Err(DatasetError::Parse(format!(
                    "row {} has {} fields, expected {}",
                    i + 1,
                    fields.len(),
                    columns.len()
                )));
            }
            let mut row = Row::new();
            for (name, value) in columns.iter().zip(&fields) {
                let v: f64 = value.trim().parse().map_err(|_| {
                    DatasetError::Parse(format!(
                        "row {}: column '{name}' is not numeric: '{value}'",
                        i + 1
                    ))
                })?;
                if !v.is_finite() {
                    return Err(DatasetError::Parse(format!(
                        "row {}: column '{name}' is not finite",
                        i + 1
                    )));
                }
                row.insert(name.clone(), v);
            }
            rows.push(row);
        }
        Ok(Self {
            columns,
            rows,
            cursor: 0,
        })
    }

    /// Read and parse a CSV file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DatasetError> {
        let text = std::fs::read_to_string(path)?;
        Self::parse(&text)
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

impl DatasetReaderDriver for CsvReader {
    fn columns(&self) -> Vec<String> {
        self.columns.clone()
    }

    fn read_rows(&mut self, max: usize) -> Result<Vec<Row>, DatasetError> {
        let end = (self.cursor + max).min(self.rows.len());
        let out = self.rows[self.cursor..end].to_vec();
        self.cursor = end;
        Ok(out)
    }

    fn seek_row(&mut self, row: usize) -> Result<(), DatasetError> {
        if row > self.rows.len() {
            return Err(DatasetError::RowOutOfRange {
                row,
                total: self.rows.len(),
            });
        }
        self.cursor = row;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_quoted_fields_and_escapes() {
        assert_eq!(
            split_record(r#"a,"b,c","d""e",f"#).unwrap(),
            vec!["a", "b,c", r#"d"e"#, "f"]
        );
        assert!(split_record(r#"a,"unterminated"#).is_err());
        assert!(split_record(r#"ab"c"#).is_err());
    }

    #[test]
    fn parses_numeric_table_with_crlf() {
        let csv = "t,speed,alt\r\n0.0,1.5,100\r\n0.1,1.6,101\r\n";
        let mut r = CsvReader::parse(csv).unwrap();
        assert_eq!(r.columns(), vec!["t", "speed", "alt"]);
        assert_eq!(r.len(), 2);
        let rows = r.read_rows(10).unwrap();
        assert_eq!(rows[1]["speed"], 1.6);
    }

    #[test]
    fn rejects_bad_cells_and_ragged_rows() {
        assert!(CsvReader::parse("a,b\n1,x\n").is_err());
        assert!(CsvReader::parse("a,b\n1\n").is_err());
        assert!(CsvReader::parse("a,b\n1,NaN\n").is_err());
        assert!(CsvReader::parse("").is_err());
    }

    #[test]
    fn chunked_reads_and_seek() {
        let mut csv = String::from("t,v\n");
        for i in 0..10 {
            csv.push_str(&format!("{i},{}\n", i * i));
        }
        let mut r = CsvReader::parse(&csv).unwrap();
        assert_eq!(r.read_rows(4).unwrap().len(), 4);
        assert_eq!(r.read_rows(4).unwrap().len(), 4);
        assert_eq!(r.read_rows(4).unwrap().len(), 2);
        assert!(r.read_rows(4).unwrap().is_empty());
        r.seek_row(7).unwrap();
        assert_eq!(r.read_rows(1).unwrap()[0]["v"], 49.0);
        assert!(r.seek_row(11).is_err());
    }
}
