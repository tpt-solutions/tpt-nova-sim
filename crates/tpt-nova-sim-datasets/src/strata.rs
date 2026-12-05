// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reader for tpt-strata tables.
//!
//! tpt-strata has no binary file format of its own. Files are read through its zero-dependency
//! CSV parser, which infers types per column. Tables built in memory with `tpt_strata::Table` can
//! be passed to [`StrataReader::from_table`] directly.
//!
//! Only numeric and boolean columns are accepted (booleans become 0.0 / 1.0). Null cells are
//! rejected, because a [`Row`] holds plain numbers and there is no sentinel that is safe to use.

use tpt_strata::{Scalar, Table};

use crate::{DatasetError, DatasetReaderDriver, Row};

pub struct StrataReader {
    columns: Vec<String>,
    rows: Vec<Row>,
    cursor: usize,
}

impl StrataReader {
    /// Convert a table into numeric rows.
    pub fn from_table(table: &Table) -> Result<Self, DatasetError> {
        let columns: Vec<String> = table
            .column_names()
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let mut rows = Vec::with_capacity(table.row_count());
        for batch in table.batches() {
            for r in 0..batch.row_count() {
                let mut row = Row::new();
                for (c, name) in columns.iter().enumerate() {
                    let value = batch.columns[c].get(r).ok_or_else(|| {
                        DatasetError::Parse(format!("column '{name}' row {r} is out of range"))
                    })?;
                    let v = match value {
                        Scalar::I32(x) => f64::from(x),
                        Scalar::I64(x) => x as f64,
                        Scalar::F64(x) if x.is_finite() => x,
                        Scalar::Bool(b) => f64::from(u8::from(b)),
                        Scalar::Null => {
                            return Err(DatasetError::Parse(format!(
                                "column '{name}' row {r} is null"
                            )));
                        }
                        other => {
                            return Err(DatasetError::Parse(format!(
                                "column '{name}' has non-numeric type {}",
                                other.type_name()
                            )));
                        }
                    };
                    row.insert(name.clone(), v);
                }
                rows.push(row);
            }
        }
        Ok(Self {
            columns,
            rows,
            cursor: 0,
        })
    }

    /// Parse CSV text with tpt-strata's parser, then convert the table.
    pub fn parse_csv(text: &str) -> Result<Self, DatasetError> {
        let table =
            tpt_strata::csv::parse_csv(text).map_err(|e| DatasetError::Parse(e.to_string()))?;
        Self::from_table(&table)
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

impl DatasetReaderDriver for StrataReader {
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
    use tpt_strata::Column;

    #[test]
    fn reads_csv_through_strata_parser() {
        let mut r = StrataReader::parse_csv("t,speed\n0.0,1.5\n0.1,2\n").unwrap();
        assert_eq!(r.columns(), vec!["t", "speed"]);
        let rows = r.read_rows(10).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1]["speed"], 2.0);
    }

    #[test]
    fn converts_in_memory_table_with_booleans_and_ints() {
        let table = Table::try_new(vec![
            Column::new("t", vec![Scalar::F64(0.0), Scalar::F64(0.5)]),
            Column::new("count", vec![Scalar::I64(3), Scalar::I64(4)]),
            Column::new("ok", vec![Scalar::Bool(true), Scalar::Bool(false)]),
        ])
        .unwrap();
        let mut r = StrataReader::from_table(&table).unwrap();
        let rows = r.read_rows(10).unwrap();
        assert_eq!(rows[0]["count"], 3.0);
        assert_eq!(rows[0]["ok"], 1.0);
        assert_eq!(rows[1]["ok"], 0.0);
    }

    #[test]
    fn rejects_text_and_null_cells() {
        let text =
            Table::try_new(vec![Column::new("name", vec![Scalar::Str("a".into())])]).unwrap();
        assert!(StrataReader::from_table(&text).is_err());
        let nulls =
            Table::try_new(vec![Column::new("x", vec![Scalar::F64(1.0), Scalar::Null])]).unwrap();
        assert!(StrataReader::from_table(&nulls).is_err());
    }

    #[test]
    fn seek_and_chunks() {
        let csv: String = std::iter::once("v\n".to_string())
            .chain((0..5).map(|i| format!("{i}\n")))
            .collect();
        let mut r = StrataReader::parse_csv(&csv).unwrap();
        r.seek_row(3).unwrap();
        assert_eq!(r.read_rows(10).unwrap().len(), 2);
        assert!(r.seek_row(6).is_err());
    }
}
