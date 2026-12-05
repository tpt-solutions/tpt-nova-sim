// SPDX-License-Identifier: MIT OR Apache-2.0
//! Point cloud importers: ASCII PLY and plain XYZ text. Binary PLY is not supported yet.

use crate::ImportError;

/// Parsed points with an optional per-point intensity.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PointData {
    pub points: Vec<[f64; 3]>,
    pub intensity: Option<Vec<f64>>,
}

/// Parse an ASCII PLY file. Requires `x`, `y`, `z` vertex properties; `intensity` is read when
/// present. Other properties are skipped.
pub fn parse_ply_ascii(text: &str) -> Result<PointData, ImportError> {
    let mut lines = text.lines().map(str::trim_end);
    if lines.next() != Some("ply") {
        return Err(ImportError::Parse("missing 'ply' magic line".into()));
    }
    let mut format_ok = false;
    let mut vertex_count: Option<usize> = None;
    let mut props: Vec<String> = Vec::new();
    let mut in_vertex = false;
    loop {
        let line = lines
            .next()
            .ok_or_else(|| ImportError::Parse("missing end_header".into()))?;
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("format") => {
                if parts.next() != Some("ascii") {
                    return Err(ImportError::Unsupported(
                        "only ASCII PLY is supported".into(),
                    ));
                }
                format_ok = true;
            }
            Some("element") => {
                in_vertex = parts.next() == Some("vertex");
                if in_vertex {
                    let n = parts
                        .next()
                        .and_then(|s| s.parse().ok())
                        .ok_or_else(|| ImportError::Parse("bad vertex count".into()))?;
                    vertex_count = Some(n);
                }
            }
            Some("property") if in_vertex => {
                let ty = parts.next();
                let name = parts.next();
                match (ty, name) {
                    (Some(_), Some(n)) => props.push(n.to_string()),
                    _ => return Err(ImportError::Parse(format!("bad property line '{line}'"))),
                }
            }
            Some("property") => {}
            Some("end_header") => break,
            _ => {}
        }
    }
    if !format_ok {
        return Err(ImportError::Parse("PLY header has no format line".into()));
    }
    let n = vertex_count.ok_or_else(|| ImportError::Parse("PLY has no vertex element".into()))?;
    let idx = |name: &str| props.iter().position(|p| p == name);
    let (ix, iy, iz) = match (idx("x"), idx("y"), idx("z")) {
        (Some(x), Some(y), Some(z)) => (x, y, z),
        _ => {
            return Err(ImportError::Invalid(
                "vertex element needs x, y and z".into(),
            ));
        }
    };
    let ii = idx("intensity");

    let mut out = PointData {
        points: Vec::with_capacity(n),
        intensity: ii.map(|_| Vec::with_capacity(n)),
    };
    for row in 0..n {
        let line = lines
            .next()
            .ok_or_else(|| ImportError::Parse(format!("expected {n} vertices, got {row}")))?;
        let vals: Vec<f64> = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<_, _>>()
            .map_err(|_| ImportError::Parse(format!("vertex {row} is not numeric")))?;
        if vals.len() != props.len() {
            return Err(ImportError::Parse(format!(
                "vertex {row} has {} values, expected {}",
                vals.len(),
                props.len()
            )));
        }
        out.points.push([vals[ix], vals[iy], vals[iz]]);
        if let (Some(i), Some(v)) = (ii, out.intensity.as_mut()) {
            v.push(vals[i]);
        }
    }
    Ok(out)
}

/// Serialise points as ASCII PLY (x, y, z, and intensity when present).
pub fn write_ply_ascii(data: &PointData) -> String {
    let mut s = String::from("ply\nformat ascii 1.0\n");
    s.push_str(&format!("element vertex {}\n", data.points.len()));
    for p in ["x", "y", "z"] {
        s.push_str(&format!("property float {p}\n"));
    }
    if data.intensity.is_some() {
        s.push_str("property float intensity\n");
    }
    s.push_str("end_header\n");
    for (i, p) in data.points.iter().enumerate() {
        s.push_str(&format!("{} {} {}", p[0], p[1], p[2]));
        if let Some(v) = &data.intensity {
            s.push_str(&format!(" {}", v[i]));
        }
        s.push('\n');
    }
    s
}

/// Parse whitespace-separated XYZ text: one point per line, optional fourth column intensity.
/// Lines starting with `#` and blank lines are ignored.
pub fn parse_xyz(text: &str) -> Result<PointData, ImportError> {
    let mut out = PointData::default();
    let mut intensities = Vec::new();
    let mut with_intensity: Option<bool> = None;
    for (no, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let vals: Vec<f64> = t
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<_, _>>()
            .map_err(|_| ImportError::Parse(format!("line {}: not numeric", no + 1)))?;
        let has_i = match vals.len() {
            3 => false,
            4 => true,
            n => {
                return Err(ImportError::Parse(format!(
                    "line {}: {n} columns, expected 3 or 4",
                    no + 1
                )));
            }
        };
        if *with_intensity.get_or_insert(has_i) != has_i {
            return Err(ImportError::Parse(format!(
                "line {}: mixed 3- and 4-column rows",
                no + 1
            )));
        }
        out.points.push([vals[0], vals[1], vals[2]]);
        if has_i {
            intensities.push(vals[3]);
        }
    }
    if with_intensity == Some(true) {
        out.intensity = Some(intensities);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ply_round_trip_with_intensity() {
        let data = PointData {
            points: vec![[1.0, 2.0, 3.0], [-0.5, 0.25, 9.0]],
            intensity: Some(vec![0.1, 0.9]),
        };
        let text = write_ply_ascii(&data);
        assert_eq!(parse_ply_ascii(&text).unwrap(), data);
    }

    #[test]
    fn ply_skips_extra_properties_and_rejects_binary() {
        let text = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nend_header\n1 2 3 255\n";
        let d = parse_ply_ascii(text).unwrap();
        assert_eq!(d.points, vec![[1.0, 2.0, 3.0]]);
        assert!(d.intensity.is_none());
        let bin = "ply\nformat binary_little_endian 1.0\nelement vertex 0\nend_header\n";
        assert!(matches!(
            parse_ply_ascii(bin),
            Err(ImportError::Unsupported(_))
        ));
    }

    #[test]
    fn ply_detects_truncated_body() {
        let text = "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2 3\n";
        assert!(parse_ply_ascii(text).is_err());
    }

    #[test]
    fn xyz_parses_comments_and_intensity() {
        let d = parse_xyz("# header\n1 2 3 0.5\n\n4 5 6 0.25\n").unwrap();
        assert_eq!(d.points.len(), 2);
        assert_eq!(d.intensity, Some(vec![0.5, 0.25]));
        assert!(parse_xyz("1 2 3\n4 5 6 7\n").is_err());
        assert!(parse_xyz("1 2\n").is_err());
    }
}
