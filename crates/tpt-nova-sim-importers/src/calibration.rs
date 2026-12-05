// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sensor calibration importer.
//!
//! Format (sections and `key = values`; values are whitespace-separated numbers; `#` starts a
//! comment):
//!
//! ```text
//! [intrinsics]
//! fx = 600.0
//! fy = 600.0
//! cx = 320.0
//! cy = 240.0
//!
//! [distortion]
//! coefficients = 0.1 0.01 0.0 0.0 0.0   # k1 k2 p1 p2 k3
//!
//! [extrinsic]
//! translation = 0.0 0.0 1.5             # sensor position in the vehicle frame, metres
//! rotation = 0.0 0.0 0.0 1.0            # quaternion x y z w
//! ```

use crate::{ImportError, parse_numbers};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Intrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    pub intrinsics: Intrinsics,
    /// Brown-Conrady coefficients `k1 k2 p1 p2 k3` (may be empty for an ideal lens).
    pub distortion: Vec<f64>,
    pub translation: [f64; 3],
    /// Unit quaternion `[x, y, z, w]`.
    pub rotation: [f64; 4],
}

pub fn parse_calibration(text: &str) -> Result<Calibration, ImportError> {
    let mut section = String::new();
    let mut seen: Vec<(String, String)> = Vec::new();
    let mut values: std::collections::BTreeMap<(String, String), String> = Default::default();

    for (no, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            section = name.trim().to_string();
            continue;
        }
        let (k, v) = line.split_once('=').ok_or_else(|| {
            ImportError::Parse(format!("line {}: expected 'key = value'", no + 1))
        })?;
        if section.is_empty() {
            return Err(ImportError::Parse(format!(
                "line {}: key outside any [section]",
                no + 1
            )));
        }
        let key = (section.clone(), k.trim().to_string());
        if values.insert(key.clone(), v.trim().to_string()).is_some() {
            return Err(ImportError::Parse(format!(
                "line {}: duplicate key '{}'",
                no + 1,
                key.1
            )));
        }
        seen.push(key);
    }

    let get = |sec: &str, key: &str| -> Result<&String, ImportError> {
        values
            .get(&(sec.to_string(), key.to_string()))
            .ok_or_else(|| ImportError::Invalid(format!("missing [{sec}] {key}")))
    };
    for (sec, key) in &seen {
        let known = matches!(
            (sec.as_str(), key.as_str()),
            ("intrinsics", "fx" | "fy" | "cx" | "cy")
                | ("distortion", "coefficients")
                | ("extrinsic", "translation" | "rotation")
        );
        if !known {
            return Err(ImportError::Invalid(format!("unknown key [{sec}] {key}")));
        }
    }

    let scalar = |key: &str| -> Result<f64, ImportError> {
        Ok(parse_numbers(get("intrinsics", key)?, 1, key)?[0])
    };
    let intrinsics = Intrinsics {
        fx: scalar("fx")?,
        fy: scalar("fy")?,
        cx: scalar("cx")?,
        cy: scalar("cy")?,
    };
    if intrinsics.fx <= 0.0 || intrinsics.fy <= 0.0 {
        return Err(ImportError::Invalid(
            "focal lengths must be positive".into(),
        ));
    }

    let distortion = match values.get(&("distortion".to_string(), "coefficients".to_string())) {
        Some(text) if !text.trim().is_empty() => {
            let v: Result<Vec<f64>, _> = text.split_whitespace().map(str::parse).collect();
            v.map_err(|_| ImportError::Parse("distortion coefficients must be numbers".into()))?
        }
        _ => Vec::new(),
    };
    if distortion.len() > 5 {
        return Err(ImportError::Invalid(
            "at most 5 distortion coefficients".into(),
        ));
    }

    let t = parse_numbers(get("extrinsic", "translation")?, 3, "translation")?;
    let r = parse_numbers(get("extrinsic", "rotation")?, 4, "rotation")?;
    let norm = r.iter().map(|x| x * x).sum::<f64>().sqrt();
    if (norm - 1.0).abs() > 1e-6 {
        return Err(ImportError::Invalid(format!(
            "rotation quaternion has norm {norm}, expected 1"
        )));
    }

    Ok(Calibration {
        intrinsics,
        distortion,
        translation: [t[0], t[1], t[2]],
        rotation: [r[0], r[1], r[2], r[3]],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = "[intrinsics]\nfx = 600\nfy = 600\ncx = 320\ncy = 240\n\
        [distortion]\ncoefficients = 0.1 0.01  # k1 k2\n\
        [extrinsic]\ntranslation = 0 0 1.5\nrotation = 0 0 0 1\n";

    #[test]
    fn parses_full_calibration() {
        let c = parse_calibration(GOOD).unwrap();
        assert_eq!(c.intrinsics.fx, 600.0);
        assert_eq!(c.distortion, vec![0.1, 0.01]);
        assert_eq!(c.translation, [0.0, 0.0, 1.5]);
        assert_eq!(c.rotation, [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn distortion_section_is_optional_content() {
        let no_dist = GOOD.replace("coefficients = 0.1 0.01  # k1 k2", "coefficients =");
        assert!(parse_calibration(&no_dist).unwrap().distortion.is_empty());
    }

    #[test]
    fn rejects_bad_input() {
        assert!(parse_calibration(&GOOD.replace("fx = 600", "fx = -1")).is_err());
        assert!(parse_calibration(&GOOD.replace("fx = 600\n", "")).is_err());
        assert!(
            parse_calibration(&GOOD.replace("rotation = 0 0 0 1", "rotation = 0 0 0 2")).is_err()
        );
        assert!(parse_calibration(&GOOD.replace("cx = 320", "cx = 320\nzz = 1")).is_err());
        assert!(parse_calibration("fx = 1\n").is_err());
    }
}
