// SPDX-License-Identifier: MIT OR Apache-2.0
//! Synthetic sensor models (spec §4.2).
//!
//! Sensors query a [`Scene`] of analytic geometry (or any [`RayScene`]) for ground truth and
//! then apply configurable noise. They never simulate physics themselves. Sampling is driven by
//! simulation ticks through [`RateClock`], never by wall-clock time.

pub mod raycast_driver;
mod scene;
mod sensors;

pub use raycast_driver::{
    LidarRayRequest, LidarRayResult, RaycastBackend, lidar_raycast_system, register_cpu_backends,
};
pub use scene::{CpuRaycastDriver, Hit, LidarRaycastDriver, Primitive, RayScene, Scene};
pub use sensors::{
    CameraFrame, CameraSensor, GpsFix, GpsSensor, ImageFormat, ImuReading, ImuSensor, LidarSensor,
    PointCloud, PointCloudId, RadarDetection, RadarSensor,
};

pub use tpt_nova_sim_time::RateClock;
use tpt_nova_sim_time::SimRng;

/// 3-vector `[x, y, z]`.
pub type Vec3 = [f64; 3];
/// Quaternion `[x, y, z, w]`.
pub type Quat = [f64; 4];

/// Errors from sensor configuration and sampling.
#[derive(Debug, Clone, PartialEq)]
pub enum SensorError {
    /// A rate, range, or resolution must be finite and positive.
    InvalidParameter(&'static str),
    /// The requested output format is outside v0.1 scope (e.g. photorealistic RGB).
    UnsupportedFormat(ImageFormat),
}

impl std::fmt::Display for SensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SensorError::InvalidParameter(p) => write!(f, "invalid sensor parameter: {p}"),
            SensorError::UnsupportedFormat(fmt) => {
                write!(
                    f,
                    "output format {fmt:?} is not supported in v0.1 (geometric ground truth only)"
                )
            }
        }
    }
}

impl std::error::Error for SensorError {}

pub(crate) fn finite_positive(v: f64, name: &'static str) -> Result<f64, SensorError> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(SensorError::InvalidParameter(name))
    }
}

/// Rotate `v` by unit quaternion `q = [x, y, z, w]`.
pub fn quat_rotate(q: Quat, v: Vec3) -> Vec3 {
    let [qx, qy, qz, qw] = q;
    // t = 2 * cross(q.xyz, v); v' = v + w*t + cross(q.xyz, t)
    let t = [
        2.0 * (qy * v[2] - qz * v[1]),
        2.0 * (qz * v[0] - qx * v[2]),
        2.0 * (qx * v[1] - qy * v[0]),
    ];
    [
        v[0] + qw * t[0] + (qy * t[2] - qz * t[1]),
        v[1] + qw * t[1] + (qz * t[0] - qx * t[2]),
        v[2] + qw * t[2] + (qx * t[1] - qy * t[0]),
    ]
}

pub fn vec_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn vec_scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn vec_dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn vec_norm(a: Vec3) -> f64 {
    vec_dot(a, a).sqrt()
}

pub fn vec_normalize(a: Vec3) -> Vec3 {
    let n = vec_norm(a);
    if n > 0.0 { vec_scale(a, 1.0 / n) } else { a }
}

/// Sensor poll system: returns whether `clock`'s sensor should sample on `tick`.
pub fn sensor_poll_system(clock: &RateClock, tick: u64) -> bool {
    clock.fires_at(tick)
}

/// Measurement noise applied to ranges and similar scalar readings. Swap variants at runtime to
/// hot-swap the degradation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SensorNoise {
    /// Perfect measurements.
    None,
    /// Additive Gaussian noise on range with the given standard deviation (metres).
    Gaussian { stddev: f64 },
    /// Weather degradation. Rain adds range jitter; fog causes returns to drop out with a
    /// probability that grows with range relative to the visibility distance.
    Weather {
        base_stddev: f64,
        rain_mm_per_h: f64,
        fog_visibility_m: f64,
    },
}

impl SensorNoise {
    /// Apply the noise model to a true range. Returns `None` when the return is lost.
    pub fn perturb_range(&self, rng: &mut SimRng, range: f64) -> Option<f64> {
        match *self {
            SensorNoise::None => Some(range),
            SensorNoise::Gaussian { stddev } => {
                Some((range + stddev * rng.next_gaussian()).max(0.0))
            }
            SensorNoise::Weather {
                base_stddev,
                rain_mm_per_h,
                fog_visibility_m,
            } => {
                if fog_visibility_m > 0.0 {
                    // Beer-Lambert-style survival: probability of a return decays with range.
                    let survive = (-3.0 * range / fog_visibility_m).exp();
                    if rng.next_f64() >= survive {
                        return None;
                    }
                }
                let stddev = base_stddev + 0.002 * rain_mm_per_h.max(0.0);
                Some((range + stddev * rng.next_gaussian()).max(0.0))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn clock_produces_exact_rate_over_one_second() {
        let tick_ns = 1_000_000; // 1 kHz simulation
        for rate in [1u32, 30, 60, 100, 1000] {
            let c = RateClock::new(rate, Duration::from_nanos(tick_ns)).unwrap();
            let fires = (0..1000u64).filter(|&t| c.fires_at(t)).count();
            assert_eq!(fires, rate as usize, "rate {rate} Hz");
        }
    }

    #[test]
    fn sensor_faster_than_sim_fires_at_most_once_per_tick() {
        // A 1 kHz IMU on a 100 Hz sim samples once per tick, never more.
        let c = RateClock::new(1000, Duration::from_millis(10)).unwrap();
        assert!((0..100u64).all(|t| sensor_poll_system(&c, t)));
    }

    #[test]
    fn clock_rejects_zero() {
        assert!(RateClock::new(0, Duration::from_nanos(1)).is_err());
        assert!(RateClock::new(10, Duration::ZERO).is_err());
    }

    #[test]
    fn quat_rotation_quarter_turn_about_z() {
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let q = [0.0, 0.0, half, half]; // 90 degrees about +Z
        let r = quat_rotate(q, [1.0, 0.0, 0.0]);
        assert!(
            (r[0]).abs() < 1e-12 && (r[1] - 1.0).abs() < 1e-12 && r[2].abs() < 1e-12,
            "{r:?}"
        );
    }

    #[test]
    fn gaussian_noise_matches_stddev() {
        let noise = SensorNoise::Gaussian { stddev: 0.02 };
        let mut rng = SimRng::new(1);
        let n = 20_000;
        let samples: Vec<f64> = (0..n)
            .map(|_| noise.perturb_range(&mut rng, 10.0).unwrap())
            .collect();
        let mean = samples.iter().sum::<f64>() / n as f64;
        let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        assert!((mean - 10.0).abs() < 0.002, "mean {mean}");
        assert!((var.sqrt() - 0.02).abs() < 0.002, "stddev {}", var.sqrt());
    }

    #[test]
    fn fog_drops_far_returns_more_than_near_ones() {
        let noise = SensorNoise::Weather {
            base_stddev: 0.0,
            rain_mm_per_h: 0.0,
            fog_visibility_m: 50.0,
        };
        let mut rng = SimRng::new(2);
        let drops = |range: f64, rng: &mut SimRng| {
            (0..5000)
                .filter(|_| noise.perturb_range(rng, range).is_none())
                .count()
        };
        let near = drops(5.0, &mut rng);
        let far = drops(100.0, &mut rng);
        assert!(far > near * 2, "near {near}, far {far}");
    }

    #[test]
    fn perfect_sensor_is_exact() {
        let mut rng = SimRng::new(0);
        assert_eq!(SensorNoise::None.perturb_range(&mut rng, 3.25), Some(3.25));
    }
}
