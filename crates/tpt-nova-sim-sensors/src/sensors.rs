// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sensor components: LiDAR, camera, and IMU.

use std::f64::consts::{PI, TAU};

use tpt_nova_sim_time::SimRng;

use crate::scene::{LidarRaycastDriver, RayScene};
use crate::{
    Quat, SensorError, SensorNoise, Vec3, finite_positive, quat_rotate, vec_add, vec_normalize,
    vec_scale,
};

/// Identifier for a produced point cloud.
pub type PointCloudId = u64;

/// A LiDAR return set in world coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct PointCloud {
    pub id: PointCloudId,
    pub points: Vec<Vec3>,
    /// Object id of the surface each point landed on (parallel to `points`).
    pub object_ids: Vec<u32>,
}

/// Rotating multi-channel LiDAR. Rays are generated on an azimuth/elevation grid in the
/// sensor frame, rotated into the world, and cast through a hot-swappable [`LidarRaycastDriver`].
#[derive(Debug, Clone, PartialEq)]
pub struct LidarSensor {
    pub position: Vec3,
    pub orientation: Quat,
    pub scan_rate_hz: f32,
    pub max_range: f32,
    /// Azimuth step between rays, in radians.
    pub angular_resolution: f32,
    /// Number of elevation channels spanning `vertical_fov` (1 = a single horizontal ring).
    pub elevation_channels: u32,
    /// Total vertical field of view in radians, centred on the horizon.
    pub vertical_fov: f32,
    pub noise_model: SensorNoise,
    pub last_scan: Option<PointCloudId>,
}

impl LidarSensor {
    pub fn validate(&self) -> Result<(), SensorError> {
        finite_positive(f64::from(self.scan_rate_hz), "scan_rate_hz")?;
        finite_positive(f64::from(self.max_range), "max_range")?;
        finite_positive(f64::from(self.angular_resolution), "angular_resolution")?;
        if self.elevation_channels == 0 {
            return Err(SensorError::InvalidParameter("elevation_channels"));
        }
        if self.elevation_channels > 1 {
            finite_positive(f64::from(self.vertical_fov), "vertical_fov")?;
        }
        Ok(())
    }

    /// World-frame ray directions for one scan, ordered by elevation channel then azimuth.
    pub fn ray_directions(&self) -> Vec<Vec3> {
        let n_az = (TAU / f64::from(self.angular_resolution)).ceil() as usize;
        let elevations: Vec<f64> = if self.elevation_channels == 1 {
            vec![0.0]
        } else {
            let half = f64::from(self.vertical_fov) / 2.0;
            let steps = (self.elevation_channels - 1) as f64;
            (0..self.elevation_channels)
                .map(|i| -half + 2.0 * half * f64::from(i) / steps)
                .collect()
        };
        let mut dirs = Vec::with_capacity(n_az * elevations.len());
        for el in elevations {
            for k in 0..n_az {
                let az = TAU * k as f64 / n_az as f64;
                let local = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
                dirs.push(quat_rotate(self.orientation, local));
            }
        }
        dirs
    }

    /// Perform one scan. Noise is drawn in ray order, so a given seed yields the same cloud on
    /// any raycast backend.
    pub fn scan(
        &mut self,
        scene: &dyn RayScene,
        driver: &dyn LidarRaycastDriver,
        rng: &mut SimRng,
        id: PointCloudId,
    ) -> Result<PointCloud, SensorError> {
        self.validate()?;
        let dirs = self.ray_directions();
        let hits = driver.cast_batch(scene, self.position, &dirs, f64::from(self.max_range));
        let mut points = Vec::new();
        let mut object_ids = Vec::new();
        for (dir, hit) in dirs.iter().zip(hits) {
            let Some(hit) = hit else { continue };
            let Some(range) = self.noise_model.perturb_range(rng, hit.distance) else {
                continue;
            };
            points.push(vec_add(self.position, vec_scale(*dir, range)));
            object_ids.push(hit.object_id);
        }
        self.last_scan = Some(id);
        Ok(PointCloud {
            id,
            points,
            object_ids,
        })
    }
}

/// What a camera outputs per pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// Photorealistic colour. Not implemented in v0.1; requesting it returns an error.
    Rgb,
    /// 1 channel: distance along the optical ray, `f32::INFINITY` where nothing was hit.
    Depth,
    /// 1 channel: object id as `f32`, `-1.0` where nothing was hit.
    Segmentation,
    /// 3 channels: unit surface normal in world space, `[0, 0, 0]` where nothing was hit.
    Normal,
}

impl ImageFormat {
    pub fn channels(self) -> usize {
        match self {
            ImageFormat::Rgb | ImageFormat::Normal => 3,
            ImageFormat::Depth | ImageFormat::Segmentation => 1,
        }
    }
}

/// Rendered ground-truth image. `data` is row-major, top row first, `channels` values per pixel.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraFrame {
    pub width: u32,
    pub height: u32,
    pub format: ImageFormat,
    pub data: Vec<f32>,
}

/// Pinhole camera looking along the sensor's local -Z axis.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraSensor {
    pub position: Vec3,
    pub orientation: Quat,
    /// Vertical field of view in radians.
    pub fov: f32,
    /// `(width, height)` in pixels.
    pub resolution: (u32, u32),
    pub output_format: ImageFormat,
}

impl CameraSensor {
    pub fn validate(&self) -> Result<(), SensorError> {
        finite_positive(f64::from(self.fov), "fov")?;
        if self.fov >= PI as f32 {
            return Err(SensorError::InvalidParameter("fov"));
        }
        if self.resolution.0 == 0 || self.resolution.1 == 0 {
            return Err(SensorError::InvalidParameter("resolution"));
        }
        Ok(())
    }

    /// Render ground truth through `driver`.
    pub fn render(
        &self,
        scene: &dyn RayScene,
        driver: &dyn LidarRaycastDriver,
    ) -> Result<CameraFrame, SensorError> {
        self.validate()?;
        if self.output_format == ImageFormat::Rgb {
            return Err(SensorError::UnsupportedFormat(ImageFormat::Rgb));
        }
        let (w, h) = self.resolution;
        let tan_v = (f64::from(self.fov) / 2.0).tan();
        let tan_h = tan_v * f64::from(w) / f64::from(h);

        let mut dirs = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            let v = (1.0 - 2.0 * (f64::from(y) + 0.5) / f64::from(h)) * tan_v;
            for x in 0..w {
                let u = (2.0 * (f64::from(x) + 0.5) / f64::from(w) - 1.0) * tan_h;
                dirs.push(quat_rotate(self.orientation, vec_normalize([u, v, -1.0])));
            }
        }

        let hits = driver.cast_batch(scene, self.position, &dirs, f64::MAX);
        let c = self.output_format.channels();
        let mut data = Vec::with_capacity(hits.len() * c);
        for hit in hits {
            match (self.output_format, hit) {
                (ImageFormat::Depth, Some(h)) => data.push(h.distance as f32),
                (ImageFormat::Depth, None) => data.push(f32::INFINITY),
                (ImageFormat::Segmentation, Some(h)) => data.push(h.object_id as f32),
                (ImageFormat::Segmentation, None) => data.push(-1.0),
                (ImageFormat::Normal, Some(h)) => data.extend(h.normal.iter().map(|&n| n as f32)),
                (ImageFormat::Normal, None) => data.extend([0.0f32; 3]),
                (ImageFormat::Rgb, _) => unreachable!("rejected above"),
            }
        }
        Ok(CameraFrame {
            width: w,
            height: h,
            format: self.output_format,
            data,
        })
    }
}

/// One IMU sample: specific force and angular rate in the sensor frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ImuReading {
    pub accel: Vec3,
    pub gyro: Vec3,
}

/// Inertial measurement unit with white noise and a bias random walk (drift).
#[derive(Debug, Clone, PartialEq)]
pub struct ImuSensor {
    pub position: Vec3,
    pub orientation: Quat,
    /// White-noise standard deviation per axis, m/s^2.
    pub accel_noise: Vec3,
    /// White-noise standard deviation per axis, rad/s.
    pub gyro_noise: Vec3,
    /// Bias random-walk strength per axis, per sqrt(second): accel in m/s^2, gyro in rad/s.
    pub drift_walk: Vec3,
    pub accel_bias: Vec3,
    pub gyro_bias: Vec3,
    pub last_reading: ImuReading,
}

impl ImuSensor {
    pub fn new(position: Vec3, orientation: Quat) -> Self {
        Self {
            position,
            orientation,
            accel_noise: [0.0; 3],
            gyro_noise: [0.0; 3],
            drift_walk: [0.0; 3],
            accel_bias: [0.0; 3],
            gyro_bias: [0.0; 3],
            last_reading: ImuReading::default(),
        }
    }

    /// Produce a reading from true sensor-frame values over `dt_s` seconds since the last sample.
    pub fn sample(
        &mut self,
        rng: &mut SimRng,
        true_accel: Vec3,
        true_gyro: Vec3,
        dt_s: f64,
    ) -> ImuReading {
        let sqrt_dt = dt_s.max(0.0).sqrt();
        let mut accel = [0.0; 3];
        let mut gyro = [0.0; 3];
        for i in 0..3 {
            self.accel_bias[i] += self.drift_walk[i] * sqrt_dt * rng.next_gaussian();
            self.gyro_bias[i] += self.drift_walk[i] * sqrt_dt * rng.next_gaussian();
            accel[i] =
                true_accel[i] + self.accel_bias[i] + self.accel_noise[i] * rng.next_gaussian();
            gyro[i] = true_gyro[i] + self.gyro_bias[i] + self.gyro_noise[i] * rng.next_gaussian();
        }
        self.last_reading = ImuReading { accel, gyro };
        self.last_reading
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{CpuRaycastDriver, Primitive, Scene};

    fn sphere_scene() -> Scene {
        let mut s = Scene::new();
        s.add(Primitive::Sphere {
            center: [20.0, 0.0, 0.0],
            radius: 2.0,
            id: 42,
        });
        s
    }

    fn lidar(noise: SensorNoise) -> LidarSensor {
        LidarSensor {
            position: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
            scan_rate_hz: 10.0,
            max_range: 100.0,
            angular_resolution: 0.01,
            elevation_channels: 16,
            vertical_fov: 0.5,
            noise_model: noise,
            last_scan: None,
        }
    }

    #[test]
    fn lidar_points_lie_on_surface() {
        let scene = sphere_scene();
        let mut l = lidar(SensorNoise::None);
        let cloud = l
            .scan(&scene, &CpuRaycastDriver::new(2), &mut SimRng::new(1), 9)
            .unwrap();
        assert!(!cloud.points.is_empty());
        assert_eq!(l.last_scan, Some(9));
        for (p, id) in cloud.points.iter().zip(&cloud.object_ids) {
            assert_eq!(*id, 42);
            let d = ((p[0] - 20.0).powi(2) + p[1].powi(2) + p[2].powi(2)).sqrt();
            assert!((d - 2.0).abs() < 1e-6, "point off surface: {d}");
        }
    }

    #[test]
    fn lidar_scan_is_reproducible_across_backends() {
        let scene = sphere_scene();
        let noise = SensorNoise::Gaussian { stddev: 0.01 };
        let mut a = lidar(noise);
        let mut b = lidar(noise);
        let ca = a
            .scan(&scene, &CpuRaycastDriver::new(1), &mut SimRng::new(5), 1)
            .unwrap();
        // Hot-swap the raycast backend to a different thread count between scans.
        let cb = b
            .scan(&scene, &CpuRaycastDriver::new(8), &mut SimRng::new(5), 1)
            .unwrap();
        assert_eq!(ca, cb);
    }

    #[test]
    fn lidar_validation_rejects_bad_parameters() {
        let mut l = lidar(SensorNoise::None);
        l.max_range = 0.0;
        assert!(l.validate().is_err());
    }

    #[test]
    fn camera_depth_at_centre_pixel() {
        let scene = sphere_scene();
        let cam = CameraSensor {
            position: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
            fov: 0.5,
            resolution: (3, 3),
            output_format: ImageFormat::Depth,
        };
        // The camera looks along -Z, so rotate it to look along +X: -Z -> +X is a -90 deg turn about Y.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let cam = CameraSensor {
            orientation: [0.0, -s, 0.0, s],
            ..cam
        };
        let frame = cam.render(&scene, &CpuRaycastDriver::new(1)).unwrap();
        assert_eq!(frame.data.len(), 9);
        let centre = frame.data[4];
        assert!((centre - 18.0).abs() < 1e-3, "centre depth {centre}");
    }

    #[test]
    fn camera_segmentation_and_normal_formats() {
        let scene = sphere_scene();
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let base = CameraSensor {
            position: [0.0; 3],
            orientation: [0.0, -s, 0.0, s],
            fov: 0.5,
            resolution: (2, 2),
            output_format: ImageFormat::Segmentation,
        };
        let base = CameraSensor {
            resolution: (3, 3),
            ..base
        };
        let seg = base.render(&scene, &CpuRaycastDriver::new(1)).unwrap();
        assert_eq!(seg.data.len(), 9);
        assert_eq!(seg.data[4], 42.0, "centre pixel hits the sphere");
        assert_eq!(seg.data[0], -1.0, "corner pixel misses");
        let nrm = CameraSensor {
            output_format: ImageFormat::Normal,
            ..base
        }
        .render(&scene, &CpuRaycastDriver::new(1))
        .unwrap();
        assert_eq!(nrm.data.len(), 9 * 3);
        // Centre pixel normal points back toward the camera, i.e. -X.
        let centre = &nrm.data[12..15];
        assert!((centre[0] + 1.0).abs() < 1e-5, "normal {centre:?}");
    }

    #[test]
    fn camera_rgb_is_explicitly_unsupported() {
        let cam = CameraSensor {
            position: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
            fov: 0.5,
            resolution: (2, 2),
            output_format: ImageFormat::Rgb,
        };
        let r = cam.render(&Scene::new(), &CpuRaycastDriver::new(1));
        assert_eq!(r, Err(SensorError::UnsupportedFormat(ImageFormat::Rgb)));
    }

    #[test]
    fn imu_bias_drifts_like_a_random_walk() {
        // Variance of the bias after T seconds should be about walk^2 * T.
        let walk = 0.01;
        let trials = 2000;
        let steps = 100; // 1 s at 100 Hz
        let mut var_acc = 0.0;
        for t in 0..trials {
            let mut imu = ImuSensor::new([0.0; 3], [0.0, 0.0, 0.0, 1.0]);
            imu.drift_walk = [walk, walk, walk];
            let mut rng = SimRng::new(10_000 + t);
            for _ in 0..steps {
                imu.sample(&mut rng, [0.0; 3], [0.0; 3], 0.01);
            }
            var_acc += imu.accel_bias[0] * imu.accel_bias[0];
        }
        let var = var_acc / trials as f64;
        let expected = walk * walk * 1.0;
        assert!(
            (var / expected - 1.0).abs() < 0.15,
            "var {var}, expected {expected}"
        );
    }

    #[test]
    fn imu_noiseless_reads_truth() {
        let mut imu = ImuSensor::new([0.0; 3], [0.0, 0.0, 0.0, 1.0]);
        let r = imu.sample(
            &mut SimRng::new(0),
            [0.0, 0.0, 9.81],
            [0.1, 0.0, 0.0],
            0.001,
        );
        assert_eq!(r.accel, [0.0, 0.0, 9.81]);
        assert_eq!(r.gyro, [0.1, 0.0, 0.0]);
        assert_eq!(imu.last_reading, r);
    }
}

/// Mean Earth radius used for the local tangent-plane conversion, in metres.
const EARTH_RADIUS_M: f64 = 6_378_137.0;

/// A GNSS fix in geodetic coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpsFix {
    pub latitude_deg: f64,
    pub longitude_deg: f64,
    pub altitude_m: f64,
}

/// GNSS receiver. Converts a true east-north-up position into a noisy geodetic fix using an
/// equirectangular approximation around the origin. Accurate to a few metres over tens of km.
#[derive(Debug, Clone, PartialEq)]
pub struct GpsSensor {
    pub origin_latitude_deg: f64,
    pub origin_longitude_deg: f64,
    pub origin_altitude_m: f64,
    pub horizontal_stddev_m: f64,
    pub vertical_stddev_m: f64,
    pub last_fix: Option<GpsFix>,
}

impl GpsSensor {
    pub fn new(
        origin_latitude_deg: f64,
        origin_longitude_deg: f64,
        origin_altitude_m: f64,
    ) -> Self {
        Self {
            origin_latitude_deg,
            origin_longitude_deg,
            origin_altitude_m,
            horizontal_stddev_m: 0.0,
            vertical_stddev_m: 0.0,
            last_fix: None,
        }
    }

    /// Sample at an east-north-up position relative to the origin.
    pub fn sample(&mut self, rng: &mut SimRng, enu: Vec3) -> GpsFix {
        let east = enu[0] + self.horizontal_stddev_m * rng.next_gaussian();
        let north = enu[1] + self.horizontal_stddev_m * rng.next_gaussian();
        let up = enu[2] + self.vertical_stddev_m * rng.next_gaussian();
        let lat0 = self.origin_latitude_deg.to_radians();
        let fix = GpsFix {
            latitude_deg: self.origin_latitude_deg + (north / EARTH_RADIUS_M).to_degrees(),
            longitude_deg: self.origin_longitude_deg
                + (east / (EARTH_RADIUS_M * lat0.cos())).to_degrees(),
            altitude_m: self.origin_altitude_m + up,
        };
        self.last_fix = Some(fix);
        fix
    }
}

/// One radar detection in the sensor frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadarDetection {
    pub range_m: f64,
    /// Azimuth from the sensor's forward axis, radians, positive to the left.
    pub azimuth_rad: f64,
    /// Elevation above the horizontal plane, radians.
    pub elevation_rad: f64,
    pub object_id: u32,
}

/// Forward-looking radar. Casts a grid of beams across its field of view and reports
/// range and angles for each return. Doppler velocity is not modelled yet.
#[derive(Debug, Clone, PartialEq)]
pub struct RadarSensor {
    pub position: Vec3,
    pub orientation: Quat,
    pub max_range: f64,
    /// Horizontal and vertical field of view, radians.
    pub fov: [f64; 2],
    /// Angular spacing between beams, radians.
    pub beam_spacing: f64,
    pub range_stddev: f64,
    pub noise_model: SensorNoise,
}

impl RadarSensor {
    pub fn validate(&self) -> Result<(), SensorError> {
        finite_positive(self.max_range, "max_range")?;
        finite_positive(self.fov[0], "fov_h")?;
        finite_positive(self.fov[1], "fov_v")?;
        finite_positive(self.beam_spacing, "beam_spacing")?;
        if self.range_stddev < 0.0 || !self.range_stddev.is_finite() {
            return Err(SensorError::InvalidParameter("range_stddev"));
        }
        Ok(())
    }

    /// Beam directions in the world frame with their (azimuth, elevation) in the sensor frame.
    fn beams(&self) -> Vec<(Vec3, f64, f64)> {
        let n_h = (self.fov[0] / self.beam_spacing).floor() as usize + 1;
        let n_v = (self.fov[1] / self.beam_spacing).floor() as usize + 1;
        let mut out = Vec::with_capacity(n_h * n_v);
        for j in 0..n_v {
            let el = -self.fov[1] / 2.0 + j as f64 * self.beam_spacing;
            for i in 0..n_h {
                let az = -self.fov[0] / 2.0 + i as f64 * self.beam_spacing;
                // Sensor frame: forward is +X, left is +Y, up is +Z.
                let local = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
                out.push((quat_rotate(self.orientation, local), az, el));
            }
        }
        out
    }

    /// Run one radar measurement.
    pub fn detect(
        &self,
        scene: &dyn RayScene,
        driver: &dyn LidarRaycastDriver,
        rng: &mut SimRng,
    ) -> Result<Vec<RadarDetection>, SensorError> {
        self.validate()?;
        let beams = self.beams();
        let dirs: Vec<Vec3> = beams.iter().map(|b| b.0).collect();
        let hits = driver.cast_batch(scene, self.position, &dirs, self.max_range);
        let mut out = Vec::new();
        for ((_, az, el), hit) in beams.iter().zip(hits) {
            let Some(hit) = hit else { continue };
            let Some(range) = self.noise_model.perturb_range(rng, hit.distance) else {
                continue;
            };
            let range = range + self.range_stddev * rng.next_gaussian();
            if range <= 0.0 || range > self.max_range {
                continue;
            }
            out.push(RadarDetection {
                range_m: range,
                azimuth_rad: *az,
                elevation_rad: *el,
                object_id: hit.object_id,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod gps_radar_tests {
    use super::*;
    use crate::scene::{CpuRaycastDriver, Primitive, Scene};

    #[test]
    fn gps_fix_round_trips_a_known_offset() {
        let mut gps = GpsSensor::new(47.0, 8.0, 400.0);
        let fix = gps.sample(&mut SimRng::new(0), [1000.0, 2000.0, 5.0]);
        // 2000 m north is about 0.01797 degrees of latitude.
        assert!((fix.latitude_deg - (47.0 + 2000.0 / 111_195.0)).abs() < 1e-4);
        assert!(fix.longitude_deg > 8.0);
        assert!((fix.altitude_m - 405.0).abs() < 1e-12);
        assert_eq!(gps.last_fix, Some(fix));
    }

    #[test]
    fn gps_noise_has_requested_spread() {
        let mut gps = GpsSensor::new(0.0, 0.0, 0.0);
        gps.horizontal_stddev_m = 3.0;
        let mut rng = SimRng::new(4);
        let n = 5000;
        let easts: Vec<f64> = (0..n)
            .map(|_| gps.sample(&mut rng, [0.0; 3]).longitude_deg)
            .collect();
        let mean = easts.iter().sum::<f64>() / n as f64;
        let sd = (easts.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
        let sd_m = sd * EARTH_RADIUS_M.to_radians();
        assert!((sd_m - 3.0).abs() < 0.15, "stddev {sd_m} m");
    }

    #[test]
    fn radar_detects_target_straight_ahead() {
        let mut scene = Scene::new();
        scene.add(Primitive::Sphere {
            center: [30.0, 0.0, 0.0],
            radius: 1.0,
            id: 9,
        });
        let radar = RadarSensor {
            position: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
            max_range: 100.0,
            fov: [0.4, 0.4],
            beam_spacing: 0.01,
            range_stddev: 0.0,
            noise_model: SensorNoise::None,
        };
        let dets = radar
            .detect(&scene, &CpuRaycastDriver::new(2), &mut SimRng::new(1))
            .unwrap();
        assert!(!dets.is_empty());
        let off_axis = |d: &RadarDetection| d.azimuth_rad.hypot(d.elevation_rad);
        let best = dets
            .iter()
            .min_by(|a, b| off_axis(a).total_cmp(&off_axis(b)))
            .unwrap();
        assert_eq!(best.object_id, 9);
        // Beams are off-axis by up to half a degree, so the slant range is slightly over 29 m.
        assert!((best.range_m - 29.0).abs() < 0.05, "range {}", best.range_m);
        assert!(off_axis(best) < 0.011);
    }

    #[test]
    fn radar_rejects_bad_parameters() {
        let radar = RadarSensor {
            position: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
            max_range: 0.0,
            fov: [0.4, 0.4],
            beam_spacing: 0.01,
            range_stddev: 0.0,
            noise_model: SensorNoise::None,
        };
        assert!(radar.validate().is_err());
    }
}
