// SPDX-License-Identifier: MIT OR Apache-2.0
//! Ground-truth geometry for ray queries, and the hot-swappable raycast backends.

use std::thread;

use crate::vec_add;
use crate::{Vec3, vec_dot, vec_normalize, vec_scale};

/// Result of a successful ray query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Distance along the (unit) ray direction.
    pub distance: f64,
    /// Identifier of the primitive that was hit (used for segmentation masks).
    pub object_id: u32,
    /// Unit surface normal at the hit point, facing the ray origin.
    pub normal: Vec3,
}

/// Anything that can answer ray queries. Must be `Sync` so raycasting can run on several threads.
pub trait RayScene: Sync {
    /// Nearest intersection with `origin + t * dir` for `0 < t <= max_range`. `dir` is unit length.
    fn cast(&self, origin: Vec3, dir: Vec3, max_range: f64) -> Option<Hit>;
}

/// Analytic primitives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Primitive {
    Sphere {
        center: Vec3,
        radius: f64,
        id: u32,
    },
    /// Infinite plane `dot(normal, p) = offset`, with `normal` unit length.
    Plane {
        normal: Vec3,
        offset: f64,
        id: u32,
    },
}

/// A set of analytic primitives. Queries return the nearest hit.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scene {
    pub primitives: Vec<Primitive>,
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, p: Primitive) -> &mut Self {
        self.primitives.push(p);
        self
    }
}

fn intersect(p: &Primitive, origin: Vec3, dir: Vec3, max_range: f64) -> Option<Hit> {
    match *p {
        Primitive::Sphere { center, radius, id } => {
            let oc = [
                origin[0] - center[0],
                origin[1] - center[1],
                origin[2] - center[2],
            ];
            // dir is unit, so the quadratic has a = 1.
            let b = vec_dot(oc, dir);
            let c = vec_dot(oc, oc) - radius * radius;
            let disc = b * b - c;
            if disc < 0.0 {
                return None;
            }
            let s = disc.sqrt();
            let t = if -b - s > 0.0 { -b - s } else { -b + s };
            if t <= 0.0 || t > max_range {
                return None;
            }
            let p_hit = vec_add(origin, vec_scale(dir, t));
            let n = vec_normalize([
                p_hit[0] - center[0],
                p_hit[1] - center[1],
                p_hit[2] - center[2],
            ]);
            Some(Hit {
                distance: t,
                object_id: id,
                normal: n,
            })
        }
        Primitive::Plane { normal, offset, id } => {
            let denom = vec_dot(normal, dir);
            if denom.abs() < 1e-12 {
                return None;
            }
            let t = (offset - vec_dot(normal, origin)) / denom;
            if t <= 0.0 || t > max_range {
                return None;
            }
            // Face the normal toward the ray origin.
            let n = if denom < 0.0 {
                normal
            } else {
                vec_scale(normal, -1.0)
            };
            Some(Hit {
                distance: t,
                object_id: id,
                normal: n,
            })
        }
    }
}

impl RayScene for Scene {
    fn cast(&self, origin: Vec3, dir: Vec3, max_range: f64) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut limit = max_range;
        for p in &self.primitives {
            if let Some(h) = intersect(p, origin, dir, limit) {
                limit = h.distance;
                best = Some(h);
            }
        }
        best
    }
}

/// A batch raycasting backend. Hot-swappable: anything that maps rays to hits can replace the
/// current implementation (CPU threads today; GPU compute is planned, see TODO).
pub trait LidarRaycastDriver: Send {
    /// Cast every ray in `dirs` from `origin`. The output has one entry per ray, in the same order.
    fn cast_batch(
        &self,
        scene: &dyn RayScene,
        origin: Vec3,
        dirs: &[Vec3],
        max_range: f64,
    ) -> Vec<Option<Hit>>;
}

/// Multithreaded CPU backend. Results are written by ray index, so output is identical for any
/// thread count.
#[derive(Debug, Clone, Copy)]
pub struct CpuRaycastDriver {
    threads: usize,
}

impl CpuRaycastDriver {
    /// `threads` of 0 is treated as 1.
    pub fn new(threads: usize) -> Self {
        Self {
            threads: threads.max(1),
        }
    }
}

impl Default for CpuRaycastDriver {
    fn default() -> Self {
        Self::new(thread::available_parallelism().map_or(1, |n| n.get()))
    }
}

impl LidarRaycastDriver for CpuRaycastDriver {
    fn cast_batch(
        &self,
        scene: &dyn RayScene,
        origin: Vec3,
        dirs: &[Vec3],
        max_range: f64,
    ) -> Vec<Option<Hit>> {
        let mut out = vec![None; dirs.len()];
        if dirs.is_empty() {
            return out;
        }
        let chunk = dirs.len().div_ceil(self.threads);
        thread::scope(|s| {
            for (dir_chunk, out_chunk) in dirs.chunks(chunk).zip(out.chunks_mut(chunk)) {
                s.spawn(move || {
                    for (d, o) in dir_chunk.iter().zip(out_chunk.iter_mut()) {
                        *o = scene.cast(origin, *d, max_range);
                    }
                });
            }
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_scene() -> Scene {
        let mut s = Scene::new();
        s.add(Primitive::Sphere {
            center: [10.0, 0.0, 0.0],
            radius: 1.0,
            id: 7,
        });
        s.add(Primitive::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: -2.0,
            id: 3,
        });
        s
    }

    #[test]
    fn sphere_hit_distance_and_normal() {
        let s = test_scene();
        let h = s.cast([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 100.0).unwrap();
        assert_eq!(h.object_id, 7);
        assert!((h.distance - 9.0).abs() < 1e-9);
        assert!((h.normal[0] + 1.0).abs() < 1e-9, "normal {:?}", h.normal);
    }

    #[test]
    fn plane_hit_faces_origin() {
        let s = test_scene();
        // Looking down from above the plane z=-2 toward it.
        let h = s.cast([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 100.0).unwrap();
        assert_eq!(h.object_id, 3);
        assert!((h.distance - 2.0).abs() < 1e-9);
        assert!((h.normal[2] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn max_range_is_respected() {
        let s = test_scene();
        assert!(s.cast([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 8.0).is_none());
    }

    #[test]
    fn cpu_driver_output_is_independent_of_thread_count() {
        let s = test_scene();
        let dirs: Vec<Vec3> = (0..257)
            .map(|i| {
                let a = f64::from(i) * 0.05;
                vec_normalize([a.cos(), a.sin(), -0.3])
            })
            .collect();
        let one = CpuRaycastDriver::new(1).cast_batch(&s, [0.0; 3], &dirs, 50.0);
        let four = CpuRaycastDriver::new(4).cast_batch(&s, [0.0; 3], &dirs, 50.0);
        let many = CpuRaycastDriver::new(16).cast_batch(&s, [0.0; 3], &dirs, 50.0);
        assert_eq!(one, four);
        assert_eq!(one, many);
        assert!(one.iter().any(Option::is_some));
    }
}
