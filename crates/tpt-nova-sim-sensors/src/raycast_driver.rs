// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hot-swappable lidar raycast backends on `tpt-nova-drivers`.
//!
//! A raycast backend is a [`tpt_nova_drivers::Driver`] bound to the [`LidarRayRequest`]
//! component. Backends are registered in a [`DriverRegistry`] and one version is active at a
//! time. Activation is atomic: the next [`DriverRegistry::snapshot`] sees the new backend, and a
//! snapshot taken earlier keeps the backend it started with. Output does not depend on which
//! backend ran, because every backend answers the same rays in the same order.
//!
//! GPU compute is not part of this module. The planned GPU backend was dropped (see TODO), and
//! any future GPU implementation plugs in as another [`LidarRaycastDriver`] wrapped in
//! [`RaycastBackend`].

use tpt_nova_drivers::{
    CapabilitySet, Driver, DriverContext, DriverError, DriverId, DriverRegistry, DriverVersion,
};
use tpt_nova_ecs::{Component, ComponentTypeId, World};

use crate::{CpuRaycastDriver, Hit, LidarRaycastDriver, Scene, Vec3};

/// Rays to cast this tick, attached to the entity that owns the sensor.
#[derive(Debug, Clone, PartialEq)]
pub struct LidarRayRequest {
    pub origin: Vec3,
    /// Unit direction per ray.
    pub dirs: Vec<Vec3>,
    pub max_range: f64,
}

impl Component for LidarRayRequest {}

/// Hits for the matching [`LidarRayRequest`], one entry per ray in the same order.
#[derive(Debug, Clone, PartialEq)]
pub struct LidarRayResult {
    pub hits: Vec<Option<Hit>>,
}

impl Component for LidarRayResult {}

/// A [`LidarRaycastDriver`] exposed as a `tpt-nova-drivers` backend.
///
/// The scene is read from the world's [`Scene`] resource, so the driver itself holds no
/// geometry and can be swapped without moving state.
pub struct RaycastBackend<B> {
    id: DriverId,
    version: DriverVersion,
    backend: B,
}

impl<B: LidarRaycastDriver> RaycastBackend<B> {
    pub fn new(name: &str, version: DriverVersion, backend: B) -> Result<Self, DriverError> {
        Ok(Self {
            id: DriverId::new(name)?,
            version,
            backend,
        })
    }
}

impl<B: LidarRaycastDriver + Sync + 'static> Driver for RaycastBackend<B> {
    fn id(&self) -> DriverId {
        self.id.clone()
    }

    fn version(&self) -> DriverVersion {
        self.version
    }

    fn component(&self) -> ComponentTypeId {
        ComponentTypeId::of::<LidarRayRequest>()
    }

    fn requested_capabilities(&self) -> CapabilitySet {
        CapabilitySet::empty()
    }

    fn update(&self, _ctx: &DriverContext, world: &mut World) -> Result<(), DriverError> {
        // Copy the requests out first so the world can be mutated once the scene borrow ends.
        let requests: Vec<_> = world
            .query_1::<LidarRayRequest>()
            .into_iter()
            .map(|(entity, req)| (entity, req.clone()))
            .collect();

        let results: Vec<_> = {
            let scene = world
                .resource::<Scene>()
                .ok_or_else(|| DriverError::Failed("world has no Scene resource".into()))?;
            requests
                .into_iter()
                .map(|(entity, req)| {
                    let hits = self
                        .backend
                        .cast_batch(scene, req.origin, &req.dirs, req.max_range);
                    (entity, LidarRayResult { hits })
                })
                .collect()
        };

        for (entity, result) in results {
            world.add_component(entity, result);
        }
        Ok(())
    }
}

/// Register the built-in CPU backends. Both produce identical output, so they can be swapped
/// mid-run.
pub fn register_cpu_backends(registry: &DriverRegistry) -> Result<(), DriverError> {
    let threaded = RaycastBackend::new(
        "lidar-raycast-cpu",
        DriverVersion::new(1, 0, 0),
        CpuRaycastDriver::default(),
    )?;
    let single = RaycastBackend::new(
        "lidar-raycast-cpu-single",
        DriverVersion::new(1, 1, 0),
        CpuRaycastDriver::new(1),
    )?;
    registry
        .register(std::sync::Arc::new(threaded))
        .map_err(|e| DriverError::Failed(e.to_string()))?;
    registry
        .register(std::sync::Arc::new(single))
        .map_err(|e| DriverError::Failed(e.to_string()))?;
    Ok(())
}

/// Run the active raycast backend over every [`LidarRayRequest`] in `world`. Writes one
/// [`LidarRayResult`] per request. Returns the number of requests processed.
pub fn lidar_raycast_system(
    world: &mut World,
    registry: &DriverRegistry,
    tick: u64,
    dt: f32,
) -> Result<usize, DriverError> {
    let driver = registry
        .active(ComponentTypeId::of::<LidarRayRequest>())
        .ok_or_else(|| DriverError::Failed("no active lidar raycast driver".into()))?;
    let count = world.query_1::<LidarRayRequest>().len();
    let ctx = DriverContext::new(tick, dt, CapabilitySet::empty());
    driver.update(&ctx, world)?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Primitive, vec_normalize};
    use std::sync::Arc;

    fn scene() -> Scene {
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

    fn request() -> LidarRayRequest {
        let dirs = (0..257)
            .map(|i| {
                let a = f64::from(i) * 0.05;
                vec_normalize([a.cos(), a.sin(), -0.3])
            })
            .collect();
        LidarRayRequest {
            origin: [0.0; 3],
            dirs,
            max_range: 50.0,
        }
    }

    /// A world with a scene and one lidar entity, plus a registry with both CPU backends.
    fn setup() -> (World, DriverRegistry, tpt_nova_ecs::Entity) {
        let mut world = World::new();
        world.add_resource(scene());
        let lidar = world.spawn();
        world.add_component(lidar, request());
        let registry = DriverRegistry::new();
        register_cpu_backends(&registry).unwrap();
        let v1 = DriverVersion::new(1, 0, 0);
        registry
            .activate(ComponentTypeId::of::<LidarRayRequest>(), v1)
            .unwrap();
        (world, registry, lidar)
    }

    fn hits(world: &World, lidar: tpt_nova_ecs::Entity) -> Vec<Option<Hit>> {
        world
            .get_component::<LidarRayResult>(lidar)
            .expect("result written")
            .hits
            .clone()
    }

    #[test]
    fn hot_swap_mid_run_keeps_output_identical() {
        let (mut world, registry, lidar) = setup();
        let component = ComponentTypeId::of::<LidarRayRequest>();
        let mut baseline = None;
        for tick in 0..6u64 {
            if tick == 3 {
                registry
                    .activate(component, DriverVersion::new(1, 1, 0))
                    .unwrap();
            }
            let n = lidar_raycast_system(&mut world, &registry, tick, 0.01).unwrap();
            assert_eq!(n, 1);
            let h = hits(&world, lidar);
            match &baseline {
                None => baseline = Some(h),
                Some(b) => assert_eq!(&h, b, "tick {tick} changed after swap"),
            }
        }
        assert_eq!(
            registry.snapshot().active_version(component),
            Some(DriverVersion::new(1, 1, 0))
        );
        assert!(baseline.unwrap().iter().any(Option::is_some));
    }

    #[test]
    fn snapshot_taken_before_swap_keeps_old_backend() {
        let (_world, registry, _lidar) = setup();
        let component = ComponentTypeId::of::<LidarRayRequest>();
        let before = registry.snapshot();
        registry
            .activate(component, DriverVersion::new(1, 1, 0))
            .unwrap();
        assert_eq!(
            before.active_version(component),
            Some(DriverVersion::new(1, 0, 0))
        );
        assert_eq!(
            registry.snapshot().active_version(component),
            Some(DriverVersion::new(1, 1, 0))
        );
    }

    #[test]
    fn system_without_active_driver_is_an_error_not_a_crash() {
        let mut world = World::new();
        world.add_resource(scene());
        let lidar = world.spawn();
        world.add_component(lidar, request());
        let registry = DriverRegistry::new();
        register_cpu_backends(&registry).unwrap();
        assert!(lidar_raycast_system(&mut world, &registry, 0, 0.01).is_err());
        assert!(world.get_component::<LidarRayResult>(lidar).is_none());
    }

    #[test]
    fn missing_scene_is_an_error() {
        let mut world = World::new();
        let lidar = world.spawn();
        world.add_component(lidar, request());
        let registry = DriverRegistry::new();
        register_cpu_backends(&registry).unwrap();
        registry
            .activate(
                ComponentTypeId::of::<LidarRayRequest>(),
                DriverVersion::new(1, 0, 0),
            )
            .unwrap();
        assert!(lidar_raycast_system(&mut world, &registry, 0, 0.01).is_err());
    }

    #[test]
    fn rollback_restores_previous_backend_and_results_match() {
        let (mut world, registry, lidar) = setup();
        let component = ComponentTypeId::of::<LidarRayRequest>();
        lidar_raycast_system(&mut world, &registry, 0, 0.01).unwrap();
        let first = hits(&world, lidar);
        registry
            .activate(component, DriverVersion::new(1, 1, 0))
            .unwrap();
        registry.rollback(component).unwrap();
        assert_eq!(
            registry.snapshot().active_version(component),
            Some(DriverVersion::new(1, 0, 0))
        );
        lidar_raycast_system(&mut world, &registry, 1, 0.01).unwrap();
        assert_eq!(hits(&world, lidar), first);
    }

    #[test]
    fn backend_wrapper_is_a_registry_handle() {
        let b = RaycastBackend::new(
            "probe",
            DriverVersion::new(0, 1, 0),
            CpuRaycastDriver::new(2),
        )
        .unwrap();
        let handle: Arc<dyn Driver> = Arc::new(b);
        assert_eq!(handle.component(), ComponentTypeId::of::<LidarRayRequest>());
        assert!(
            RaycastBackend::new("  ", DriverVersion::default(), CpuRaycastDriver::new(1)).is_err()
        );
    }
}
