use std::{
    sync::mpsc::{Receiver, Sender, TryRecvError, channel},
    thread,
    time::{Duration, Instant},
};

use glam::{Mat3, Vec3};
use rapier3d::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use tessera_dom::{
    CFrame, Change, ClassId, Cursor, Dom, InstanceId, Scope, Shape, Slot, Source, Variant, WEDGE_POINTS,
    part, workspace,
};

const STUDS_PER_METER: f32 = 1.0 / 0.28;
const DENSITY: f32 = 0.7;
const FRICTION: f32 = 0.5;

struct Entry {
    body: Option<RigidBodyHandle>,
    collider: ColliderHandle,
}

pub struct Physics {
    /// none while the worker has it
    world: Option<Box<PhysicsWorld>>,
    to_worker: Sender<Box<PhysicsWorld>>,
    from_worker: Receiver<(Box<PhysicsWorld>, Duration)>,
    last_step: Duration,
    parts: FxHashMap<InstanceId, Entry>,
    awake: FxHashSet<InstanceId>,
    cursor: Cursor,
}

impl Default for Physics {
    fn default() -> Self {
        Self::new()
    }
}

impl Physics {
    pub fn new() -> Self {
        let mut world = Box::new(PhysicsWorld::new());
        world.integration_parameters.length_unit = STUDS_PER_METER;
        let (to_worker, jobs) = channel::<Box<PhysicsWorld>>();
        let (done, from_worker) = channel();
        //
        thread::Builder::new()
            .name("physics".into())
            .spawn(move || {
                for mut world in jobs {
                    let start = Instant::now();
                    world.step();
                    if done.send((world, start.elapsed())).is_err() {
                        break;
                    }
                }
            })
            .expect("couldn't start physics thread");
        Self {
            world: Some(world),
            to_worker,
            from_worker,
            last_step: Duration::ZERO,
            parts: FxHashMap::default(),
            awake: FxHashSet::default(),
            cursor: Cursor::default(),
        }
    }

    pub fn last_step(&self) -> Duration {
        self.last_step
    }

    pub fn busy(&self) -> bool {
        self.world.is_none()
    }

    fn world(&mut self) -> &mut PhysicsWorld {
        self.world.as_mut().expect("physics is busy, finish the step first")
    }

    /// how far we read the change log
    pub fn cursor(&self) -> Cursor {
        self.cursor
    }

    /// how many parts we simulate, anchored ones too
    pub fn len(&self) -> usize {
        self.parts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    pub fn awake(&self) -> usize {
        self.awake.len()
    }

    /// does a whole step right here and waits for it
    pub fn step(&mut self, dom: &mut Dom, dt: f32) {
        self.start(dom, dt);
        self.finish(dom, true);
    }

    pub fn start(&mut self, dom: &Dom, dt: f32) {
        self.sync(dom);
        self.world().integration_parameters.dt = dt;
        let world = self.world.take().expect("sync just used it");
        self.to_worker.send(world).expect("the physics thread died");
    }

    pub fn finish(&mut self, dom: &mut Dom, wait: bool) -> bool {
        if !self.busy() {
            return true;
        }
        let done = if wait {
            self.from_worker.recv().ok()
        } else {
            match self.from_worker.try_recv() {
                Ok(done) => Some(done),
                Err(TryRecvError::Empty) => return false,
                Err(TryRecvError::Disconnected) => None,
            }
        };
        let (world, took) = done.expect("the physics thread died");
        self.world = Some(world);
        self.last_step = took;
        self.write_back(dom);
        true
    }

    fn sync(&mut self, dom: &Dom) {
        let ws = dom.service(ClassId::Workspace);
        self.world().gravity = Vec3::NEG_Y * dom.prop(ws, workspace::GRAVITY).number() as f32;
        for change in dom.changes_since(self.cursor) {
            match *change {
                Change::Moved { id, to: Scope::Workspace, .. } => self.insert(dom, id),
                Change::Moved { id, from: Scope::Workspace, .. } => self.remove(id),
                Change::Moved { .. } | Change::Prop { source: Source::Physics, .. } => {}
                Change::Prop { id, slot, .. } => self.update(dom, id, slot),
            }
        }
        self.cursor = dom.end();
    }

    fn insert(&mut self, dom: &Dom, id: InstanceId) {
        let Some(inst) = dom.get(id) else { return };
        if !inst.class().is_a(ClassId::BasePart) || self.parts.contains_key(&id) {
            return;
        }
        let place = pose(dom.prop(id, part::CFRAME).cframe());
        let collider = ColliderBuilder::new(collider_shape(dom, id))
            .collision_groups(groups(dom, id))
            .density(DENSITY)
            .friction(FRICTION);
        let entry = if dom.prop(id, part::ANCHORED).bool() {
            Entry { body: None, collider: self.world().insert_collider(collider.position(place), None) }
        } else {
            let body = RigidBodyBuilder::dynamic()
                .pose(place)
                .linvel(dom.prop(id, part::LINEAR_VELOCITY).vector3())
                .angvel(dom.prop(id, part::ANGULAR_VELOCITY).vector3())
                .user_data(id.to_bits() as u128);
            let (body, collider) = self.world().insert(body, collider);
            Entry { body: Some(body), collider }
        };
        self.parts.insert(id, entry);
    }

    fn remove(&mut self, id: InstanceId) {
        if let Some(e) = self.parts.remove(&id) {
            self.wake_touching(e.collider);
            match e.body {
                Some(body) => drop(self.world().remove_body(body)),
                None => drop(self.world().remove_collider(e.collider)),
            }
            self.awake.remove(&id);
        }
    }

    fn update(&mut self, dom: &Dom, id: InstanceId, slot: Slot) {
        let (Some(e), Some(_)) = (self.parts.get(&id), dom.get(id)) else { return };
        let (body, collider) = (e.body, e.collider);
        match slot {
            part::CFRAME => {
                self.wake_touching(collider);
                let place = pose(dom.prop(id, part::CFRAME).cframe());
                match body {
                    Some(b) => self.world().bodies[b].set_position(place, true),
                    None => self.world().colliders[collider].set_position(place),
                }
            }
            part::LINEAR_VELOCITY => {
                if let Some(b) = body {
                    let v = dom.prop(id, part::LINEAR_VELOCITY).vector3();
                    self.world().bodies[b].set_linvel(v, true);
                }
            }
            part::ANGULAR_VELOCITY => {
                if let Some(b) = body {
                    let v = dom.prop(id, part::ANGULAR_VELOCITY).vector3();
                    self.world().bodies[b].set_angvel(v, true);
                }
            }
            part::ANCHORED => {
                if body.is_none() != dom.prop(id, part::ANCHORED).bool() {
                    self.remove(id);
                    self.insert(dom, id);
                }
            }
            part::SIZE | part::SHAPE => {
                self.wake_touching(collider);
                self.world().colliders[collider].set_shape(collider_shape(dom, id));
                self.wake(body);
            }
            part::CAN_COLLIDE => {
                self.wake_touching(collider);
                self.world().colliders[collider].set_collision_groups(groups(dom, id));
                self.wake(body);
            }
            _ => {}
        }
    }

    fn wake(&mut self, body: Option<RigidBodyHandle>) {
        if let Some(b) = body {
            self.world().wake_up(b, true);
        }
    }

    fn wake_touching(&mut self, collider: ColliderHandle) {
        let world = self.world();
        let touching: Vec<_> = world
            .narrow_phase
            .contact_pairs_with(collider)
            .map(|p| if p.collider1 == collider { p.collider2 } else { p.collider1 })
            .filter_map(|c| world.colliders.get(c)?.parent())
            .collect();
        for b in touching {
            world.wake_up(b, true);
        }
    }

    fn write_back(&mut self, dom: &mut Dom) {
        let floor = {
            let ws = dom.service(ClassId::Workspace);
            dom.prop(ws, workspace::FALLEN_PARTS_DESTROY_HEIGHT).number() as f32
        };
        let mut awake = FxHashSet::with_capacity_and_hasher(self.awake.len(), Default::default());
        let mut fallen = vec![];
        let world = self.world.as_ref().expect("finish just put it back");
        for handle in world.islands.active_bodies() {
            let body = &world.bodies[handle];
            let id = InstanceId::from_bits(body.user_data as u64);
            if dom.get(id).is_none() {
                continue;
            }
            let p = body.position();
            if !p.translation.is_finite() || !p.rotation.is_finite() {
                continue;
            }
            awake.insert(id);
            let cf = CFrame { pos: p.translation, rot: Mat3::from_quat(p.rotation) };
            dom.set_prop(id, part::CFRAME, Variant::CFrame(cf), Source::Physics);
            dom.set_prop(id, part::LINEAR_VELOCITY, Variant::Vector3(body.linvel()), Source::Physics);
            dom.set_prop(id, part::ANGULAR_VELOCITY, Variant::Vector3(body.angvel()), Source::Physics);
            if cf.pos.y < floor {
                fallen.push(id);
            }
        }
        // just fell asleep, make sure scripts see a speed of zero
        for id in self.awake.difference(&awake) {
            for slot in [part::LINEAR_VELOCITY, part::ANGULAR_VELOCITY] {
                dom.set_prop(*id, slot, Variant::Vector3(Vec3::ZERO), Source::Physics);
            }
        }
        self.awake = awake;
        for id in fallen {
            // cant really fail, only services and the camera say no
            let _ = dom.destroy(id);
        }
    }
}

fn pose(cf: CFrame) -> Pose {
    Pose::from_parts(cf.pos, cf.quat())
}

fn groups(dom: &Dom, id: InstanceId) -> InteractionGroups {
    if dom.prop(id, part::CAN_COLLIDE).bool() { InteractionGroups::all() } else { InteractionGroups::none() }
}

fn collider_shape(dom: &Dom, id: InstanceId) -> SharedShape {
    let shape = match dom[id].class_id() {
        ClassId::Part => Shape::from_item(dom.prop(id, part::SHAPE).enum_item()),
        _ => Shape::Block,
    };
    let size = shape.fit(dom.prop(id, part::SIZE).vector3());
    let half = size * 0.5;
    let block = || SharedShape::cuboid(half.x, half.y, half.z);
    match shape {
        Shape::Block => block(),
        Shape::Ball => SharedShape::ball(half.x),
        Shape::Cylinder => cylinder_hull(half).unwrap_or_else(block),
        Shape::Wedge => SharedShape::convex_hull(&WEDGE_POINTS.map(|p| p * size)).unwrap_or_else(block),
    }
}

// 32 / 10 | 14.8 --> 15s
fn cylinder_hull(half: Vec3) -> Option<SharedShape> {
    const SIDES: usize = 32;
    let points: Vec<Vec3> = (0..SIDES)
        .flat_map(|i| {
            let a = (i as f32 + 0.5) / SIDES as f32 * std::f32::consts::TAU;
            [-half.x, half.x].map(|x| Vec3::new(x, a.cos() * half.y, a.sin() * half.y))
        })
        .collect();
    SharedShape::convex_hull(&points)
}

#[cfg(test)]
mod tests {
    use tessera_dom::{EnumItem, enums};

    use super::*;

    const DT: f32 = 1.0 / 60.0;

    // y = 0
    struct World {
        dom: Dom,
        physics: Physics,
    }

    impl World {
        fn new() -> Self {
            let mut w = Self { dom: Dom::new(), physics: Physics::new() };
            let floor = w.part(Vec3::new(0.0, -5.0, 0.0), Vec3::new(400.0, 10.0, 400.0));
            w.set(floor, part::ANCHORED, Variant::Bool(true));
            w
        }

        fn part(&mut self, pos: Vec3, size: Vec3) -> InstanceId {
            let id = self.dom.create(ClassId::Part);
            self.set(id, part::SIZE, Variant::Vector3(size));
            self.set(id, part::CFRAME, Variant::CFrame(CFrame::from_pos(pos)));
            let ws = self.dom.service(ClassId::Workspace);
            self.dom.set_parent(id, Some(ws)).unwrap();
            id
        }

        fn set(&mut self, id: InstanceId, slot: Slot, v: Variant) {
            self.dom.set_prop(id, slot, v, Source::Script);
        }

        fn shape(&mut self, id: InstanceId, name: &str) {
            let item: EnumItem = enums::PART_TYPE.item(name).unwrap();
            self.set(id, part::SHAPE, Variant::Enum(item));
        }

        fn run(&mut self, seconds: f32) {
            for _ in 0..(seconds / DT) as usize {
                self.physics.step(&mut self.dom, DT);
            }
        }

        fn pos(&self, id: InstanceId) -> Vec3 {
            self.dom.prop(id, part::CFRAME).cframe().pos
        }
    }

    #[test]
    fn every_shape_falls_and_rests_at_the_right_height() {
        let mut w = World::new();
        let size = Vec3::new(4.0, 2.0, 2.0);
        let ids: Vec<_> = ["Block", "Ball", "Cylinder", "Wedge"]
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let id = w.part(Vec3::new(i as f32 * 10.0, 8.0, 0.0), size);
                w.shape(id, name);
                (id, *name)
            })
            .collect();
        w.run(5.0);
        for (id, name) in ids {
            let y = w.pos(id).y;
            assert!((y - 1.0).abs() < 0.1, "{name} stopped at y={y}, expected 1");
        }
        assert_eq!(w.physics.awake(), 0, "everything should be asleep");
    }

    #[test]
    fn rolling_does_not_create_energy() {
        for name in ["Ball", "Cylinder"] {
            let mut w = World::new();
            let id = w.part(Vec3::new(0.0, 1.0, 0.0), Vec3::new(4.0, 2.0, 2.0));
            w.shape(id, name);
            w.set(id, part::LINEAR_VELOCITY, Variant::Vector3(Vec3::Z * 10.0));
            w.set(id, part::ANGULAR_VELOCITY, Variant::Vector3(Vec3::X * 10.0));
            for s in 1..=15 {
                w.run(1.0);
                let v = w.dom.prop(id, part::LINEAR_VELOCITY).vector3().length();
                assert!(v < 10.5, "{name} is at {v} studs/s after {s}s");
            }
        }
    }

    #[test]
    fn free_fall_follows_gravity() {
        let mut w = World::new();
        let id = w.part(Vec3::new(0.0, 200.0, 0.0), Vec3::ONE);
        w.run(1.0);
        let fell = 200.0 - w.pos(id).y;
        assert!((fell - 98.1).abs() < 3.0, "fell {fell} studs in 1s");
        let v = w.dom.prop(id, part::LINEAR_VELOCITY).vector3().y;
        assert!((v + 196.2).abs() < 4.0, "speed {v}");
    }

    #[test]
    fn anchored_stays_put_and_falls_once_released() {
        let mut w = World::new();
        let id = w.part(Vec3::new(0.0, 20.0, 0.0), Vec3::ONE);
        w.set(id, part::ANCHORED, Variant::Bool(true));
        w.run(1.0);
        assert_eq!(w.pos(id).y, 20.0);
        w.set(id, part::ANCHORED, Variant::Bool(false));
        w.run(3.0);
        assert!((w.pos(id).y - 0.5).abs() < 0.1, "{}", w.pos(id));
    }

    #[test]
    fn sleeping_brick_wakes_when_its_support_changes() {
        type Edit = fn(&mut World, InstanceId);
        let edits: [(&str, Edit); 4] = [
            ("move", |w, p| {
                w.set(p, part::CFRAME, Variant::CFrame(CFrame::from_pos(Vec3::new(100.0, 10.0, 0.0))))
            }),
            ("destroy", |w, p| w.dom.destroy(p).unwrap()),
            ("CanCollide", |w, p| w.set(p, part::CAN_COLLIDE, Variant::Bool(false))),
            ("shrink", |w, p| w.set(p, part::SIZE, Variant::Vector3(Vec3::splat(0.05)))),
        ];
        for (name, edit) in edits {
            let mut w = World::new();
            let platform = w.part(Vec3::new(0.0, 10.0, 0.0), Vec3::new(10.0, 1.0, 10.0));
            w.set(platform, part::ANCHORED, Variant::Bool(true));
            let block = w.part(Vec3::new(2.0, 12.0, 2.0), Vec3::splat(2.0));
            w.run(4.0);
            assert_eq!(w.physics.awake(), 0, "{name}: the brick should be asleep");
            assert!((w.pos(block).y - 11.5).abs() < 0.1, "{name}: {}", w.pos(block));
            assert_eq!(w.dom.prop(block, part::LINEAR_VELOCITY).vector3(), Vec3::ZERO);
            edit(&mut w, platform);
            w.run(4.0);
            assert!((w.pos(block).y - 1.0).abs() < 0.1, "{name}: stopped at {}", w.pos(block));
        }
    }

    #[test]
    fn anchored_parts_push_things_when_a_script_moves_them() {
        let mut w = World::new();
        let brick = w.part(Vec3::new(0.0, 1.0, 0.0), Vec3::splat(2.0));
        let wall = w.part(Vec3::new(6.0, 2.0, 0.0), Vec3::new(2.0, 4.0, 4.0));
        w.set(wall, part::ANCHORED, Variant::Bool(true));
        w.run(3.0);
        assert_eq!(w.physics.awake(), 0, "should be asleep before the wall shows up");
        for i in 0..60 {
            let x = 6.0 - i as f32 * 0.1;
            w.set(wall, part::CFRAME, Variant::CFrame(CFrame::from_pos(Vec3::new(x, 2.0, 0.0))));
            w.physics.step(&mut w.dom, DT);
        }
        w.run(0.5);
        let x = w.pos(brick).x;
        assert!(x < -1.8, "the wall went through it, brick is at x={x}");
        assert!((w.pos(wall).x - 0.1).abs() < 1e-3, "physics moved an anchored part");
    }

    #[test]
    fn anchoring_in_midair_freezes_it() {
        let mut w = World::new();
        let id = w.part(Vec3::new(0.0, 50.0, 0.0), Vec3::splat(2.0));
        w.run(0.5);
        w.set(id, part::ANCHORED, Variant::Bool(true));
        let y = w.pos(id).y;
        w.run(1.0);
        assert_eq!(w.pos(id).y, y);
        assert_eq!((w.physics.awake(), w.physics.len()), (0, 2));
        w.set(id, part::ANCHORED, Variant::Bool(false));
        w.run(3.0);
        assert!((w.pos(id).y - 1.0).abs() < 0.1, "didn't fall after letting go");
    }

    #[test]
    fn falling_out_of_the_world_destroys_it() {
        let mut w = World::new();
        let id = w.part(Vec3::new(1000.0, 0.0, 0.0), Vec3::ONE);
        w.run(4.0);
        assert!(w.dom.get(id).is_none());
        assert_eq!(w.physics.len(), 1, "just the floor");
    }

    #[test]
    fn scripts_can_push_and_teleport() {
        let mut w = World::new();
        let ws = w.dom.service(ClassId::Workspace);
        w.set(ws, workspace::GRAVITY, Variant::Number(0.0));
        let id = w.part(Vec3::new(0.0, 50.0, 0.0), Vec3::ONE);
        w.run(0.1);
        w.set(id, part::LINEAR_VELOCITY, Variant::Vector3(Vec3::X * 10.0));
        w.run(1.0);
        assert!((w.pos(id).x - 10.0).abs() < 0.5, "{}", w.pos(id));
        w.set(id, part::CFRAME, Variant::CFrame(CFrame::from_pos(Vec3::new(0.0, 80.0, 0.0))));
        w.run(0.5);
        assert!(w.pos(id).abs_diff_eq(Vec3::new(5.0, 80.0, 0.0), 0.5), "{}", w.pos(id));
    }
}
