mod walker;

use std::{
    sync::{
        Mutex,
        mpsc::{Receiver, RecvTimeoutError, Sender, channel},
    },
    thread,
    time::{Duration, Instant},
};

use glam::{Mat3, Vec3};
use rapier3d::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use tessera_dom::{
    CFrame, Change, ClassId, Cursor, Dom, InstanceId, Scope, Shape, Slot, Source, Variant, WEDGE_POINTS,
    part, role, workspace,
};

use walker::Walker;
pub use walker::{Footing, Motion, STAND};

const STUDS_PER_METER: f32 = 1.0 / 0.28;
const DENSITY: f32 = 0.7;
const FRICTION: f32 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Touch {
    pub a: InstanceId,
    pub b: InstanceId,
    pub started: bool,
}

pub struct Hit {
    pub id: InstanceId,
    pub position: Vec3,
    pub normal: Vec3,
    pub distance: f32,
}

const FEELER: u128 = 1 << 64;
const SOLID: u128 = 1 << 65;

fn id_of(collider: &Collider) -> InstanceId {
    InstanceId::from_bits(collider.user_data as u64)
}

#[derive(Default)]
struct Touches(Mutex<Vec<RawTouch>>);

struct RawTouch {
    colliders: [ColliderHandle; 2],
    ids: [Option<InstanceId>; 2],
    started: bool,
}

impl EventHandler for Touches {
    fn handle_collision_event(
        &self,
        _: &RigidBodySet,
        colliders: &ColliderSet,
        event: CollisionEvent,
        _: Option<&ContactPair>,
    ) {
        let handles = [event.collider1(), event.collider2()];
        let found = handles.map(|h| colliders.get(h));
        if found.iter().flatten().any(|c| c.user_data & SOLID != 0) {
            return;
        }
        let ids = found.map(|c| c.map(id_of));
        self.0.lock().unwrap().push(RawTouch { colliders: handles, ids, started: event.started() });
    }

    fn handle_contact_force_event(
        &self,
        _: Real,
        _: &RigidBodySet,
        _: &ColliderSet,
        _: &ContactPair,
        _: Real,
    ) {
    }

    fn handle_soft_body_tear_event(&self, _: &SoftBodySet, _: &SoftBodyTearEvent) {}
}

struct Done {
    world: Box<PhysicsWorld>,
    touches: Vec<RawTouch>,
    took: Duration,
}

struct Entry {
    body: Option<RigidBodyHandle>,
    collider: ColliderHandle,
}

pub struct Physics {
    /// none while the worker has it
    world: Option<Box<PhysicsWorld>>,
    to_worker: Sender<Box<PhysicsWorld>>,
    from_worker: Receiver<Done>,
    stepping: bool,
    last_step: Duration,
    parts: FxHashMap<InstanceId, Entry>,
    awake: FxHashSet<InstanceId>,
    walkers: FxHashMap<InstanceId, Walker>,
    moved: FxHashMap<ColliderHandle, (Pose, Pose)>,
    touches: Vec<Touch>,
    removed: FxHashMap<ColliderHandle, InstanceId>,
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
        thread::Builder::new()
            .name("physics".into())
            .spawn(move || {
                for mut world in jobs {
                    let start = Instant::now();
                    let touches = Touches::default();
                    world.step_with_events(&(), &touches);
                    let touches = touches.0.into_inner().unwrap();
                    if done.send(Done { world, touches, took: start.elapsed() }).is_err() {
                        break;
                    }
                }
            })
            .expect("couldn't start the physics thread");
        Self {
            world: Some(world),
            to_worker,
            from_worker,
            stepping: false,
            last_step: Duration::ZERO,
            parts: FxHashMap::default(),
            awake: FxHashSet::default(),
            walkers: FxHashMap::default(),
            moved: FxHashMap::default(),
            touches: vec![],
            removed: FxHashMap::default(),
            cursor: Cursor::default(),
        }
    }

    pub fn last_step(&self) -> Duration {
        self.last_step
    }

    /// true between start and finish
    pub fn busy(&self) -> bool {
        self.stepping
    }

    pub fn drive(&mut self, root: InstanceId, motion: Motion) {
        if let Some(w) = self.walkers.get_mut(&root) {
            w.motion = motion;
        }
    }

    pub fn footing(&self, root: InstanceId) -> Option<Footing> {
        self.walkers.get(&root).map(|w| w.footing)
    }

    pub fn take_touches(&mut self) -> Vec<Touch> {
        std::mem::take(&mut self.touches)
    }

    pub fn raycast(&mut self, from: Vec3, ray: Vec3, keep: &dyn Fn(InstanceId) -> bool) -> Option<Hit> {
        if self.world.is_none() {
            let done = self.from_worker.recv().expect("the physics thread died");
            self.take_back(done);
        }
        let length = ray.length();
        let direction = ray.try_normalize()?;
        let wanted = |_: ColliderHandle, c: &Collider| c.user_data & FEELER == 0 && keep(id_of(c));
        let filter = QueryFilter::new().predicate(&wanted);
        let world = self.world.as_ref().expect("we just waited for it");
        let ray = Ray::new(from, direction);
        let (collider, hit) = world.cast_ray_and_get_normal(&ray, length, true, filter)?;
        Some(Hit {
            id: id_of(&world.colliders[collider]),
            position: ray.point_at(hit.time_of_impact),
            normal: hit.normal,
            distance: hit.time_of_impact,
        })
    }

    fn take_back(&mut self, done: Done) {
        self.world = Some(done.world);
        self.last_step = done.took;
        for t in done.touches {
            let who = |i: usize| t.ids[i].or_else(|| self.removed.get(&t.colliders[i]).copied());
            if let (Some(a), Some(b)) = (who(0), who(1)) {
                self.touches.push(Touch { a, b, started: t.started });
            }
        }
        self.removed.clear();
    }

    fn world(&mut self) -> &mut PhysicsWorld {
        self.world.as_mut().expect("physics is busy, finish the step first")
    }

    pub fn cursor(&self) -> Cursor {
        self.cursor
    }

    /// how many parts we simulate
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
        self.finish(dom, Duration::MAX);
    }

    pub fn start(&mut self, dom: &Dom, dt: f32) {
        self.sync(dom);
        self.walk(dom, dt);
        self.moved.clear();
        self.world().integration_parameters.dt = dt;
        self.stepping = true;
        let world = self.world.take().expect("sync just used it");
        self.to_worker.send(world).expect("the physics thread died");
    }

    pub fn finish(&mut self, dom: &mut Dom, wait: Duration) -> bool {
        if !self.stepping {
            return true;
        }
        if self.world.is_none() {
            let done = match self.from_worker.recv_timeout(wait) {
                Ok(done) => Some(done),
                Err(RecvTimeoutError::Timeout) => return false,
                Err(RecvTimeoutError::Disconnected) => None,
            };
            self.take_back(done.expect("the physics thread died"));
        }
        self.stepping = false;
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
        let role = dom.prop(id, part::ROLE).number();
        if role == role::LIMB {
            return;
        }
        let place = pose(dom.prop(id, part::CFRAME).cframe());
        let data = id.to_bits() as u128;
        if role == role::ROOT {
            let body = walker::body()
                .pose(place)
                .linvel(dom.prop(id, part::LINEAR_VELOCITY).vector3())
                .user_data(data);
            let solid = walker::solid().density(DENSITY).user_data(data | SOLID);
            let (body, collider) = self.world().insert(body, solid);
            let feeler = walker::feeler().user_data(data | FEELER);
            let feeler = self.world().insert_collider(feeler, Some(body));
            self.parts.insert(id, Entry { body: Some(body), collider });
            self.walkers.insert(id, Walker::new(feeler));
            return;
        }
        let collider = ColliderBuilder::new(collider_shape(dom, id))
            .sensor(!dom.prop(id, part::CAN_COLLIDE).bool())
            .active_events(events(dom, id))
            .user_data(data)
            .density(DENSITY)
            .friction(FRICTION);
        let entry = if dom.prop(id, part::ANCHORED).bool() {
            Entry { body: None, collider: self.world().insert_collider(collider.position(place), None) }
        } else {
            let body = RigidBodyBuilder::dynamic()
                .pose(place)
                .linvel(dom.prop(id, part::LINEAR_VELOCITY).vector3())
                .angvel(dom.prop(id, part::ANGULAR_VELOCITY).vector3())
                .user_data(data);
            let (body, collider) = self.world().insert(body, collider);
            Entry { body: Some(body), collider }
        };
        self.parts.insert(id, entry);
    }

    fn remove(&mut self, id: InstanceId) {
        if let Some(w) = self.walkers.remove(&id) {
            self.removed.insert(w.feeler, id);
        }
        if let Some(e) = self.parts.remove(&id) {
            self.removed.insert(e.collider, id);
            self.wake_touching(e.collider);
            match e.body {
                Some(body) => drop(self.world().remove_body(body)),
                None => drop(self.world().remove_collider(e.collider)),
            }
            self.awake.remove(&id);
        }
    }

    fn update(&mut self, dom: &Dom, id: InstanceId, slot: Slot) {
        if slot == part::ROLE {
            // limbs arent in here at all so this can go both ways
            self.remove(id);
            if dom.get(id).is_some_and(|i| i.scope() == Scope::Workspace) {
                self.insert(dom, id);
            }
            return;
        }
        let (Some(e), Some(_)) = (self.parts.get(&id), dom.get(id)) else { return };
        let (body, collider) = (e.body, e.collider);
        match slot {
            part::CFRAME => {
                self.wake_touching(collider);
                let place = pose(dom.prop(id, part::CFRAME).cframe());
                match body {
                    Some(b) => self.world().bodies[b].set_position(place, true),
                    None => {
                        let old = *self.world().colliders[collider].position();
                        self.moved.entry(collider).or_insert((old, place)).1 = place;
                        self.world().colliders[collider].set_position(place);
                    }
                }
            }
            part::LINEAR_VELOCITY => {
                if let Some(b) = body {
                    let v = dom.prop(id, part::LINEAR_VELOCITY).vector3();
                    self.world().bodies[b].set_linvel(v, true);
                    if let Some(w) = self.walkers.get_mut(&id).filter(|_| v.y > 1.0) {
                        w.lift = 0.15;
                    }
                }
            }
            part::ANGULAR_VELOCITY => {
                if let Some(b) = body {
                    let v = dom.prop(id, part::ANGULAR_VELOCITY).vector3();
                    self.world().bodies[b].set_angvel(v, true);
                }
            }
            part::ANCHORED if !self.walkers.contains_key(&id) => {
                if body.is_none() != dom.prop(id, part::ANCHORED).bool() {
                    self.remove(id);
                    self.insert(dom, id);
                }
            }
            part::SIZE | part::SHAPE if !self.walkers.contains_key(&id) => {
                self.wake_touching(collider);
                self.world().colliders[collider].set_shape(collider_shape(dom, id));
                self.wake(body);
            }
            part::CAN_COLLIDE => {
                self.wake_touching(collider);
                self.world().colliders[collider].set_sensor(!dom.prop(id, part::CAN_COLLIDE).bool());
                self.wake(body);
            }
            part::LISTENS => self.world().colliders[collider].set_active_events(events(dom, id)),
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
        // a script wrote these while we were busy, so it wins
        let newer: FxHashSet<(InstanceId, Slot)> = dom
            .changes_since(self.cursor)
            .iter()
            .filter_map(|c| match *c {
                Change::Prop { id, slot, source: Source::Script | Source::Engine } => Some((id, slot)),
                _ => None,
            })
            .collect();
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
            for (slot, v) in [
                (part::CFRAME, Variant::CFrame(cf)),
                (part::LINEAR_VELOCITY, Variant::Vector3(body.linvel())),
                (part::ANGULAR_VELOCITY, Variant::Vector3(body.angvel())),
            ] {
                if newer.is_empty() || !newer.contains(&(id, slot)) {
                    dom.set_prop(id, slot, v, Source::Physics);
                }
            }
            if cf.pos.y < floor {
                fallen.push(id);
            }
        }
        // make sure scripts see a speed of zero
        for id in self.awake.difference(&awake) {
            for slot in [part::LINEAR_VELOCITY, part::ANGULAR_VELOCITY] {
                if dom.get(*id).is_none() || newer.contains(&(*id, slot)) {
                    continue;
                }
                dom.set_prop(*id, slot, Variant::Vector3(Vec3::ZERO), Source::Physics);
            }
        }
        self.awake = awake;
        for id in fallen {
            let _ = dom.destroy(id);
        }
    }
}

fn pose(cf: CFrame) -> Pose {
    Pose::from_parts(cf.pos, cf.quat())
}

fn events(dom: &Dom, id: InstanceId) -> ActiveEvents {
    if dom.prop(id, part::LISTENS).bool() { ActiveEvents::COLLISION_EVENTS } else { ActiveEvents::empty() }
}

fn collider_shape(dom: &Dom, id: InstanceId) -> SharedShape {
    let shape = dom.shape(id);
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

    fn character(w: &mut World, feet: Vec3) -> InstanceId {
        let id = w.part(feet + Vec3::Y * STAND, Vec3::new(2.0, 2.0, 1.0));
        w.set(id, part::ROLE, Variant::Number(role::ROOT));
        id
    }

    fn go(w: &mut World, id: InstanceId, seconds: f32, motion: Motion) {
        for _ in 0..(seconds / DT) as usize {
            w.physics.drive(id, motion);
            w.physics.step(&mut w.dom, DT);
        }
    }

    fn anchored(w: &mut World, pos: Vec3, size: Vec3) -> InstanceId {
        let id = w.part(pos, size);
        w.set(id, part::ANCHORED, Variant::Bool(true));
        id
    }

    const RIGHT: Motion =
        Motion { walk: Vec3::new(16.0, 0.0, 0.0), jump: None, facing: Some(-std::f32::consts::FRAC_PI_2) };

    #[test]
    fn characters_stand_walk_and_stop() {
        let mut w = World::new();
        let id = character(&mut w, Vec3::new(0.0, 4.0, 0.0));
        go(&mut w, id, 1.0, Motion::default());
        assert!((w.pos(id).y - STAND).abs() < 0.02, "standing at {}", w.pos(id));
        go(&mut w, id, 1.0, RIGHT);
        let x = w.pos(id).x;
        assert!((14.5..16.5).contains(&x), "walked {x} studs in 1s");
        let look = w.dom.prop(id, part::CFRAME).cframe().look_vector();
        assert!(look.x > 0.99, "should look where it walks, looks at {look}");
        go(&mut w, id, 0.5, Motion::default());
        assert!(w.pos(id).x - x < 1.0, "slid {} studs", w.pos(id).x - x);
    }

    #[test]
    fn jumps_go_as_high_as_asked() {
        let mut w = World::new();
        let id = character(&mut w, Vec3::ZERO);
        go(&mut w, id, 0.3, Motion::default());
        let jump = Motion { jump: Some((2.0f32 * 196.2 * 7.2).sqrt()), ..Motion::default() };
        go(&mut w, id, DT * 1.5, jump);
        let mut top = 0.0f32;
        for _ in 0..40 {
            go(&mut w, id, DT * 1.5, Motion::default());
            top = top.max(w.pos(id).y - STAND);
        }
        assert!((top - 7.2).abs() < 0.6, "jumped {top} studs");
        go(&mut w, id, 0.5, Motion::default());
        assert!(w.physics.footing(id).unwrap().grounded);
    }

    #[test]
    fn walks_up_steps_and_ramps_but_not_walls() {
        let mut w = World::new();
        for i in 0..4 {
            let h = (i + 1) as f32 * 0.9;
            anchored(&mut w, Vec3::new(6.0 + i as f32 * 3.0, h / 2.0, 0.0), Vec3::new(3.0, h, 8.0));
        }
        let id = character(&mut w, Vec3::ZERO);
        go(&mut w, id, 1.0, RIGHT);
        let p = w.pos(id);
        assert!((p.y - STAND - 3.6).abs() < 0.1 && p.x > 13.0, "stuck on the stairs at {p}");

        let mut w = World::new();
        let ramp = anchored(&mut w, Vec3::new(10.0, 2.0, 0.0), Vec3::new(8.0, 4.0, 12.0));
        w.shape(ramp, "Wedge");
        let turn = CFrame {
            pos: Vec3::new(10.0, 2.0, 0.0),
            ..CFrame::angles(0.0, std::f32::consts::FRAC_PI_2, 0.0)
        };
        w.set(ramp, part::CFRAME, Variant::CFrame(turn));
        let id = character(&mut w, Vec3::ZERO);
        go(&mut w, id, 0.62, RIGHT);
        let p = w.pos(id);
        let expected = STAND + (p.x - 4.0) / 3.0;
        assert!((p.y - expected).abs() < 0.3, "at {p}, the ramp says {expected}");

        let mut w = World::new();
        anchored(&mut w, Vec3::new(8.0, 3.0, 0.0), Vec3::new(2.0, 6.0, 20.0));
        let id = character(&mut w, Vec3::ZERO);
        go(&mut w, id, 1.5, RIGHT);
        let p = w.pos(id);
        assert!(p.x < 6.3 && (p.y - STAND).abs() < 0.1, "went through the wall to {p}");
    }

    #[test]
    fn platforms_and_conveyors_carry_you() {
        let mut w = World::new();
        let lift = anchored(&mut w, Vec3::new(0.0, 20.0, 0.0), Vec3::new(8.0, 1.0, 8.0));
        let id = character(&mut w, Vec3::new(1.0, 20.5, 1.0));
        go(&mut w, id, 0.3, Motion::default());
        for i in 1..=120 {
            let t = i as f32 * DT;
            let at = Vec3::new((t * 2.0).sin() * 12.0, 20.0 + t * 4.0, 0.0);
            w.set(lift, part::CFRAME, Variant::CFrame(CFrame::from_pos(at)));
            go(&mut w, id, DT * 1.5, Motion::default());
            let off = w.pos(id) - at - Vec3::new(1.0, 0.5 + STAND, 1.0);
            assert!(off.length() < 0.35, "slipped {off} after {t}s");
        }

        let mut w = World::new();
        let belt = anchored(&mut w, Vec3::new(0.0, 0.5, 0.0), Vec3::new(100.0, 1.0, 8.0));
        w.set(belt, part::LINEAR_VELOCITY, Variant::Vector3(Vec3::X * 10.0));
        let id = character(&mut w, Vec3::Y);
        go(&mut w, id, 1.0, Motion::default());
        assert!((w.pos(id).x - 10.0).abs() < 1.0, "the belt moved us {}", w.pos(id).x);
    }

    #[test]
    fn touching_works_for_walls_floors_and_ghosts() {
        let mut w = World::new();
        let ghost = anchored(&mut w, Vec3::new(4.0, 0.1, 0.0), Vec3::new(1.0, 0.2, 8.0));
        w.set(ghost, part::CAN_COLLIDE, Variant::Bool(false));
        let wall = anchored(&mut w, Vec3::new(10.0, 3.0, 0.0), Vec3::new(1.0, 6.0, 8.0));
        let id = character(&mut w, Vec3::ZERO);
        go(&mut w, id, 0.1, Motion::default());
        w.physics.take_touches();
        go(&mut w, id, 1.0, RIGHT);
        let touches = w.physics.take_touches();
        let met =
            |other, started| touches.iter().any(|t| (t.a == other || t.b == other) && t.started == started);
        assert!(met(ghost, true) && met(ghost, false), "walked over the ghost: {touches:?}");
        assert!(met(wall, true) && !met(wall, false), "{touches:?}");
        assert!(w.pos(id).x > 7.5, "the ghost blocked us at {}", w.pos(id));
    }

    #[test]
    fn bricks_only_report_touches_when_someone_listens() {
        let mut w = World::new();
        let pad = anchored(&mut w, Vec3::new(0.0, 0.5, 0.0), Vec3::new(4.0, 1.0, 4.0));
        let brick = w.part(Vec3::new(0.0, 6.0, 0.0), Vec3::ONE);
        w.run(1.0);
        assert!(w.physics.take_touches().is_empty());
        w.set(pad, part::LISTENS, Variant::Bool(true));
        w.set(brick, part::CFRAME, Variant::CFrame(CFrame::from_pos(Vec3::new(0.0, 6.0, 0.0))));
        w.run(1.0);
        let touches = w.physics.take_touches();
        assert!(touches.iter().any(|t| t.started && (t.a == brick || t.b == brick)), "{touches:?}");
    }

    #[test]
    fn scripts_can_launch_a_character() {
        let mut w = World::new();
        let id = character(&mut w, Vec3::ZERO);
        go(&mut w, id, 0.3, Motion::default());
        w.set(id, part::LINEAR_VELOCITY, Variant::Vector3(Vec3::Y * 100.0));
        go(&mut w, id, 0.4, Motion::default());
        assert!(w.pos(id).y > 20.0, "only got to {}", w.pos(id));
    }

    #[test]
    fn writes_made_during_a_step_survive_it() {
        let mut w = World::new();
        let id = w.part(Vec3::new(0.0, 50.0, 0.0), Vec3::ONE);
        w.run(0.1);
        w.physics.start(&w.dom, DT);
        w.set(id, part::CFRAME, Variant::CFrame(CFrame::from_pos(Vec3::new(30.0, 80.0, 0.0))));
        w.physics.finish(&mut w.dom, Duration::MAX);
        assert_eq!(w.pos(id).x, 30.0);
        w.run(0.1);
        assert!(w.pos(id).x == 30.0 && w.pos(id).y > 75.0, "it snapped back to {}", w.pos(id));
    }

    #[test]
    fn rays_find_the_first_thing_we_want() {
        let mut w = World::new();
        let near = anchored(&mut w, Vec3::new(5.0, 3.0, 0.0), Vec3::splat(2.0));
        let far = anchored(&mut w, Vec3::new(15.0, 3.0, 0.0), Vec3::splat(2.0));
        w.run(0.1);
        let (from, ray) = (Vec3::new(0.0, 3.0, 0.0), Vec3::X * 100.0);
        let hit = w.physics.raycast(from, ray, &|_| true).unwrap();
        assert!(hit.id == near && (hit.distance - 4.0).abs() < 1e-3 && hit.normal.x < -0.99);
        // works in the middle of a step too
        w.physics.start(&w.dom, DT);
        assert_eq!(w.physics.raycast(from, ray, &|id| id != near).unwrap().id, far);
        assert!(w.physics.raycast(from, Vec3::Y * 100.0, &|_| true).is_none());
        assert!(w.physics.finish(&mut w.dom, Duration::ZERO), "the step is already back");
    }

    #[test]
    fn touching_ends_when_one_side_goes_away() {
        let mut w = World::new();
        let zone = anchored(&mut w, Vec3::new(0.0, 3.0, 0.0), Vec3::splat(4.0));
        w.set(zone, part::CAN_COLLIDE, Variant::Bool(false));
        let id = character(&mut w, Vec3::ZERO);
        go(&mut w, id, 0.2, Motion::default());
        let started = w.physics.take_touches();
        assert_eq!(started.iter().filter(|t| t.started && (t.a == zone || t.b == zone)).count(), 1);
        w.set(id, part::ROLE, Variant::Number(role::LIMB));
        w.run(0.1);
        let ended = w.physics.take_touches();
        assert!(ended.iter().any(|t| !t.started && (t.a == zone || t.b == zone)), "{ended:?}");
    }

    #[test]
    fn anchored_characters_freeze() {
        let mut w = World::new();
        let id = character(&mut w, Vec3::Y * 20.0);
        w.set(id, part::ANCHORED, Variant::Bool(true));
        go(&mut w, id, 1.0, RIGHT);
        assert!(w.pos(id).abs_diff_eq(Vec3::Y * (20.0 + STAND), 1e-3), "moved to {}", w.pos(id));
        w.set(id, part::ANCHORED, Variant::Bool(false));
        go(&mut w, id, 1.0, Motion::default());
        assert!(w.pos(id).y < 10.0);
    }
}
