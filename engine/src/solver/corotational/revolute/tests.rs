//! Closed forms, invariances and refusals of the revolute joint. The rotation algebra here is
//! written out again rather than taken from the solver.

use super::*;
use serde_json::{json, Value};

const E: f64 = 200_000.0; // MPa
const EI: f64 = E * 1000.0 * I;
const A: f64 = 0.01;
const I: f64 = 1e-4;
const FIXED: [bool; 6] = [true; 6];

type V3 = [f64; 3];

/// Rodrigues.
fn turned(psi: V3, v: V3) -> V3 {
    let t = dot(psi, psi).sqrt();
    if t == 0.0 {
        return v;
    }
    let k = psi.map(|c| c / t);
    let (kxv, kv) = (cross(k, v), dot(k, v));
    [0, 1, 2].map(|i| v[i] * t.cos() + kxv[i] * t.sin() + k[i] * kv * (1.0 - t.cos()))
}

fn add(a: V3, b: V3) -> V3 {
    [0, 1, 2].map(|k| a[k] + b[k])
}

fn near(a: V3, b: V3, tol: f64) {
    assert!((0..3).all(|k| (a[k] - b[k]).abs() <= tol), "{a:?} against {b:?} (tolerance {tol:e})");
}

/// Pipe A through `a`, pipe B through `b`, each leg in `n` members. The last node of A is the
/// master and the first of B the slave; the outer ends are supported.
struct Model {
    input: SolverInput3D,
    points: Vec<V3>,
    master: usize,
    last: usize,
}

fn model(a: &[V3], b: &[V3], n: usize, j: f64, end: ([bool; 6], V3), loads: impl Fn(usize, usize) -> Value) -> Model {
    let (mut nodes, mut elements) = (serde_json::Map::new(), serde_json::Map::new());
    let mut points: Vec<V3> = Vec::new();
    let mut master = 0;
    for path in [a, b] {
        points.push(path[0]);
        for leg in path.windows(2) {
            for i in 1..=n {
                let s = i as f64 / n as f64;
                points.push(if i == n { leg[1] } else { [0, 1, 2].map(|k| leg[0][k] + s * (leg[1][k] - leg[0][k])) });
                let id = points.len();
                elements.insert(id.to_string(), json!({"id": id, "type": "frame", "nodeI": id - 1, "nodeJ": id, "materialId": 1, "sectionId": 1}));
            }
        }
        if master == 0 {
            master = points.len();
        }
    }
    for (i, p) in points.iter().enumerate() {
        nodes.insert((i + 1).to_string(), json!({"id": i + 1, "x": p[0], "y": p[1], "z": p[2]}));
    }
    let last = points.len();
    let support = |node: usize, h: [bool; 6], d: V3| json!({"nodeId": node, "rx": h[0], "ry": h[1], "rz": h[2],
        "rrx": h[3], "rry": h[4], "rrz": h[5], "dx": d[0], "dy": d[1], "dz": d[2]});
    let input = serde_json::from_value(json!({
        "nodes": nodes, "elements": elements,
        "materials": {"1": {"id": 1, "e": E, "nu": 0.3}},
        "sections": {"1": {"id": 1, "a": A, "iy": I, "iz": I, "j": j}},
        "supports": {"1": support(1, FIXED, [0.0; 3]), "2": support(last, end.0, end.1)},
        "loads": loads(master, last),
    })).unwrap();
    Model { input, points, master, last }
}

fn nodal(node: usize, f: V3, m: V3) -> Value {
    json!({"type": "nodal", "data": {"nodeId": node, "fx": f[0], "fy": f[1], "fz": f[2], "mx": m[0], "my": m[1], "mz": m[2]}})
}

impl Model {
    fn joint(&self, axis: V3) -> RevoluteJoint3D {
        RevoluteJoint3D { master_node: self.master, slave_node: self.master + 1, axis }
    }

    fn solve(&self, axis: V3, increments: usize) -> RevoluteResult3D {
        solve_corotational_3d_revolute(&self.input, &[self.joint(axis)], 200, 1e-9, increments).unwrap()
    }
}

fn motion(r: &RevoluteResult3D, node: usize) -> (V3, V3) {
    let d = r.solution.results.displacements.iter().find(|d| d.node_id == node).unwrap();
    ([d.ux, d.uy, d.uz], [d.rx, d.ry, d.rz])
}

fn straight(end: ([bool; 6], V3), j: f64, loads: impl Fn(usize, usize) -> Value) -> Model {
    model(&[[0.0; 3], [2.0, 0.0, 0.0]], &[[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], 2, j, end, loads)
}

#[test]
fn the_slave_spin_is_the_masters_plus_the_turn_about_the_carried_axis() {
    let (psi, a0, turn) = ([0.9, -1.4, 0.7], [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0], 2.1);
    let (spin, rate, h) = ([0.3, -0.5, 0.8], 0.6, 1e-6);
    let slave = |t: f64, v: V3| {
        turned(spin.map(|s| s * t), turned(psi, turned(a0.map(|a| a * (turn + rate * t)), v)))
    };
    let omega = add(spin, turned(psi, a0).map(|a| a * rate));
    for v in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        let (p, m) = (slave(h, v), slave(-h, v));
        near([0, 1, 2].map(|k| (p[k] - m[k]) / (2.0 * h)), cross(omega, slave(0.0, v)), 1e-8);
        near(turned(composed(psi, a0.map(|a| a * turn), [0.0; 3]), v), slave(0.0, v), 1e-14);
    }
}

#[test]
fn composition_keeps_counting_past_a_whole_turn() {
    let axis = [0.6, 0.0, 0.8];
    let mut psi = [0.0; 3];
    for step in 1..=30 {
        psi = composed(axis.map(|a| 0.5 * a), psi, psi);
        near(psi, axis.map(|a| 0.5 * a * step as f64), 1e-12);
    }
}

/// Bending about the axis: two cantilevers side by side. Across it: a beam fixed at both ends.
#[test]
fn a_small_load_bends_two_cantilevers_about_the_axis_and_one_beam_across_it() {
    let p = 1e-3;
    let m = straight((FIXED, [0.0; 3]), 2.0 * I, |node, _| json!([nodal(node, [0.0, p, p], [0.0; 3])]));
    let r = m.solve([0.0, -3.0, 0.0], 1);
    let hinged = p / (2.0 * 3.0 * EI / 8.0);
    let continuous = p * 64.0 / (192.0 * EI);
    near(motion(&r, m.master).0, [0.0, continuous, hinged], 1e-7 * hinged);
    assert_eq!(motion(&r, m.master).0, motion(&r, m.master + 1).0);
    // Each cantilever end turns 3δ/2L, the two in opposite senses; the axis given is −Y.
    let turn = -2.0 * 3.0 * hinged / (2.0 * 2.0);
    assert!((r.joints[0].turn.abs() - turn.abs()).abs() < 1e-6 * turn.abs());
    // The beam across the axis carries PL/8 through the joint.
    assert!((r.joints[0].moment[2].abs() - p * 4.0 / 8.0).abs() < 1e-6 * p);
}

#[test]
fn a_moving_anchor_bends_both_pipes_in_series() {
    let d = 1e-5;
    let m = straight((FIXED, [0.0, 0.0, d]), 2.0 * I, |_, _| json!([]));
    let r = m.solve([0.0, 1.0, 0.0], 2);
    near(motion(&r, m.master).0, [0.0, 0.0, d / 2.0], 1e-6 * d);
    let force = d / (2.0 * 8.0 / (3.0 * EI));
    assert!((r.joints[0].force[2].abs() - force).abs() < 1e-5 * force);
}

#[test]
fn heat_between_anchors_passes_through_the_joint() {
    let (alpha, dt) = (1e-5, 5.0);
    let m = straight((FIXED, [0.0; 3]), 2.0 * I, |master, _| {
        json!((2..=2 * master).filter(|&e| e != master + 1).map(|e| json!({"type": "thermal", "data":
            {"elementId": e, "dtUniform": dt, "dtGradientY": 0.0, "dtGradientZ": 0.0, "alpha": alpha}})).collect::<Vec<_>>())
    });
    let r = m.solve([0.0, 1.0, 0.0], 1);
    let n = E * 1000.0 * A * alpha * dt;
    assert!((r.joints[0].force[0].abs() - n).abs() < 1e-6 * n, "{:?} against {n}", r.joints[0]);
}

/// Both pipes roll one radian about their line before a small force acts across it. The hinge has
/// to yield about its rolled axis; a joint that kept its first axis bends the wrong way.
///
/// The members bend about their mean end frame, which is off by the square of the twist within
/// each one: the error has to vanish at that rate as the pipes are divided.
#[test]
fn the_axis_follows_a_finite_turn_that_both_pipes_share() {
    let j = 1e-5 * I; // so slack in torsion that the torque does not matter to bending
    let gj = E * 1000.0 / 2.6 * j;
    let (roll, p) = (1.0f64, 1e-3);
    let torque = roll * gj / 2.0;
    let end = [true, true, true, false, true, true];
    let axis = [0.0, roll.cos(), roll.sin()];
    let across = cross([1.0, 0.0, 0.0], axis);
    let hinged = p * across[2] / (2.0 * 3.0 * EI / 8.0);
    let continuous = p * axis[2] * 64.0 / (192.0 * EI);
    let expected = [0, 1, 2].map(|k| hinged * across[k] + continuous * axis[k]);
    let errors = [4, 8, 16].map(|n| {
        let m = model(&[[0.0; 3], [2.0, 0.0, 0.0]], &[[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], n, j, (end, [0.0; 3]), |node, last| {
            json!([nodal(node, [0.0, 0.0, p], [0.0; 3]), nodal(last, [0.0; 3], [torque, 0.0, 0.0])])
        });
        let r = m.solve([0.0, 1.0, 0.0], 10);
        near(motion(&r, m.master).1, [roll, 0.0, 0.0], 1e-4);
        assert!((motion(&r, m.last).1[0] - 2.0 * roll).abs() < 1e-4);
        near(r.joints[0].axis, axis, 1e-4);
        let off = add(motion(&r, m.master).0, expected.map(|v| -v));
        dot(off, off).sqrt() / hinged.abs()
    });
    assert!(errors[2] < 1e-3, "{errors:?}");
    for pair in errors.windows(2) {
        assert!((3.5..4.5).contains(&(pair[0] / pair[1])), "{errors:?}");
    }
}

const PATH_A: [V3; 3] = [[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [6.0, 5.0, 1.0]];
const PATH_B: [V3; 3] = [[6.0, 5.0, 1.0], [7.0, 9.0, 3.0], [12.0, 9.0, 0.0]];
const AXIS: V3 = [0.3, -0.5, 0.8];
const PUSH: V3 = [150.0, 250.0, -400.0];
const TWIST: V3 = [30.0, 60.0, -20.0];

fn spatial(frame: V3) -> (Model, RevoluteResult3D) {
    let at = |p: V3| turned(frame, p);
    let m = model(&PATH_A.map(at), &PATH_B.map(at), 4, 2.0 * I, (FIXED, [0.0; 3]), |node, _| {
        json!([nodal(node, at(PUSH), at(TWIST))])
    });
    let r = m.solve(at(AXIS), 10);
    (m, r)
}

#[test]
fn a_spatial_line_under_finite_turns_is_in_equilibrium_and_keeps_its_joint() {
    let (m, r) = spatial([0.0; 3]);
    let joint = &r.joints[0];
    let ((u, psi_m), (u_s, psi_s)) = (motion(&r, m.master), motion(&r, m.master + 1));
    assert!(dot(psi_m, psi_m).sqrt() > 0.1 && joint.turn.abs() > 0.1, "{psi_m:?}, {joint:?}");

    // Kinematics, from the reported displacements alone.
    let a0 = AXIS.map(|a| a / dot(AXIS, AXIS).sqrt());
    assert_eq!(u, u_s);
    near(turned(psi_m, a0), joint.axis, 1e-13);
    near(turned(psi_s, a0), joint.axis, 1e-13);
    let v = cross(a0, [1.0, 0.0, 0.0]);
    near(turned(psi_s, v), turned(psi_m, turned(a0.map(|a| a * joint.turn), v)), 1e-13);

    // No moment about the axis; whole structure and each pipe balance where they stand now.
    let scale = dot(PUSH, PUSH).sqrt() * 10.0;
    assert!(dot(joint.moment, joint.axis).abs() < 1e-7 * scale);
    let p = add(m.points[m.master - 1], u);
    let (mut force, mut moment) = (PUSH, add(cross(p, PUSH), TWIST));
    for x in &r.solution.results.reactions {
        let f = [x.fx, x.fy, x.fz];
        let own = [x.mx, x.my, x.mz];
        force = add(force, f);
        moment = add(moment, add(own, cross(m.points[x.node_id - 1], f)));
        if x.node_id == m.last {
            near(add(joint.force, f), [0.0; 3], 1e-7 * scale);
            let about = add(add(cross(p, joint.force), joint.moment), add(cross(m.points[m.last - 1], f), own));
            near(about, [0.0; 3], 1e-7 * scale);
        }
    }
    near(force, [0.0; 3], 1e-7 * scale);
    near(moment, [0.0; 3], 1e-7 * scale);
}

#[test]
fn the_answer_turns_with_the_model() {
    let frame = [0.7, -1.1, 0.4];
    let ((m, r), (_, s)) = (spatial([0.0; 3]), spatial(frame));
    near(turned(frame, motion(&r, m.master).0), motion(&s, m.master).0, 1e-7);
    near(turned(frame, motion(&r, m.master).1), motion(&s, m.master).1, 1e-7);
    near(turned(frame, r.joints[0].axis), s.joints[0].axis, 1e-7);
    near(turned(frame, r.joints[0].moment), s.joints[0].moment, 1e-4);
    assert!((r.joints[0].turn - s.joints[0].turn).abs() < 1e-7);
}

#[test]
fn master_and_slave_may_be_exchanged_and_the_axis_reversed() {
    let (m, r) = spatial([0.0; 3]);
    let there = m.joint(AXIS);
    let back = RevoluteJoint3D { master_node: there.slave_node, slave_node: there.master_node, axis: AXIS };
    let s = solve_corotational_3d_revolute(&m.input, &[back], 200, 1e-9, 10).unwrap();
    near(motion(&r, m.master).0, motion(&s, m.master).0, 1e-7);
    assert!((r.joints[0].turn + s.joints[0].turn).abs() < 1e-7);
    let t = m.solve(AXIS.map(|a| -5.0 * a), 10);
    near(motion(&r, m.master).0, motion(&t, m.master).0, 1e-7);
    assert!((r.joints[0].turn + t.joints[0].turn).abs() < 1e-7);
}

#[test]
fn what_is_not_solved_is_refused_by_name() {
    let load = |node: usize, _: usize| json!([nodal(node, [0.0, 0.0, 1.0], [0.0; 3])]);
    let m = straight((FIXED, [0.0; 3]), 2.0 * I, load);
    let y = [0.0, 1.0, 0.0];
    let refused = |input: &SolverInput3D, joints: &[RevoluteJoint3D], words: &str| {
        let e = solve_corotational_3d_revolute(input, joints, 50, 1e-9, 1).unwrap_err();
        assert!(e.contains(words), "{e}");
    };
    let with = |master_node, slave_node, axis| [RevoluteJoint3D { master_node, slave_node, axis }];
    refused(&m.input, &[], "No revolute joints");
    refused(&m.input, &with(3, 4, [0.0; 3]), "axis");
    refused(&m.input, &with(3, 4, [f64::NAN, 0.0, 1.0]), "axis");
    refused(&m.input, &with(3, 5, y), "do not coincide");
    refused(&m.input, &with(3, 3, y), "more than once");
    refused(&m.input, &with(3, 99, y), "does not exist");
    refused(&m.input, &with(1, 4, y), "support");
    refused(&m.input, &[m.joint(y), m.joint(y)], "more than once");

    let mut tied = m.input.clone();
    tied.constraints = vec![serde_json::from_value(json!({"type": "equalDOF", "masterNode": 3, "slaveNode": 4, "dofs": [0, 1, 2]})).unwrap()];
    refused(&tied, &with(3, 4, y), "constraints");

    // The second pipe hangs from the hinge alone.
    let loose = straight(([false; 6], [0.0; 3]), 2.0 * I, load);
    refused(&loose.input, &[loose.joint(y)], "mechanism");

    for (iterations, tolerance, increments) in [(0, 1e-9, 1), (50, 0.0, 1), (50, f64::NAN, 1), (50, 1e-9, 0)] {
        assert!(solve_corotational_3d_revolute(&m.input, &[m.joint(y)], iterations, tolerance, increments).is_err());
    }
    // The same stable frame resolves with sufficient iterations. A single
    // iteration must not expose the unbalanced predictor as a solution.
    assert!(solve_corotational_3d_revolute(&m.input, &[m.joint(y)], 50, 1e-9, 1).unwrap().solution.converged);
    assert!(solve_corotational_3d_revolute(&m.input, &[m.joint(y)], 1, 1e-9, 1).is_err());
}

mod mixed;
mod springs;
mod steps;

#[test]
fn a_long_jointed_line_transmits_the_prescribed_axial_extension() {
    // The global extension is shared equally by the two identical halves.
    // Tension keeps the long, slender frame stable. The hinge cannot carry
    // any bending moment under this load.
    for n in [2, 599] {
        let d = 0.04;
        let m = model(&[[0.; 3], [50., 0., 0.]], &[[50., 0., 0.], [100., 0., 0.]],
            n, 2. * I, (FIXED, [d, 0., 0.]), |_, _| json!([]));
        let r = solve_corotational_3d_revolute(&m.input, &[m.joint([0., 1., 0.])], 60, 1e-7, 2).unwrap();
        near(motion(&r, m.master).0, [0.5 * d, 0., 0.], 1e-9);
        near(motion(&r, m.master + 1).0, [0.5 * d, 0., 0.], 1e-9);
        near(r.joints[0].force, [-E * 1000. * A * d / 100., 0., 0.], 1e-5);
        near(r.joints[0].moment, [0.; 3], 1e-8);
    }
}

#[test]
fn sparse_stability_gate_rejects_a_soft_pivot_and_an_indefinite_block() {
    let n = SPARSE_THRESHOLD + 1;
    let mut rows: Vec<_> = (0..n).collect();
    let mut cols = rows.clone();
    rows.push(n - 1);
    cols.push(0);
    let mut cache = None;
    for (coupling, stable) in [(0.5, true), (1. - 1e-14, false), (1., false), (1.1, false), (0.2, true)] {
        let mut values = vec![1.; n];
        values.push(coupling);
        let k = CscMatrix::from_triplets(n, &rows, &cols, &values);
        assert_eq!(refuse_unstable(k, &mut cache, "test").is_ok(), stable);
    }
}
