//! Supports that follow a bowed path to their prescribed translation.

use super::*;
use serde_json::{json, Value};

const E: f64 = 200_000.0; // MPa
const A: f64 = 0.005;
const I: f64 = 1e-5;
const SPAN: f64 = 6.0;
const SHOES: usize = 7;
/// Elements per span.
const DIVISIONS: usize = 4;
const LENGTH: f64 = SPAN * SHOES as f64;
const FIXED: [bool; 3] = [true; 3];

fn support(node: usize, held: [bool; 3], turns_held: bool, motion: [f64; 3]) -> Value {
    json!({"nodeId": node, "rx": held[0], "ry": held[1], "rz": held[2], "rrx": turns_held, "rry": false, "rrz": false,
        "dx": motion[0], "dy": motion[1], "dz": motion[2]})
}

/// Position of a point of the arm at distance `s` from the hinge, turned by `angle` about Z.
fn turned(s: f64, angle: f64) -> [f64; 3] {
    [s * angle.cos(), s * angle.sin(), 0.0]
}

fn shoe(k: usize) -> usize {
    k * DIVISIONS + 1
}

/// A 42 m arm, laid at `laid` rad and hinged at the origin, whose shoes are carried `swing` rad
/// further. Each node away from the supports carries `load`.
fn arm(laid: f64, swing: f64, load: [f64; 3]) -> SolverInput3D {
    let count = SHOES * DIVISIONS;
    let at = |i: usize| LENGTH * i as f64 / count as f64;
    let mut nodes = serde_json::Map::new();
    let mut elements = serde_json::Map::new();
    let mut loads = Vec::new();
    for i in 0..=count {
        let [x, y, z] = turned(at(i), laid);
        nodes.insert((i + 1).to_string(), json!({"id": i + 1, "x": x, "y": y, "z": z}));
        if i > 0 {
            elements.insert(i.to_string(), json!({"id": i, "type": "frame", "nodeI": i, "nodeJ": i + 1, "materialId": 1, "sectionId": 1}));
        }
        if i % DIVISIONS != 0 {
            loads.push(json!({"type": "nodal", "data": {"nodeId": i + 1, "fx": load[0], "fy": load[1], "fz": load[2], "mx": 0.0, "my": 0.0, "mz": 0.0}}));
        }
    }
    let mut supports = serde_json::Map::new();
    supports.insert("0".into(), support(1, FIXED, true, [0.0; 3]));
    for k in 1..=SHOES {
        let s = SPAN * k as f64;
        let (from, to) = (turned(s, laid), turned(s, laid + swing));
        supports.insert(k.to_string(), support(shoe(k), FIXED, false, std::array::from_fn(|i| to[i] - from[i])));
    }
    serde_json::from_value(json!({
        "nodes": nodes, "elements": elements,
        "materials": {"1": {"id": 1, "e": E, "nu": 0.3}},
        "sections": {"1": {"id": 1, "a": A, "iy": I, "iz": I, "j": 2.0 * I}},
        "supports": supports, "loads": loads,
    }))
    .unwrap()
}

/// Offset that takes each shoe through the arc at half the swing.
fn arc(swing: f64) -> Bow {
    (1..=SHOES)
        .map(|k| {
            let s = SPAN * k as f64;
            let (from, middle, to) = (turned(s, 0.0), turned(s, swing / 2.0), turned(s, swing));
            (shoe(k), std::array::from_fn(|i| middle[i] - (from[i] + to[i]) / 2.0))
        })
        .collect()
}

fn close(what: &str, actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{what}: {actual:e} != {expected:e} (± {tolerance:e})");
}

fn error(r: Result<CorotationalResult3D, String>) -> String {
    let e = r.err().expect("refused");
    println!("{e}");
    e
}

#[test]
fn the_path_passes_the_offset_midpoint_and_lands_on_the_target() {
    let swing = 0.4;
    let input = arm(0.0, swing, [0.0; 3]);
    let dofs = DofNumbering::build_3d(&input);
    let motion = SupportMotion::along(&input, &dofs, &arc(swing)).unwrap();
    let straight = SupportMotion::new(&input, &dofs).unwrap();
    assert_eq!(motion.at(1.0), straight.target);
    assert!(motion.at(0.0).iter().all(|&u| u == 0.0));
    let shortening = |path: &SupportMotion, t: f64| {
        let u = path.at(t);
        let at = |axis: usize| u[dofs.global_dof(shoe(SHOES), axis).unwrap() - dofs.n_free];
        1.0 - (LENGTH + at(0)).hypot(at(1)) / LENGTH
    };
    close("arc at half the swing", shortening(&motion, 0.5), 0.0, 1e-15);
    close("chord at half the swing", shortening(&straight, 0.5), 1.0 - (swing / 2.0).cos(), 1e-15);
    for i in 0..=20 {
        assert!(shortening(&motion, i as f64 / 20.0).abs() < swing.powi(4) / 100.0);
    }
}

/// The swing leaves every span at its length, so the answer is the arm laid at the final angle
/// under the same loads, solved without any motion.
#[test]
fn a_long_arm_swung_along_the_arc_lands_on_the_arm_laid_there() {
    let load = [0.0, 0.3, -0.5];
    let laid = |angle: f64| {
        let r = solve_corotational_3d(&arm(angle, 0.0, load), 60, 1e-9, 4, false).unwrap();
        assert!(r.converged);
        r
    };
    // Whether the straight path fails depends on the swing, so its outcomes are only counted.
    let mut lost = 0;
    for swing in [0.05, 0.14, 0.3, 0.6] {
        let reference = laid(swing);
        let input = arm(0.0, swing, load);
        let matches = |r: &CorotationalResult3D| {
            r.results.reactions.iter().all(|a| {
                let b = reference.results.reactions.iter().find(|b| b.node_id == a.node_id).unwrap();
                [a.fx - b.fx, a.fy - b.fy, a.fz - b.fz].iter().all(|d| d.abs() < 1e-3)
            })
        };
        let straight = solve_corotational_3d(&input, 60, 1e-9, 8, false);
        let straight_lands = straight.as_ref().is_ok_and(|r| r.converged && matches(r));
        lost += usize::from(!straight_lands);
        let r = solve_corotational_3d_curved(&input, 60, 1e-9, 8, false, &arc(swing)).unwrap();
        println!(
            "swing {swing}: curved {} iterations; straight lands {straight_lands}, {:?}",
            r.iterations, straight.map(|s| (s.converged, s.load_factor, s.iterations)),
        );
        assert!(r.converged && r.load_factor == 1.0);
        assert!(matches(&r), "swing {swing}: reactions differ from the arm laid at the final angle");

        // Supports exactly on target, and equilibrium about the hinge in the final position.
        for s in input.supports.values() {
            let d = r.results.displacements.iter().find(|d| d.node_id == s.node_id).unwrap();
            assert_eq!([d.ux, d.uy, d.uz], [s.dx, s.dy, s.dz].map(Option::unwrap));
        }
        let mut force = [0.0; 3];
        let mut moment = [0.0; 3];
        let mut add = |node: usize, f: [f64; 3], m: [f64; 3]| {
            let n = input.nodes.values().find(|n| n.id == node).unwrap();
            let d = r.results.displacements.iter().find(|d| d.node_id == node).unwrap();
            let p = [n.x + d.ux, n.y + d.uy, n.z + d.uz];
            for i in 0..3 {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                force[i] += f[i];
                moment[i] += m[i] + p[j] * f[k] - p[k] * f[j];
            }
        };
        for q in &r.results.reactions {
            add(q.node_id, [q.fx, q.fy, q.fz], [q.mx, q.my, q.mz]);
        }
        for l in &input.loads {
            if let SolverLoad3D::Nodal(l) = l {
                add(l.node_id, [l.fx, l.fy, l.fz], [0.0; 3]);
            }
        }
        for i in 0..3 {
            close("force balance", force[i], 0.0, 1e-5);
            close("moment balance", moment[i], 0.0, 1e-4);
        }
    }
    assert!(lost > 0, "the straight path was expected to lose at least one of these swings");
}

/// Every axis ends where it started: the bow is all the motion there is.
#[test]
fn a_path_that_returns_to_its_start_leaves_the_arm_as_it_was() {
    for load in [[0.0; 3], [0.0, 0.0, -0.5]] {
        let input = arm(0.0, 0.0, load);
        let still = solve_corotational_3d(&input, 60, 1e-9, 4, false).unwrap();
        let bow = (1..=SHOES).map(|k| (shoe(k), [0.0, 0.002 * k as f64, 0.0])).collect();
        for modified in [false, true] {
            let r = solve_corotational_3d_curved(&input, 200, 1e-9, 4, modified, &bow).unwrap();
            for (a, b) in r.results.reactions.iter().zip(&still.results.reactions) {
                assert_eq!(a.node_id, b.node_id);
                for (a, b) in [(a.fx, b.fx), (a.fy, b.fy), (a.fz, b.fz)] {
                    close("reaction", a, b, 1e-5);
                }
            }
        }
    }
}

#[test]
fn no_bow_is_the_straight_solve_bit_for_bit() {
    let input = arm(0.0, 0.02, [0.0, 0.3, -0.5]);
    let straight = solve_corotational_3d(&input, 60, 1e-9, 4, false).unwrap();
    assert!(straight.converged);
    for bow in [Bow::new(), Bow::from([(shoe(1), [0.0; 3])])] {
        let r = solve_corotational_3d_curved(&input, 60, 1e-9, 4, false, &bow).unwrap();
        assert_eq!(r.iterations, straight.iterations);
        assert_eq!(serde_json::to_value(&r.results).unwrap(), serde_json::to_value(&straight.results).unwrap());
    }
}

#[test]
fn invalid_bows_are_refused_by_name() {
    let input = arm(0.0, 0.02, [0.0, 0.0, -0.5]);
    let with = |input: &SolverInput3D, node: usize, bow: [f64; 3], increments: usize| {
        error(solve_corotational_3d_curved(input, 60, 1e-9, increments, false, &Bow::from([(node, bow)])))
    };
    assert!(with(&input, 999, [0.0; 3], 4).contains("no such node"));
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(with(&input, shoe(1), [0.0, bad, 0.0], 4).contains("along y is not finite"));
        assert!(with(&input, 2, [0.0, bad, 0.0], 4).contains("along y is not finite"));
    }
    assert!(with(&input, 2, [0.0, 0.0, 0.1], 4).contains("rigidly along z"));
    assert!(with(&input, shoe(1), [0.0, 0.1, 0.0], 1).contains("at least 2"));
    let mut free = input.clone();
    let s = free.supports.get_mut("1").unwrap();
    (s.rx, s.dx, s.kx) = (false, None, Some(1e4));
    assert!(with(&free, shoe(1), [0.1, 0.0, 0.0], 4).contains("rigidly along x"));
    let mut inclined = input.clone();
    let s = inclined.supports.get_mut("1").unwrap();
    (s.dx, s.dy, s.dz) = (None, None, None);
    (s.is_inclined, s.normal_x, s.normal_y, s.normal_z) = (Some(true), Some(0.0), Some(0.0), Some(1.0));
    assert!(with(&inclined, shoe(1), [0.0, 0.0, 0.1], 4).contains("inclined"));
    // A node that only bows is a moved node: ties to it are refused.
    let mut tied = arm(0.0, 0.0, [0.0, 0.0, -0.5]);
    tied.constraints = vec![serde_json::from_value(json!({"type": "equalDOF", "masterNode": shoe(1), "slaveNode": 2, "dofs": [1]})).unwrap()];
    assert!(with(&tied, shoe(1), [0.0, 0.1, 0.0], 4).contains("which a support moves"));
}

#[test]
fn an_unfinished_curved_ramp_is_an_error_not_a_partial_result() {
    let input = arm(0.0, 0.3, [0.0, 0.3, -0.5]);
    let e = error(solve_corotational_3d_curved(&input, 1, 1e-9, 8, false, &arc(0.3)));
    assert!(e.contains("did not converge: last converged load factor 0 "), "{e}");
}
