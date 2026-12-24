use super::*;
use serde_json::{json, Value};

const E: f64 = 200_000.0; // MPa
const A: f64 = 0.01;
const I: f64 = 1e-4;

/// A straight member along X, `n` elements, node 1 at the origin.
fn line(length: f64, n: usize, supports: Value, loads: Value) -> SolverInput3D {
    let nodes: serde_json::Map<String, Value> = (0..=n)
        .map(|i| ((i + 1).to_string(), json!({"id": i + 1, "x": length * i as f64 / n as f64, "y": 0.0, "z": 0.0})))
        .collect();
    let elements: serde_json::Map<String, Value> = (1..=n)
        .map(|i| (i.to_string(), json!({"id": i, "type": "frame", "nodeI": i, "nodeJ": i + 1, "materialId": 1, "sectionId": 1})))
        .collect();
    serde_json::from_value(json!({
        "nodes": nodes, "elements": elements,
        "materials": {"1": {"id": 1, "e": E, "nu": 0.3}},
        "sections": {"1": {"id": 1, "a": A, "iy": I, "iz": I, "j": 2.0 * I}},
        "supports": supports, "loads": loads,
    }))
    .unwrap()
}

fn support(node: usize, held: [bool; 6], motion: [f64; 3]) -> Value {
    json!({"nodeId": node, "rx": held[0], "ry": held[1], "rz": held[2], "rrx": held[3], "rry": held[4], "rrz": held[5],
        "dx": motion[0], "dy": motion[1], "dz": motion[2]})
}

fn nodal(node: usize, f: [f64; 3]) -> Value {
    json!({"type": "nodal", "data": {"nodeId": node, "fx": f[0], "fy": f[1], "fz": f[2], "mx": 0.0, "my": 0.0, "mz": 0.0}})
}

const FIXED: [bool; 6] = [true; 6];

fn solved(input: &SolverInput3D, increments: usize, modified: bool) -> CorotationalResult3D {
    let r = solve_corotational_3d(input, 100, 1e-9, increments, modified).unwrap();
    assert!(r.converged && r.load_factor == 1.0, "stopped at {}", r.load_factor);
    r
}

fn at(r: &CorotationalResult3D, node: usize) -> &Displacement3D {
    r.results.displacements.iter().find(|d| d.node_id == node).unwrap()
}

fn reaction(r: &CorotationalResult3D, node: usize) -> &Reaction3D {
    r.results.reactions.iter().find(|x| x.node_id == node).unwrap()
}

fn close(what: &str, actual: f64, expected: f64, tolerance: f64) {
    println!("{what}: {actual:.12e} expected {expected:.12e}");
    assert!((actual - expected).abs() <= tolerance, "{what}: {actual:e} != {expected:e} (± {tolerance:e})");
}

#[test]
fn zero_motion_is_the_solve_without_motion_bit_for_bit() {
    let mut still = line(4.0, 4, json!({"1": support(1, FIXED, [0.0; 3])}), json!([nodal(5, [3.0, -20.0, 40.0])]));
    let zero = serde_json::to_value(&solved(&still, 3, false).results).unwrap();
    let s = still.supports.get_mut("1").unwrap();
    (s.dx, s.dy, s.dz) = (None, None, None);
    assert_eq!(zero, serde_json::to_value(&solved(&still, 3, false).results).unwrap());
}

#[test]
fn a_rigid_translation_adds_no_force_and_does_not_hide_a_small_load() {
    let travel = [3.0, -2.0, 5.0];
    for n in [2, 24] {
        for load in [0.0, 1e-3, 30.0] {
            let model = |t: [f64; 3]| {
                line(6.0, n, json!({"1": support(1, FIXED, t), "2": support(n + 1, FIXED, t)}), json!([nodal(n / 2 + 1, [0.0, 0.5 * load, -load])]))
            };
            let moved = solved(&model(travel), 1, false);
            let still = solved(&model([0.0; 3]), 1, false);
            for node in 1..=n + 1 {
                let (m, s) = (at(&moved, node), at(&still, node));
                for (a, b) in [(m.ux - travel[0], s.ux), (m.uy - travel[1], s.uy), (m.uz - travel[2], s.uz)] {
                    assert!((a - b).abs() < 1e-11, "node {node}: {a:e} != {b:e}");
                }
            }
            for node in [1, n + 1] {
                let (m, s) = (reaction(&moved, node), reaction(&still, node));
                close(&format!("n {n} P {load} fx"), m.fx, s.fx, 1e-7);
                close(&format!("n {n} P {load} fz"), m.fz, s.fz, 1e-7);
                close(&format!("n {n} P {load} my"), m.my, s.my, 1e-7);
            }
        }
    }
}

#[test]
fn an_imposed_elongation_gives_the_axial_force_and_its_reactions() {
    let (l, delta) = (5.0, 0.01);
    let input = line(l, 4, json!({"1": support(1, FIXED, [0.0; 3]), "2": support(5, FIXED, [delta, 0.0, 0.0])}), json!([]));
    let r = solved(&input, 2, false);
    let n = E * 1000.0 * A * delta / l;
    close("N", r.results.element_forces[0].n_start, n, 1e-6);
    close("Rx far end", reaction(&r, 5).fx, n, 1e-6);
    close("Rx near end", reaction(&r, 1).fx, -n, 1e-6);
    close("ux mid", at(&r, 3).ux, delta / 2.0, 1e-13);
}

#[test]
fn travel_swings_a_pinned_member_through_a_finite_angle_without_force() {
    let (l, angle) = (3.0f64, std::f64::consts::FRAC_PI_3);
    let input = line(l, 1, json!({
        "1": support(1, [true, true, true, true, false, false], [0.0; 3]),
        "2": support(2, [false, true, true, false, false, false], [0.0, l * angle.sin(), 0.0]),
    }), json!([]));
    let r = solved(&input, 6, false);
    close("ux", at(&r, 2).ux, l * (angle.cos() - 1.0), 1e-10);
    close("uy", at(&r, 2).uy, l * angle.sin(), 0.0);
    close("rz", at(&r, 1).rz, angle, 1e-10);
    close("N", r.results.element_forces[0].n_start, 0.0, 1e-5);
    close("Ry", reaction(&r, 2).fy, 0.0, 1e-5);
}

/// Large transverse travel of a cantilever tip against the same tip pushed by the reaction, and
/// equilibrium of forces and moments in the deformed position.
#[test]
fn large_travel_matches_the_force_that_produces_it() {
    for (n, modified, increments) in [(8, false, 10), (8, true, 160), (24, false, 10), (24, true, 160)] {
        let (l, dy, dz, p) = (4.0, 0.6, -1.2, 25.0);
        let middle = n / 2 + 1;
        let base = support(1, FIXED, [0.0; 3]);
        let load = nodal(middle, [0.0, 0.0, -p]);
        let driven = solved(&line(l, n, json!({
            "1": base.clone(), "2": support(n + 1, [false, true, true, false, false, false], [0.0, dy, dz]),
        }), json!([load.clone()])), increments, modified);
        let (tip, root) = (reaction(&driven, n + 1), reaction(&driven, 1));
        let pushed = solved(&line(l, n, json!({"1": base}), json!([load, nodal(n + 1, [0.0, tip.fy, tip.fz])])), 10, false);
        let (d, f) = (at(&driven, n + 1), at(&pushed, n + 1));
        println!("n {n} modified {modified}: iterations {} tip reaction {:.6} {:.6}", driven.iterations, tip.fy, tip.fz);
        for (what, a, b) in [("ux", d.ux, f.ux), ("uy", dy, f.uy), ("uz", dz, f.uz), ("ry", d.ry, f.ry), ("rz", d.rz, f.rz)] {
            close(what, a, b, 1e-7);
        }
        close("sum fx", root.fx, 0.0, 1e-5);
        close("sum fy", root.fy + tip.fy, 0.0, 1e-5);
        close("sum fz", root.fz + tip.fz, p, 1e-5);
        let m = at(&driven, middle);
        close("moment y", root.my - (l + d.ux) * tip.fz + (l / 2.0 + m.ux) * p, 0.0, 1e-4);
        close("moment z", root.mz + (l + d.ux) * tip.fy, 0.0, 1e-4);
    }
}

#[test]
fn a_small_travel_matches_the_linear_solution() {
    let input = line(4.0, 4, json!({"1": support(1, FIXED, [0.0; 3]), "2": support(5, FIXED, [0.0, 0.0, 1e-6])}), json!([]));
    let r = solved(&input, 1, false);
    let expected = 12.0 * E * 1000.0 * I * 1e-6 / 64.0;
    close("Rz", reaction(&r, 5).fz, expected, 1e-6 * expected);
    let linear = crate::solver::linear::solve_3d(&input).unwrap();
    let lin = linear.reactions.iter().find(|x| x.node_id == 5).unwrap();
    close("Rz linear", reaction(&r, 5).fz, lin.fz, 1e-6 * expected);
}

#[test]
fn a_stationary_inclined_support_elsewhere_is_honoured() {
    let model = |inclined: bool| {
        let mut roller = support(3, [false, false, true, false, false, false], [0.0; 3]);
        if inclined {
            for (k, v) in [("isInclined", json!(true)), ("normalX", json!(0.0)), ("normalY", json!(0.0)), ("normalZ", json!(1.0))] {
                roller[k] = v;
            }
        }
        line(4.0, 4, json!({"1": support(1, FIXED, [0.0; 3]), "2": support(5, FIXED, [0.0, 0.1, 0.2]), "3": roller}), json!([]))
    };
    let (a, b) = (solved(&model(false), 4, false), solved(&model(true), 4, false));
    for node in [1, 3, 5] {
        close("fz", reaction(&b, node).fz, reaction(&a, node).fz, 1e-4);
        close("fy", reaction(&b, node).fy, reaction(&a, node).fy, 1e-4);
    }
}

#[test]
fn an_unfinished_ramp_reports_the_supports_where_it_stopped() {
    let input = line(4.0, 8, json!({
        "1": support(1, FIXED, [0.0; 3]), "2": support(9, [false, true, true, false, false, false], [0.0, 0.0, -2.0]),
    }), json!([nodal(5, [0.0, 0.0, -1e-3])]));
    let partial = (1..12)
        .filter_map(|max_iter| solve_corotational_3d(&input, max_iter, 1e-9, 8, false).ok())
        .inspect(|r| println!("factor {} converged {}", r.load_factor, r.converged))
        .collect::<Vec<_>>();
    assert!(partial.iter().any(|r| r.converged) && partial.iter().any(|r| !r.converged));
    for r in &partial {
        close("uz", at(r, 9).uz, -2.0 * r.load_factor, 0.0);
        close("sum fz", reaction(r, 1).fz + reaction(r, 9).fz, 1e-3 * r.load_factor, 1e-6);
    }
}

#[test]
fn unsupported_motion_is_refused_by_name() {
    let base = || line(4.0, 2, json!({"1": support(1, FIXED, [0.0; 3]), "2": support(3, FIXED, [0.0, 0.0, 0.01])}), json!([]));
    let refused = |input: &SolverInput3D, words: &str| {
        let e = solve_corotational_3d(input, 50, 1e-8, 2, false).err().expect("refused");
        println!("{e}");
        assert!(e.contains(words), "{e}");
    };
    let mut m = base();
    m.supports.get_mut("2").unwrap().drx = Some(0.01);
    refused(&m, "rotations");
    let mut m = base();
    let s = m.supports.get_mut("2").unwrap();
    (s.is_inclined, s.normal_x, s.normal_y, s.normal_z) = (Some(true), Some(0.0), Some(0.0), Some(1.0));
    refused(&m, "inclined");
    let mut m = base();
    m.supports.get_mut("2").unwrap().rz = false;
    refused(&m, "not restrained");
    let mut m = base();
    m.constraints = vec![serde_json::from_value(json!({"type": "rigidLink", "masterNode": 3, "slaveNode": 2})).unwrap()];
    refused(&m, "constraints");
    let mut m = base();
    m.loads = vec![serde_json::from_value(json!({"type": "thermal", "data": {"elementId": 1, "dtUniform": 20.0, "dtGradientY": 5.0, "dtGradientZ": 0.0}})).unwrap()];
    refused(&m, "thermal");
    let mut m = base();
    let s = m.supports.get_mut("2").unwrap();
    s.dz = Some(0.0);
    s.drx = Some(0.0);
    assert!(solve_corotational_3d(&m, 50, 1e-8, 2, false).unwrap().converged);
}

/// With the travelling end held axially the beam stretches, so its reaction is not the one of
/// the linear theory; the same end pushed by the co-rotational reaction still lands on the travel.
#[test]
fn travel_of_an_axially_held_end_matches_the_force_that_produces_it() {
    let (l, dz, p) = (6.0, -0.01, 5.0);
    let base = support(1, FIXED, [0.0; 3]);
    let load = nodal(4, [0.0, 0.0, -p]);
    let model = |held: bool, dz: f64, loads: Value| {
        line(l, 6, json!({"1": base.clone(), "2": support(7, [true, true, held, false, false, false], [0.0, 0.0, dz])}), loads)
    };
    let driven = solved(&model(true, dz, json!([load.clone()])), 4, false);
    let r = reaction(&driven, 7);
    let linear = 3.0 * E * 1000.0 * I * dz / l.powi(3) + p * 9.0 * (3.0 * l - 3.0) / (2.0 * l.powi(3));
    println!("reaction {:.6} linear {linear:.6} axial {:.6}", r.fz, r.fx);
    let pushed = solved(&model(false, 0.0, json!([load, nodal(7, [0.0, 0.0, r.fz])])), 4, false);
    close("uz tip", at(&pushed, 7).uz, dz, 1e-10);
    close("uz mid", at(&pushed, 4).uz, at(&driven, 4).uz, 1e-10);
    close("Rx", reaction(&pushed, 7).fx, r.fx, 1e-6);
}

fn heat(element: usize, dt: f64) -> Value {
    json!({"type":"thermal", "data":{
        "elementId":element, "dtUniform":dt, "dtGradientY":0.0, "dtGradientZ":0.0, "alpha":1e-5
    }})
}

#[test]
fn moving_restraint_and_heat_give_the_difference_of_the_two_strains() {
    let length = 4.0;
    for (dt, dx) in [(50., 0.002), (50., 0.001), (-50., -0.001)] {
        let loads = Value::Array((1..=4).map(|id| heat(id, dt)).collect());
        let model = line(length, 4, json!({
            "1":support(1, FIXED, [0.; 3]),
            "2":support(5, FIXED, [dx, 0., 0.])
        }), loads);
        let expected = E * 1000. * A * (dx / length - 1e-5 * dt);
        for modified in [false, true] {
            let r = solved(&model, 4, modified);
            close("midpoint", at(&r, 3).ux, dx / 2., 1e-12);
            close("base", reaction(&r, 1).fx, -expected, 1e-6);
            close("tip", reaction(&r, 5).fx, expected, 1e-6);
            for f in &r.results.element_forces {
                close("member axial force", f.n_start, expected, 1e-6);
            }
        }
    }
}

#[test]
fn freely_expanding_member_swings_with_imposed_lateral_travel() {
    let (length, dy) = (3.0_f64, 1.8_f64);
    let model = line(length, 1, json!({
        "1":support(1, [true,true,true,true,false,false], [0.; 3]),
        "2":support(2, [false,true,true,false,false,false], [0.,dy,0.])
    }), json!([heat(1,100.)]));
    let r = solved(&model, 12, false);
    let grown = length * 1.001;
    close("chord", (length + at(&r, 2).ux).hypot(dy), grown, 1e-10);
    close("angle", at(&r, 1).rz, (dy / grown).asin(), 1e-9);
    close("axial force", r.results.element_forces[0].n_start, 0., 1e-5);
    close("travel reaction", reaction(&r, 2).fy, 0., 1e-5);
}
