//! Uniform member temperature in the 3D co-rotational solver, against closed forms:
//! N = EA·(L/L0 − 1 − α·ΔT), whatever the rotation of the member.

use dedaliano_engine::solver::corotational::solve_corotational_3d;
use dedaliano_engine::types::*;
use serde_json::{json, Value};

const E: f64 = 200_000.0; // MPa
const A: f64 = 0.01;
const I: f64 = 1e-4;
const EA: f64 = E * 1000.0 * A;
const EI: f64 = E * 1000.0 * I;
const ALPHA: f64 = 1.2e-5;

type V3 = [f64; 3];
/// An orthonormal basis along none of the global axes.
const BASIS: [V3; 3] = [
    [2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0],
    [-2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0],
    [1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0],
];

fn global(v: V3) -> V3 {
    std::array::from_fn(|k| (0..3).map(|i| v[i] * BASIS[i][k]).sum())
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn support(node: usize, fixed: [bool; 6]) -> Value {
    json!({"nodeId": node, "rx": fixed[0], "ry": fixed[1], "rz": fixed[2], "rrx": fixed[3], "rry": fixed[4], "rrz": fixed[5]})
}

fn heat(element: usize, dt: f64) -> Value {
    json!({"type": "thermal", "data": {"elementId": element, "dtUniform": dt, "dtGradientY": 0.0, "dtGradientZ": 0.0, "alpha": ALPHA}})
}

fn nodal(node: usize, f: V3, m: V3) -> Value {
    json!({"type": "nodal", "data": {"nodeId": node, "fx": f[0], "fy": f[1], "fz": f[2], "mx": m[0], "my": m[1], "mz": m[2]}})
}

fn model(points: &[V3], members: &[(usize, usize)], kind: &str, supports: Vec<Value>, loads: Vec<Value>) -> Value {
    let keyed = |values: Vec<Value>| -> Value {
        values.into_iter().enumerate().map(|(i, v)| ((i + 1).to_string(), v)).collect::<serde_json::Map<_, _>>().into()
    };
    json!({
        "nodes": keyed(points.iter().enumerate().map(|(i, p)| json!({"id": i + 1, "x": p[0], "y": p[1], "z": p[2]})).collect()),
        "materials": {"1": {"id": 1, "e": E, "nu": 0.3}},
        "sections": {"1": {"id": 1, "a": A, "iy": I, "iz": I, "j": 2.0 * I}},
        "elements": keyed(members.iter().enumerate().map(|(i, (a, b))| json!({
            "id": i + 1, "type": kind, "nodeI": a, "nodeJ": b, "materialId": 1, "sectionId": 1})).collect()),
        "supports": keyed(supports),
        "loads": loads,
        "constraints": [],
    })
}

/// `n` equal members from the origin along `direction`.
fn line(n: usize, length: f64, direction: V3, supports: Vec<Value>, loads: Vec<Value>) -> Value {
    let points: Vec<V3> = (0..=n).map(|i| direction.map(|d| d * length * i as f64 / n as f64)).collect();
    let members: Vec<_> = (1..=n).map(|i| (i, i + 1)).collect();
    model(&points, &members, "frame", supports, loads)
}

fn input(m: Value) -> SolverInput3D {
    serde_json::from_value(m).unwrap()
}

fn solve(m: Value, increments: usize, modified: bool) -> CorotationalResult3D {
    let r = solve_corotational_3d(&input(m), 100, 1e-9, increments, modified).unwrap();
    assert!(r.converged);
    r
}

fn error(m: Value) -> String {
    solve_corotational_3d(&input(m), 50, 1e-9, 2, false).err().expect("refused")
}

fn moved(r: &CorotationalResult3D, node: usize) -> V3 {
    let d = r.results.displacements.iter().find(|d| d.node_id == node).unwrap();
    [d.ux, d.uy, d.uz]
}

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{actual} vs {expected}");
}

fn near3(actual: V3, expected: V3, tolerance: f64) {
    for (a, e) in actual.into_iter().zip(expected) {
        near(a, e, tolerance);
    }
}

#[test]
fn a_free_member_expands_without_force() {
    // 30 m long: heated 100 °C, EA·α·ΔT is 11 times its Euler load. 20 members take the sparse path.
    for n in [1, 4, 20] {
        for dt in [100.0, -100.0] {
            for (increments, modified) in [(1, false), (3, false), (3, true)] {
                let loads = (1..=n).map(|e| heat(e, dt)).collect();
                let r = solve(line(n, 30.0, BASIS[0], vec![support(1, [true; 6])], loads), increments, modified);
                near3(moved(&r, n + 1), BASIS[0].map(|d| d * 30.0 * ALPHA * dt), 1e-9);
                for f in &r.results.element_forces {
                    for v in [f.n_start, f.n_end, f.vy_start, f.vz_start, f.my_start, f.mz_end] {
                        near(v, 0.0, 1e-5);
                    }
                }
                let base = &r.results.reactions[0];
                near3([base.fx, base.fy, base.fz], [0.0; 3], 1e-5);
            }
        }
    }
}

#[test]
fn a_restrained_member_carries_the_whole_thermal_force_once() {
    for dt in [40.0, -40.0] {
        // Two loads on each member: they add.
        let loads = vec![heat(1, 0.25 * dt), heat(1, 0.75 * dt), heat(2, dt)];
        let r = solve(line(2, 6.0, BASIS[0], vec![support(1, [true; 6]), support(3, [true; 6])], loads), 2, false);
        let n = -EA * ALPHA * dt;
        near3(moved(&r, 2), [0.0; 3], 1e-12);
        for f in &r.results.element_forces {
            near(f.n_start, n, 1e-6);
            near(f.n_end, n, 1e-6);
        }
        for (node, sign) in [(1, -1.0), (3, 1.0)] {
            let s = r.results.reactions.iter().find(|s| s.node_id == node).unwrap();
            near3([s.fx, s.fy, s.fz], BASIS[0].map(|d| sign * n * d), 1e-6);
        }
    }
}

#[test]
fn an_elastic_restraint_shares_the_expansion() {
    let (l, k, dt) = (5.0, 3.0e4, 80.0);
    let mut spring = support(2, [false, true, true, true, true, true]);
    spring["kx"] = json!(k);
    let r = solve(line(1, l, [1.0, 0.0, 0.0], vec![support(1, [true; 6]), spring], vec![heat(1, dt)]), 1, false);
    let u = EA * ALPHA * dt / (EA / l + k);
    near(moved(&r, 2)[0], u, 1e-10);
    near(r.results.element_forces[0].n_start, -k * u, 1e-6);
}

#[test]
fn thermal_compression_softens_a_column_sideways() {
    // Pinned column held axially, heated to `ratio` of its Euler load, with a small
    // midspan force: w = P/(2N)·(tan(kL/2)/k − L/2), k² = N/EI.
    let (n, l, p) = (16, 20.0, 1e-3);
    let euler = std::f64::consts::PI.powi(2) * EI / (l * l);
    for ratio in [0.3, 0.7] {
        let axial: f64 = ratio * euler;
        let mut loads: Vec<_> = (1..=n).map(|e| heat(e, axial / (EA * ALPHA))).collect();
        loads.push(nodal(n / 2 + 1, [0.0, 0.0, p], [0.0; 3]));
        let supports = vec![support(1, [true, true, true, true, false, false]), support(n + 1, [true, true, true, false, false, false])];
        let r = solve(line(n, l, [1.0, 0.0, 0.0], supports, loads), 1, false);
        let k = (axial / EI).sqrt();
        let w = p / (2.0 * axial) * ((k * l / 2.0).tan() / k - l / 2.0);
        near(moved(&r, n / 2 + 1)[2], w, 0.01 * w);
        near(r.results.element_forces[0].n_start, -axial, 1e-3 * axial);
    }
}

#[test]
fn a_heated_tripod_finds_its_apex_at_a_finite_rotation() {
    // Bars from (4 cos φ, 4 sin φ, 0) to (0, 0, 3): L0 = 5, 10% free strain.
    let dt = 0.1 / ALPHA;
    let mut points: Vec<V3> = (0..3).map(|i| {
        let phi = 0.3 + i as f64 * std::f64::consts::TAU / 3.0;
        [4.0 * phi.cos(), 4.0 * phi.sin(), 0.0]
    }).collect();
    points.push([0.0, 0.0, 3.0]);
    let bases = || (1..=3).map(|i| support(i, [true, true, true, false, false, false])).collect::<Vec<_>>();
    for p in [0.0, 2.0e4, -2.0e4] {
        // 3·N(h)·h/L(h) = p, by bisection: independent of the solver.
        let axial = |h: f64| EA * ((16.0 + h * h).sqrt() / 5.0 - 1.1);
        let (mut low, mut high) = (3.0, 5.0);
        for _ in 0..200 {
            let h: f64 = 0.5 * (low + high);
            if 3.0 * axial(h) * h / (16.0 + h * h).sqrt() < p { low = h } else { high = h }
        }
        let mut loads: Vec<_> = (1..=3).map(|e| heat(e, dt)).collect();
        if p != 0.0 {
            loads.push(nodal(4, [0.0, 0.0, p], [0.0; 3]));
        }
        let r = solve(model(&points, &[(1, 4), (2, 4), (3, 4)], "truss", bases(), loads), 4, false);
        near3(moved(&r, 4), [0.0, 0.0, low - 3.0], 1e-8);
        for f in &r.results.element_forces {
            near(f.n_start, axial(low), 1e-2);
        }
        near(r.results.reactions.iter().map(|s| s.fz).sum::<f64>(), -p, 1e-3);
        assert!(r.iterations <= 28, "Newton took {} iterations", r.iterations);
    }
}

#[test]
fn a_heated_cantilever_rolled_a_quarter_turn_stays_free_of_axial_force() {
    // Under an end moment every member turns M·l/EI and N = 0, so each chord is
    // l·(1 + α·ΔT) at its mean angle: the discrete answer is exact.
    let (n, l, dt) = (6, 6.0, 0.05 / ALPHA);
    let turn = std::f64::consts::FRAC_PI_2 / n as f64;
    let m = EI * turn / (l / n as f64);
    let mut loads: Vec<_> = (1..=n).map(|e| heat(e, dt)).collect();
    loads.push(nodal(n + 1, [0.0; 3], BASIS[2].map(|d| d * m)));
    let r = solve(line(n, l, BASIS[0], vec![support(1, [true; 6])], loads), 6, false);
    let chord = l / n as f64 * 1.05;
    let mut tip = [-l, 0.0, 0.0];
    for i in 0..n {
        let angle = (i as f64 + 0.5) * turn;
        tip[0] += chord * angle.cos();
        tip[1] += chord * angle.sin();
    }
    near3(moved(&r, n + 1), global(tip), 1e-6);
    for f in &r.results.element_forces {
        near(f.n_start, 0.0, 0.1);
        near(f.my_start.hypot(f.mz_start), m, 1e-5 * m);
    }
}

#[test]
fn reactions_and_end_actions_balance_a_heated_member_in_its_deformed_state() {
    let (n, l, dt) = (4, 5.0, 0.02 / ALPHA);
    let p = global([-300.0, 900.0, 500.0]);
    let mut loads: Vec<_> = (1..=n).map(|e| heat(e, dt)).collect();
    loads.push(nodal(n + 1, p, [0.0; 3]));
    let r = solve(line(n, l, BASIS[0], vec![support(1, [true; 6])], loads), 10, false);
    let tip = moved(&r, n + 1);
    assert!(tip.iter().map(|v| v * v).sum::<f64>().sqrt() > 0.2 * l);
    let arm: V3 = std::array::from_fn(|k| l * BASIS[0][k] + tip[k]);
    let base = &r.results.reactions[0];
    near3([base.fx, base.fy, base.fz], p.map(|v| -v), 1e-4);
    near3([base.mx, base.my, base.mz], cross(arm, p).map(|v| -v), 1e-2);
    let size = p.iter().map(|v| v * v).sum::<f64>().sqrt();
    for f in &r.results.element_forces {
        near(f.n_start.hypot(f.vy_start).hypot(f.vz_start), size, 1e-4);
        near(f.n_end.hypot(f.vy_end).hypot(f.vz_end), size, 1e-4);
    }
}

#[test]
fn an_unconverged_solve_reports_the_temperature_it_reached() {
    // A shallow heated tripod pushed past what it can carry stops part way.
    let mut points: Vec<V3> = (0..3).map(|i| {
        let phi = i as f64 * std::f64::consts::TAU / 3.0;
        [4.0 * phi.cos(), 4.0 * phi.sin(), 0.0]
    }).collect();
    points.push([0.0, 0.0, 0.5]);
    let supports = (1..=3).map(|i| support(i, [true, true, true, false, false, false])).collect();
    let mut loads: Vec<_> = (1..=3).map(|e| heat(e, 50.0)).collect();
    loads.push(nodal(4, [0.0, 0.0, -2.0e4], [0.0; 3]));
    let m = input(model(&points, &[(1, 4), (2, 4), (3, 4)], "truss", supports, loads));
    let r = solve_corotational_3d(&m, 4, 1e-9, 100, false).unwrap();
    assert!(!r.converged && r.load_factor > 0.0 && r.load_factor < 1.0, "{} at {}", r.converged, r.load_factor);
    let h = 0.5 + moved(&r, 4)[2];
    let l0 = 16.25f64.sqrt();
    let n = EA * ((16.0 + h * h).sqrt() / l0 - 1.0 - ALPHA * 50.0 * r.load_factor);
    for f in &r.results.element_forces {
        near(f.n_start, n, 1e-3);
    }
    near(r.results.reactions.iter().map(|s| s.fz).sum::<f64>(), 2.0e4 * r.load_factor, 1e-3);
}

#[test]
fn what_the_element_does_not_model_is_still_refused() {
    let base = |load: Value| line(1, 3.0, [1.0, 0.0, 0.0], vec![support(1, [true; 6])], vec![load]);
    for gradient in ["dtGradientY", "dtGradientZ"] {
        let mut load = heat(1, 20.0);
        load["data"][gradient] = json!(5.0);
        let e = error(base(load));
        assert!(e.contains("does not support thermal loads with a gradient") && e.contains("member 1"), "{e}");
    }
    let e = error(base(heat(1, -1.0 / ALPHA - 1.0)));
    assert!(e.contains("stress-free length"), "{e}");

    let mut cable = base(heat(1, 20.0));
    cable["elements"]["1"]["type"] = json!("cable");
    let e = error(cable);
    assert!(e.contains("cable_analysis_required"), "{e}");

    let mut settled = base(heat(1, 20.0));
    settled["supports"]["1"]["dry"] = json!(0.01);
    let e = error(settled);
    assert!(e.contains("prescribed support displacements"), "{e}");
}
