//! Two pipes that meet at coincident nodes tied in translation, while their anchors move.

use super::*;
use serde_json::{json, Value};

const E: f64 = 200_000.0; // MPa
const A: f64 = 0.01;
const I: f64 = 1e-4;
const ALPHA: f64 = 1e-5;
const FIXED: [bool; 6] = [true; 6];

/// Pipe A along X from 0 to `la` (nodes 1..=n+1), pipe B from there to `la + lb` (nodes
/// n+2..=2n+2). The pipes share no node.
fn pipes((la, lb): (f64, f64), n: usize, supports: Value, loads: Value, constraints: Value) -> SolverInput3D {
    let mut nodes = serde_json::Map::new();
    let mut elements = serde_json::Map::new();
    for (first, start, length) in [(1, 0.0, la), (n + 2, la, lb)] {
        for i in 0..=n {
            let id = first + i;
            nodes.insert(id.to_string(), json!({"id": id, "x": start + length * i as f64 / n as f64, "y": 0.0, "z": 0.0}));
            if i < n {
                elements.insert(id.to_string(), json!({"id": id, "type": "frame", "nodeI": id, "nodeJ": id + 1, "materialId": 1, "sectionId": 1}));
            }
        }
    }
    serde_json::from_value(json!({
        "nodes": nodes, "elements": elements,
        "materials": {"1": {"id": 1, "e": E, "nu": 0.3}},
        "sections": {"1": {"id": 1, "a": A, "iy": I, "iz": I, "j": 2.0 * I}},
        "supports": supports, "loads": loads, "constraints": constraints,
    }))
    .unwrap()
}

fn support(node: usize, held: [bool; 6], motion: [f64; 3]) -> Value {
    json!({"nodeId": node, "rx": held[0], "ry": held[1], "rz": held[2], "rrx": held[3], "rry": held[4], "rrz": held[5],
        "dx": motion[0], "dy": motion[1], "dz": motion[2]})
}

fn anchors(n: usize, a: [f64; 3], b: [f64; 3]) -> Value {
    json!({"1": support(1, FIXED, a), "2": support(2 * n + 2, FIXED, b)})
}

fn tie(master: usize, slave: usize, dofs: &[usize]) -> Value {
    json!({"type": "equalDOF", "masterNode": master, "slaveNode": slave, "dofs": dofs})
}

fn nodal(node: usize, f: [f64; 3]) -> Value {
    json!({"type": "nodal", "data": {"nodeId": node, "fx": f[0], "fy": f[1], "fz": f[2], "mx": 0.0, "my": 0.0, "mz": 0.0}})
}

fn heat(element: usize, dt: f64) -> Value {
    json!({"type": "thermal", "data": {"elementId": element, "dtUniform": dt, "dtGradientY": 0.0, "dtGradientZ": 0.0, "alpha": ALPHA}})
}

fn solved(input: &SolverInput3D, increments: usize, modified: bool) -> CorotationalResult3D {
    let r = solve_corotational_3d(input, 100, 1e-9, increments, modified).unwrap();
    assert!(r.converged && r.load_factor == 1.0, "stopped at {}", r.load_factor);
    r
}

fn at(r: &CorotationalResult3D, node: usize) -> [f64; 3] {
    let d = r.results.displacements.iter().find(|d| d.node_id == node).unwrap();
    [d.ux, d.uy, d.uz]
}

/// Force and moment of the support at `node`.
fn reaction(r: &CorotationalResult3D, node: usize) -> ([f64; 3], [f64; 3]) {
    let x = r.results.reactions.iter().find(|x| x.node_id == node).unwrap();
    ([x.fx, x.fy, x.fz], [x.mx, x.my, x.mz])
}

/// Force the tie exerts on slave `node`.
fn multiplier(r: &CorotationalResult3D, node: usize) -> [f64; 3] {
    ["ux", "uy", "uz"].map(|dof| {
        r.results.constraint_forces.iter().filter(|f| f.node_id == node && f.dof == dof).map(|f| f.force).sum()
    })
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn close(what: &str, actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{what}: {actual:e} != {expected:e} (± {tolerance:e})");
}

fn close3(what: &str, actual: [f64; 3], expected: [f64; 3], tolerance: f64) {
    for i in 0..3 {
        close(&format!("{what}[{i}]"), actual[i], expected[i], tolerance);
    }
}

/// Statics of a free body in its deformed position: forces at (reference x, node), plus couples.
fn balanced(what: &str, r: &CorotationalResult3D, forces: &[(f64, usize, [f64; 3])], couples: &[[f64; 3]]) {
    let (mut f, mut m) = ([0.0; 3], [0.0; 3]);
    for &(x, node, force) in forces {
        let u = at(r, node);
        let arm = cross([x + u[0], u[1], u[2]], force);
        for i in 0..3 {
            f[i] += force[i];
            m[i] += arm[i];
        }
    }
    for c in couples {
        for i in 0..3 {
            m[i] += c[i];
        }
    }
    close3(&format!("{what}: force"), f, [0.0; 3], 1e-4);
    close3(&format!("{what}: moment"), m, [0.0; 3], 1e-3);
}

/// Bars in series: N = EA·(δ − α·ΔT·La)/(La + Lb), whichever node is the master.
#[test]
fn tied_bars_in_series_share_the_imposed_and_thermal_elongation() {
    let (la, lb, n) = (3.0, 5.0, 3);
    let ea = E * 1000.0 * A;
    for (delta, dt) in [(0.004, 0.0), (0.004, 60.0), (0.0018, 60.0), (-0.001, -40.0)] {
        for (master, slave) in [(n + 1, n + 2), (n + 2, n + 1)] {
            for modified in [false, true] {
                let loads = Value::Array(if dt == 0.0 { vec![] } else { (1..=n).map(|e| heat(e, dt)).collect() });
                let r = solved(&pipes((la, lb), n, anchors(n, [0.0; 3], [delta, 0.0, 0.0]), loads, json!([tie(master, slave, &[0, 1, 2])])), 3, modified);
                let force = ea * (delta - ALPHA * dt * la) / (la + lb);
                close3("anchor A", reaction(&r, 1).0, [-force, 0.0, 0.0], 1e-6);
                close3("anchor B", reaction(&r, 2 * n + 2).0, [force, 0.0, 0.0], 1e-6);
                let joint = delta - force * lb / ea;
                close3("joint", at(&r, slave), [joint, 0.0, 0.0], 1e-12);
                assert_eq!(at(&r, master), at(&r, slave));
                // Pipe A (slave n+1) is pulled by +N, pipe B by −N.
                let sign = if slave == n + 1 { 1.0 } else { -1.0 };
                close3("multiplier", multiplier(&r, slave), [sign * force, 0.0, 0.0], 1e-6);
            }
        }
    }
}

/// Two equal pipes and no load: the figure is symmetric about its centre, so the hinge stands at
/// half the travel, and each half is a cantilever carrying the multiplier.
#[test]
fn a_hinge_between_equal_pipes_stands_at_half_the_travel() {
    let (l, travel) = (3.0, [-0.05, 0.6, -0.9]);
    for (n, modified, increments) in [(4, false, 10), (4, true, 160), (12, false, 10)] {
        let r = solved(&pipes((l, l), n, anchors(n, [0.0; 3], travel), json!([]), json!([tie(n + 1, n + 2, &[0, 1, 2])])), increments, modified);
        close3("hinge", at(&r, n + 2), travel.map(|t| t / 2.0), 1e-8);
        let ((fa, ma), (fb, mb)) = (reaction(&r, 1), reaction(&r, 2 * n + 2));
        close3("anchor forces", fa, fb.map(|f| -f), 1e-4);
        close3("anchor moments", ma, mb, 1e-3);
    }
}

/// Heat, load and large travel of both anchors at once. The joint is cut: each pipe alone, with
/// the reported multiplier as a load, must take the same shape; and both free bodies balance.
#[test]
fn heat_load_and_travel_balance_and_match_the_pipes_cut_at_the_joint() {
    let (la, lb) = (3.0, 4.0);
    let (ta, tb, p) = ([0.02, -0.1, 0.0], [-0.03, 0.5, -0.8], [1.0, 4.0, -20.0]);
    for (n, modified, increments) in [(4, false, 10), (4, true, 160), (12, false, 10), (12, true, 160)] {
        let (joint_a, joint_b, end) = (n + 1, n + 2, 2 * n + 2);
        let mut loads: Vec<Value> = (1..=n).map(|e| heat(e, 80.0)).collect();
        loads.push(nodal(joint_a, p));
        let model = pipes((la, lb), n, anchors(n, ta, tb), Value::Array(loads.clone()), json!([tie(joint_a, joint_b, &[0, 1, 2])]));
        let r = solved(&model, increments, modified);
        assert_eq!(at(&r, joint_a), at(&r, joint_b));

        let g = multiplier(&r, joint_b);
        assert!(g.iter().all(|g| g.abs() > 1e-2), "{g:?}");
        let ((fa, ma), (fb, mb)) = (reaction(&r, 1), reaction(&r, end));
        let on_a: [f64; 3] = std::array::from_fn(|i| p[i] - g[i]);
        balanced("pipe A", &r, &[(0.0, 1, fa), (la, joint_a, on_a)], &[ma]);
        balanced("pipe B", &r, &[(la, joint_b, g), (la + lb, end, fb)], &[mb]);
        balanced("whole", &r, &[(0.0, 1, fa), (la, joint_a, p), (la + lb, end, fb)], &[ma, mb]);

        // Untied, unmoved and pushed by g: displacements measured from each anchor.
        loads.pop();
        loads.extend([nodal(joint_a, on_a), nodal(joint_b, g)]);
        let cut = solved(&pipes((la, lb), n, anchors(n, [0.0; 3], [0.0; 3]), Value::Array(loads), json!([])), 10, false);
        for node in 1..=end {
            let (t, u) = (if node <= joint_a { ta } else { tb }, at(&cut, node));
            close3(&format!("node {node}"), at(&r, node), std::array::from_fn(|i| t[i] + u[i]), 1e-7);
        }
    }
}

/// R_f = F − f_int + Cᵀ-forces, formed here from the assembly: the raw residual is large at the
/// joint, vanishes with the multipliers, and adds up to zero over the tied pair.
#[test]
fn the_residual_vanishes_only_with_the_multipliers() {
    let n = 4;
    let p = [0.0, 3.0, -15.0];
    let input = pipes((3.0, 4.0), n, anchors(n, [0.0; 3], [0.0, 0.3, -0.5]), json!([nodal(n + 1, p)]), json!([tie(n + 2, n + 1, &[0, 1, 2])]));
    let r = solved(&input, 8, false);
    let dofs = DofNumbering::build_3d(&input);
    let mut u = vec![0.0; dofs.n_total];
    for d in &r.results.displacements {
        for (i, v) in [d.ux, d.uy, d.uz, d.rx, d.ry, d.rz].into_iter().enumerate() {
            u[dofs.map[&(d.node_id, i)]] = v;
        }
    }
    let mut internal = vec![0.0; dofs.n_total];
    assemble_corotational_3d_impl(&input, &dofs, &u, &mut internal, &mut |_, _, _| {}, false);
    let g = multiplier(&r, n + 1);
    let mut largest = 0.0f64;
    for node in 1..=2 * n + 2 {
        for i in 0..6 {
            let dof = dofs.map[&(node, i)];
            if dof >= dofs.n_free {
                continue;
            }
            let applied = if node == n + 1 && i < 3 { p[i] } else { 0.0 };
            let raw = applied - internal[dof];
            let tied = match node {
                _ if i > 2 => 0.0,
                _ if node == n + 1 => g[i],
                _ if node == n + 2 => -g[i],
                _ => 0.0,
            };
            largest = largest.max(raw.abs());
            close(&format!("node {node} dof {i}"), raw + tied, 0.0, 1e-5);
        }
    }
    assert!(largest > 1.0, "the ties carry nothing: {largest:e}");
}

/// Anchors that travel together carry the pipes along: no force appears and a small load is
/// neither lost nor hidden behind the elastic force of the travel.
#[test]
fn a_common_travel_does_not_hide_a_small_load() {
    let (n, travel) = (4, [3.0, -2.0, 5.0]);
    for load in [0.0, 1e-3, 30.0] {
        let model = |t| pipes((3.0, 4.0), n, anchors(n, t, t), json!([nodal(n + 2, [0.0, 0.5 * load, -load])]), json!([tie(n + 1, n + 2, &[0, 1, 2])]));
        let (moved, still) = (solved(&model(travel), 1, false), solved(&model([0.0; 3]), 1, false));
        for node in 1..=2 * n + 2 {
            let u = at(&moved, node);
            close3("shape", std::array::from_fn(|i| u[i] - travel[i]), at(&still, node), 1e-11);
        }
        for node in [1, 2 * n + 2] {
            close3("reaction", reaction(&moved, node).0, reaction(&still, node).0, 1e-7);
        }
        close3("multiplier", multiplier(&moved, n + 2), multiplier(&still, n + 2), 1e-7);
    }
}

/// Opposite loads on the two tied nodes cancel in the tie: they are no scale for the residual,
/// and only the multiplier sees them.
#[test]
fn loads_that_cancel_in_the_tie_change_only_its_force() {
    let n = 4;
    let q = [0.0, 0.0, 1e6];
    let model = |loads| pipes((3.0, 4.0), n, anchors(n, [0.0; 3], [0.0, 0.0, -0.01]), loads, json!([tie(n + 1, n + 2, &[0, 1, 2])]));
    let plain = solved(&model(json!([])), 2, false);
    let r = solved(&model(json!([nodal(n + 1, q), nodal(n + 2, q.map(|q| -q))])), 2, false);
    close3("joint", at(&r, n + 2), at(&plain, n + 2), 1e-10);
    let (g, g0) = (multiplier(&r, n + 2), multiplier(&plain, n + 2));
    close("multiplier", g[2] - g0[2], q[2], 1e-5);
}

/// A tie on some axes only leaves the others free: a sliding joint carries no axial force.
#[test]
fn an_axis_left_out_of_the_tie_slides() {
    let n = 4;
    let r = solved(&pipes((3.0, 3.0), n, anchors(n, [0.0; 3], [0.2, 0.0, 0.0]), json!([]), json!([tie(n + 1, n + 2, &[1, 2])])), 2, false);
    close3("pipe A", at(&r, n + 1), [0.0; 3], 1e-10);
    close3("pipe B", at(&r, n + 2), [0.2, 0.0, 0.0], 1e-10);
    close3("anchor", reaction(&r, 1).0, [0.0; 3], 1e-5);
}

/// Three pipes at one joint: tied in a chain, in either order, or to a single master.
#[test]
fn a_branch_tied_in_a_chain_or_to_one_master_is_the_same_joint() {
    let (n, foot, top) = (4, 101, 100);
    let (a, b, end) = (n + 1, n + 2, 2 * n + 2);
    let all = [0, 1, 2];
    let solve = |ties: Value| {
        let mut supports = anchors(n, [0.0; 3], [0.0, 0.3, -0.4]);
        supports["3"] = support(foot, FIXED, [0.0, 0.0, 0.002]);
        let mut model = serde_json::to_value(pipes((3.0, 4.0), n, supports, json!([]), ties)).unwrap();
        model["nodes"]["100"] = json!({"id": top, "x": 3.0, "y": 0.0, "z": 0.0});
        model["nodes"]["101"] = json!({"id": foot, "x": 3.0, "y": 0.0, "z": -2.0});
        model["elements"]["100"] = json!({"id": 100, "type": "frame", "nodeI": foot, "nodeJ": top, "materialId": 1, "sectionId": 1});
        solved(&serde_json::from_value(model).unwrap(), 10, false)
    };
    let star = solve(json!([tie(a, b, &all), tie(a, top, &all)]));
    for ties in [json!([tie(a, b, &all), tie(b, top, &all)]), json!([tie(b, top, &all), tie(a, b, &all)])] {
        let chain = solve(ties);
        assert_eq!((at(&chain, a), at(&chain, a)), (at(&chain, b), at(&chain, top)));
        close3("joint", at(&chain, a), at(&star, a), 1e-9);
        let forces = [1, end, foot].map(|node| reaction(&chain, node).0);
        close3("whole", std::array::from_fn(|i| forces.iter().map(|f| f[i]).sum()), [0.0; 3], 1e-4);
        for (node, f) in [1, end, foot].into_iter().zip(forces) {
            close3("reaction", f, reaction(&star, node).0, 1e-3);
        }
    }
}

#[test]
fn unsupported_ties_are_refused_only_next_to_a_moving_support() {
    let n = 2;
    let (a, b, end) = (n + 1, n + 2, 2 * n + 2);
    let good = tie(a, b, &[0, 1, 2]);
    let model = |travel: f64, extra: Option<Value>, constraints: Value| {
        let mut supports = anchors(n, [0.0; 3], [0.0, 0.0, travel]);
        if let Some(s) = extra {
            supports["3"] = s;
        }
        pipes((2.0, 2.0), n, supports, json!([nodal(b, [0.0, 0.0, -1.0])]), constraints)
    };
    let solve = |input: &SolverInput3D| solve_corotational_3d(input, 50, 1e-8, 2, false);
    let mut inclined = support(a, [false, false, true, false, false, false], [0.0; 3]);
    for (k, v) in [("isInclined", json!(true)), ("normalX", json!(0.0)), ("normalY", json!(0.0)), ("normalZ", json!(1.0))] {
        inclined[k] = v;
    }
    let held = support(b, [false, false, true, false, false, false], [0.0; 3]);
    let mpc = json!({"type": "linearMPC", "terms": [
        {"nodeId": a, "dof": 2, "coefficient": 1.0}, {"nodeId": b, "dof": 2, "coefficient": -1.0}]});
    for (words, extra, constraints) in [
        ("which a support moves", None, json!([good, tie(end, a - 1, &[1])])),
        ("which a support moves", None, json!([good, tie(a - 1, end, &[1])])),
        ("not a translation", None, json!([tie(a, b, &[0, 1, 2, 4])])),
        ("which a support restrains", Some(held), json!([good])),
        ("inclined support", Some(inclined), json!([good])),
        ("to itself", None, json!([good, tie(2, 2, &[0])])),
        ("already follows", None, json!([good, tie(2, b, &[2])])),
        ("closes a ring", None, json!([tie(a, b, &[2]), tie(b, a, &[2])])),
        ("closes a ring", None, json!([tie(a, b, &[2]), tie(b, 2, &[2]), tie(2, a, &[2])])),
        ("rigid link", None, json!([good, {"type": "rigidLink", "masterNode": a, "slaveNode": b}])),
        ("MPC", None, json!([mpc])),
    ] {
        let e = solve(&model(0.01, extra, constraints)).err().expect(words);
        assert!(e.contains("prescribed support displacements") && e.contains(words), "{words}: {e}");
    }
    // Without motion the other constraints are solved as before.
    for constraints in [json!([tie(a, b, &[0, 1, 2, 4])]), json!([{"type": "rigidLink", "masterNode": a, "slaveNode": b, "dofs": [0, 1, 2, 3, 4, 5]}])] {
        assert!(solve(&model(0.0, None, constraints)).unwrap().converged);
    }
}

/// Exercise the sparse reference assembly with imposed and thermal travel,
/// and compare against both bar statics and the same two bars on a dense mesh.
#[test]
fn sparse_reference_retains_tied_axial_equilibrium() {
    for n in [1, 16, 64] {
        let (la, lb, dt, delta) = (3., 5., 60., 0.004);
        let load: Vec<_> = (1..=n).map(|id| heat(id, dt)).collect();
        let input = pipes((la, lb), n, anchors(n, [0.;3], [delta,0.,0.]),
            json!(load), json!([tie(n + 1, n + 2, &[0,1,2])]));
        let r = solved(&input, 4, false);
        let strain = (delta - ALPHA * dt * la) / (la + lb);
        let force = E * 1000. * A * strain;
        close("left reaction", reaction(&r, 1).0[0], -force, 1e-5);
        close("right reaction", reaction(&r, 2 * n + 2).0[0], force, 1e-5);
        for id in [n + 1, n + 2] {
            close("joint extension", at(&r, id)[0], la * (strain + ALPHA * dt), 1e-10);
        }
    }
}
