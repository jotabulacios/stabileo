//! One ball joint and one revolute joint in the same line: anchor, pipe A, ball, pipe B,
//! revolute, pipe C, anchor.

use super::*;

const N: usize = 4;

/// Three pipes of two legs each, every leg in `N` members. Nodes are numbered along the line, so
/// each joint is made of the last node of a pipe and the first of the next.
pub(super) struct Line {
    pub(super) input: SolverInput3D,
    points: Vec<V3>,
    /// First and last node of each pipe.
    pipes: [[usize; 2]; 3],
}

pub(super) fn line(path: [V3; 7], settle: V3, loads: &[(usize, V3, V3)]) -> Line {
    let (mut nodes, mut elements) = (serde_json::Map::new(), serde_json::Map::new());
    let mut points: Vec<V3> = Vec::new();
    let mut pipes = [[0; 2]; 3];
    for (pipe, ends) in pipes.iter_mut().enumerate() {
        ends[0] = points.len() + 1;
        for i in 0..=2 * N {
            let (leg, s) = (2 * pipe + (i / N).min(1), if i == 2 * N { 1.0 } else { (i % N) as f64 / N as f64 });
            points.push([0, 1, 2].map(|k| if s == 1.0 { path[leg + 1][k] } else { path[leg][k] + s * (path[leg + 1][k] - path[leg][k]) }));
            let id = points.len();
            let p = points[id - 1];
            nodes.insert(id.to_string(), json!({"id": id, "x": p[0], "y": p[1], "z": p[2]}));
            if i > 0 {
                elements.insert(id.to_string(), json!({"id": id, "type": "frame", "nodeI": id - 1, "nodeJ": id, "materialId": 1, "sectionId": 1}));
            }
        }
        ends[1] = points.len();
    }
    let anchor = |node: usize, d: V3| json!({"nodeId": node, "rx": true, "ry": true, "rz": true,
        "rrx": true, "rry": true, "rrz": true, "dx": d[0], "dy": d[1], "dz": d[2]});
    let input = serde_json::from_value(json!({
        "nodes": nodes, "elements": elements,
        "materials": {"1": {"id": 1, "e": E, "nu": 0.3}},
        "sections": {"1": {"id": 1, "a": A, "iy": I, "iz": I, "j": 2.0 * I}},
        "supports": {"1": anchor(1, [0.0; 3]), "2": anchor(points.len(), settle)},
        "constraints": [{"type": "equalDOF", "masterNode": pipes[0][1], "slaveNode": pipes[1][0], "dofs": [0, 1, 2]}],
        "loads": loads.iter().map(|&(node, f, m)| nodal(node, f, m)).collect::<Vec<_>>(),
    })).unwrap();
    Line { input, points, pipes }
}

impl Line {
    pub(super) fn hinge(&self, axis: V3) -> RevoluteJoint3D {
        RevoluteJoint3D { master_node: self.pipes[1][1], slave_node: self.pipes[2][0], axis }
    }

    pub(super) fn solve(&self, axis: V3) -> RevoluteResult3D {
        solve_corotational_3d_revolute(&self.input, &[self.hinge(axis)], 200, 1e-9, 10).unwrap()
    }
}

/// Force the ball exerts on its slave node.
pub(super) fn ball_force(forces: &[crate::types::ConstraintForce], slave: usize) -> V3 {
    assert!(forces.iter().all(|f| f.node_id == slave), "{forces:?}");
    ["ux", "uy", "uz"].map(|dof| forces.iter().find(|f| f.dof == dof).map_or(0.0, |f| f.force))
}

// Nodes 9|10 are the ball, 18|19 the revolute; 14 is the bend of pipe B.
pub(super) const PATH: [V3; 7] = [
    [0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 3.0, 0.0], [3.0, 6.0, 1.0], [6.0, 7.0, 2.0], [9.0, 7.0, 0.0], [9.0, 3.0, 0.0],
];
pub(super) const HINGE: V3 = [0.4, 0.3, 0.9];
pub(super) const SETTLE: V3 = [0.05, -0.08, 0.1];
pub(super) const LOADS: [(usize, V3, V3); 4] = [
    (9, [100.0, 50.0, -300.0], [0.0; 3]),
    (10, [40.0, 0.0, -100.0], [60.0, -30.0, 50.0]),
    (14, [150.0, 200.0, -400.0], [40.0, 50.0, -30.0]),
    (19, [-50.0, 100.0, -200.0], [0.0, 80.0, 0.0]),
];

fn spatial_line(frame: V3) -> (Line, RevoluteResult3D) {
    let at = |p: V3| turned(frame, p);
    let l = line(PATH.map(at), at(SETTLE), &LOADS.map(|(node, f, m)| (node, at(f), at(m))));
    assert_eq!(l.pipes, [[1, 9], [10, 18], [19, 27]]);
    let r = l.solve(at(HINGE));
    (l, r)
}

#[test]
fn each_pipe_balances_in_its_deformed_place_and_both_joints_hold() {
    let (l, r) = spatial_line([0.0; 3]);
    let [[_, ball_m], [ball_s, hinge_m], [hinge_s, last]] = l.pipes;
    let joint = &r.joints[0];

    // Ball: one place, rotations apart about more than one axis.
    let ((u_m, psi_m), (u_s, psi_s)) = (motion(&r, ball_m), motion(&r, ball_s));
    assert_eq!(u_m, u_s);
    assert!(psi_m.iter().zip(psi_s).filter(|(m, s)| (*m - s).abs() > 0.02).count() >= 2, "{psi_m:?}, {psi_s:?}");

    // Revolute: one place, one axis carried by both pipes, apart by the reported turn about it.
    let ((v_m, chi_m), (v_s, chi_s)) = (motion(&r, hinge_m), motion(&r, hinge_s));
    assert_eq!(v_m, v_s);
    let a0 = HINGE.map(|a| a / dot(HINGE, HINGE).sqrt());
    assert!(joint.turn.abs() > 0.05 && dot(chi_m, chi_m).sqrt() > 0.05, "{chi_m:?}, {joint:?}");
    near(turned(chi_m, a0), joint.axis, 1e-13);
    near(turned(chi_s, a0), joint.axis, 1e-13);
    let across = cross(a0, [1.0, 0.0, 0.0]);
    near(turned(chi_s, across), turned(chi_m, turned(a0.map(|a| a * joint.turn), across)), 1e-13);
    near(motion(&r, last).0, SETTLE, 0.0);

    // Free bodies cut at the joints. The ball enters with a force alone, so the moment balance
    // of pipes A and B also proves that it transmits no moment.
    let scale = 1e4;
    let minus = |v: V3| v.map(|c| -c);
    let ball = ball_force(&r.solution.results.constraint_forces, ball_s);
    assert!(dot(ball, ball).sqrt() > 10.0, "{ball:?}");
    assert!(dot(joint.moment, joint.axis).abs() < 1e-7 * scale);
    assert!(dot(joint.moment, joint.moment).sqrt() > 10.0, "{joint:?}");
    let mut wrenches: Vec<(usize, V3, V3)> = LOADS.to_vec();
    wrenches.extend([
        (ball_m, minus(ball), [0.0; 3]), (ball_s, ball, [0.0; 3]),
        (hinge_m, minus(joint.force), minus(joint.moment)), (hinge_s, joint.force, joint.moment),
    ]);
    wrenches.extend(r.solution.results.reactions.iter().map(|x| (x.node_id, [x.fx, x.fy, x.fz], [x.mx, x.my, x.mz])));
    for [first, end] in l.pipes {
        let (mut force, mut moment) = ([0.0; 3], [0.0; 3]);
        for &(node, f, m) in wrenches.iter().filter(|w| (first..=end).contains(&w.0)) {
            let p = add(l.points[node - 1], motion(&r, node).0);
            force = add(force, f);
            moment = add(moment, add(m, cross(p, f)));
        }
        near(force, [0.0; 3], 1e-7 * scale);
        near(moment, [0.0; 3], 1e-7 * scale);
    }
}

#[test]
fn the_mixed_answer_turns_with_the_model() {
    let frame = [0.7, -1.1, 0.4];
    let ((l, r), (_, s)) = (spatial_line([0.0; 3]), spatial_line(frame));
    for node in l.pipes.into_iter().flatten() {
        near(turned(frame, motion(&r, node).0), motion(&s, node).0, 1e-7);
    }
    let slave = l.pipes[1][0];
    let ball = |r: &RevoluteResult3D| ball_force(&r.solution.results.constraint_forces, slave);
    near(turned(frame, ball(&r)), ball(&s), 1e-4);
    near(turned(frame, r.joints[0].moment), s.joints[0].moment, 1e-4);
    assert!((r.joints[0].turn - s.joints[0].turn).abs() < 1e-7);
}

pub(super) fn straight_path() -> [V3; 7] {
    [0, 1, 2, 3, 4, 5, 6].map(|i| [i as f64, 0.0, 0.0])
}

/// About the hinge axis the middle pipe is pinned at both ends. Across it, the pipe continues
/// the far cantilever up to the ball.
#[test]
fn a_small_load_finds_a_pinned_link_about_the_axis_and_a_long_cantilever_across_it() {
    let p = 1e-3;
    let r = line(straight_path(), [0.0; 3], &[(14, [0.0, 0.0, p], [0.0; 3]), (9, [0.0, p, 0.0], [0.0; 3])]).solve([0.0, 1.0, 0.0]);
    let short = 3.0 * EI / 8.0;
    let at_ball = motion(&r, 9).0;
    let expected = [0.0, p / (short + 3.0 * EI / 64.0), p / 2.0 / short];
    near(at_ball, expected, 1e-6 * expected[2]);
    assert!((motion(&r, 18).0[2] - expected[2]).abs() < 1e-6 * expected[2]);
}

/// In a plane the hinge axis never moves, so EqualDOF ties are exact for the revolute too and
/// `solve_corotational_3d`, which knows no revolute, must find the same finite state.
#[test]
fn a_plane_line_agrees_with_the_solver_that_ties_both_joints() {
    let path = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 3.0], [4.0, 0.0, 4.0], [6.0, 0.0, 4.0], [7.0, 0.0, 2.0], [7.0, 0.0, 0.0]];
    let l = line(path, [0.0; 3], &[(9, [500.0, 0.0, 0.0], [0.0; 3]), (14, [200.0, 0.0, -300.0], [0.0, 40.0, 0.0])]);
    let r = l.solve([0.0, 1.0, 0.0]);
    let mut tied = l.input.clone();
    tied.constraints.push(serde_json::from_value(json!({"type": "equalDOF", "masterNode": 18, "slaveNode": 19, "dofs": [0, 1, 2, 3, 5]})).unwrap());
    let s = solve_corotational_3d(&tied, 200, 1e-9, 10, false).unwrap();
    assert!(s.converged);
    let rotation = |id: usize| s.results.displacements.iter().find(|d| d.node_id == id).unwrap().ry;
    assert!((rotation(19) - rotation(18)).abs() > 0.05);
    assert!((r.joints[0].turn - (rotation(19) - rotation(18))).abs() < 1e-7);
    for d in &s.results.displacements {
        let (u, psi) = motion(&r, d.node_id);
        near(u, [d.ux, d.uy, d.uz], 1e-7);
        near(psi, [d.rx, d.ry, d.rz], 1e-7);
    }
    let at = |forces: &[crate::types::ConstraintForce], node: usize| {
        ball_force(&forces.iter().filter(|f| f.node_id == node).cloned().collect::<Vec<_>>(), node)
    };
    near(at(&r.solution.results.constraint_forces, 10), at(&s.results.constraint_forces, 10), 1e-4);
    near(r.joints[0].force, at(&s.results.constraint_forces, 19), 1e-4);
}

#[test]
fn the_ball_does_not_care_which_node_is_master_nor_how_its_dofs_are_ordered() {
    let (mut l, r) = spatial_line([0.0; 3]);
    l.input.constraints = vec![serde_json::from_value(json!({"type": "equalDOF", "masterNode": 10, "slaveNode": 9, "dofs": [2, 0, 1]})).unwrap()];
    let s = l.solve(HINGE);
    for node in 1..=27 {
        near(motion(&r, node).0, motion(&s, node).0, 1e-7);
    }
    let [a, b] = [(&r, 10), (&s, 9)].map(|(r, slave)| ball_force(&r.solution.results.constraint_forces, slave));
    near(a, b.map(|c| -c), 1e-4);
}

#[test]
fn a_tie_that_is_not_an_independent_ball_is_refused_by_name() {
    let l = line(PATH, [0.0; 3], &LOADS);
    let refused = |constraints: Value, words: &str| {
        let mut input = l.input.clone();
        input.constraints = serde_json::from_value(constraints).unwrap();
        let e = solve_corotational_3d_revolute(&input, &[l.hinge(HINGE)], 50, 1e-9, 1).unwrap_err();
        assert!(e.contains(words), "{e}");
    };
    let tie = |m: usize, s: usize, dofs: &[usize]| json!({"type": "equalDOF", "masterNode": m, "slaveNode": s, "dofs": dofs});
    let xyz = [0, 1, 2];
    for dofs in [&[0, 1][..], &[], &[0, 1, 1], &[0, 1, 2, 2], &[0, 1, 2, 3], &[3, 4, 5], &[0, 1, 9]] {
        refused(json!([tie(9, 10, dofs)]), "ties DOFs");
    }
    refused(json!([tie(9, 10, &xyz), {"type": "rigidLink", "masterNode": 9, "slaveNode": 10, "dofs": xyz}]), "constraint 1 is a rigid link");
    refused(json!([tie(9, 11, &xyz)]), "do not coincide");
    refused(json!([tie(9, 99, &xyz)]), "99");
    refused(json!([tie(1, 10, &xyz)]), "support");
    refused(json!([tie(9, 9, &xyz)]), "more than once");
    refused(json!([tie(9, 10, &xyz), tie(10, 9, &xyz)]), "more than once");
    refused(json!([tie(9, 10, &xyz), tie(18, 19, &xyz)]), "more than once");
    // The ball is needed: without it pipe B hangs from the revolute alone.
    assert!(solve_corotational_3d_revolute(&SolverInput3D { constraints: vec![], ..l.input.clone() }, &[l.hinge(HINGE)], 50, 1e-9, 1)
        .is_err_and(|e| e.contains("mechanism")));
}

/// The middle pipe can spin about its own line when the hinge axis lies along it.
#[test]
fn a_link_that_spins_between_its_joints_is_a_mechanism() {
    let l = line(straight_path(), [0.0; 3], &[(14, [0.0, 0.0, 1.0], [0.0; 3])]);
    let e = solve_corotational_3d_revolute(&l.input, &[l.hinge([1.0, 0.0, 0.0])], 50, 1e-9, 1).unwrap_err();
    assert!(e.contains("mechanism"), "{e}");
}
