//! Grounded rotational springs at the nodes of revolute and ball joints.

use super::mixed::{ball_force, line, straight_path, Line, HINGE, LOADS, PATH, SETTLE};
use super::*;

/// Adds a support with the given fields at `node`.
fn support(input: &mut SolverInput3D, node: usize, fields: Value) {
    let mut s = json!({"nodeId": node, "rx": false, "ry": false, "rz": false, "rrx": false, "rry": false, "rrz": false});
    s.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
    let key = (input.supports.len() + 1).to_string();
    input.supports.insert(key, serde_json::from_value(s).unwrap());
}

fn springs(input: &mut SolverInput3D, node: usize, k: V3) {
    support(input, node, json!({"krx": k[0], "kry": k[1], "krz": k[2]}));
}

fn reaction(r: &RevoluteResult3D, node: usize) -> (V3, V3) {
    let x = r.solution.results.reactions.iter().find(|x| x.node_id == node).unwrap();
    ([x.fx, x.fy, x.fz], [x.mx, x.my, x.mz])
}

/// Two cantilevers of length L share their tip deflection, one with its tip free to turn. The
/// loaded tip turns with stiffness 4EI/L − (6EI/L²)²/(15EI/L³) = 1.6·EI/L, next to the spring.
#[test]
fn a_spring_adds_its_stiffness_to_the_loaded_side_of_the_hinge() {
    let (moment, k) = (1e-2, 0.7 * EI);
    // The finer line is solved through the sparse tangent.
    for (n, slave) in [(2, 0), (2, 1), (100, 0), (100, 1)] {
        let mut m = model(&[[0.0; 3], [2.0, 0.0, 0.0]], &[[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], n, 2.0 * I,
            (FIXED, [0.0; 3]), |master, _| json!([nodal(master + slave, [0.0; 3], [0.0, moment, 0.0])]));
        let node = m.master + slave;
        springs(&mut m.input, node, [0.0, k, 0.0]);
        let r = solve_corotational_3d_revolute(&m.input, &[m.joint([0.0, 1.0, 0.0])], 60, 1e-7, 1).unwrap();
        let turn = moment / (1.6 * EI / 2.0 + k);
        near(motion(&r, node).1, [0.0, turn, 0.0], 1e-5 * turn);
        near(reaction(&r, node).1, [0.0, -k * turn, 0.0], 1e-5 * moment);
        // The hinge carries none of it.
        near(r.joints[0].moment, [0.0; 3], 1e-5 * moment);
    }
}

/// The same line with the moments of the springs applied as loads has to stand in the same place,
/// with the same forces in both joints: that solve knows no springs.
#[test]
fn springs_act_as_the_external_moments_that_the_reactions_report() {
    for stiffness in [2e3, 1e9] {
        let bare = line(PATH, SETTLE, &LOADS);
        let mut sprung = line(PATH, SETTLE, &LOADS);
        let at = [
            (9, [stiffness, 0.0, 0.0]), (10, [0.0, stiffness, 0.5 * stiffness]),
            (18, [0.0, 0.0, stiffness]), (19, [0.3 * stiffness, stiffness, 0.0]),
        ];
        for (node, k) in at {
            springs(&mut sprung.input, node, k);
        }
        let r = sprung.solve(HINGE);
        let mut loads: Vec<(usize, V3, V3)> = LOADS.to_vec();
        for (node, k) in at {
            let (force, moment) = reaction(&r, node);
            let psi = motion(&r, node).1;
            assert_eq!(force, [0.0; 3]);
            near(moment, [0, 1, 2].map(|i| -k[i] * psi[i]), 1e-9 * dot(moment, moment).sqrt());
            assert!(dot(moment, moment).sqrt() > 1.0, "{node}: {moment:?}");
            loads.push((node, [0.0; 3], moment));
        }
        assert!(dot(motion(&r, 14).0, motion(&r, 14).0).sqrt() > 0.05);
        let s = line(PATH, SETTLE, &loads).solve(HINGE);
        for node in 1..=27 {
            let ((u, psi), (v, chi)) = (motion(&r, node), motion(&s, node));
            near(u, v, 1e-6);
            near(psi, chi, 1e-6);
        }
        let (a, b) = (&r.joints[0], &s.joints[0]);
        near(a.force, b.force, 1e-2);
        near(a.moment, b.moment, 1e-2);
        assert!(dot(a.moment, a.axis).abs() < 1e-3);
        let ball = |r: &RevoluteResult3D| ball_force(&r.solution.results.constraint_forces, 10);
        near(ball(&r), ball(&s), 1e-2);

        // The joint is still exact, and the springs did change the answer.
        let (psi_m, psi_s) = (motion(&r, 18).1, motion(&r, 19).1);
        let a0 = HINGE.map(|c| c / dot(HINGE, HINGE).sqrt());
        assert_eq!(motion(&r, 18).0, motion(&r, 19).0);
        assert_eq!(motion(&r, 9).0, motion(&r, 10).0);
        near(turned(psi_m, a0), a.axis, 1e-13);
        near(turned(psi_s, a0), a.axis, 1e-13);
        let free = motion(&bare.solve(HINGE), 14).0;
        assert!((0..3).any(|k| (free[k] - motion(&r, 14).0[k]).abs() > 1e-3));
    }
}

/// The middle pipe spins about its own line between the ball and a hinge along that line.
fn spinning(moment: f64, k: V3) -> Result<RevoluteResult3D, String> {
    let mut l = line(straight_path(), [0.0; 3], &[(14, [0.0; 3], [moment, 0.0, 0.0])]);
    springs(&mut l.input, 10, k);
    solve_corotational_3d_revolute(&l.input, &[l.hinge([1.0, 0.0, 0.0])], 60, 1e-9, 10)
}

#[test]
fn a_spring_holds_a_spin_that_was_a_mechanism_only_about_its_own_axis_and_below_half_a_turn() {
    let k = 5.0;
    let r = spinning(2.0 * k, [k, 0.0, 0.0]).unwrap();
    near(motion(&r, 10).1, [2.0, 0.0, 0.0], 1e-7);
    near(reaction(&r, 10).1, [-2.0 * k, 0.0, 0.0], 1e-6);
    for idle in [[0.0; 3], [0.0, k, k]] {
        assert!(spinning(2.0 * k, idle).is_err_and(|e| e.contains("mechanism")));
    }
    let e = spinning(3.3 * k, [k, 0.0, 0.0]).unwrap_err();
    assert!(e.contains("node 10") && e.contains("half a turn"), "{e}");
}

#[test]
fn a_support_that_is_more_than_rotational_springs_is_refused_at_every_joint_node() {
    let solve = |l: &Line| solve_corotational_3d_revolute(&l.input, &[l.hinge(HINGE)], 200, 1e-9, 10);
    for node in [9, 10, 18, 19] {
        for (fields, words) in [
            (json!({"ry": true}), "translation"),
            (json!({"kz": 10.0, "krx": 5.0}), "translation"),
            (json!({"rrz": true, "krx": 5.0}), "rigidly"),
            (json!({"krx": 5.0, "drx": 0.01}), "prescribe"),
            (json!({"krx": 5.0, "dz": 0.01}), "prescribe"),
            (json!({"kw": 5.0}), "warping"),
            (json!({"krx": -5.0}), "negative"),
            (json!({"krx": 5.0, "isInclined": true, "normalX": 1.0, "normalY": 1.0, "normalZ": 0.0}), "inclined"),
        ] {
            let mut l = line(PATH, SETTLE, &LOADS);
            support(&mut l.input, node, fields.clone());
            let e = solve(&l).unwrap_err();
            assert!(e.contains(words), "{fields}: {e}");
        }
        // An open stop: no stiffness, no prescribed movement.
        let mut l = line(PATH, SETTLE, &LOADS);
        support(&mut l.input, node, json!({"krx": 0.0, "drx": 0.0}));
        near(motion(&solve(&l).unwrap(), 14).0, motion(&line(PATH, SETTLE, &LOADS).solve(HINGE), 14).0, 1e-12);
    }
}
