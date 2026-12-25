//! Increments that do not converge in one step, and residuals that rounding holds up.

use super::*;

/// A pipe line with a straight pipe of length `stub` on each side of the joint and a load on it.
fn stubbed(stub: f64, inertia: f64, p: f64) -> Model {
    let a = [[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [6.0, 5.0 - stub, 1.0], [6.0, 5.0, 1.0]];
    let b = [[6.0, 5.0, 1.0], [6.0, 5.0 + stub, 1.0], [7.0, 9.0, 3.0], [12.0, 9.0, 0.0]];
    let mut m = model(&a, &b, 2, 2.0 * inertia, (FIXED, [0.0; 3]), |node, _| json!([nodal(node, [0.3 * p, 0.0, -p], [0.0; 3])]));
    for s in m.input.sections.values_mut() {
        (s.iy, s.iz) = (inertia, inertia);
    }
    m
}

/// Newton leaves the basin of attraction when the whole load is applied to these slender pipes.
/// The increment is divided, and must end where a finely stepped solve ends.
#[test]
fn an_increment_too_long_for_newton_is_divided_and_reaches_the_same_equilibrium() {
    let m = stubbed(0.5, 1e-2 * I, 100.0);
    let solve = |increments| solve_corotational_3d_revolute(&m.input, &[m.joint(AXIS)], 60, 1e-7, increments).unwrap();
    let (one, many) = (solve(1), solve(64));
    // More iterations than one step may take: it was divided.
    assert!(one.solution.iterations > 60, "{}", one.solution.iterations);
    assert_eq!((one.solution.load_increments, one.solution.load_factor), (1, 1.0));
    for node in 1..=m.last {
        let ((u, psi), (v, chi)) = (motion(&one, node), motion(&many, node));
        near(u, v, 1e-5);
        near(psi, chi, 1e-5);
    }
    near(one.joints[0].force, many.joints[0].force, 1e-3);
    // The reactions carry the whole load: nothing was accepted short of it.
    let force = one.solution.results.reactions.iter().fold([30.0, 0.0, -100.0], |f, r| add(f, [r.fx, r.fy, r.fz]));
    near(force, [0.0; 3], 1e-3);
}

/// A short stiff member multiplies any lost translation by 12EI/L³.
/// Even after improving the displacement arithmetic the extremely short
/// model must pass an independent tangent stability check to be reported.
#[test]
fn short_stubs_balance_and_the_unresolvable_tangent_is_refused() {
    let solve = |stub, count| {
        let m = stubbed(stub, I, 0.1);
        solve_corotational_3d_revolute(&m.input, &[m.joint(AXIS)], 60, 1e-7, count)
    };
    assert!(solve(1e-3, 4).is_err());
    let a = solve(0.05, 4).unwrap();
    let b = solve(0.05, 8).unwrap();
    near(a.joints[0].force, b.joints[0].force, 1e-7);
    for result in [a, b] {
        let force = result.solution.results.reactions.iter()
            .fold([0.03, 0.0, -0.1], |f, r| add(f, [r.fx, r.fy, r.fz]));
        near(force, [0.0; 3], 1e-7);
    }
}
