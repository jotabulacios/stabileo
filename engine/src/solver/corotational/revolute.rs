//! Finite-rotation revolute joints between the frames of a 3D co-rotational model.
//!
//! A joint couples two coincident nodes. Both translate together, and the slave's rotation is
//!
//! ```text
//! u_s = u_m,    R_s = R_m · exp(φ·a₀)
//! ```
//!
//! where `a₀` is the hinge axis in the undeformed model and `φ` the turn of the joint. The axis
//! is carried by the pipes: it stands at a = R_m·a₀ = R_s·a₀, however far they turn together.
//! An EqualDOF tie of two rotation components is this joint only for infinitesimal rotations,
//! because it leaves the axis where it was and subtracts rotation vectors.
//!
//! The constraint is eliminated, not penalised. The unknowns at a joint are the master's
//! displacement and spin and φ; the slave's spin is δθ_s = δθ_m + a·δφ, and by virtual work the
//! equilibrium equations are
//!
//! ```text
//! f_m + f_s = 0,    m_m + m_s = 0,    a·m_s = 0
//! ```
//!
//! Rotations are updated by composition (exp(δθ)·R), so every iterate satisfies the joint to
//! rounding, and a step is accepted on the residual of these equations alone, under the
//! caller's tolerance. The tangent only decides how fast that state is reached.
//!
//! Next to revolute joints, an EqualDOF constraint on the three translations of two coincident
//! nodes is a ball joint: u_s = u_m with every rotation free, hence f_m + f_s = 0, m_m = 0 and
//! m_s = 0. It is exact for finite rotations, because the tie has no arm and couples no
//! rotation, and its translations are eliminated together with those of the revolute joints.
//!
//! Either node of a joint may also stand on grounded rotational springs. As at every other node,
//! the moment on the node about global axis i is −k_i·ψ_i, with ψ the total rotation vector of
//! that node. It is an external action: it enters the equations above with the members' moments
//! and is reported in the reactions, not in the moment of the joint. Its tangent keeps k_i alone,
//! which leaves the residual exact; the stability check sees the spring through that same k_i, not
//! through the variation of ψ with the spin, which differs from it by terms of order ψ. ψ is
//! unique only below half a turn, so larger turns of a node on springs are refused.
//!
//! The members are those of [`solve_corotational_3d`], with the limits of their formulation.

use super::super::convergence::EquilibriumMetric;
use super::*;

/// Smallest pivot of the tangent, scaled to unit diagonal, that still counts as stiffness.
const MIN_PIVOT: f64 = 1e-12;

/// Halvings of a load increment that does not converge as one step.
const MAX_HALVINGS: u32 = 6;

/// Iterations without a new smallest residual after which a part of an increment is given up.
/// The undivided increment always has the caller's whole budget.
const STALLED: usize = 15;

/// A frictionless hinge between two coincident nodes that share no member.
#[derive(Debug, Clone, PartialEq)]
pub struct RevoluteJoint3D {
    pub master_node: usize,
    pub slave_node: usize,
    /// Hinge axis in the undeformed model, global components, any nonzero length.
    pub axis: [f64; 3],
}

/// A joint in the solved state.
#[derive(Debug, Clone, PartialEq)]
pub struct RevoluteState3D {
    pub master_node: usize,
    pub slave_node: usize,
    /// Turn of the slave relative to the master about the axis (rad, right-handed). It is
    /// accumulated, not wrapped to one revolution.
    pub turn: f64,
    /// Unit axis in the deformed configuration, global components.
    pub axis: [f64; 3],
    /// Force the joint exerts on the slave node (kN, global). The master receives the opposite.
    pub force: [f64; 3],
    /// Moment the joint exerts on the slave node (kN·m, global), normal to `axis` within the
    /// solution tolerance. The master receives the opposite.
    pub moment: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct RevoluteResult3D {
    /// Always converged at the full load. Revolute joint forces are in `joints`; those of ball
    /// joints are in `results.constraint_forces`, as the force on the slave node (kN, global).
    pub solution: CorotationalResult3D,
    /// One state per joint, in input order.
    pub joints: Vec<RevoluteState3D>,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Rotation vector of exp(`left`)·exp(`right`), on the branch nearest to `near`.
fn composed(left: [f64; 3], right: [f64; 3], near: [f64; 3]) -> [f64; 3] {
    let v = rotation_vector_delta(&compose_rotation_deltas(&rotation_delta(left), &rotation_delta(right)));
    let angle = dot(v, v).sqrt();
    let size = dot(near, near).sqrt();
    // The identity has no axis of its own: whole turns continue about the previous one.
    let axis = if angle > 0.0 {
        v.map(|c| c / angle)
    } else if size > 0.0 {
        near.map(|c| c / size)
    } else {
        return v;
    };
    let turns = ((dot(near, axis) - angle) / std::f64::consts::TAU).round();
    if turns == 0.0 { v } else { axis.map(|c| c * (angle + std::f64::consts::TAU * turns)) }
}

/// Displacements of every DOF and turns of the revolute joints.
#[derive(Clone)]
struct State {
    // Low parts of the translations travel with the accepted state on a retry.
    low: Vec<f64>,
    u: Vec<f64>,
    turns: Vec<f64>,
}

struct Load {
    factor: f64,
    f_ext: Vec<f64>,
}

/// Free translations of the two nodes of a ball joint.
struct Ball {
    master: [usize; 3],
    slave: [usize; 3],
}

struct Joint {
    /// Global DOFs of the two nodes, translations first.
    master: [usize; 6],
    slave: [usize; 6],
    axis: [f64; 3],
}

impl Joint {
    fn current_axis(&self, u: &[f64]) -> [f64; 3] {
        rotate_by([3, 4, 5].map(|k| u[self.master[k]]), &self.axis)
    }
}

/// Condensation of the free DOFs onto the independent ones, for a given set of current axes.
/// The slave's DOFs are eliminated and each joint adds its turn after the other unknowns.
struct Condensation {
    /// Independent unknowns that each free DOF follows, with their coefficients.
    rows: Vec<Vec<(usize, f64)>>,
    n: usize,
}

impl Condensation {
    fn new(joints: &[Joint], balls: &[Ball], axes: &[[f64; 3]], nf: usize) -> Self {
        let slaves: std::collections::HashSet<usize> = joints.iter().flat_map(|j| j.slave)
            .chain(balls.iter().flat_map(|b| b.slave))
            .collect();
        let mut rows = vec![Vec::new(); nf];
        let mut n = 0;
        for (_, row) in rows.iter_mut().enumerate().filter(|(dof, _)| !slaves.contains(dof)) {
            *row = vec![(n, 1.0)];
            n += 1;
        }
        for ball in balls {
            for k in 0..3 {
                rows[ball.slave[k]] = rows[ball.master[k]].clone();
            }
        }
        for (joint, axis) in joints.iter().zip(axes) {
            for k in 0..6 {
                rows[joint.slave[k]] = rows[joint.master[k]].clone();
            }
            for k in 0..3 {
                rows[joint.slave[3 + k]].push((n, axis[k]));
            }
            n += 1;
        }
        Self { rows, n }
    }

    fn vector(&self, free: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n];
        for (row, value) in self.rows.iter().zip(free) {
            for &(q, c) in row {
                out[q] += c * value;
            }
        }
        out
    }

    fn expand(&self, q: &[f64]) -> Vec<f64> {
        self.rows.iter().map(|row| row.iter().map(|&(i, c)| c * q[i]).sum()).collect()
    }

    /// Projected tangent, made symmetric. `slave_moments` are the moments (internal less
    /// applied) on the slaves: the axis turns with the master, and the second variation of the
    /// slave's rotation, ½·δφ·δθ_m × a, does work on them.
    fn tangent(&self, entries: &[(usize, usize, f64)], joints: &[Joint], axes: &[[f64; 3]], slave_moments: &[[f64; 3]]) -> CscMatrix {
        let n = self.n;
        let mut rows = Vec::with_capacity(entries.len());
        let mut cols = Vec::with_capacity(entries.len());
        let mut values = Vec::with_capacity(entries.len());
        let mut add = |row, col, value| {
            rows.push(row);
            cols.push(col);
            values.push(value);
        };
        // Assembly emits both directions. CSC folds them into one triangle:
        // symmetrize AFTER projection, since distinct full DOFs can coincide
        // on the reduced diagonal. Keep K_fr out of this symmetric block.
        for &(i, j, value) in entries {
            if j >= self.rows.len() { continue; }
            for &(p, a) in &self.rows[i] {
                for &(q, b) in &self.rows[j] {
                    let v = a * value * b;
                    add(p, q, if p == q { v } else { 0.5 * v });
                }
            }
        }
        for (index, ((joint, axis), moment)) in joints.iter().zip(axes).zip(slave_moments).enumerate() {
            let turn = n - joints.len() + index;
            let coupling = cross(*axis, *moment);
            for k in 0..3 {
                let spin = self.rows[joint.master[3 + k]][0].0;
                add(turn, spin, 0.5 * coupling[k]);
            }
        }
        CscMatrix::from_triplets(n, &rows, &cols, &values)
    }
}

/// The free residual or load with the forces the joints carry cancelled, still one entry per DOF
/// so that the equilibrium metric weighs moments against forces as it always does.
fn balanced(full: &[f64], joints: &[Joint], balls: &[Ball], axes: &[[f64; 3]]) -> Vec<f64> {
    let mut out = full.to_vec();
    for ball in balls {
        for k in 0..3 {
            out[ball.master[k]] += full[ball.slave[k]];
            out[ball.slave[k]] = 0.0;
        }
    }
    for (joint, axis) in joints.iter().zip(axes) {
        for k in 0..6 {
            out[joint.master[k]] += full[joint.slave[k]];
            out[joint.slave[k]] = 0.0;
        }
        let about = dot([3, 4, 5].map(|k| full[joint.slave[k]]), *axis);
        for k in 0..3 {
            out[joint.slave[3 + k]] = about * axis[k];
        }
    }
    out
}

/// A mechanism, or a state that is not a stable equilibrium, has no answer to report.
fn refuse_unstable(mut k: CscMatrix, cache: &mut Option<SparseSymbolicCache>, state: &str) -> Result<(), String> {
    let scale = k.diagonal();
    let stable = scale.iter().all(|d| d.is_finite() && *d > 0.0) && {
        for j in 0..k.n {
            for p in k.col_ptr[j]..k.col_ptr[j + 1] {
                k.values[p] /= scale[k.row_idx[p]].sqrt() * scale[j].sqrt();
            }
        }
        if k.n < SPARSE_THRESHOLD {
            let mut l = k.to_dense_symmetric();
            cholesky_decompose(&mut l, k.n) && (0..k.n).all(|i| l[i * k.n + i].powi(2) > MIN_PIVOT)
        } else {
            // No LU fallback for acceptance. A solvable indefinite system
            // still fails the positive stiffness check at a converged state.
            crate::solver::sparse_tangent::cached_numeric(cache, &k).is_some_and(|l| {
                (0..k.n).all(|i| l.l_values[l.symbolic.l_col_ptr[i]].powi(2) > MIN_PIVOT)
            })
        }
    };
    if stable {
        Ok(())
    } else {
        Err(format!(
            "Co-rotational 3D with revolute joints: the tangent stiffness is not positive definite {state}; \
             the structure is a mechanism or has lost stability"
        ))
    }
}

/// Node pairs of the ball joints that `constraints` describe; anything else is refused.
fn ball_pairs(constraints: &[Constraint]) -> Result<Vec<[usize; 2]>, String> {
    constraints.iter().enumerate().map(|(index, constraint)| {
        let refuse = |why: String| Err(format!(
            "Revolute joints are solved together with no constraints other than ball joints (EqualDOF on the \
             translations 0, 1 and 2 of two coincident nodes): constraint {index} {why}"
        ));
        let Constraint::EqualDOF(tie) = constraint else {
            return refuse("is a rigid link, diaphragm, eccentric connection or MPC".into());
        };
        let mut dofs = tie.dofs.clone();
        dofs.sort_unstable();
        if dofs != [0, 1, 2] {
            return refuse(format!("ties DOFs {:?}", tie.dofs));
        }
        Ok([tie.master_node, tie.slave_node])
    }).collect()
}

/// Why `support` cannot stand at a joint: it does more than resist rotation elastically.
fn beyond_rotational_springs(support: &SolverSupport3D) -> Option<&'static str> {
    let s = support;
    let acts = |values: &[Option<f64>]| values.iter().flatten().any(|&v| v != 0.0);
    if s.rx || s.ry || s.rz || acts(&[s.kx, s.ky, s.kz]) {
        Some("restrains translation")
    } else if s.rrx || s.rry || s.rrz {
        Some("restrains rotation rigidly")
    } else if s.rw.unwrap_or(false) || acts(&[s.kw]) {
        Some("restrains warping")
    } else if acts(&[s.dx, s.dy, s.dz, s.drx, s.dry, s.drz]) {
        Some("prescribes a movement")
    } else if [s.krx, s.kry, s.krz].iter().flatten().any(|k| !k.is_finite() || *k < 0.0) {
        Some("has a rotational spring that is negative or not finite")
    } else {
        None
    }
}

/// Both kinds of joint take two coincident frame nodes, used by no other joint and supported by
/// grounded rotational springs at most.
fn checked_joints(
    input: &SolverInput3D, joints: &[RevoluteJoint3D], balls: &[[usize; 2]], dof_num: &DofNumbering,
) -> Result<(Vec<Joint>, Vec<Ball>), String> {
    let nodes = input.nodes_by_id();
    let framed: std::collections::HashSet<usize> = crate::ordered::values(&input.elements)
        .filter(|e| e.elem_type == "frame")
        .flat_map(|e| [e.node_i, e.node_j])
        .collect();
    let mut used = std::collections::HashSet::new();
    let mut check_pair = |name: &str, pair: [usize; 2]| {
        let refuse = |why: String| Err(format!("{name} {why}"));
        for node in pair {
            if !nodes.contains_key(&node) {
                return refuse(format!("refers to node {node}, which does not exist"));
            }
            if !framed.contains(&node) {
                return refuse(format!("needs a frame member at node {node}"));
            }
            if !used.insert(node) {
                return refuse(format!("uses node {node} more than once: each node belongs to one joint"));
            }
            if let Some(why) = crate::ordered::values(&input.supports)
                .filter(|s| s.node_id == node)
                .find_map(beyond_rotational_springs)
            {
                return refuse(format!(
                    "is at node {node}, whose support {why}: only grounded rotational springs may stand at a joint"
                ));
            }
        }
        let [m, s] = pair.map(|n| nodes[&n]);
        if (m.x, m.y, m.z) != (s.x, s.y, s.z) {
            return refuse(format!("joins nodes {} and {}, which do not coincide", pair[0], pair[1]));
        }
        Ok(())
    };
    let dofs = |name: &str, node: usize| -> Result<[usize; 6], String> {
        let mut out = [0; 6];
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = dof_num.global_dof(node, k).filter(|&d| d < dof_num.n_free)
                .ok_or_else(|| format!("{name} needs six free DOFs at node {node}"))?;
        }
        Ok(out)
    };
    let hinges = joints.iter().enumerate().map(|(index, joint)| {
        let name = format!("Revolute joint {index}");
        check_pair(&name, [joint.master_node, joint.slave_node])?;
        // Scaled first, so that no finite axis overflows or underflows.
        let largest = joint.axis.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if joint.axis.iter().any(|v| !v.is_finite()) || largest == 0.0 {
            return Err(format!("{name} has an axis that is zero or not finite"));
        }
        let axis = joint.axis.map(|v| v / largest);
        let length = dot(axis, axis).sqrt();
        Ok(Joint {
            master: dofs(&name, joint.master_node)?,
            slave: dofs(&name, joint.slave_node)?,
            axis: axis.map(|v| v / length),
        })
    }).collect::<Result<Vec<_>, String>>()?;
    let balls = balls.iter().enumerate().map(|(index, &pair)| {
        let name = format!("Ball joint in constraints entry {index}");
        check_pair(&name, pair)?;
        let [master, slave] = [dofs(&name, pair[0])?, dofs(&name, pair[1])?];
        Ok(Ball { master: [0, 1, 2].map(|k| master[k]), slave: [0, 1, 2].map(|k| slave[k]) })
    }).collect::<Result<Vec<_>, String>>()?;
    Ok((hinges, balls))
}

/// Solve a 3D frame with revolute joints by co-rotational large displacement analysis.
///
/// `input` describes the frames alone, the two nodes of each joint unconnected: any EqualDOF tie
/// that stood for the joint must be removed. The one exception to "unconnected" is the ball
/// joint: an EqualDOF constraint on DOFs 0, 1 and 2 of another pair of coincident nodes, whose
/// rotations all stay free. Loads, uniform temperatures and prescribed support
/// translations are ramped together over `n_increments` and mean what they mean in
/// [`solve_corotational_3d`]; loads keep their global direction. `tolerance` applies as given.
///
/// The nodes of both kinds of joint may have grounded rotational springs `krx`, `kry` and `krz`
/// about the global axes, on either node or on both. The reactions report their moments on each
/// node; the `moment` of a [`RevoluteState3D`] is what the hinge alone transmits.
///
/// Refused with an error, never approximated:
/// - no joints; joints whose nodes are missing, apart, reused or without a frame; a zero or
///   non-finite axis;
/// - ball joints whose nodes are missing, apart, without a frame, or used by any other joint of
///   either kind, so three pipes cannot share one ball;
/// - a support at a joint node that is not made of rotational springs alone, and a joint node on
///   such springs that has turned by half a turn or more at a converged increment;
/// - any other entry in `constraints`, any connector, and inclined supports;
/// - everything [`solve_corotational_3d`] refuses;
/// - mechanisms and unstable states: the condensed tangent must be positive definite in the
///   undeformed model and at every converged increment, so a hinge that only tension
///   stabilises is refused too, and so is a straight pipe between two balls, which spins freely;
/// - an increment that does not converge within `max_iter` iterations, neither whole nor in
///   parts down to 1/64 of it, each under the same tolerance;
/// - a residual that stalls above `tolerance` at the rounding level of the displacements, as it
///   does next to very short stiff members: the error says so, and shorter steps are not tried.
///
/// Large systems use a sparse projected tangent and reuse its symbolic factorization.
pub fn solve_corotational_3d_revolute(
    input: &SolverInput3D,
    joints: &[RevoluteJoint3D],
    max_iter: usize,
    tolerance: f64,
    n_increments: usize,
) -> Result<RevoluteResult3D, String> {
    if joints.is_empty() {
        return Err("No revolute joints given: use solve_corotational_3d".into());
    }
    if n_increments == 0 {
        return Err("Number of load increments must be at least 1".into());
    }
    if max_iter == 0 {
        return Err("Max iterations must be at least 1".into());
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err("Convergence tolerance must be finite and positive".into());
    }
    if !input.connectors.is_empty() {
        return Err("Revolute joints are not solved together with connectors".into());
    }
    let ball_pairs = ball_pairs(&input.constraints)?;
    if input.supports.values().any(|s| s.is_inclined.unwrap_or(false)) {
        return Err("Revolute joints are not solved together with inclined supports".into());
    }

    let canonical = crate::solver::member_loads::space_input(input);
    let input = canonical.as_ref();
    crate::solver::linear::validate_input_3d(input)?;
    crate::solver::linear::refuse_initial_free_rotation_loads_3d(input)?;
    let pre_solve = crate::solver::pre_solve_gates::run_pre_solve_gates_3d(input);
    if !(input.plates.is_empty() && input.quads.is_empty() && input.quad9s.is_empty()
        && input.solid_shells.is_empty() && input.curved_shells.is_empty())
    {
        return Err("Corotational 3D solver does not support shell elements".into());
    }
    prescribed_motion::refuse_unsupported_motion(input)?;
    crate::solver::feature_gates::refuse_3d(input, "Corotational analysis", &[crate::solver::feature_gates::Feature::Warping])?;
    refuse_unsupported_thermal_3d(input)?;
    let input = &checked_corotational_frames_3d(input)?;

    let dof_num = DofNumbering::build_3d(input);
    let (n, nf) = (dof_num.n_total, dof_num.n_free);
    let (ties, balls) = checked_joints(input, joints, &ball_pairs, &dof_num)?;
    // Only recovers the forces of the ball joints; the solution does not use it.
    let recovery = FreeConstraintSystem::build_3d(input, &dof_num)?;
    crate::solver::stability::refuse_axial_tips_3d(input, &dof_num, None, std::iter::empty())?;
    let metric = EquilibriumMetric::for_3d(input, &dof_num, None)?;
    let left_hand = input.left_hand.unwrap_or(false);
    let f_total = assembly::assemble_load_vector_3d_dense(input, &external_loads_3d(input), &dof_num, &[]);
    let thermal_force = thermal_force_scale(input);
    let motion = prescribed_motion::SupportMotion::new(input, &dof_num);

    let sprung: Vec<(usize, [usize; 3])> = joints.iter().flat_map(|j| [j.master_node, j.slave_node])
        .chain(ball_pairs.iter().flatten().copied())
        .filter(|&node| input.supports.values()
            .any(|s| s.node_id == node && [s.krx, s.kry, s.krz].iter().flatten().any(|&k| k > 0.0)))
        .filter_map(|node| {
            let d = [3, 4, 5].map(|k| dof_num.global_dof(node, k));
            Some((node, [d[0]?, d[1]?, d[2]?]))
        })
        .collect();

    // Nodes free to turn every way compose their rotations. Where a support holds some
    // components, the others are updated as they are in `solve_corotational_3d`.
    let slaves: std::collections::HashSet<usize> = joints.iter().map(|j| j.slave_node).collect();
    let turning: Vec<[usize; 3]> = dof_num.node_order.iter()
        .filter(|node| !slaves.contains(node))
        .filter_map(|&node| {
            let d = [3, 4, 5].map(|k| dof_num.global_dof(node, k).filter(|&d| d < nf));
            Some([d[0]?, d[1]?, d[2]?])
        })
        .collect();

    let assembled = |u: &[f64], low: &[f64], force: f64, tangent: f64| {
        let mut f_int = vec![0.0; n];
        let mut k = Vec::new();
        let mut add = |i, j, v| {
            if i < nf && v != 0.0 { k.push((i, j, v)); }
        };
        assemble_corotational_3d_impl_with_magnitude(
            input, &dof_num, u, low, &mut f_int, &mut |i, j, v, _| add(i, j, v),
            left_hand, ThermalFactors { force, tangent }, |_, _| {},
        );
        add_spring_contributions_3d(input, &dof_num, u, &mut f_int, &mut add);
        (f_int, k)
    };
    let slave_moments = |f_int: &[f64], f_ext: &[f64]| -> Vec<[f64; 3]> {
        ties.iter().map(|t| [3, 4, 5].map(|k| f_int[t.slave[k]] - f_ext[t.slave[k]])).collect()
    };

    let mut state = State { low: vec![0.0; n], u: vec![0.0; n], turns: vec![0.0; ties.len()] };
    let mut iterations = 0;
    let mut conditioning = None;
    let mut cache = None;
    let mut naturals = member_deformations_3d(input, &dof_num, &state.u, left_hand);
    let mut converged_factor = 0.0;
    let mut joint_forces = vec![0.0; n];

    {
        let axes: Vec<_> = ties.iter().map(|t| t.axis).collect();
        let condensed = Condensation::new(&ties, &balls, &axes, nf);
        let k = condensed.tangent(&assembled(&state.u, &state.low, 0.0, 0.0).1, &ties, &axes, &vec![[0.0; 3]; ties.len()]);
        refuse_unstable(k, &mut cache, "in the undeformed model")?;
    }

    // What the tolerance is compared with, for a force vector out of balance at a state.
    let relative = |force: &[f64], u: &[f64], axes: &[[f64; 3]], load: &Load| {
        let unbalance = balanced(force, &ties, &balls, axes);
        let applied = balanced(&load.f_ext, &ties, &balls, axes);
        match &motion {
            _ if thermal_force != 0.0 && metric.free_norm(&applied, None) == 0.0 => {
                metric.residual_against(&unbalance, load.factor * thermal_force, None)
            }
            None => metric.relative_residual(&unbalance, &applied, None, None),
            Some(motion) => motion.relative_error(&metric, &unbalance, &applied, load.factor, None, || {
                prescribed_motion::largest_member_force(input, &dof_num, u, left_hand)
            }),
        }
    };
    // Residual that remains because the displacements are rounded to double precision: half a
    // unit in the last place of each one, through the stiffness of every member it moves. In a
    // short member that is of the order of 12EI/L³ times the rounding of its translations.
    let rounding = |u: &[f64], load: &Load| {
        let mut force = vec![0.0f64; n];
        for (i, j, v) in assembled(u, &[], load.factor, load.factor).1 {
            force[i] = force[i].hypot(0.5 * f64::EPSILON * v * u[j]);
        }
        let axes: Vec<_> = ties.iter().map(|t| t.current_axis(u)).collect();
        relative(&force, u, &axes, load)
    };
    let translations: Vec<_> = dof_num.map.iter()
        .filter_map(|(&(_, axis), &d)| (axis < 3 && d < nf).then_some(d)).collect();
    // The state after a Newton step, its rotations composed.
    let advanced = |from: &State, condensed: &Condensation, step: &[f64]| {
        let before = &from.u;
        let delta = condensed.expand(step);
        let mut u = before.clone();
        let mut turns = from.turns.clone();
        for (at, d) in u.iter_mut().zip(&delta) {
            *at += d;
        }
        // TwoSum retains the part of a Newton step smaller than one ulp
        // of a node's travel. It matters in the difference across a stiff stub.
        let mut low = from.low.clone();
        for &d in &translations {
            let inc = delta[d] + low[d];
            let sum = before[d] + inc;
            let b = sum - before[d];
            low[d] = (before[d] - (sum - b)) + (inc - b);
            u[d] = sum;
        }
        for dofs in &turning {
            let psi = dofs.map(|d| before[d]);
            for (d, v) in dofs.iter().zip(composed(dofs.map(|d| delta[d]), psi, psi)) {
                u[*d] = v;
            }
        }
        for (index, tie) in ties.iter().enumerate() {
            turns[index] += step[condensed.n - ties.len() + index];
            let master = [3, 4, 5].map(|k| u[tie.master[k]]);
            let near = [3, 4, 5].map(|k| before[tie.slave[k]]);
            let slave = composed(master, tie.axis.map(|a| a * turns[index]), near);
            for k in 0..3 {
                u[tie.slave[k]] = u[tie.master[k]];
                u[tie.slave[3 + k]] = slave[k];
            }
        }
        State { u, turns, low }
    };

    // Position within the current increment, in parts of 2^MAX_HALVINGS, and the step tried next.
    const WHOLE: u32 = 1 << MAX_HALVINGS;
    let (mut increment, mut done, mut part) = (1, 0u32, WHOLE);
    while increment <= n_increments {
        let load_factor = if done + part == WHOLE {
            increment as f64 / n_increments as f64
        } else {
            ((increment - 1) as f64 + (done + part) as f64 / WHOLE as f64) / n_increments as f64
        };
        let divided = part < WHOLE;
        let load = Load { factor: load_factor, f_ext: f_total.iter().map(|f| load_factor * f).collect() };
        let mut trial = state.clone();
        let mut supports_to = motion.as_ref().map(|m| m.at(load_factor));
        let mut failure = None;
        let mut converged = false;
        let (mut best, mut best_at, mut best_u) = (f64::INFINITY, 0, Vec::new());
        for iter in 0..max_iter {
            iterations += 1;
            let predictor = iter == 0 && thermal_force != 0.0;
            let axes: Vec<_> = ties.iter().map(|t| t.current_axis(&trial.u)).collect();
            let (f_int, k) = assembled(&trial.u, &trial.low, load_factor, if predictor { converged_factor } else { load_factor });
            let residual: Vec<f64> = load.f_ext.iter().zip(&f_int).map(|(e, i)| e - i).collect();
            // Not a state of this increment until the supports have moved.
            let error = if supports_to.is_some() { f64::INFINITY } else { relative(&residual, &trial.u, &axes, &load) };
            let condensed = Condensation::new(&ties, &balls, &axes, nf);
            if error < tolerance {
                let k = if predictor { assembled(&trial.u, &trial.low, load_factor, load_factor).1 } else { k };
                let k = condensed.tangent(&k, &ties, &axes, &slave_moments(&f_int, &load.f_ext));
                refuse_unstable(k, &mut cache, &format!("at load factor {load_factor}"))?;
                joint_forces = residual.iter().map(|r| -r).collect();
                converged = true;
                break;
            }
            if error < best {
                (best, best_at) = (error, iter);
                best_u.clone_from(&trial.u);
            } else if divided && iter - best_at >= STALLED {
                break;
            }

            let mut r_f = residual[..nf].to_vec();
            if let Some(to) = &supports_to {
                let step: Vec<f64> = to.iter().zip(&trial.u[nf..]).map(|(to, at)| to - at).collect();
                // Use the original free-to-restrained block before eliminating joints.
                for &(i, j, value) in &k {
                    if j >= nf { r_f[i] -= value * step[j - nf]; }
                }
            }
            let k = condensed.tangent(&k, &ties, &axes, &slave_moments(&f_int, &load.f_ext));
            let rhs = condensed.vector(&r_f);
            let step = if k.n < SPARSE_THRESHOLD {
                solve_free_dofs(&k.to_dense_symmetric(), &rhs, k.n, &mut conditioning)
            } else {
                crate::solver::sparse_tangent::solve_joint_tangent(&k, &rhs, &mut cache, &mut conditioning)
            };
            let step = match step {
                Ok(step) if step.iter().all(|v| v.is_finite()) => step,
                Ok(_) => break,
                Err(why) => {
                    failure = Some(why);
                    break;
                }
            };
            trial = advanced(&trial, &condensed, &step);
            if let Some(to) = supports_to.take() {
                trial.u[nf..].copy_from_slice(&to);
            }
        }
        if !converged {
            // The floor falls no faster than the load, so shorter steps cannot pass under it.
            let floor = if best.is_finite() { rounding(&best_u, &load) } else { 0.0 };
            if best <= floor {
                return Err(format!(
                    "Co-rotational 3D with revolute joints did not converge at load factor {load_factor} \
                     (last converged {converged_factor}): the residual stalled at {best:.1e}, above the tolerance \
                     {tolerance:.1e} but within the rounding of the displacements (about {floor:.1e}); \
                     a member is too short for its stiffness"
                ));
            }
            if part > 1 {
                part /= 2;
                continue;
            }
            return Err(failure.unwrap_or_else(|| format!(
                "Co-rotational 3D with revolute joints did not converge at load factor {load_factor} \
                 (last converged {converged_factor}; smallest residual {best:.1e} against {tolerance:.1e}); \
                 use more load increments or iterations"
            )));
        }
        let u = &trial.u;
        // A step that lands on another branch is too long as well.
        naturals = match on_one_branch_3d(input, &dof_num, (&state.u, &naturals), u, left_hand) {
            Ok(now) => now,
            Err(_) if part > 1 => {
                part /= 2;
                continue;
            }
            Err(why) => return Err(why),
        };
        for &(node, dofs) in &sprung {
            let psi = dofs.map(|d| u[d]);
            let angle = dot(psi, psi).sqrt();
            if angle >= std::f64::consts::PI {
                return Err(format!(
                    "Co-rotational 3D with revolute joints: joint node {node} has turned {angle:.3} rad at load factor \
                     {load_factor}; its grounded rotational springs are defined only below half a turn"
                ));
            }
        }
        state = trial;
        converged_factor = load_factor;
        done += part;
        if done == WHOLE {
            (increment, done) = (increment + 1, 0);
        }
        // Lengthen the step again where the coarser division allows it.
        if part < WHOLE && done % (2 * part) == 0 {
            part *= 2;
        }
    }
    let State { u, turns, low } = state;

    let mut results = build_precise_results_3d(input, &dof_num, &u, &low, left_hand, &recovery, pre_solve, &[])?;
    let issues = &mut results.structured_diagnostics;
    crate::known_issues::attach(issues, conditioning.into_iter().collect());
    crate::known_issues::attach(issues, crate::known_issues::for_3d(input, crate::known_issues::Analysis::Corotational));
    if naturals.iter().any(|d| d.natural > crate::known_issues::NL3_NATURAL_ROTATION) {
        crate::known_issues::attach(issues, vec![crate::known_issues::corotational_natural_rotation()]);
    }
    crate::known_issues::refuse(issues)?;

    let states = joints.iter().zip(&ties).zip(&turns).map(|((joint, tie), &turn)| RevoluteState3D {
        master_node: joint.master_node,
        slave_node: joint.slave_node,
        turn,
        axis: tie.current_axis(&u),
        force: [0, 1, 2].map(|k| joint_forces[tie.slave[k]]),
        moment: [3, 4, 5].map(|k| joint_forces[tie.slave[k]]),
    }).collect();
    Ok(RevoluteResult3D {
        solution: CorotationalResult3D {
            results,
            iterations,
            converged: true,
            load_increments: n_increments,
            load_factor: 1.0,
            max_displacement: compute_max_displacement_3d(&dof_num, &u),
        },
        joints: states,
    })
}

/// Restrained force of the uniform temperatures, EA·α·ΔT over the heated members: the
/// convergence reference where nothing else loads the structure.
fn thermal_force_scale(input: &SolverInput3D) -> f64 {
    let e: std::collections::HashMap<_, _> = input.materials.values().map(|m| (m.id, m.e * 1000.0)).collect();
    let a: std::collections::HashMap<_, _> = input.sections.values().map(|s| (s.id, s.a)).collect();
    let strains = uniform_thermal_strains_3d(input);
    crate::ordered::values(&input.elements)
        .filter_map(|el| Some(e[&el.material_id] * a[&el.section_id] * strains.get(&el.id)?))
        .fold(0.0, f64::hypot)
}

#[cfg(test)]
mod tests;
