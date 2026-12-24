//! Prescribed support translations of the 3D co-rotational solve, ramped with the loads.
//!
//! At load factor λ every restrained DOF stands at λ times its prescribed value. Each increment
//! opens with a tangent step from the last converged state, K_ff·Δu_f = R_f − K_fr·Δu_r, and
//! moves the supports together with the free DOFs. Moving the supports alone first would
//! stretch the members next to them by the whole step, and a rigid translation would start its
//! Newton iteration from a large fictitious axial force.
//!
//! [`solve_corotational_3d_curved`] adds a bow b to that path: u(λ) = λ·d + 4λ(1−λ)·b. It is the
//! midpoint offset from the straight path and vanishes at both ends.
//!
//! EqualDOF ties between free translations of nodes that no support moves may coexist with the
//! motion. They are homogeneous, u_f = C·u_i, and C has no part in the restrained DOFs, so the
//! step above is projected whole: Cᵀ·K_ff·C·Δu_i = Cᵀ·(R_f − K_fr·Δu_r).

use super::super::convergence::EquilibriumMetric;
use super::*;

/// Residual, relative to the elastic force K_fr·u_r of the prescribed motion, that rounding the
/// displacements alone leaves behind.
const ROUND_OFF: f64 = 256.0 * f64::EPSILON;

/// Midpoint offset (m) of the path of each node along the global axes.
pub(super) type Bow = std::collections::BTreeMap<usize, [f64; 3]>;

pub(super) struct SupportMotion {
    /// Final displacement of each restrained DOF (global index minus `n_free`).
    target: Vec<f64>,
    /// Midpoint offset of each restrained DOF, or empty when every path is straight.
    bow: Vec<f64>,
}

impl SupportMotion {
    /// `None` when no support moves, so that such a model is solved exactly as without this module.
    pub(super) fn new(input: &SolverInput3D, dof_num: &DofNumbering) -> Option<Self> {
        let target = crate::solver::linear::prescribed_displacements_3d(input, dof_num);
        target.iter().any(|&v| v != 0.0).then_some(Self { target, bow: Vec::new() })
    }

    /// As [`Self::new`], along the bowed path. `bow` must have passed [`refuse_unsupported_path`].
    pub(super) fn along(input: &SolverInput3D, dof_num: &DofNumbering, bow: &Bow) -> Option<Self> {
        if is_straight(bow) {
            return Self::new(input, dof_num);
        }
        let target = crate::solver::linear::prescribed_displacements_3d(input, dof_num);
        let mut offsets = vec![0.0; target.len()];
        for (&node, offset) in bow {
            for (axis, &value) in offset.iter().enumerate().filter(|(_, v)| **v != 0.0) {
                let dof = dof_num.global_dof(node, axis).expect("checked bow");
                offsets[dof - dof_num.n_free] = value;
            }
        }
        Some(Self { target, bow: offsets })
    }

    pub(super) fn at(&self, load_factor: f64) -> Vec<f64> {
        let mut at: Vec<f64> = self.target.iter().map(|u| load_factor * u).collect();
        // Zero at λ = 1, so the supports land on the target exactly.
        let share = 4.0 * load_factor * (1.0 - load_factor);
        for (u, b) in at.iter_mut().zip(&self.bow) {
            *u += share * b;
        }
        at
    }

    /// Displacements whose elastic force sets the rounding level of the motion, when they are
    /// not the final ones: a path that returns to its start has no final displacement.
    pub(super) fn rounding_state(&self) -> Option<&[f64]> {
        (!self.bow.is_empty() && self.target.iter().all(|&v| v == 0.0)).then_some(self.bow.as_slice())
    }

    /// Error to compare with the tolerance.
    ///
    /// The applied load is the reference whenever there is one: the elastic force K_fr·u_r of
    /// the motion can be orders of magnitude above every real force (a structure carried along
    /// by its supports has none), and would accept a state that ignores the loads. Without
    /// loads the reference is the largest force in the members that reach a free DOF. A
    /// residual at the rounding level of the motion is zero. With ties, forces are measured on
    /// the independent DOFs, where the forces the ties carry cancel.
    pub(super) fn relative_error(
        &self,
        metric: &EquilibriumMetric,
        residual: &[f64],
        f_ext: &[f64],
        load_factor: f64,
        cs: Option<&FreeConstraintSystem>,
        member_force: impl FnOnce() -> f64,
    ) -> f64 {
        let zero = vec![0.0; residual.len()];
        if metric.relative_residual(residual, &zero, Some(load_factor), cs) <= ROUND_OFF {
            return 0.0;
        }
        if metric.free_norm(f_ext, cs) > 0.0 {
            return metric.relative_residual(residual, f_ext, None, cs);
        }
        let unbalance = metric.free_norm(residual, cs);
        let reference = member_force();
        if unbalance.is_finite() && reference.is_finite() && reference > 0.0 {
            unbalance / reference
        } else {
            f64::INFINITY
        }
    }
}

/// Subtracts K_fr·`step` from the free residual. The tangent is the full dense matrix, or the
/// lower triangle in triplets when `dense` is empty.
pub(super) fn subtract_support_step(
    r_f: &mut [f64],
    step: &[f64],
    dense: &[f64],
    (rows, cols, values): (&[usize], &[usize], &[f64]),
) {
    let (nf, n) = (r_f.len(), r_f.len() + step.len());
    if dense.is_empty() {
        for ((&i, &j), &k) in rows.iter().zip(cols).zip(values) {
            let (restrained, free) = (i.max(j), i.min(j));
            if free < nf && restrained >= nf {
                r_f[free] -= k * step[restrained - nf];
            }
        }
    } else {
        for (i, r) in r_f.iter_mut().enumerate() {
            *r -= step.iter().enumerate().map(|(j, s)| dense[i * n + nf + j] * s).sum::<f64>();
        }
    }
}

/// Largest end force (moments over the member length) of the members that reach a free DOF.
pub(super) fn largest_member_force(input: &SolverInput3D, dof_num: &DofNumbering, u: &[f64], left_hand: bool) -> f64 {
    let coupled: std::collections::HashSet<usize> = crate::ordered::values(&input.elements)
        .filter(|e| dof_num.element_dofs(e.node_i, e.node_j).iter().any(|&d| d < dof_num.n_free))
        .map(|e| e.id)
        .collect();
    elastic_corotational_forces_3d(input, dof_num, u, left_hand)
        .iter()
        .filter(|f| coupled.contains(&f.element_id))
        .flat_map(|f| {
            let end = |n: f64, vy: f64, vz: f64, m: [f64; 3]| {
                m.into_iter().fold(n.hypot(vy).hypot(vz), |norm, m| norm.hypot(m / f.length))
            };
            [
                end(f.n_start, f.vy_start, f.vz_start, [f.mx_start, f.my_start, f.mz_start]),
                end(f.n_end, f.vy_end, f.vz_end, [f.mx_end, f.my_end, f.mz_end]),
            ]
        })
        .fold(0.0, f64::max)
}

/// Only translations along the global axes of rigidly restrained DOFs are prescribed; every
/// other nonzero motion is refused by name, and so are the constraints it cannot coexist with.
pub(super) fn refuse_unsupported_motion(input: &SolverInput3D) -> Result<(), String> {
    refuse_unsupported_path(input, &Bow::new())
}

pub(super) fn is_straight(bow: &Bow) -> bool {
    bow.values().flatten().all(|&v| v == 0.0)
}

/// Every node of the bow must exist and every offset must be finite. A nonzero offset needs a
/// translation that a support holds rigidly along that global axis; its final value may be zero.
fn refuse_unsupported_bow(input: &SolverInput3D, bow: &Bow) -> Result<(), String> {
    for (&node, offset) in bow {
        let refuse = |why: String| Err(format!("Invalid support path bow at node {node}: {why}"));
        if !input.nodes.values().any(|n| n.id == node) {
            return refuse("the model has no such node".into());
        }
        for (axis, value) in ["x", "y", "z"].into_iter().zip(offset) {
            if !value.is_finite() {
                return refuse(format!("the offset along {axis} is not finite"));
            }
        }
        if offset.iter().all(|&v| v == 0.0) {
            continue;
        }
        let supports = || input.supports.values().filter(|s| s.node_id == node);
        if supports().any(|s| s.is_inclined.unwrap_or(false)) {
            return refuse("its support is inclined".into());
        }
        for (i, axis) in ["x", "y", "z"].into_iter().enumerate() {
            if offset[i] != 0.0 && !supports().any(|s| support_dofs_3d(s)[i].restrained) {
                return refuse(format!("no support restrains it rigidly along {axis}"));
            }
        }
    }
    Ok(())
}

/// [`refuse_unsupported_motion`] for a path with a bow; nodes that only bow are moving too.
pub(super) fn refuse_unsupported_path(input: &SolverInput3D, bow: &Bow) -> Result<(), String> {
    refuse_unsupported_bow(input, bow)?;
    let mut moving: std::collections::BTreeSet<usize> =
        bow.iter().filter(|(_, b)| b.iter().any(|&v| v != 0.0)).map(|(&node, _)| node).collect();
    for (key, sup) in crate::ordered::entries(&input.supports) {
        let nonzero = |v: Option<f64>| v.filter(|&v| v != 0.0);
        let translations = [("dx", sup.dx), ("dy", sup.dy), ("dz", sup.dz)];
        let rotations = [("drx", sup.drx), ("dry", sup.dry), ("drz", sup.drz)];
        let refuse = |name: &str, why: &str| {
            Err(format!(
                "Corotational analysis does not support prescribed support displacements {why} (support {key}, node {}: {name})",
                sup.node_id
            ))
        };
        if let Some((name, _)) = rotations.into_iter().find(|&(_, v)| nonzero(v).is_some()) {
            return refuse(name, "that are rotations: only translations are ramped");
        }
        let restrained = support_dofs_3d(sup);
        for (i, (name, value)) in translations.into_iter().enumerate() {
            let Some(value) = nonzero(value) else { continue };
            if !value.is_finite() {
                return refuse(name, "that are not finite");
            }
            if sup.is_inclined.unwrap_or(false) {
                return refuse(name, "on inclined supports");
            }
            if !restrained[i].restrained {
                return refuse(name, "in a direction the support does not restrain rigidly");
            }
            moving.insert(sup.node_id);
        }
    }
    if moving.is_empty() {
        return Ok(());
    }
    refuse_unsupported_ties(input, &moving)
}

/// Next to a moving support, only EqualDOF ties between free global translations of nodes that
/// no support moves are solved. Each tied axis may follow one master only: the transform keeps
/// the last of several equations and would drop the others without a word.
fn refuse_unsupported_ties(input: &SolverInput3D, moving: &std::collections::BTreeSet<usize>) -> Result<(), String> {
    // Master node of each tied (slave node, DOF).
    let mut masters = std::collections::HashMap::new();
    for (index, constraint) in input.constraints.iter().enumerate() {
        let refuse = |why: String| {
            Err(format!(
                "Corotational analysis does not support prescribed support displacements (support at node {}) \
                 together with constraints other than EqualDOF ties between free translations of other nodes: \
                 constraint {index} {why}",
                moving.first().copied().unwrap_or_default()
            ))
        };
        let Constraint::EqualDOF(tie) = constraint else {
            return refuse("is a rigid link, diaphragm, eccentric connection or MPC".into());
        };
        if tie.master_node == tie.slave_node {
            return refuse(format!("ties node {} to itself", tie.slave_node));
        }
        if let Some(&dof) = tie.dofs.iter().find(|&&dof| dof > 2) {
            return refuse(format!("ties DOF {dof}, which is not a translation"));
        }
        for node in [tie.master_node, tie.slave_node] {
            if moving.contains(&node) {
                return refuse(format!("ties node {node}, which a support moves"));
            }
            for sup in crate::ordered::values(&input.supports).filter(|s| s.node_id == node) {
                if sup.is_inclined.unwrap_or(false) {
                    return refuse(format!("ties node {node}, which has an inclined support"));
                }
                let held = support_dofs_3d(sup);
                if let Some(&dof) = tie.dofs.iter().find(|&&dof| held[dof].restrained) {
                    return refuse(format!("ties DOF {dof} of node {node}, which a support restrains"));
                }
            }
        }
        for &dof in &tie.dofs {
            if masters.insert((tie.slave_node, dof), tie.master_node).is_some() {
                return refuse(format!("ties DOF {dof} of node {}, which already follows another node", tie.slave_node));
            }
            // Every slave has one master, so a ring closed by this tie leads back to its slave.
            let mut node = tie.master_node;
            while let Some(&next) = masters.get(&(node, dof)) {
                if next == tie.slave_node {
                    return refuse(format!("closes a ring of ties on DOF {dof} of node {next}"));
                }
                node = next;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tie_tests;

#[cfg(test)]
mod curved_tests;
