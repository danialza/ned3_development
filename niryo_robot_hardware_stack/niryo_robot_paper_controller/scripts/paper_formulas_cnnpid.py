#!/usr/bin/env python3
"""
Mathematical formulas from:
Rahimi Nohooji, "Constrained neural adaptive PID control for robot manipulators",
Journal of the Franklin Institute 357 (2020) 3907-3923.

This file is intentionally independent from ROS runtime.
It is a reusable math module that maps paper equations to Python functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


Array = np.ndarray


@dataclass
class TwoLinkRobotParams:
    """Physical parameters used in Section 5 of the paper (2-DOF vertical manipulator)."""

    m1: float = 5.0
    m2: float = 2.0
    L1: float = 1.0
    L2: float = 0.75
    I1: float = 0.2
    I2: float = 0.2
    g: float = 9.81


@dataclass
class AdaptiveNNConfig:
    """Design parameters for Eq. (7) and Eq. (8)."""

    alpha: float = 10.0
    gamma: float = 100.0
    lambda_reg: float = 0.05


@dataclass
class BLFConfig:
    """Design parameters for constrained controller in Eq. (9)."""

    kb: float = 1.0
    C: float = 0.1


def two_link_dynamics_matrices(
    q: Array,
    q_dot: Array,
    params: TwoLinkRobotParams,
) -> Tuple[Array, Array, Array]:
    """
    Section 5 dynamics (simulation model): returns M(q), C(q,q_dot), G(q).

    Inputs:
    - q: [q1, q2] joint angles (rad), shape (2,)
    - q_dot: [q1_dot, q2_dot] joint velocities (rad/s), shape (2,)
    - params: physical parameters of the 2-link robot

    Outputs:
    - M: inertia matrix, shape (2,2)
    - C: Coriolis/centrifugal matrix, shape (2,2)
    - G: gravity vector, shape (2,)
    """
    q1, q2 = q
    q1_dot, q2_dot = q_dot

    p1 = params.m1 * (params.L1 / 2.0) ** 2 + params.m2 * (params.L2 / 2.0) ** 2 + params.I1
    p2 = params.m2 * (params.L2 / 2.0) ** 2 + params.I2
    p3 = params.m2 * params.L1 * (params.L2 / 2.0)
    p4 = params.m1 * (params.L1 / 2.0) + params.m2 * params.L1
    p5 = params.m2 * (params.L2 / 2.0)

    M = np.array(
        [
            [p1 + p2 + 2.0 * p3 * np.cos(q2), p2 + p3 * np.cos(q2)],
            [p2 + p3 * np.cos(q2), p2],
        ],
        dtype=float,
    )

    C = np.array(
        [
            [-p3 * q2_dot * np.sin(q2), -p3 * (q1_dot + q2_dot) * np.sin(q2)],
            [p3 * q1_dot * np.sin(q2), 0.0],
        ],
        dtype=float,
    )

    G = np.array(
        [
            p4 * params.g * np.cos(q1) + p5 * params.g * np.cos(q1 + q2),
            p5 * params.g * np.cos(q1 + q2),
        ],
        dtype=float,
    )
    return M, C, G


def position_error(q_d: Array, q: Array) -> Array:
    """e = q_d - q (used in Eq. (5))."""
    return np.asarray(q_d, dtype=float) - np.asarray(q, dtype=float)


def velocity_error(q_d_dot: Array, q_dot: Array) -> Array:
    """e_dot = q_d_dot - q_dot (used in Eq. (5))."""
    return np.asarray(q_d_dot, dtype=float) - np.asarray(q_dot, dtype=float)


def generalized_error(e: Array, e_int: Array, e_dot: Array, kappa0: float) -> Array:
    """
    Lemma 2 variable (paper symbol: \u03d6-like filtered error):
    z = e_dot + 2*kappa0*e + kappa0^2*e_int

    Inputs:
    - e: position error
    - e_int: integral of position error
    - e_dot: derivative of position error
    - kappa0: positive tuning scalar from Section 3.1

    Output:
    - z: filtered/generalized error
    """
    e = np.asarray(e, dtype=float)
    e_int = np.asarray(e_int, dtype=float)
    e_dot = np.asarray(e_dot, dtype=float)
    return e_dot + 2.0 * kappa0 * e + (kappa0 ** 2) * e_int


def pid_base_gains_from_kappa0(kd: float, kappa0: float) -> Tuple[float, float, float]:
    """
    Section 3.1 gain coupling relations:
    k_p = 2*kappa0*k_d, k_i = kappa0^2*k_d, k_d = k_d

    Output: (k_p, k_i, k_d)
    """
    kp = 2.0 * kappa0 * kd
    ki = (kappa0 ** 2) * kd
    return kp, ki, kd


def adaptive_gain_from_nn(alpha: float, w_hat: Array, h: Array) -> float:
    """
    Eq. (7): kappa_D(t) = alpha * w_hat^T * h

    Inputs:
    - alpha: positive scalar
    - w_hat: estimated NN weights, shape (sigma,)
    - h: RBF basis vector, shape (sigma,)

    Output:
    - kappa_D: adaptive (time-varying) gain component
    """
    w_hat = np.asarray(w_hat, dtype=float).reshape(-1)
    h = np.asarray(h, dtype=float).reshape(-1)
    return float(alpha * np.dot(w_hat, h))


def update_nn_weights(
    w_hat: Array,
    z: Array,
    h: Array,
    config: AdaptiveNNConfig,
    dt: float,
) -> Tuple[Array, Array]:
    """
    Eq. (8) discretized with forward Euler:
    w_hat_dot = gamma * (alpha * ||z||^2 * h - lambda_reg * w_hat)
    w_hat_next = w_hat + dt * w_hat_dot

    Inputs:
    - w_hat: current NN weights
    - z: generalized error vector
    - h: RBF basis output
    - config: adaptive law constants (alpha, gamma, lambda_reg)
    - dt: integration timestep (s)

    Outputs:
    - w_hat_next: updated weights
    - w_hat_dot: current derivative of weights
    """
    w_hat = np.asarray(w_hat, dtype=float).reshape(-1)
    h = np.asarray(h, dtype=float).reshape(-1)
    z = np.asarray(z, dtype=float).reshape(-1)

    z_norm_sq = float(np.dot(z, z))
    w_hat_dot = config.gamma * (config.alpha * z_norm_sq * h - config.lambda_reg * w_hat)
    w_hat_next = w_hat + dt * w_hat_dot
    return w_hat_next, w_hat_dot


def rbf_gaussian_basis(z_in: Array, centers: Array, widths: Array) -> Array:
    """
    Eq. (3): h_i(z) = exp( -||z - mu_i||^2 / (2*rho_i^2) )

    Inputs:
    - z_in: NN input vector Z, shape (q,)
    - centers: matrix of RBF centers, shape (sigma, q)
    - widths: vector of positive widths rho_i, shape (sigma,)

    Output:
    - h: RBF basis vector, shape (sigma,)
    """
    z_in = np.asarray(z_in, dtype=float).reshape(1, -1)
    centers = np.asarray(centers, dtype=float)
    widths = np.asarray(widths, dtype=float).reshape(-1)

    if centers.ndim != 2:
        raise ValueError("centers must be 2D with shape (sigma, q)")
    if centers.shape[0] != widths.shape[0]:
        raise ValueError("centers rows and widths length must match")
    if np.any(widths <= 0.0):
        raise ValueError("all widths must be positive")

    diff = centers - z_in
    dist_sq = np.sum(diff * diff, axis=1)
    denom = 2.0 * (widths ** 2)
    return np.exp(-dist_sq / denom)


def unconstrained_pid_torque(kd: float, kappa_D: float, z: Array) -> Array:
    """
    Eq. (6): tau = K_D * z, where K_D = k_d + kappa_D(t)

    Inputs:
    - kd: constant positive derivative gain
    - kappa_D: adaptive gain term from Eq. (7)
    - z: generalized error vector

    Output:
    - tau: control input vector
    """
    z = np.asarray(z, dtype=float)
    K_D = kd + kappa_D
    return K_D * z


def blf_term(z: Array, kb: float, C: float, eps: float = 1e-9) -> Array:
    """
    Section 4 (Eq. (9) text): K_D_blf = kb / (C^2 - z^2)

    This implementation is element-wise for vector z.
    A small eps keeps denominator away from zero for numeric safety.

    Inputs:
    - z: generalized error vector
    - kb: positive BLF gain
    - C: positive constraint boundary (desired |z_i| < C)
    - eps: small numeric margin

    Output:
    - K_D_blf(z): element-wise barrier gain
    """
    z = np.asarray(z, dtype=float)
    denom = (C ** 2) - (z ** 2)
    denom_safe = np.where(np.abs(denom) < eps, np.sign(denom) * eps + (denom == 0.0) * eps, denom)
    return kb / denom_safe


def constrained_pid_torque(
    kd: float,
    kappa_D: float,
    z: Array,
    blf_cfg: BLFConfig,
) -> Array:
    """
    Eq. (9): tau = K_D_blf_total * z
    with K_D_blf_total = kd + kappa_D + kb/(C^2 - z^2)

    Inputs:
    - kd: constant gain
    - kappa_D: adaptive term from NN
    - z: generalized error
    - blf_cfg: BLF parameters (kb, C)

    Output:
    - tau: constrained control input vector
    """
    z = np.asarray(z, dtype=float)
    K_D_blf = blf_term(z, blf_cfg.kb, blf_cfg.C)
    K_D_total = kd + kappa_D + K_D_blf
    return K_D_total * z


def build_rbf_input(
    e: Array,
    e_dot: Array,
    q: Array,
    z: Array,
    q_ddot_d: Array,
    z_dot: Array,
) -> Array:
    """
    Section 5 suggested RBF input:
    Z = [e^T, e_dot^T, q^T, z^T, q_ddot_d^T, z_dot^T]^T

    Output shape is (6*n,), for n-DOF system.
    """
    return np.concatenate(
        [
            np.asarray(e, dtype=float).reshape(-1),
            np.asarray(e_dot, dtype=float).reshape(-1),
            np.asarray(q, dtype=float).reshape(-1),
            np.asarray(z, dtype=float).reshape(-1),
            np.asarray(q_ddot_d, dtype=float).reshape(-1),
            np.asarray(z_dot, dtype=float).reshape(-1),
        ]
    )


def _demo() -> None:
    """Small numeric demo of formula flow (no ROS, no real robot)."""
    params = TwoLinkRobotParams()
    nn_cfg = AdaptiveNNConfig(alpha=10.0, gamma=100.0, lambda_reg=0.05)
    blf_cfg = BLFConfig(kb=1.0, C=0.1)

    q = np.array([1.0, -1.0])
    q_dot = np.array([0.0, 0.0])
    q_d = np.array([0.8, -0.8])
    q_d_dot = np.array([0.0, 0.0])
    q_d_ddot = np.array([0.0, 0.0])

    e = position_error(q_d, q)
    e_dot = velocity_error(q_d_dot, q_dot)
    e_int = np.zeros_like(e)
    z = generalized_error(e, e_int, e_dot, kappa0=1.0)
    z_dot = np.zeros_like(z)

    Z_in = build_rbf_input(e, e_dot, q, z, q_d_ddot, z_dot)

    sigma = 10
    centers = np.zeros((sigma, Z_in.size))
    widths = np.full((sigma,), 10.0)
    w_hat = np.zeros((sigma,))

    h = rbf_gaussian_basis(Z_in, centers, widths)
    kappa_D = adaptive_gain_from_nn(nn_cfg.alpha, w_hat, h)

    tau_u = unconstrained_pid_torque(kd=10.0, kappa_D=kappa_D, z=z)
    tau_c = constrained_pid_torque(kd=10.0, kappa_D=kappa_D, z=z, blf_cfg=blf_cfg)

    w_hat_next, w_hat_dot = update_nn_weights(w_hat, z, h, nn_cfg, dt=0.001)
    M, C, G = two_link_dynamics_matrices(q, q_dot, params)

    print("e:", e)
    print("z (generalized error):", z)
    print("tau unconstrained:", tau_u)
    print("tau constrained:", tau_c)
    print("w_hat_dot (first 3):", w_hat_dot[:3])
    print("M shape:", M.shape, "C shape:", C.shape, "G shape:", G.shape)
    print("w_hat_next norm:", float(np.linalg.norm(w_hat_next)))


if __name__ == "__main__":
    _demo()
