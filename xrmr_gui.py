# -*- coding: utf-8 -*-
"""
Created on Thu Aug 14 15:08:15 2025

@author: lady6861
"""

# xrmr_gui.py
import sys, ast, traceback
import numpy as np
from dataclasses import dataclass
from typing import List
from PyQt5 import QtCore, QtWidgets
from scipy.optimize import differential_evolution, least_squares

from PyQt5.QtCore import Qt
import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from xraydb import XrayDB

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT

# ----------------- Your model (unchanged) -----------------
@dataclass
class Layer:
    name: str
    thickness: float
    roughness: float
    delta: float
    beta: float
    delta_m: float = 0.0
    beta_m: float = 0.0
    xi: float = 0.0
    phi: float = 0.0
    M: float = 0.0
    def M_unit(self):
        if self.M <= 0: return np.array([0.0, 0.0, 0.0])
        s, c = np.sin(self.xi), np.cos(self.xi)
        return np.array([s*np.cos(self.phi), s*np.sin(self.phi), c])

def k0_from_lambda(wl_A): return 2*np.pi / wl_A
def theta_from_qz(qz, wl_A): return np.arcsin(np.clip(qz * wl_A / (4*np.pi), 0, 1))

def parratt_amplitude(layers: List[Layer], qz: np.ndarray, wl_A: float):
    vac = Layer("vac", 0.0, 0.0, 0.0, 0.0)
    stack = [vac] + layers[:]
    k0 = k0_from_lambda(wl_A)
    dA = np.array([L.thickness*10.0 for L in stack])
    sA = np.array([L.roughness*10.0 for L in stack])
    n  = np.array([1.0 - L.delta + 1j*L.beta for L in stack])
    kz = np.array([k0*np.sqrt(nj**2 - 1.0 + (qz/(2*k0))**2) for nj in n])
    r = np.zeros_like(qz, dtype=complex)
    for j in range(len(stack)-2, -1, -1):
        kzi, kzj1 = kz[j], kz[j+1]
        rj = (kzi - kzj1) / (kzi + kzj1)
        if sA[j+1] > 0:
            rj *= np.exp(-2.0 * kzi * kzj1 * sA[j+1]**2)
        phase = np.exp(2j * kzj1 * dA[j+1])
        r = (rj + r * phase) / (1.0 + rj * r * phase)
    return r
def magnetic_amplitude_andreeva_proj(layers_local, qz_arr, wl_A, proj_idx_local):
    vac = Layer("vac", 0.0, 0.0, 0.0, 0.0)
    stack = [vac] + layers_local[:]
    k0 = 2*np.pi / wl_A
    dA = np.array([L.thickness*10.0 for L in stack])
    n  = np.array([1.0 - L.delta + 1j*L.beta for L in stack], dtype=complex)
    kz = np.array([k0*np.sqrt(nj**2 - 1.0 + (qz_arr/(2*k0))**2) for nj in n])

    # downward Parratt pass to get effective reflectivities from each depth
    r_eff = np.zeros((len(stack), len(qz_arr)), dtype=complex)
    for j in range(len(stack)-2, -1, -1):
        kzi, kzj1 = kz[j], kz[j+1]
        rj = (kzi - kzj1)/(kzi + kzj1)
        phase = np.exp(2j * kzj1 * dA[j+1])
        r_eff[j,:] = (rj + r_eff[j+1,:]*phase) / (1 + rj*r_eff[j+1,:]*phase)

    def theta_from_qz_local(qz, wl):
        return np.arcsin(np.clip(qz * wl / (4*np.pi), 0, 1))

    theta = theta_from_qz_local(qz_arr, wl_A)
    Q = 4*np.pi*np.sin(theta)/wl_A

    Rm = np.zeros_like(qz_arr, dtype=complex)
    depth = 0.0
    for idx, L in enumerate(layers_local):
        if L.thickness <= 0.0:
            continue
        z0 = depth; z1 = depth + L.thickness*10.0
        P = L.M_unit()[proj_idx_local]
        if (L.delta_m != 0.0) or (L.beta_m != 0.0):
            Ns = max(10, int(np.ceil(L.thickness)))
            zc = np.linspace(z0 + (z1-z0)/(2*Ns), z1 - (z1-z0)/(2*Ns), Ns)
            dz = (z1 - z0) / Ns
            Rb = r_eff[1+idx,:]
            SW = np.exp(1j*np.outer(Q, zc))
            Etot_sq = (1.0 + Rb[:,None]*SW)**2
            chi_m = (L.delta_m + 1j*L.beta_m) * P
            pref = (k0*dz)/(2*np.sin(theta) + 1e-30)
            Rm += (pref[:,None] * Etot_sq * chi_m).sum(axis=1)
        depth = z1
    return Rm

# Minimal simulate_Energy using your original (imports stripped for brevity).
# NOTE: To keep this file self-contained, we remove xraydb usage; if you rely on it,
# just paste your full simulate_Energy() here instead. This stub preserves the API shape.
def simulate_Energy(**kwargs):
    """
    Stand-alone XRMR energy scan at fixed qz, using:
      - Parratt recursion for the charge baseline R_iso(E)
      - Andreeva standing-wave integral for the magnetic amplitude R_m(E)
        with COMPLEX χ_m(E) = Δδ(E) + iΔβ(E)
    Returns: I_plus(E), I_minus(E), asym(E)

    ---- Kwargs (all optional; sensible defaults provided) ----
    E_eV: np.ndarray            # energy axis [eV]; default np.linspace(700,740,300)
    qz_fixed: float             # fixed qz [Å^-1]; default 0.20
    I0: float                   # incident scale; default 1.0
    bkg: float                  # background (added to each channel); default 0.0
    projection_axis: str        # 'x'|'y'|'z' for XMCD projection; default 'y'
    magnetic_boost: float       # multiplies Δδ and Δβ together; default 1.0
    add_white_lines: bool       # add Voigt "white line" tweak atop Chantler; default False
    L3: tuple                   # (E0, gamma_L, sigma_G, area) for L3; default (707.0,0.40,0.25,1.0)
    L2: tuple                   # (E0, gamma_L, sigma_G, area) for L2; default (720.0,0.55,0.25,0.7)
    xmcd_scale: float           # XMCD magnitude scaling; default 0.25
    xmcd_ratio: float           # L2 sign/area ratio vs L3 (often negative); default -0.7
    layers: List[Layer]         # custom stack (top->bottom). If omitted, a MgO/Fe/Ru/Fe/Pt demo stack is used.
    fe_density: float           # g/cm^3 for Fe in C(E) conversion; default 7.87
    fe_molar_mass: float        # g/mol for Fe; default 55.845

    Notes:
    - If you pass `layers`, only Fe layers get energy dependence (others remain constant unless you extend models).
    - Set `projection_axis` to match your beamline XMCD geometry.
    """
    # ---- defaults ----
    E = np.asarray(kwargs.get("E_eV", np.linspace(700.0, 740.0, 300)), dtype=float)
    qz_fixed = float(kwargs.get("qz_fixed", 0.20))
    I0 = float(kwargs.get("I0", 1.0))
    bkg = float(kwargs.get("bkg", 1e-7))
    projection_axis = kwargs.get("projection_axis", "y").lower()
    proj_idx = {"x":0, "y":1, "z":2}.get(projection_axis, 1)
    magnetic_boost = float(kwargs.get("magnetic_boost", 1.0))
    add_white_lines = bool(kwargs.get("add_white_lines", True))
    L3 = kwargs.get("L3", (707.0, 0.40, 0.25, 1.0))
    L2 = kwargs.get("L2", (720.0, 0.55, 0.25, 0.7))
    xmcd_scale = float(kwargs.get("xmcd_scale", 1.25))
    xmcd_ratio = float(kwargs.get("xmcd_ratio", 1.7))
    fe_density = float(kwargs.get("fe_density", 7.87))
    fe_molar   = float(kwargs.get("fe_molar_mass", 55.845))

    # ---- build default stack if not provided ----
    layers = kwargs.get("layers", None)
    if layers is None:
        layers = [
            Layer("Pt", thickness=3.0, roughness=0.3, delta=1.0e-5, beta=2.0e-6),
            Layer("Fe_top", thickness=8.0, roughness=0.4, delta=8.0e-5, beta=1.5e-5,
                  xi=np.deg2rad(10), phi=np.deg2rad(90), M=1.0),
            Layer("Ru", thickness=0.8, roughness=0.3, delta=6.0e-6, beta=1.0e-6),
            Layer("Fe_bottom", thickness=8.0, roughness=0.4, delta=8.0e-5, beta=1.5e-5,
                  xi=np.deg2rad(10), phi=np.deg2rad(90), M=1.0),
            Layer("MgO_sub", thickness=0.0, roughness=0.2, delta=5.0e-6, beta=1.0e-7),
        ]

    # ---- Fe Chantler + (optional) Voigt+KK model (charge & magnetic) ----
    xdb_local = XrayDB()
    r_e = 2.8179403262e-5        # Å
    hc_eVA = 12398.419843320025  # eV·Å
    NA = 6.02214076e23           # 1/mol
    def lambda_from_e(E_eV): return hc_eVA / np.asarray(E_eV, dtype=float)
    def number_density_atoms_per_A3(rho_g_cm3, M_g_mol):
        return (rho_g_cm3 * NA / M_g_mol) / 1e24
    def C_conv(E_eV, n_a):
        lam = lambda_from_e(E_eV)
        return (r_e * lam**2 * n_a) / (2*np.pi)
    def gaussian(E, E0, sigmaG, A):
        norm = sigmaG * np.sqrt(2*np.pi); return A*np.exp(-0.5*((E-E0)/sigmaG)**2)/(norm+1e-300)
    def lorentz(E, E0, gL, A):
        return A*(gL/np.pi)/((E-E0)**2 + gL**2)
    def voigt_pseudo(E, E0, sigmaG, gL, A):
        Fg = 2.354820045 * sigmaG; Fl = 2.0 * gL
        F = (Fl**5 + 2.69269*Fl**4*Fg + 2.42843*Fl**3*Fg**2
             + 4.47163*Fl**2*Fg**3 + 0.07842*Fl*Fg**4 + Fg**5)**(1/5)
        eta = 1.36603*(Fl/F) - 0.47719*(Fl/F)**2 + 0.11116*(Fl/F)**3
        eta = np.clip(eta, 0.0, 1.0)
        AL, AG = eta*A, (1.0-eta)*A
        return eta*lorentz(E,E0,gL,AL) + (1.0-eta)*gaussian(E,E0,sigmaG,AG)
    def kk_dispersion(y):
        y = np.asarray(y, dtype=float); yc = y - y.mean()
        Y = np.fft.fft(yc); N = y.size; h = np.zeros(N)
        if N % 2 == 0: h[1:N//2] = 2.0; h[N//2] = 0.0
        else:          h[1:(N+1)//2] = 2.0
        return np.fft.ifft(Y*h).imag

    # Chantler baseline (Fe)
    f1c_fe = np.array(xdb_local.f1_chantler('Fe', E))
    f2c_fe = np.array(xdb_local.f2_chantler('Fe', E))
    C_fe = C_conv(E, number_density_atoms_per_A3(fe_density, fe_molar))
    delta_step_fe = C_fe * f1c_fe
    beta_step_fe  = C_fe * f2c_fe

    # Optional "white lines" (Voigt) on top of Chantler for Fe
    if add_white_lines:
        E0_L3, gL3, sG3, A3 = L3
        E0_L2, gL2, sG2, A2 = L2
        f2_add = voigt_pseudo(E, E0_L3, sG3, gL3, A3) + voigt_pseudo(E, E0_L2, sG2, gL2, A2)
        f1_add_raw = kk_dispersion(f2_add)
        scale_KK   = (np.max(np.abs(f2_add)) / (np.max(np.abs(f1_add_raw)) + 1e-30)) if np.any(f2_add) else 0.0
        f1_add     = 0.6 * scale_KK * f1_add_raw
    else:
        f2_add = 0.0; f1_add = 0.0

    delta_E_fe = delta_step_fe + C_fe * f1_add
    beta_E_fe  = beta_step_fe  + C_fe * f2_add

    # XMCD (Voigt, signed at L3/L2) + KK → Δβ(E), Δδ(E)
    E0_L3, gL3, sG3, A3 = L3
    E0_L2, gL2, sG2, A2 = L2
    A3m = xmcd_scale * A3
    A2m = -xmcd_scale * A2 * xmcd_ratio
    f2m = voigt_pseudo(E, E0_L3, sG3, gL3, A3m) + voigt_pseudo(E, E0_L2, sG2, gL2, A2m)
    f1m_raw = kk_dispersion(f2m)
    scale_KKm = (np.max(np.abs(f2m)) / (np.max(np.abs(f1m_raw)) + 1e-30)) if np.any(f2m) else 0.0
    f1m = 0.6 * scale_KKm * f1m_raw
    delta_m_E_fe = magnetic_boost * (C_fe * f1m)
    beta_m_E_fe  = magnetic_boost * (C_fe * f2m)

    # ---- run reflectivity for each energy ----
    wl = 12398.419843320025 / E
    I_plus  = np.zeros_like(E)
    I_minus = np.zeros_like(E)
    asym    = np.zeros_like(E)

    # Local magnetic amplitude that respects projection axis
    def magnetic_amplitude_andreeva_proj(layers_local, qz_arr, wl_A, proj_idx_local):
        vac = Layer("vac", 0.0, 0.0, 0.0, 0.0)
        stack = [vac] + layers_local[:]
        k0 = 2*np.pi / wl_A
        dA = np.array([L.thickness*10.0 for L in stack])
        n  = np.array([1.0 - L.delta + 1j*L.beta for L in stack], dtype=complex)
        kz = np.array([k0*np.sqrt(nj**2 - 1.0 + (qz_arr/(2*k0))**2) for nj in n])

        r_eff = np.zeros((len(stack), len(qz_arr)), dtype=complex)
        for j in range(len(stack)-2, -1, -1):
            kzi, kzj1 = kz[j], kz[j+1]
            rj = (kzi - kzj1)/(kzi + kzj1)
            phase = np.exp(2j * kzj1 * dA[j+1])
            r_eff[j,:] = (rj + r_eff[j+1,:]*phase) / (1 + rj*r_eff[j+1,:]*phase)

        theta = theta_from_qz(qz_arr, wl_A)
        Q = 4*np.pi*np.sin(theta)/wl_A
        Rm = np.zeros_like(qz_arr, dtype=complex)
        depth = 0.0
        for idx, L in enumerate(layers_local):
            if L.thickness <= 0.0:
                continue
            z0 = depth; z1 = depth + L.thickness*10.0
            P = L.M_unit()[proj_idx_local]  # <-- projection axis
            if (L.delta_m != 0.0) or (L.beta_m != 0.0):
                Ns = max(10, int(np.ceil(L.thickness)))
                zc = np.linspace(z0 + (z1-z0)/(2*Ns), z1 - (z1-z0)/(2*Ns), Ns)
                dz = (z1 - z0) / Ns
                Rb = r_eff[1+idx,:]
                SW = np.exp(1j*np.outer(Q, zc))
                Etot_sq = (1.0 + Rb[:,None]*SW)**2
                chi_m = (L.delta_m + 1j*L.beta_m) * P
                pref = (k0*dz)/(2*np.sin(theta) + 1e-30)
                Rm += (pref[:,None] * Etot_sq * chi_m).sum(axis=1)
            depth = z1
        return Rm

    qz_arr = np.array([qz_fixed], dtype=float)

    for i, wli in enumerate(wl):
        # energy-dependent layer copies (Fe layers get δ(E),β(E),Δδ(E),Δβ(E))
        le = []
        for L in layers:
            dE, bE, dmE, bmE = L.delta, L.beta, L.delta_m, L.beta_m
            if "fe" in L.name.lower():
                dE  = float(delta_E_fe[i])
                bE  = float(beta_E_fe[i])
                dmE = float(delta_m_E_fe[i])
                bmE = float(beta_m_E_fe[i])
            le.append(Layer(L.name, L.thickness, L.roughness, dE, bE,
                            delta_m=dmE, beta_m=bmE, xi=L.xi, phi=L.phi, M=L.M))
        R_iso = parratt_amplitude(le, qz_arr, wli)
        R_m   = magnetic_amplitude_andreeva_proj(le, qz_arr, wli, proj_idx)
        I_p   = I0 * np.abs(R_iso + R_m)**2 + bkg
        I_m   = I0 * np.abs(R_iso - R_m)**2 + bkg
        I_plus[i]  = I_p[0]
        I_minus[i] = I_m[0]
        asym[i]    = (I_p[0] - I_m[0]) / (I_p[0] + I_m[0] + 1e-300)

    return I_plus, I_minus, asym
# -------------------------------------------------------------------------------
def simulate_qz_line(qz_vals, E_fixed_eV, layers, projection_axis="y",
                     L3=None, L2=None, xmcd_scale=1.25, xmcd_ratio=1.7, magnetic_boost=1.0,
                     fe_density=7.87, fe_molar_mass=55.845, add_white_lines=True,
                     I0=1.0, bkg=1e-7):
    # Reuse simulate_Energy’s Fe line-shape machinery by calling it at single E per qz
    # This is simple (and plenty fast for DE with moderate Nq).
    qz_vals = np.asarray(qz_vals, dtype=float)
    I_plus  = np.zeros_like(qz_vals)
    I_minus = np.zeros_like(qz_vals)
    Asym    = np.zeros_like(qz_vals)
    for i, q in enumerate(qz_vals):
        Ip, Im, A = simulate_Energy(
            E_eV=np.array([E_fixed_eV], dtype=float),
            qz_fixed=float(q),
            layers=layers,
            projection_axis=projection_axis,
            L3=L3, L2=L2,
            xmcd_scale=xmcd_scale, xmcd_ratio=xmcd_ratio,
            magnetic_boost=magnetic_boost,
            fe_density=fe_density, fe_molar_mass=fe_molar_mass,
            add_white_lines=add_white_lines,
            I0=I0, bkg=bkg
        )
        I_plus[i], I_minus[i], Asym[i] = float(Ip[0]), float(Im[0]), float(A[0])
    return I_plus, I_minus, Asym

# ----------------- Matplotlib canvas -----------------
class MplCanvas(FigureCanvasQTAgg):
    def __init__(self):
        self.fig = plt.Figure(figsize=(12, 7))
        super().__init__(self.fig)
        # Layout: 3 colormaps on top, 2x2 on bottom (stacked pairs)
        gs_outer = self.fig.add_gridspec(nrows=2, ncols=1, height_ratios=[2.0, 1.4], hspace=0.35)
        self.gs_top = gs_outer[0].subgridspec(1, 3, wspace=0.28)
        self.gs_bot = gs_outer[1].subgridspec(1, 2, wspace=0.30)

        self.ax_pc = self.fig.add_subplot(self.gs_top[0, 0])
        self.ax_nc = self.fig.add_subplot(self.gs_top[0, 1])
        self.ax_as = self.fig.add_subplot(self.gs_top[0, 2])

        bl = self.gs_bot[0].subgridspec(2, 1, hspace=0.0)
        self.ax_h_top = self.fig.add_subplot(bl[0, 0])
        self.ax_h_bot = self.fig.add_subplot(bl[1, 0], sharex=self.ax_h_top)

        br = self.gs_bot[1].subgridspec(2, 1, hspace=0.0)
        self.ax_v_top = self.fig.add_subplot(br[0, 0])
        self.ax_v_bot = self.fig.add_subplot(br[1, 0], sharex=self.ax_v_top)

        for ax in (self.ax_h_top, self.ax_v_top):
            ax.grid(True, ls="--", alpha=0.4)
        for ax in (self.ax_h_bot, self.ax_v_bot):
            ax.grid(True, ls="--", alpha=0.4)

        self.pcm0 = self.pcm1 = self.pcm2 = None
        self.cbar0 = self.cbar1 = self.cbar2 = None
        self.hline0 = self.hline1 = self.hline2 = None
        self.vline0 = self.vline1 = self.vline2 = None

    def init_maps(self, E, qz, pc_map, nc_map, asym_map, exp_data=None, xmcd_data=None):
        self.exp_data = exp_data
        self.xmcd_data = xmcd_data
        # ... rest unchanged


        # normalisation (row-wise max of mean channel) for display parity
        tot = np.maximum(((pc_map + nc_map) / 2.0).max(axis=1, keepdims=True), 1e-30)
        pcN = pc_map / tot
        ncN = nc_map / tot

        # clear previous
        for ax in (self.ax_pc, self.ax_nc, self.ax_as,
                   self.ax_h_top, self.ax_h_bot, self.ax_v_top, self.ax_v_bot):
            ax.clear()

        self.pcm0 = self.ax_pc.pcolormesh(E, qz, pcN, shading="auto", cmap="viridis")
        self.ax_pc.set_title("PC (I⁺)"); self.ax_pc.set_ylabel(r"$q_z$ (Å$^{-1}$)"); self.ax_pc.set_xlabel("Energy (eV)")
        self.pcm1 = self.ax_nc.pcolormesh(E, qz, ncN, shading="auto", cmap="viridis")
        self.ax_nc.set_title("NC (I⁻)"); self.ax_nc.set_xlabel("Energy (eV)")
        self.pcm2 = self.ax_as.pcolormesh(E, qz, np.clip(asym_map, -1, 1), shading="auto", cmap="coolwarm", vmin=-1, vmax=1)
        self.ax_as.set_title("Asymmetry"); self.ax_as.set_xlabel("Energy (eV)")

        if self.cbar0: self.cbar0.remove()
        if self.cbar1: self.cbar1.remove()
        if self.cbar2: self.cbar2.remove()
        self.cbar0 = self.fig.colorbar(self.pcm0, ax=self.ax_pc, label="Reflectivity (norm.)")
        self.cbar1 = self.fig.colorbar(self.pcm1, ax=self.ax_nc, label="Reflectivity (norm.)")
        self.cbar2 = self.fig.colorbar(self.pcm2, ax=self.ax_as, label="Asymmetry")

        self.fig.tight_layout()
        self.draw_idle()

    def draw_cross_sections(self, E, qz, pc_map, nc_map, asym_map, iq, ie):
        # guide lines
        for l in (self.hline0, self.hline1, self.hline2, self.vline0, self.vline1, self.vline2):
            if l is not None:
                try: l.remove()
                except Exception: pass
        self.hline0 = self.ax_pc.axhline(qz[iq], color="k", lw=0.8, ls="--", alpha=0.7)
        self.hline1 = self.ax_nc.axhline(qz[iq], color="k", lw=0.8, ls="--", alpha=0.7)
        self.hline2 = self.ax_as.axhline(qz[iq], color="k", lw=0.8, ls="--", alpha=0.7)
        self.vline0 = self.ax_pc.axvline(E[ie],  color="k", lw=0.8, ls="--", alpha=0.7)
        self.vline1 = self.ax_nc.axvline(E[ie],  color="k", lw=0.8, ls="--", alpha=0.7)
        self.vline2 = self.ax_as.axvline(E[ie],  color="k", lw=0.8, ls="--", alpha=0.7)
        
        self.ax_h_top.clear()
        self.ax_h_bot.clear()
        self.ax_h_top.plot(E, nc_map[iq, :], label="NC (I⁻)")
        self.ax_h_top.plot(E, pc_map[iq, :], label="PC (I⁺)")
        self.ax_h_top.set_ylabel("Refl. (norm.)")
        self.ax_h_top.legend(loc="best")
        self.ax_h_top.grid(True, ls="--", alpha=0.4)
        self.ax_h_bot.plot(E, asym_map[iq, :], color="k")
        self.ax_h_bot.set_xlabel("Energy (eV)")
        self.ax_h_bot.set_ylabel("Asym")
        self.ax_h_bot.grid(True, ls="--", alpha=0.4)

        # vertical (fixed E) — vs qz
        self.ax_v_top.clear()
        self.ax_v_bot.clear()
        if self.exp_data is not None:
            print('plotting data')
            exp_th, exp_PC, exp_NC, exp_Asym = self.exp_data
            self.ax_v_top.plot(exp_th/160, exp_NC/100, 'bo',markersize=0.2)
            self.ax_v_top.plot(exp_th/160, exp_PC/100, 'ro',markersize=0.2)
            self.ax_v_bot.plot(exp_th/160, exp_Asym, 'o',markersize=0.2, color="r", label="Asym exp")
            # ----- Overlay XMCD if available -----
        if getattr(self, "xmcd_data", None) is not None:
            xmcd_x, xmcd_pc_refl, xmcd_nc_refl, xmcd_asym_refl = self.xmcd_data
        
            # Scale to match sim magnitude on current horizontal cut
            sim_pc_E = pc_map[iq, :]   # simulated PC (I⁺) vs energy at fixed qz index
            sim_nc_E = nc_map[iq, :]   # simulated NC (I⁻) vs energy at fixed qz index

            scale_E = max(1e-12, 0.5 * (sim_pc_E + sim_nc_E).max())
            # Interpolate simulated PC/NC onto xmcd_x for endpoint matching
            sim_pc_interp = np.interp(xmcd_x, E, sim_pc_E)
            sim_nc_interp = np.interp(xmcd_x, E, sim_nc_E)
            
            # Force endpoints of exp to match sim
            xmcd_pc_refl[0]  = sim_pc_interp[0]
            xmcd_pc_refl[-1] = sim_pc_interp[-1]
            xmcd_nc_refl[0]  = sim_nc_interp[0]
            xmcd_nc_refl[-1] = sim_nc_interp[-1]

            self.ax_h_top.plot(xmcd_x, xmcd_nc_refl * scale_E, 's', ms=4, label="NC XMCD")
            self.ax_h_top.plot(xmcd_x, xmcd_pc_refl * scale_E, 's', ms=4, label="PC XMCD")
            self.ax_h_bot.plot(xmcd_x, xmcd_asym_refl, 's', ms=4, label="XMCD refl")

        # horizontal (fixed qz) — vs Energy
        self.ax_v_top.plot(qz, nc_map[:, ie], c='b', label="NC (I⁻)")
        self.ax_v_top.plot(qz, pc_map[:, ie], c='r', label="PC (I⁺)")
        self.ax_v_top.set_ylabel("Refl. (norm.)")
        self.ax_v_top.set_yscale("log")
        self.ax_v_top.legend(loc="best")
        self.ax_v_top.grid(True, ls="--", alpha=0.4)
        self.ax_v_bot.plot(qz, asym_map[:, ie], color="k")
        self.ax_v_bot.set_xlabel(r"$q_z$ (Å$^{-1}$)")
        self.ax_v_bot.set_ylabel("Asym")
        self.ax_v_bot.grid(True, ls="--", alpha=0.4)

        self.fig.tight_layout()
        self.draw_idle()

# ----------------- Main Window -----------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("XRMR Map Explorer (compute once; explore with sliders)")
        self.resize(1280, 820)

        # Cached data
        self.E = None
        self.qz = None
        self.pc_map = None
        self.nc_map = None
        self.asym_map = None

        # Central UI
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        # Left: controls
        ctrl = QtWidgets.QWidget()
        ctrl.setMaximumWidth(380)
        form = QtWidgets.QFormLayout(ctrl)
        form.setLabelAlignment(Qt.AlignRight)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)

        self.e_min = QtWidgets.QDoubleSpinBox(); self.e_min.setDecimals(3); self.e_min.setRange(100, 20000); self.e_min.setValue(700.0)
        self.e_max = QtWidgets.QDoubleSpinBox(); self.e_max.setDecimals(3); self.e_max.setRange(100, 20000); self.e_max.setValue(730.0)
        self.e_pts = QtWidgets.QSpinBox();       self.e_pts.setRange(20, 2000); self.e_pts.setValue(20)

        self.q_min = QtWidgets.QDoubleSpinBox(); self.q_min.setDecimals(5); self.q_min.setRange(0.00001, 5.0); self.q_min.setValue(0.008)
        self.q_max = QtWidgets.QDoubleSpinBox(); self.q_max.setDecimals(5); self.q_max.setRange(0.00001, 5.0); self.q_max.setValue(0.80)
        self.q_pts = QtWidgets.QSpinBox();       self.q_pts.setRange(20, 2000); self.q_pts.setValue(20)

        form.addRow("E min (eV)", self.e_min)
        form.addRow("E max (eV)", self.e_max)
        form.addRow("E points",   self.e_pts)
        form.addRow("qz min (Å⁻¹)", self.q_min)
        form.addRow("qz max (Å⁻¹)", self.q_max)
        form.addRow("qz points",    self.q_pts)

        self.layers_edit = QtWidgets.QPlainTextEdit()
        self.layers_edit.setPlaceholderText(
            "Optional: paste a Python list of Layer(...) definitions here.\n"
            "Example (copy/paste and modify):\n"
            "[\n"
            "    Layer('Pt', 3.0, 0.3, 1.0e-5, 2.0e-6),\n"
            "    Layer('Fe_top', 8.0, 0.4, 8.0e-5, 1.5e-5, xi=np.deg2rad(10), phi=np.deg2rad(90), M=1.0),\n"
            "    Layer('Ru', 0.8, 0.3, 6.0e-6, 1.0e-6),\n"
            "    Layer('Fe_bottom', 8.0, 0.4, 8.0e-5, 1.5e-5, xi=np.deg2rad(10), phi=np.deg2rad(90), M=1.0),\n"
            "    Layer('MgO_sub', 0.0, 0.2, 5.0e-6, 1.0e-7)\n"
            "]"
        )
        self.layers_edit.setFixedHeight(150)
        form.addRow("Layers (optional)", self.layers_edit)
        
        # Experimental data selection
        self.data_file_path = None
        self.data_label = QtWidgets.QLabel("No experimental file selected")
        self.data_label.setWordWrap(True)
        browse_btn = QtWidgets.QPushButton("Browse XRMR Data File")
        browse_btn.clicked.connect(self.select_data_file)
        form.addRow("XRMR Data", browse_btn)
        form.addRow(self.data_label)
        # XMCD data selection
        self.xmcd_file_path = None
        self.xmcd_label = QtWidgets.QLabel("No XMCD file selected")
        self.xmcd_label.setWordWrap(True)
        browse_xmcd_btn = QtWidgets.QPushButton("Browse XMCD Data File")
        browse_xmcd_btn.clicked.connect(self.select_xmcd_file)
        form.addRow("XMCD Data", browse_xmcd_btn)
        form.addRow(self.xmcd_label)


        self.compute_btn = QtWidgets.QPushButton("Compute Maps")
        self.compute_btn.clicked.connect(self.compute_maps)
        self.cofit_btn = QtWidgets.QPushButton("Co-Fit (DE → Polish)")
        self.cofit_btn.setEnabled(True)
        self.cofit_btn.clicked.connect(self.run_cofit)
        form.addWidget(self.cofit_btn)

        form.addWidget(self.compute_btn)

        form.addRow(QtWidgets.QLabel("<b>Cross-section sliders (no recompute)</b>"))

        self.q_slider = QtWidgets.QSlider(Qt.Horizontal); self.q_slider.setEnabled(False)
        self.e_slider = QtWidgets.QSlider(Qt.Horizontal); self.e_slider.setEnabled(False)
        self.q_label  = QtWidgets.QLabel("qz = — Å⁻¹")
        self.e_label  = QtWidgets.QLabel("E  = — eV")
        form.addRow(self.q_label); form.addRow(self.q_slider)
        form.addRow(self.e_label); form.addRow(self.e_slider)

        layout.addWidget(ctrl)

        # Right: figure
        right = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(right)
        self.canvas = MplCanvas()
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        vbox.addWidget(self.toolbar)
        vbox.addWidget(self.canvas)
        layout.addWidget(right, 1)

        # Signals
        self.q_slider.valueChanged.connect(self.update_cross_sections_from_slider)
        self.e_slider.valueChanged.connect(self.update_cross_sections_from_slider)

        # Status
        self.statusBar().showMessage("Ready")
    def select_xmcd_file(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select XMCD Data File", "", "NumPy files (*.npz);;All Files (*)"
        )
        if file_path:
            self.xmcd_file_path = file_path
            self.xmcd_label.setText(file_path)
        else:
            self.xmcd_label.setText("No XMCD file selected")
            
    def load_xrmr_data(self, file_path):
        data = np.loadtxt(file_path, skiprows=1)
        th = data[:, 0]
        PC = data[:, 1]
        NC = data[:, 2]
    
        Itot = 0.5 * (PC + NC)
        Asym = 2 * (PC - NC) / (PC + NC + 1e-12)
    
        Itot /= np.max(Itot)
        return th, PC, NC, Asym
    def run_cofit(self):
        # --- guards ---
        if self.E is None or self.qz is None:
            QtWidgets.QMessageBox.information(self, "Co-Fit", "Compute the maps first, then position the sliders and try again.")
            return
        if not self.data_file_path or not self.xmcd_file_path:
            QtWidgets.QMessageBox.information(self, "Co-Fit", "Please load BOTH XRMR (.txt) and XMCD (.npz) files first.")
            return
    
        # ------- Fit Monitor (created lazily once) -------
        def ensure_fit_monitor():
            if getattr(self, "_fitdock", None) is not None:
                return
            dock = QtWidgets.QDockWidget("Fit Monitor", self)
            dock.setObjectName("FitMonitorDock")
            w = QtWidgets.QWidget(dock)
            v = QtWidgets.QVBoxLayout(w); v.setContentsMargins(8, 8, 8, 8)
    
            # FOM canvas
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
            fig = plt.Figure(figsize=(4.0, 2.4))
            ax = fig.add_subplot(111)
            ax.set_xlabel("Generation")
            ax.set_ylabel("FOM (χ²)")
            ax.grid(True, ls="--", alpha=0.4)
            canvas = FigureCanvasQTAgg(fig)
            v.addWidget(canvas)
    
            # Param table
            table = QtWidgets.QTableWidget()
            table.setColumnCount(3)
            table.setHorizontalHeaderLabels(["Param", "Best", "± σ(pop)"])
            table.verticalHeader().setVisible(False)
            table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
            table.horizontalHeader().setStretchLastSection(True)
            v.addWidget(table, 1)
    
            w.setLayout(v)
            dock.setWidget(w)
            self.addDockWidget(Qt.RightDockWidgetArea, dock)
    
            # stash
            self._fitdock = dock
            self._fom_fig = fig
            self._fom_ax = ax
            self._fom_canvas = canvas
            self._param_table = table
            self._fom_hist = []
            self._fit_lines = []  # live overlay artists we’ll clean each gen
    
        ensure_fit_monitor()
    
        # --------- Load datasets ----------
        try:
            exp_th, exp_PC_q, exp_NC_q, exp_Asym_q = self.load_xrmr_data(self.data_file_path)
            xmcd_npz = np.load(self.xmcd_file_path)
            E_exp = np.asarray(xmcd_npz['x'], dtype=float)
            PC_E  = np.asarray(xmcd_npz['pc_refl'], dtype=float)
            NC_E  = np.asarray(xmcd_npz['nc_refl'], dtype=float)
            AsE   = np.asarray(xmcd_npz['xmcd_refl'], dtype=float)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Co-Fit", f"Failed to load data:\n{e}")
            return
    
        # Cross-sections (from sliders)
        iq = self.q_slider.value()  # energy scan fixed qz
        ie = self.e_slider.value()  # qz scan fixed energy
        qz_fixed_for_E = float(self.qz[iq])
        E_fixed_for_q  = float(self.E[ie])
    
        # XRMR TXT θ→qz mapping used upstream
        qz_exp = np.asarray(exp_th, dtype=float) / 160.0
    
        # Base layers
        layers0 = self.parse_layers()
        if layers0 is None:
            # peek defaults used by simulate_Energy
            _, _, _ = simulate_Energy(E_eV=np.array([E_fixed_for_q]), qz_fixed=qz_fixed_for_E)
            layers0 = [
                Layer("Pt", 3.0, 0.3, 1.0e-5, 2.0e-6),
                Layer("Fe_top", 8.0, 0.4, 8.0e-5, 1.5e-5, xi=np.deg2rad(10), phi=np.deg2rad(90), M=1.0),
                Layer("Ru", 0.8, 0.3, 6.0e-6, 1.0e-6),
                Layer("Fe_bottom", 8.0, 0.4, 8.0e-5, 1.5e-5, xi=np.deg2rad(10), phi=np.deg2rad(90), M=1.0),
                Layer("MgO_sub", 0.0, 0.2, 5.0e-6, 1.0e-7),
            ]
        fe_idx = [i for i, L in enumerate(layers0) if "fe" in L.name.lower()]
    
        # ------ Parameterization & names ------
        def names_for_pack():
            n = ["L3.E0","L3.gL","L3.sG","L3.A","L2.E0","L2.gL","L2.sG","L2.A","xmcd_scale","xmcd_ratio"]
            for k, i in enumerate(fe_idx, 1):
                n += [f"Fe{i}.xi", f"Fe{i}.phi", f"Fe{i}.M"]
            n += ["I0_E","b_E","dE","I0_q","b_q","eps_q","q0","leak_p"]
            return n
    
        def pack(layers, L3, L2, xmcd_scale, xmcd_ratio, nuis):
            v = []
            v.extend([L3[0], L3[1], L3[2], L3[3]])
            v.extend([L2[0], L2[1], L2[2], L2[3]])
            v.extend([xmcd_scale, xmcd_ratio])
            for i in fe_idx:
                v.extend([layers[i].xi, layers[i].phi, layers[i].M])
            v.extend(nuis)  # 8 nuisance params
            return np.array(v, dtype=float)
    
        def unpack(x, layers_template):
            layers = [Layer(**vars(L)) for L in layers_template]  # deepcopy
            L3 = [x[0], x[1], x[2], x[3]]
            L2 = [x[4], x[5], x[6], x[7]]
            xmcd_scale, xmcd_ratio = x[8], x[9]
            k = 10
            for i in fe_idx:
                layers[i].xi  = x[k]; layers[i].phi = x[k+1]; layers[i].M = x[k+2]; k += 3
            I0_E, b_E, dE, I0_q, b_q, eps_q, q0, p = x[k:k+8]
            return layers, L3, L2, xmcd_scale, xmcd_ratio, (I0_E, b_E, dE, I0_q, b_q, eps_q, q0, p)
    
        L3_0 = [707.0, 0.40, 0.25, 1.0]
        L2_0 = [720.0, 0.55, 0.25, 0.7]
        xmcd_scale0, xmcd_ratio0 = 1.25, 1.7
        nuis0 = [1.0, 1e-7, 0.0,  1.0, 1e-7, 0.0, 0.0, 0.02]
    
        x0 = pack(layers0, L3_0, L2_0, xmcd_scale0, xmcd_ratio0, nuis0)
        param_names = names_for_pack()
    
        # Bounds
        LB, UB = [], []
        LB += [706.0, 0.10, 0.05, 0.05,   719.0, 0.10, 0.05, 0.05]
        UB += [708.0, 1.20, 0.80, 5.00,   721.0, 1.20, 0.80, 5.00]
        LB += [0.2,  -3.0];  UB += [3.0,  +3.0]
        for _ in fe_idx:
            LB += [0.0, -np.pi, 0.0];  UB += [np.pi, np.pi, 1.0]
        LB += [1e-4, 0.0,  -1.0,  1e-4, 0.0,  -0.02, -0.01, 0.0]
        UB += [1e+4, 1e-2, +1.0,  1e+4, 1e-2, +0.02, +0.01, 0.20]
        bounds = list(zip(LB, UB))
    
        def mad(a):
            m = np.median(a); return np.median(np.abs(a - m)) + 1e-12
    
        use_log_q = True
    
        # Residuals (same as your version)
        def residual(x):
            layers, L3, L2, xmcd_scale, xmcd_ratio, nuis = unpack(x, layers0)
            I0_E, b_E, dE, I0_q, b_q, eps_q, q0, p = nuis
    
            # ENERGY scan (fixed qz)
            E_model = E_exp + dE
            Ip_E, Im_E, _ = simulate_Energy(
                E_eV=E_model, qz_fixed=qz_fixed_for_E, layers=layers,
                L3=tuple(L3), L2=tuple(L2), xmcd_scale=xmcd_scale, xmcd_ratio=xmcd_ratio
            )
            PCm_E = (1.0 - p)*Ip_E + p*Im_E
            NCm_E = (1.0 - p)*Im_E + p*Ip_E
            yhat_PC_E = I0_E * PCm_E + b_E
            yhat_NC_E = I0_E * NCm_E + b_E
    
            # QZ scan (fixed energy)
            qz_model = (1.0 + eps_q) * self.qz + q0
            Ip_q, Im_q, _ = simulate_qz_line(
                qz_model, E_fixed_for_q, layers,
                L3=tuple(L3), L2=tuple(L2), xmcd_scale=xmcd_scale, xmcd_ratio=xmcd_ratio
            )
            PCm_q = (1.0 - p)*Ip_q + p*Im_q
            NCm_q = (1.0 - p)*Im_q + p*Ip_q
            yhat_PC_qz = I0_q * PCm_q + b_q
            yhat_NC_qz = I0_q * NCm_q + b_q
    
            # Interp to experimental axes
            yPC_qz = np.interp(qz_exp, qz_model, yhat_PC_qz, left=np.nan, right=np.nan)
            yNC_qz = np.interp(qz_exp, qz_model, yhat_NC_qz, left=np.nan, right=np.nan)
            mask_q = np.isfinite(yPC_qz) & np.isfinite(yNC_qz)
    
            # Weights
            wE_PC = 1.0 / mad(PC_E)
            wE_NC = 1.0 / mad(NC_E)
            wq_PC = 1.0 / mad(exp_PC_q[mask_q])
            wq_NC = 1.0 / mad(exp_NC_q[mask_q])
    
            r = []
            r.append(wE_PC * (PC_E - yhat_PC_E))
            r.append(wE_NC * (NC_E - yhat_NC_E))
            if use_log_q:
                r.append(wq_PC * (np.log(np.maximum(exp_PC_q[mask_q], 1e-20)) - np.log(np.maximum(yPC_qz[mask_q], 1e-20))))
                r.append(wq_NC * (np.log(np.maximum(exp_NC_q[mask_q], 1e-20)) - np.log(np.maximum(yNC_qz[mask_q], 1e-20))))
            else:
                r.append(wq_PC * (exp_PC_q[mask_q] - yPC_qz[mask_q]))
                r.append(wq_NC * (exp_NC_q[mask_q] - yNC_qz[mask_q]))
    
            # Preferentially include asymmetry
            alpha, beta = 0.25, 0.25
            r.append(alpha * (AsE - ((yhat_PC_E - yhat_NC_E)/(yhat_PC_E + yhat_NC_E + 1e-30))))
            As_q_model = (yhat_PC_qz - yhat_NC_qz) / (yhat_PC_qz + yhat_NC_qz + 1e-30)
            As_q_on_exp = np.interp(qz_exp, qz_model, As_q_model, left=np.nan, right=np.nan)
            r.append(beta  * (exp_Asym_q[mask_q] - As_q_on_exp[mask_q]))
    
            # Light regularizer
            lam = 1e-4; p = nuis[-1]
            reg = lam * np.array([
                max(0.0, x[1]-1.2), max(0.0, x[5]-1.2),
                max(0.0, 0.10-x[1]), max(0.0, 0.10-x[5]),
                max(0.0, p-0.2)
            ])
            r.append(reg)
            return np.concatenate([ri.ravel() for ri in r])
    
        def obj(x):  # scalar FOM
            r = residual(x)
            return float(np.dot(r, r))
    
        # ---- Live monitor helpers ----
        def update_overlays_and_monitor(gen_idx, best_x, pop, pop_foms):
            # FOM trace
            best_fom = float(np.min(pop_foms))
            self._fom_hist.append(best_fom)
            self._fom_ax.cla()
            self._fom_ax.set_xlabel("Generation"); self._fom_ax.set_ylabel("FOM (χ²)")
            self._fom_ax.grid(True, ls="--", alpha=0.4)
            self._fom_ax.plot(np.arange(len(self._fom_hist)), self._fom_hist, lw=1.6)
            self._fom_canvas.draw_idle()
    
            # Param table (best ± σ(pop))
            pop_std = np.std(pop, axis=0)
            self._param_table.setRowCount(len(param_names))
            for i, name in enumerate(param_names):
                items = [
                    QtWidgets.QTableWidgetItem(name),
                    QtWidgets.QTableWidgetItem(f"{best_x[i]:.6g}"),
                    QtWidgets.QTableWidgetItem(f"{pop_std[i]:.3g}")
                ]
                for j, it in enumerate(items):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter) if j>0 else it.setTextAlignment(Qt.AlignLeft|Qt.AlignVCenter)
                    self._param_table.setItem(i, j, it)
    
            # Live overlays on bottom panels
            for ln in self._fit_lines:
                try: ln.remove()
                except Exception: pass
            self._fit_lines.clear()
    
            layers_fit, L3, L2, xmcd_scale, xmcd_ratio, nuis = unpack(best_x, layers0)
            I0_E, b_E, dE, I0_q, b_q, eps_q, q0, p_leak = nuis
    
            # Energy overlay
            E_model = E_exp + dE
            IpE, ImE, _ = simulate_Energy(E_eV=E_model, qz_fixed=qz_fixed_for_E, layers=layers_fit,
                                          L3=tuple(L3), L2=tuple(L2), xmcd_scale=xmcd_scale, xmcd_ratio=xmcd_ratio)
            PCmE = (1.0-p_leak)*IpE + p_leak*ImE; NCmE = (1.0-p_leak)*ImE + p_leak*IpE
            yPC_E = I0_E*PCmE + b_E; yNC_E = I0_E*NCmE + b_E
            AsE_model = (yPC_E - yNC_E) / (yPC_E + yNC_E + 1e-30)
    
            self._fit_lines += self.canvas.ax_h_top.plot(E_exp, yNC_E, '-', lw=1.5, label="NC model (live)")
            self._fit_lines += self.canvas.ax_h_top.plot(E_exp, yPC_E, '-', lw=1.5, label="PC model (live)")
            self.canvas.ax_h_top.legend(loc="best")
    
            self._fit_lines += self.canvas.ax_h_bot.plot(E_exp, AsE_model, '-', lw=1.5, label="Asym model (live)")
            self.canvas.ax_h_bot.legend(loc="best")
    
            # qz overlay
            qz_model = (1.0 + eps_q) * self.qz + q0
            Ipq, Imq, _ = simulate_qz_line(qz_model, E_fixed_for_q, layers_fit,
                                           L3=tuple(L3), L2=tuple(L2), xmcd_scale=xmcd_scale, xmcd_ratio=xmcd_ratio)
            PCmq = (1.0-p_leak)*Ipq + p_leak*Imq; NCmq = (1.0-p_leak)*Imq + p_leak*Ipq
            yPC_q = I0_q*PCmq + b_q; yNC_q = I0_q*NCmq + b_q
            Asq_model = (yPC_q - yNC_q) / (yPC_q + yNC_q + 1e-30)
    
            self._fit_lines += self.canvas.ax_v_top.plot(qz_model, yNC_q, '-', lw=1.5, label="NC model (live)")
            self._fit_lines += self.canvas.ax_v_top.plot(qz_model, yPC_q, '-', lw=1.5, label="PC model (live)")
            self.canvas.ax_v_top.legend(loc="best")
            self._fit_lines += self.canvas.ax_v_bot.plot(qz_model, Asq_model, '-', lw=1.5, label="Asym model (live)")
            self.canvas.ax_v_bot.legend(loc="best")
    
            self.canvas.draw_idle()
            QtWidgets.QApplication.processEvents()
    
        # ---- DE stepping loop (1 gen at a time to get live population) ----
        from scipy.optimize import differential_evolution
        self.statusBar().showMessage("Co-Fit: Differential Evolution (live)…")
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
    
        try:
            max_gens  = 60
            popsize   = 18
            seed      = 123
    
            # first call (random init)
            res = differential_evolution(
                func=obj, bounds=bounds, maxiter=1, popsize=popsize, tol=1e-4,
                polish=False, seed=seed, updating='deferred', workers=1, init='random'
            )
            pop = np.array(res.population, copy=True)
            foms = np.array(res.population_energies, copy=True)
            best_idx = int(np.argmin(foms))
            best_x = pop[best_idx].copy()
            update_overlays_and_monitor(0, best_x, pop, foms)
    
            # iterate further gens by seeding with last population
            for gen in range(1, max_gens):
                res = differential_evolution(
                    func=obj, bounds=bounds, maxiter=1, popsize=popsize, tol=1e-4,
                    polish=False, seed=seed+gen, updating='deferred', workers=1, init=pop
                )
                pop = np.array(res.population, copy=True)
                foms = np.array(res.population_energies, copy=True)
                best_idx = int(np.argmin(foms))
                best_x = pop[best_idx].copy()
                update_overlays_and_monitor(gen, best_x, pop, foms)
    
                # (optional) simple early stop
                if gen > 6 and np.std(self._fom_hist[-5:]) < 1e-6:
                    break
    
            # ---- Local polish (soft-L1) ----
            from scipy.optimize import least_squares
            self.statusBar().showMessage("Co-Fit: local polishing (soft-L1)…")
            ls = least_squares(residual, best_x, method='trf', loss='soft_l1',
                               f_scale=1.0, xtol=1e-6, ftol=1e-6, gtol=1e-6, max_nfev=300)
            x_best = ls.x
    
            # final monitor update with "polished" x (reuse last pop for σ display)
            update_overlays_and_monitor(len(self._fom_hist), x_best, pop, foms)
    
            # Unpack for summary
            layers_fit, L3, L2, xmcd_scale, xmcd_ratio, nuis = unpack(x_best, layers0)
            I0_E, b_E, dE, I0_q, b_q, eps_q, q0, p = nuis
    
            msg = QtWidgets.QMessageBox(self)
            msg.setWindowTitle("Co-Fit Complete")
            msg.setIcon(QtWidgets.QMessageBox.Information)
            msg.setText(
                "Co-Fit converged.\n\n"
                f"L3: E0={L3[0]:.3f} eV, gL={L3[1]:.3f}, sG={L3[2]:.3f}, A={L3[3]:.3f}\n"
                f"L2: E0={L2[0]:.3f} eV, gL={L2[1]:.3f}, sG={L2[2]:.3f}, A={L2[3]:.3f}\n"
                f"XMCD scale={xmcd_scale:.3f}, ratio={xmcd_ratio:.3f}\n"
                f"I0_E={I0_E:.3g}, b_E={b_E:.3g}, dE={dE:.3f}\n"
                f"I0_q={I0_q:.3g}, b_q={b_q:.3g}, eps_q={eps_q:.4f}, q0={q0:.5f}, p={p:.3f}"
            )
            msg.exec_()
    
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.statusBar().showMessage("Done")


    def select_data_file(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select XRMR Data File", "", "Text Files (*.txt);;All Files (*)"
        )
        if file_path:
            self.data_file_path = file_path
            self.data_label.setText(file_path)
        else:
            self.data_label.setText("No experimental file selected")

    def parse_layers(self):
        text = self.layers_edit.toPlainText().strip()
        if not text:
            return None
        try:
            # Safely eval list of Layer(...) by mapping name to class in globals
            # We wrap in 'ast.parse' to provide a clean error if malformed.
            ast.parse(text)  # syntax check
            # Evaluate in a tiny namespace exposing only Layer
            ns = {"Layer": Layer, "np": np, "np_deg2rad": np.deg2rad}
            # For convenience, allow np.deg2rad() written as np.deg2rad
            return eval(text, ns, {})
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Layer Parse Error",
                                           f"Could not parse Layers.\n\n{e}\n\n{traceback.format_exc()}")
            return None

    def compute_maps(self):
        # guard ranges
        exp_th = exp_PC = exp_NC = exp_Asym = None
        if self.data_file_path:
            try:
                exp_th, exp_PC, exp_NC, exp_Asym = self.load_xrmr_data(self.data_file_path)
                exp_PC/=np.max(exp_PC)
                exp_NC/=np.max(exp_NC)
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Data Load Error",
                                              f"Could not load experimental data:\n{e}")

        Emin, Emax, Ne = self.e_min.value(), self.e_max.value(), self.e_pts.value()
        qmin, qmax, Nq = self.q_min.value(), self.q_max.value(), self.q_pts.value()
        if Emax <= Emin or qmax <= qmin:
            QtWidgets.QMessageBox.warning(self, "Input error", "Ensure Emax>Emin and qmax>qmin.")
            return

        self.statusBar().showMessage("Computing maps…")
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        QtWidgets.QApplication.processEvents()

        E = np.linspace(Emin, Emax, Ne)
        qz_vals = np.linspace(qmin, qmax, Nq)
        pc_map   = np.zeros((Nq, Ne))
        nc_map   = np.zeros((Nq, Ne))
        asym_map = np.zeros((Nq, Ne))

        layers = self.parse_layers()  # None means use defaults in simulate_Energy

        # Compute once (can be heavy; start with modest sizes)
        for iq, qz_val in enumerate(qz_vals):
            pc, nc, asym = simulate_Energy(E_eV=E, qz_fixed=float(qz_val), layers=layers)
            pc_map[iq, :]   = pc
            nc_map[iq, :]   = nc
            asym_map[iq, :] = asym

            # light progress update
            if iq % max(1, Nq//20) == 0:
                self.statusBar().showMessage(f"Computing maps… {iq+1}/{Nq}")

        # Cache
        xmcd_data = None
        if self.xmcd_file_path:
            try:
                data = np.load(self.xmcd_file_path)
                xmcd_data = (
                    data['x'],
                    data['pc_refl'],
                    data['nc_refl'],
                    data['xmcd_refl']
                )
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Data Load Error",
                                              f"Could not load XMCD data:\n{e}")

        self.E, self.qz = E, qz_vals
        self.pc_map, self.nc_map, self.asym_map = pc_map, nc_map, asym_map

        # Init figure and sliders
        self.canvas.init_maps(E, qz_vals, pc_map, nc_map, asym_map,
                      exp_data=None if exp_th is None else (exp_th, exp_PC, exp_NC, exp_Asym),
                      xmcd_data=xmcd_data)


        self.q_slider.setEnabled(True); self.e_slider.setEnabled(True)
        self.q_slider.setMinimum(0); self.q_slider.setMaximum(Nq-1); self.q_slider.setValue(Nq//3)
        self.e_slider.setMinimum(0); self.e_slider.setMaximum(Ne-1); self.e_slider.setValue(int(0.6*Ne))

        # First draw
        self.update_cross_sections_from_slider()
        
        QtWidgets.QApplication.restoreOverrideCursor()
        self.statusBar().showMessage("Done")

    def update_cross_sections_from_slider(self):
        if self.E is None: return
        iq = self.q_slider.value()
        ie = self.e_slider.value()
        # live labels
        self.q_label.setText(f"qz = {self.qz[iq]:.6f} Å⁻¹")
        self.e_label.setText(f"E  = {self.E[ie]:.3f} eV")
        # redraw bottom panels & guide lines only (no recompute)
        self.canvas.draw_cross_sections(self.E, self.qz, self.pc_map, self.nc_map, self.asym_map, iq, ie)

def main():
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
