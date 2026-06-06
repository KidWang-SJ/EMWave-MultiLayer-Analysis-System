# -*- coding: utf-8 -*-
"""
电磁波多层介质反射/透射系数计算与模拟程序
使用传输矩阵法（TMM）计算多层介质的反射系数和透射系数
支持：正入射/斜入射、TE/TM偏振、频谱扫描、层结构可视化、波形模拟
"""
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
import cmath
import sys
import os

# ==================== 材料数据库 ====================
MATERIAL_DB = {
    # --- 非磁性介质 (σ=0) ---
    '真空':              {'epsilon': 1.0,    'mu': 1.0, 'sigma': 0},
    '空气':              {'epsilon': 1.0006, 'mu': 1.0, 'sigma': 0},
    '聚四氟乙烯(PTFE)':  {'epsilon': 2.1,    'mu': 1.0, 'sigma': 0},
    '聚乙烯(PE)':        {'epsilon': 2.25,   'mu': 1.0, 'sigma': 0},
    '聚苯乙烯(PS)':      {'epsilon': 2.55,   'mu': 1.0, 'sigma': 0},
    '石英玻璃(SiO₂)':    {'epsilon': 3.8,    'mu': 1.0, 'sigma': 0},
    'FR4环氧板':         {'epsilon': 4.4,    'mu': 1.0, 'sigma': 0},
    '窗玻璃':            {'epsilon': 5.5,    'mu': 1.0, 'sigma': 0},
    '氧化铝(Al₂O₃)':     {'epsilon': 9.8,    'mu': 1.0, 'sigma': 0},
    '硅(Si)':            {'epsilon': 11.9,   'mu': 1.0, 'sigma': 0},
    '砷化镓(GaAs)':      {'epsilon': 12.9,   'mu': 1.0, 'sigma': 0},
    '锗(Ge)':            {'epsilon': 16.0,   'mu': 1.0, 'sigma': 0},
    '水(20°C)':          {'epsilon': 81.0,   'mu': 1.0, 'sigma': 0},
    '海水':              {'epsilon': 72.0,   'mu': 1.0, 'sigma': 4.0},
    '钛酸钡(BaTiO₃)':    {'epsilon': 1200.0, 'mu': 1.0, 'sigma': 0},
    # --- 有损介质 (σ>0) ---
    '湿土壤(10%含水)':   {'epsilon': 10.0,   'mu': 1.0, 'sigma': 0.01},
    '湿土壤(30%含水)':   {'epsilon': 20.0,   'mu': 1.0, 'sigma': 0.1},
    '人体肌肉组织':      {'epsilon': 55.0,   'mu': 1.0, 'sigma': 1.5},
    '人体脂肪组织':      {'epsilon': 5.5,    'mu': 1.0, 'sigma': 0.05},
    '石墨':              {'epsilon': 12.0,   'mu': 1.0, 'sigma': 7e4},
    # --- 良导体 / 金属 (σ很大) ---
    '铜(Cu)':            {'epsilon': 1.0,    'mu': 1.0, 'sigma': 5.96e7},
    '铝(Al)':            {'epsilon': 1.0,    'mu': 1.0, 'sigma': 3.77e7},
    '银(Ag)':            {'epsilon': 1.0,    'mu': 1.0, 'sigma': 6.30e7},
    # --- 理想导体 PEC (σ→∞) ---
    '理想导体(PEC)':     {'epsilon': 1.0,    'mu': 1.0, 'sigma': 1e12},
    '理想介质(无损)':    {'epsilon': 1.0,    'mu': 1.0, 'sigma': 0},
    # --- 磁性材料 (μr≠1) ---
    'NiZn铁氧体':        {'epsilon': 12.0,   'mu': 15.0,  'sigma': 0},
    'MnZn铁氧体':        {'epsilon': 15.0,   'mu': 600.0, 'sigma': 0},
    'Ni铁氧体(微波)':    {'epsilon': 10.0,   'mu': 30.0,  'sigma': 0},
    'YIG石榴石':         {'epsilon': 15.0,   'mu': 1.0,   'sigma': 0},
    '镍(Ni)':            {'epsilon': 1.0,    'mu': 100.0, 'sigma': 1.43e7},
    '坡莫合金':          {'epsilon': 1.0,    'mu': 8000.0,'sigma': 1.6e6},
    # --- 左手材料 ---
    '左手材料A(ε<0,μ<0)': {'epsilon': -2.0, 'mu': -1.0, 'sigma': 0},
    # --- 自定义 ---
    '自定义':            {'epsilon': 1.0,    'mu': 1.0, 'sigma': 0},
}

# ==================== 物理计算引擎 ====================
class EMCalculator:
    """电磁波传输矩阵法计算器"""

    @staticmethod
    def calc_reflection_transmission(layers, freq, theta_deg, polarization='TE'):
        """
        计算多层结构的反射/透射系数
        layers: list of dict {'d': 厚度(m), 'epsilon': 相对介电常数, 'mu': 相对磁导率(默认1), 'name': 名称}
        freq: 频率(Hz)，可以是单个值或数组
        theta_deg: 入射角(度)
        polarization: 'TE' 或 'TM'
        """
        theta = np.deg2rad(theta_deg)
        c = 299792458.0  # 光速
        epsilon0 = 8.854187817e-12
        mu0 = 4e-7 * np.pi
        eta0 = np.sqrt(mu0 / epsilon0)  # 自由空间波阻抗

        freq = np.atleast_1d(freq)
        nf = len(freq)
        omega = 2 * np.pi * freq
        k0 = omega / c  # 自由空间波数

        r = np.zeros(nf, dtype=complex)
        t = np.zeros(nf, dtype=complex)

        # 入射介质（第一层半无限）和出射介质（最后一层半无限）
        eps_in = layers[0]['epsilon']
        mu_in = layers[0].get('mu', 1.0)
        sigma_in = layers[0].get('sigma', 0)
        eps_out = layers[-1]['epsilon']
        mu_out = layers[-1].get('mu', 1.0)
        sigma_out = layers[-1].get('sigma', 0)

        n_in = np.sqrt(eps_in * mu_in)  # 入射介质折射率（用于kx计算，需用实部）
        n_out = np.sqrt(eps_out * mu_out)

        for idx_f in range(nf):
            k0i = k0[idx_f]
            omega_i = omega[idx_f]

            # 复介电常数: εc = εr - jσ/(ωε₀) ；PEC → 极大复值
            def _eps_c(layer):
                if layer.get('pec', False):
                    return 1e10 - 1j*1e10  # 理想导体
                return layer['epsilon'] - 1j * layer.get('sigma', 0) / (omega_i * epsilon0)

            eps_c_in = _eps_c(layers[0])
            eps_c_out = _eps_c(layers[-1])

            # 入射介质中的波矢x分量（使用实折射率）
            kx = k0i * n_in * np.sin(theta)

            # 各层波阻抗和z方向波数
            M = np.eye(2, dtype=complex)

            # 只处理中间层
            for i in range(1, len(layers) - 1):
                layer = layers[i]
                eps_i = layer['epsilon']
                mu_i = layer.get('mu', 1.0)
                sigma_i = layer.get('sigma', 0)
                d_i = layer['d']
                # 复介电常数（含PEC处理）
                eps_ci = _eps_c(layer)
                n_ci = np.sqrt(eps_ci * mu_i)

                kzi = k0i * np.sqrt(n_ci**2 - (n_in * np.sin(theta))**2 + 0j)
                if np.imag(kzi) < 0:
                    kzi = np.conj(kzi)

                if polarization == 'TE':
                    eta_i = (k0i * mu_i) / kzi * eta0
                else:
                    eta_i = (kzi / (k0i * eps_ci)) * eta0

                phi_i = kzi * d_i
                Mi = np.array([
                    [np.cos(phi_i), 1j * eta_i * np.sin(phi_i)],
                    [1j / eta_i * np.sin(phi_i), np.cos(phi_i)]
                ])
                M = M @ Mi

            # 入射和出射的z方向波数（使用复介电常数）
            kz_in = k0i * np.sqrt(eps_c_in * mu_in - (n_in * np.sin(theta))**2 + 0j)
            if np.imag(kz_in) < 0:
                kz_in = np.conj(kz_in)
            kz_out = k0i * np.sqrt(eps_c_out * mu_out - (n_in * np.sin(theta))**2 + 0j)
            if np.imag(kz_out) < 0:
                kz_out = np.conj(kz_out)

            if polarization == 'TE':
                eta_in = (k0i * mu_in) / kz_in * eta0
                eta_out = (k0i * mu_out) / kz_out * eta0
            else:
                eta_in = (kz_in / (k0i * eps_c_in)) * eta0
                eta_out = (kz_out / (k0i * eps_c_out)) * eta0

            A, B = M[0, 0], M[0, 1]
            C, D = M[1, 0], M[1, 1]

            denom = A * eta_out + B + C * eta_in * eta_out + D * eta_in
            r[idx_f] = (A * eta_out + B - C * eta_in * eta_out - D * eta_in) / denom
            t[idx_f] = (2 * eta_out) / denom

        return r, t

    @staticmethod
    def calc_swr(reflection_coeff):
        """计算驻波比"""
        mag = np.abs(reflection_coeff)
        swr = np.where(mag < 1, (1 + mag) / (1 - mag), np.inf)
        return swr

    @staticmethod
    def calc_absorbed_power(r, t):
        """计算吸收功率比例"""
        R = np.abs(r)**2
        T = np.abs(t)**2
        A = 1 - R - T
        return R, T, A

    @staticmethod
    def validate_structure(layers):
        """验证层结构的物理合理性"""
        warnings = []
        errors = []

        if len(layers) < 2:
            errors.append("至少需要入射介质和出射介质（≥2层）")
            return errors, warnings

        for i, layer in enumerate(layers):
            if 'epsilon' not in layer:
                errors.append(f"第{i+1}层缺少相对介电常数")
            # 注意：允许 epsilon 为负（左手材料），也允许为复数（导电介质自动处理）

            if layer.get('mu', 1.0) <= 0 and layer.get('mu', 1.0) > -1e-9:
                pass  # 允许负磁导率（左手材料）
            # 对 sigma 不做严格限制，0 到极大值均合法

            # 第一层和最后一层是半无限的，不需要厚度
            if i > 0 and i < len(layers) - 1:
                if layer.get('d', 0) <= 0:
                    errors.append(f"第{i+1}层厚度必须为正数（入射和出射介质除外）")

        # 检查全反射条件（仅对无损介质）
        eps1, sigma1 = layers[0]['epsilon'], layers[0].get('sigma', 0)
        n_in = np.sqrt(eps1 * layers[0].get('mu', 1.0))
        for i in range(1, len(layers)):
            eps_i = layers[i]['epsilon']
            sigma_i = layers[i].get('sigma', 0)
            n_i = np.sqrt(eps_i * layers[i].get('mu', 1.0))
            if sigma1 == 0 and sigma_i == 0 and n_in > n_i and eps_i > 0 and eps1 > 0:
                theta_c = np.rad2deg(np.arcsin(n_i / n_in))
                warnings.append(f"从第1层到第{i+1}层可能发生全反射（临界角≈{theta_c:.1f}°）")

        # 检测理想导体界面
        for i in range(1, len(layers)):
            sigma_i = layers[i].get('sigma', 0)
            if sigma_i >= 1e10:
                warnings.append(f"第{i+1}层电导率极大（≈PEC），电磁波几乎无法穿透，"
                              f"|r|≈1, |t|≈0")
                break  # PEC 之后层无意义

        return errors, warnings

    @staticmethod
    def calc_field_distribution(layers, freq_hz, theta_deg, r_coeff, t_coeff, polarization='TE', n_pts=800):
        """
        计算全层电磁场分布（电场 E 和磁场 H，用于波形可视化）
        返回归一化位置坐标与复场值
        注意：对于 PEC 层，内部 E→0, H→0（切向分量边界条件）
        """
        theta = np.deg2rad(theta_deg)
        c = 299792458.0
        epsilon0 = 8.854187817e-12
        mu0 = 4e-7 * np.pi
        eta0 = np.sqrt(mu0 / epsilon0)
        omega = 2 * np.pi * freq_hz
        k0 = omega / c

        eps_in = layers[0]['epsilon']
        mu_in = layers[0].get('mu', 1.0)
        sigma_in = layers[0].get('sigma', 0)
        eps_out = layers[-1]['epsilon']
        mu_out = layers[-1].get('mu', 1.0)
        sigma_out = layers[-1].get('sigma', 0)
        n_in = np.sqrt(eps_in * mu_in)
        n_out = np.sqrt(eps_out * mu_out)

        # 复介电常数（含PEC处理）
        def _eps_c_fd(layer):
            if layer.get('pec', False):
                return 1e10 - 1j*1e10
            return layer['epsilon'] - 1j * layer.get('sigma', 0) / (omega * epsilon0)

        def _is_pec(layer):
            """判断是否为PEC（理想导体）"""
            return layer.get('pec', False) or layer.get('sigma', 0) >= 1e10

        eps_c_in = _eps_c_fd(layers[0])
        eps_c_out = _eps_c_fd(layers[-1])

        # 预计算各层的 kz 和 eta
        kz_in = k0 * np.sqrt(eps_c_in * mu_in - n_in**2 * np.sin(theta)**2 + 0j)
        if np.imag(kz_in) < 0:
            kz_in = np.conj(kz_in)
        kz_out = k0 * np.sqrt(eps_c_out * mu_out - n_in**2 * np.sin(theta)**2 + 0j)
        # 出射波沿+z方向传播/衰减，要求 Im(kz) ≤ 0（否则倏逝波指数增长→NaN）
        if np.imag(kz_out) > 0:
            kz_out = np.conj(kz_out)

        if polarization == 'TE':
            eta_in = (k0 * mu_in) / kz_in * eta0
            eta_out = (k0 * mu_out) / kz_out * eta0
        else:
            eta_in = (kz_in / (k0 * eps_c_in)) * eta0
            eta_out = (kz_out / (k0 * eps_c_out)) * eta0

        layer_kz = [kz_in]
        layer_eta = [eta_in]
        layer_is_pec = [_is_pec(layers[0])]
        for i in range(1, len(layers) - 1):
            layer = layers[i]
            ni = np.sqrt(layer['epsilon'] * layer.get('mu', 1.0))
            eps_ci = _eps_c_fd(layer)
            kzi = k0 * np.sqrt(eps_ci * layer.get('mu', 1.0) - (n_in * np.sin(theta))**2 + 0j)
            if np.imag(kzi) < 0:
                kzi = np.conj(kzi)
            if polarization == 'TE':
                etai = (k0 * layer.get('mu', 1.0)) / kzi * eta0
            else:
                etai = (kzi / (k0 * eps_ci)) * eta0
            layer_kz.append(kzi)
            layer_eta.append(etai)
            layer_is_pec.append(_is_pec(layer))
        layer_kz.append(kz_out)
        layer_eta.append(eta_out)
        layer_is_pec.append(_is_pec(layers[-1]))

        # 总厚度（用于归一化显示）
        total_d = sum(l['d'] for l in layers[1:-1])
        if total_d <= 0:
            total_d = 1.0

        # 自由空间波长，用于确定入射/出射区的物理展宽下限
        lambda0 = c / freq_hz
        # 入射/出射区域的物理展宽：至少2个自由空间波长，避免薄结构时波形不可见
        min_phys_extent = max(2 * lambda0, 0.35 * total_d)
        scale_inc_out = min_phys_extent / 0.35  # 归一化坐标→物理坐标的缩放因子

        # 逐层推进，记录场值
        x_positions = []
        E_values = []
        H_values = []

        # --- 入射区域 (x < 0) ---
        x_inc = np.linspace(-0.35, 0, 120)
        for xi in x_inc:
            phys_x = xi * scale_inc_out
            # E = E0*exp(-jkz*z) + r*E0*exp(+jkz*z)
            E_val = np.exp(-1j * kz_in * phys_x) + r_coeff * np.exp(1j * kz_in * phys_x)
            # H = (E0/eta)*exp(-jkz*z) - (r*E0/eta)*exp(+jkz*z)
            H_val = (np.exp(-1j * kz_in * phys_x) - r_coeff * np.exp(1j * kz_in * phys_x)) / eta_in
            x_positions.append(xi)
            E_values.append(E_val)
            H_values.append(H_val)

        # --- 中间各层 ---
        E_cur = 1.0 + r_coeff     # 第一个界面处总电场
        H_cur = (1.0 - r_coeff) / eta_in  # 第一个界面处总磁场
        current_x_norm = 0.0

        for i in range(1, len(layers) - 1):
            layer = layers[i]
            d_i = layer['d']
            kz_i = layer_kz[i]
            eta_i = layer_eta[i]
            is_pec = layer_is_pec[i]

            n_local = max(int(n_pts * d_i / total_d), 15)
            x_local = np.linspace(0, d_i, n_local)

            if is_pec:
                # PEC内部：切向电场→0，磁场也→0（理想导体边界条件）
                for xl in x_local:
                    x_positions.append(current_x_norm + xl / total_d)
                    E_values.append(0j)
                    H_values.append(0j)
                # 到达PEC界面后场归零，后续层无需计算
                current_x_norm += d_i / total_d
                E_cur = 0j
                H_cur = 0j
                continue

            for xl in x_local:
                phi = kz_i * xl
                # 数值保护：防止 exp(|imag(kz)|*d) 溢出
                if np.abs(np.imag(phi)) > 80:
                    # 极度衰减，场≈0
                    x_positions.append(current_x_norm + xl / total_d)
                    E_values.append(0j)
                    H_values.append(0j)
                else:
                    Mx = np.array([
                        [np.cos(phi), -1j * eta_i * np.sin(phi)],
                        [-1j / eta_i * np.sin(phi), np.cos(phi)]
                    ])
                    EH = Mx @ np.array([E_cur, H_cur])
                    x_positions.append(current_x_norm + xl / total_d)
                    E_values.append(EH[0])
                    H_values.append(EH[1])

            # 推进到层末尾
            if is_pec:
                E_cur, H_cur = 0j, 0j
            else:
                phi_d = kz_i * d_i
                if np.abs(np.imag(phi_d)) > 80:
                    E_cur, H_cur = 0j, 0j
                else:
                    Md = np.array([
                        [np.cos(phi_d), -1j * eta_i * np.sin(phi_d)],
                        [-1j / eta_i * np.sin(phi_d), np.cos(phi_d)]
                    ])
                    EH_end = Md @ np.array([E_cur, H_cur])
                    E_cur = EH_end[0]
                    H_cur = EH_end[1]
            current_x_norm += d_i / total_d

        # --- 出射区域 ---
        x_out = np.linspace(current_x_norm, current_x_norm + 0.35, 120)
        for xi in x_out:
            phys_x = (xi - current_x_norm) * scale_inc_out
            E_val = t_coeff * np.exp(-1j * kz_out * phys_x)
            H_val = (t_coeff / eta_out) * np.exp(-1j * kz_out * phys_x)
            x_positions.append(xi)
            E_values.append(E_val)
            H_values.append(H_val)

        x_arr = np.array(x_positions)
        E_arr = np.array(E_values)
        H_arr = np.array(H_values)

        # 数值安全：替换 inf/nan 为 0
        E_arr = np.nan_to_num(E_arr, nan=0.0, posinf=0.0, neginf=0.0)
        H_arr = np.nan_to_num(H_arr, nan=0.0, posinf=0.0, neginf=0.0)

        # 将 H 场乘以 η₀ 归一化到与 E 同量级（物理上 H=E/η，η~η₀≈377Ω）
        # 否则 H 量级约 0.003，在图上看起来是一条贴零轴的直线
        H_arr = H_arr * eta0

        # 层边界位置（归一化）
        boundaries = [0.0]
        cx = 0.0
        for l in layers[1:-1]:
            cx += l['d'] / total_d
            boundaries.append(cx)

        return x_arr, E_arr, H_arr, boundaries, layer_kz, layer_eta

    @staticmethod
    def compute_layer_angles(layers, theta_deg):
        """根据入射角计算各层的折射角（弧度），超过临界角返回π/2"""
        theta_rad = np.deg2rad(theta_deg)
        n_inc = np.sqrt(layers[0]['epsilon'] * layers[0].get('mu', 1.0))
        sin_const = n_inc * np.sin(theta_rad)
        angles = []
        for layer in layers:
            n = np.sqrt(layer['epsilon'] * layer.get('mu', 1.0))
            sin_val = sin_const / n
            angles.append(np.arcsin(np.clip(sin_val, -1.0, 1.0)))
        return angles

    @staticmethod
    def calc_interface_coefficients(layers, freq_hz, theta_deg, polarization='TE'):
        """
        计算每一层界面处的反射/透射系数
        返回: list of dict, 每个dict包含:
          - 局部菲涅尔系数 (local_r, local_t)
          - 从该界面看入的累计系数 (cumul_r, cumul_t)
          - 两侧阻抗
        """
        theta = np.deg2rad(theta_deg)
        c = 299792458.0
        epsilon0 = 8.854187817e-12
        mu0 = 4e-7 * np.pi
        eta0 = np.sqrt(mu0 / epsilon0)
        omega = 2 * np.pi * freq_hz
        k0 = omega / c

        n_in = np.sqrt(layers[0]['epsilon'] * layers[0].get('mu', 1.0))

        # 预计算各层 kz 和 eta（使用复介电常数，含PEC处理）
        def _eps_c_if(layer):
            if layer.get('pec', False):
                return 1e10 - 1j*1e10
            return layer['epsilon'] - 1j * layer.get('sigma', 0) / (omega * epsilon0)

        layer_kz = []
        layer_eta = []
        layer_names = []
        for i, layer in enumerate(layers):
            ni = np.sqrt(layer['epsilon'] * layer.get('mu', 1.0))
            eps_ci = _eps_c_if(layer)
            n_ci = np.sqrt(eps_ci * layer.get('mu', 1.0))
            if i == 0:
                kzi = k0 * n_ci * np.cos(theta)
            else:
                kzi = k0 * np.sqrt(eps_ci * layer.get('mu', 1.0) - (n_in * np.sin(theta))**2 + 0j)
                if np.imag(kzi) < 0:
                    kzi = np.conj(kzi)

            if polarization == 'TE':
                etai = (k0 * layer.get('mu', 1.0)) / kzi * eta0
            else:
                etai = (kzi / (k0 * eps_ci)) * eta0

            layer_kz.append(kzi)
            layer_eta.append(etai)
            layer_names.append(layer['name'])

        N = len(layers)
        results = []

        for k in range(N - 1):  # 界面在layer k和layer k+1之间
            eta_i = layer_eta[k]
            eta_j = layer_eta[k + 1]

            # ---- 局部菲涅耳系数 ----
            r_local = (eta_j - eta_i) / (eta_j + eta_i)
            t_local = 2 * eta_j / (eta_j + eta_i)

            # ---- 从界面k看入的累计系数（子结构: layer k+1 到 layer N-1） ----
            M = np.eye(2, dtype=complex)
            for m in range(k + 1, N - 1):
                layer_m = layers[m]
                d_m = layer_m['d']
                kz_m = layer_kz[m]
                eta_m = layer_eta[m]
                phi_m = kz_m * d_m
                Mm = np.array([
                    [np.cos(phi_m), 1j * eta_m * np.sin(phi_m)],
                    [1j / eta_m * np.sin(phi_m), np.cos(phi_m)]
                ])
                M = M @ Mm

            A, B = M[0, 0], M[0, 1]
            C, D = M[1, 0], M[1, 1]
            eta_out = layer_eta[-1]
            denom = A * eta_out + B + C * eta_i * eta_out + D * eta_i
            r_cumul = (A * eta_out + B - C * eta_i * eta_out - D * eta_i) / denom
            t_cumul = (2 * eta_out) / denom

            # 能量守恒检查
            R_local = np.abs(r_local)**2
            T_local = np.abs(t_local)**2 * np.real(eta_i / eta_j)  # 功率透射率
            R_cumul = np.abs(r_cumul)**2
            T_cumul = np.abs(t_cumul)**2 * np.real(eta_i / eta_out)

            results.append({
                'index': k + 1,
                'from_layer': layer_names[k],
                'to_layer': layer_names[k + 1],
                'eta_from': eta_i,
                'eta_to': eta_j,
                'r_local': r_local,
                't_local': t_local,
                'r_cumul': r_cumul,
                't_cumul': t_cumul,
                'R_local': np.abs(r_local)**2,
                'T_local': T_local,
                'R_cumul': R_cumul,
                'T_cumul': T_cumul,
            })

        return results


# ==================== 鼠标悬停提示工具 ====================
class ToolTip:
    """为 Treeview 表头提供鼠标悬停提示"""
    def __init__(self, widget):
        self.widget = widget
        self.tip_win = None
        self._descriptions = {}  # column_id -> description text
        self.widget.bind('<Motion>', self._on_motion)
        self.widget.bind('<Leave>', self._on_leave)

    def set_column_tip(self, col_id, text):
        """为指定列设置悬停提示文字"""
        self._descriptions[col_id] = text

    def _on_motion(self, event):
        region = self.widget.identify_region(event.x, event.y)
        if region != 'heading':
            self._hide_tip()
            return
        col = self.widget.identify_column(event.x)
        if col not in self._descriptions:
            self._hide_tip()
            return
        self._show_tip(event.x_root + 16, event.y_root + 10, self._descriptions[col])

    def _on_leave(self, event=None):
        self._hide_tip()

    def _show_tip(self, x, y, text):
        if self.tip_win:
            return
        self.tip_win = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(tw, text=text, justify=tk.LEFT,
                         background="#ffffe0", foreground="#333333",
                         relief=tk.SOLID, borderwidth=1,
                         font=('Microsoft YaHei', 9), padx=6, pady=3)
        label.pack()

    def _hide_tip(self):
        if self.tip_win:
            self.tip_win.destroy()
            self.tip_win = None


# ==================== 主GUI程序 ====================
class EMWaveApp:
    def __init__(self, root):
        self.root = root
        self.root.geometry("1280x820")
        self.root.minsize(1024, 700)

        # 设置中文字体
        try:
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
        except:
            pass

        self.style = ttk.Style()
        self.style.theme_use('clam')

        # 国际化翻译字典
        self.TRANS = {
            # 窗口
            'window_title': {'zh': '电磁波多层介质分析与模拟系统', 'en': 'EM Wave Multi-layer Analysis & Simulation'},
            'header_title': {'zh': '电磁波多层介质反射/透射系数计算与模拟系统', 'en': 'EM Wave Reflection/Transmission Analysis & Simulation'},
            'header_subtitle': {'zh': '基于传输矩阵法 (Transfer Matrix Method)', 'en': 'Based on Transfer Matrix Method (TMM)'},
            # Tab names
            'tab_spectrum': {'zh': '频谱响应', 'en': 'Spectrum'},
            'tab_structure': {'zh': '层结构图', 'en': 'Structure'},
            'tab_waveform': {'zh': '波形模拟', 'en': 'Waveform'},
            'tab_3d': {'zh': '3D 视图', 'en': '3D View'},
            'tab_interface': {'zh': '界面系数', 'en': 'Interface Coeffs'},
            'tab_data': {'zh': '数据表格', 'en': 'Data Table'},
            'tab_help': {'zh': '帮助', 'en': 'Help'},
            'tab_about': {'zh': '关于', 'en': 'About'},
            # Left panel - structure
            'structure_title': {'zh': '层结构设置', 'en': 'Layer Structure'},
            'period_count': {'zh': '周期数:', 'en': 'Periods:'},
            'periodic_repeat': {'zh': '周期重复', 'en': 'Periodic'},
            'col_#': {'zh': '#', 'en': '#'},
            'col_name': {'zh': '层名', 'en': 'Name'},
            'col_eps': {'zh': 'εr', 'en': 'εr'},
            'col_mu': {'zh': 'μr', 'en': 'μr'},
            'col_sigma': {'zh': 'σ (S/m)', 'en': 'σ (S/m)'},
            'col_d': {'zh': 'd (mm)', 'en': 'd (mm)'},
            'col_pec': {'zh': 'PEC', 'en': 'PEC'},
            'btn_add_layer': {'zh': '＋ 添加介质层', 'en': '+ Add Layer'},
            'btn_remove_layer': {'zh': '－ 删除介质层', 'en': '- Remove Layer'},
            'only_mid_deletable': {'zh': '仅可删中间层', 'en': 'Only middle layers'},
            'material_preset': {'zh': '材料预设库:', 'en': 'Material Preset:'},
            'fill_hint': {'zh': '选行→选材料→填充', 'en': 'Select row→material→apply'},
            'btn_total_reflection': {'zh': '在此处发生全反射', 'en': 'Total Reflection Here'},
            'btn_brewster': {'zh': '在此处发生全透射', 'en': 'Brewster Here'},
            'btn_total_reflection_hint': {'zh': '选行(非入射)→修改该层εr', 'en': 'Select row (not incident)→set εr'},
            # Left panel - params
            'param_title': {'zh': '计算参数设置', 'en': 'Calculation Parameters'},
            'center_freq': {'zh': '中心频率:', 'en': 'Center Freq:'},
            'freq_range': {'zh': '扫描范围:', 'en': 'Scan Range:'},
            'wavelength_ref': {'zh': '参考波长 λ0:', 'en': 'Ref Wavelength λ0:'},
            'freq': {'zh': '频率(GHz):', 'en': 'Freq(GHz):'},
            'theta': {'zh': '入射角(°):', 'en': 'Incident Angle(°):'},
            'polarization': {'zh': '极化方向:', 'en': 'Polarization:'},
            'pol_TE': {'zh': '垂直极化 (电场⟂入射面)', 'en': 'Perpendicular (E⟂Plane of Incidence)'},
            'pol_TM': {'zh': '平行极化 (电场∥入射面)', 'en': 'Parallel (E∥Plane of Incidence)'},
            'pol_TE_short': {'zh': '垂直极化', 'en': 'Perpendicular'},
            'pol_TM_short': {'zh': '平行极化', 'en': 'Parallel'},
            'pol_note': {'zh': '(θ=0时两极化等效)', 'en': '(Equivalent at θ=0)'},
            'freq_points': {'zh': '频率扫描点数:', 'en': 'Freq. Scan Points:'},
            'scan_points': {'zh': '扫描点数:', 'en': 'Scan Points:'},
            'btn_set_critical': {'zh': '由界面设 θc (全反射)', 'en': 'Set θc from Interface'},
            'btn_set_brewster_angle': {'zh': '由界面设 θB (布儒斯特)', 'en': 'Set θB from Interface'},
            # Controls
            'btn_calculate': {'zh': '▶ 开始计算', 'en': '▶ Calculate'},
            'btn_calculating': {'zh': '计算中...', 'en': 'Calculating...'},
            'btn_single_calc': {'zh': '单频点计算', 'en': 'Single Freq Calc'},
            'btn_clear': {'zh': '清空结果', 'en': 'Clear Results'},
            'btn_save': {'zh': '保存结果', 'en': 'Save Results'},
            'btn_export_csv': {'zh': '导出CSV', 'en': 'Export CSV'},
            # Results
            'result_title': {'zh': '计算结果', 'en': 'Results'},
            'result_reflection': {'zh': '反射系数 |Γ|:', 'en': 'Reflection |Γ|:'},
            'result_transmission': {'zh': '透射系数 |τ|:', 'en': 'Transmission |τ|:'},
            'result_reflectance': {'zh': '反射率 R:', 'en': 'Reflectance R:'},
            'result_transmittance': {'zh': '透射率 T:', 'en': 'Transmittance T:'},
            'result_absorption': {'zh': '吸收率 A:', 'en': 'Absorption A:'},
            'result_swr': {'zh': '驻波比 SWR:', 'en': 'SWR:'},
            'result_reflection_db': {'zh': '反射系数(dB):', 'en': 'Reflection(dB):'},
            'result_transmission_db': {'zh': '透射系数(dB):', 'en': 'Transmission(dB):'},
            # Language
            'language': {'zh': '语言 / Language:', 'en': '语言 / Language:'},
            'lang_zh': {'zh': '中文', 'en': '中文'},
            'lang_en': {'zh': 'English', 'en': 'English'},
            # Messages
            'msg_success': {'zh': '计算完成', 'en': 'Calculation Complete'},
            'msg_success_detail': {'zh': '所有结果已更新，请查看各可视化面板。', 'en': 'All results updated. Check visualization panels.'},
            'msg_save_title': {'zh': '保存结果', 'en': 'Save Results'},
            'msg_saved': {'zh': '结果已保存', 'en': 'Results Saved'},
            'msg_no_calc': {'zh': '请先进行电磁计算！', 'en': 'Please calculate first!'},
            'msg_invalid_angle': {'zh': '入射角必须在0°~90°之间', 'en': 'Incident angle must be 0°~90°'},
            'msg_angle_error': {'zh': '角度错误', 'en': 'Angle Error'},
            'msg_select_layer': {'zh': '请先选中一行（不能是第一行入射介质）', 'en': 'Select a row (not the first/incident layer)'},
            'msg_no_layer_selected': {'zh': '未选中行', 'en': 'No Row Selected'},
            'msg_sample_points_warn': {'zh': '采样点数不能小于2，已自动调整为默认值500。', 'en': 'Sample points must be ≥2, reset to 500.'},
            'msg_prompt': {'zh': '提示', 'en': 'Info'},
            'msg_warning': {'zh': '警告', 'en': 'Warning'},
            'msg_error': {'zh': '错误', 'en': 'Error'},
            'msg_set': {'zh': '已设置', 'en': 'Set'},
            'msg_no_data': {'zh': '无数据', 'en': 'No Data'},
            'msg_export_success': {'zh': '导出成功', 'en': 'Export Successful'},
            'msg_data_exported': {'zh': '数据已导出到:\n', 'en': 'Data exported to:\n'},
            'placeholder_text': {'zh': '请设置参数并点击\"开始计算\"\n来查看可视化结果', 'en': 'Set parameters and click \"Calculate\"\nto view visualization results'},
            'semi_infinite': {'zh': '半无限', 'en': 'semi-inf'},
            'pec_yes': {'zh': '是', 'en': 'Yes'},
            'pec_no': {'zh': '否', 'en': 'No'},
            # Waveform tab
            'wf_play': {'zh': '▶ 播放', 'en': '▶ Play'},
            'wf_pause': {'zh': '⏸ 暂停', 'en': '⏸ Pause'},
            'wf_reset': {'zh': '↺ 重置', 'en': '↺ Reset'},
            'wf_time_phase': {'zh': '  时间相位:', 'en': '  Time Phase:'},
            'wf_display': {'zh': '  显示:', 'en': '  Display:'},
            'wf_show_both': {'zh': 'E+H', 'en': 'E+H'},
            'wf_show_E': {'zh': '仅电场 E', 'en': 'E only'},
            'wf_show_H': {'zh': '仅磁场 H', 'en': 'H only'},
            'wf_speed': {'zh': '速度:', 'en': 'Speed:'},
            # 3D tab
            '3d_length': {'zh': '长条长度:', 'en': 'Length:'},
            '3d_time': {'zh': '  时间:', 'en': '  Time:'},
            '3d_display_length': {'zh': '  显示长度:', 'en': '  Display Length:'},
            '3d_drag_hint': {'zh': '  拖拽旋转 | 滚轮缩放', 'en': '  Drag to rotate | Scroll to zoom'},
            # Spectrum plots
            'spectrum_reflectance': {'zh': '反射率 |Γ|²', 'en': 'Reflectance |Γ|²'},
            'spectrum_transmittance': {'zh': '透射率 |τ|²', 'en': 'Transmittance |τ|²'},
            'spectrum_absorption': {'zh': '吸收率', 'en': 'Absorption'},
            'spectrum_swr': {'zh': '驻波比 SWR', 'en': 'SWR'},
            'spectrum_freq': {'zh': '频率 (GHz)', 'en': 'Frequency (GHz)'},
            'spectrum_power_pct': {'zh': '功率比例 (%)', 'en': 'Power Ratio (%)'},
            'spectrum_amplitude_db': {'zh': '幅度 (dB)', 'en': 'Amplitude (dB)'},
            'spectrum_phase_deg': {'zh': '相位 (度)', 'en': 'Phase (deg)'},
            'spectrum_ref_phase': {'zh': '反射相位 ∠Γ', 'en': 'Refl Phase ∠Γ'},
            'spectrum_trans_phase': {'zh': '透射相位 ∠τ', 'en': 'Trans Phase ∠τ'},
            'spectrum_reflection_coeff': {'zh': '反射系数', 'en': 'Reflection Coeff.'},
            'spectrum_power_RT': {'zh': '功率反射率/透射率 (极化: {}, θ={}°)', 'en': 'Power Reflectance/Transmittance (Pol: {}, θ={}°)'},
            'spectrum_RT_dB': {'zh': '反射率/透射率 (dB)', 'en': 'Reflectance/Transmittance (dB)'},
            'spectrum_phase_title': {'zh': '反射/透射系数相位', 'en': 'Reflection/Transmission Phase'},
            'spectrum_swr_title': {'zh': '电压驻波比 (SWR)', 'en': 'Voltage Standing Wave Ratio (SWR)'},
            'smith_title': {'zh': '史密斯圆图 (反射系数 Γ)  |  {}, θ={}°', 'en': 'Smith Chart (Reflection Γ)  |  {}, θ={}°'},
            'smith_re': {'zh': 'Re(Γ)', 'en': 'Re(Γ)'},
            'smith_im': {'zh': 'Im(Γ)', 'en': 'Im(Γ)'},
            # Interface tab
            'iface_info': {'zh': '频率: {:.4f} GHz  |  入射角: {}°  |  极化: {}  |  共 {} 层 / {} 个界面', 'en': 'Freq: {:.4f} GHz  |  θ: {}°  |  Pol: {}  |  {} layers / {} interfaces'},
            'iface_col_idx': {'zh': '界面序号', 'en': 'Interface #'},
            'iface_col_iface': {'zh': '界  面', 'en': 'Interface'},
            'iface_col_r_loc_amp': {'zh': '|Γₗ|', 'en': '|Γₗ|'},
            'iface_col_r_loc_ang': {'zh': '∠Γₗ', 'en': '∠Γₗ'},
            'iface_col_t_loc_amp': {'zh': '|τₗ|', 'en': '|τₗ|'},
            'iface_col_t_loc_ang': {'zh': '∠τₗ', 'en': '∠τₗ'},
            'iface_col_r_cum_amp': {'zh': '|Γ|', 'en': '|Γ|'},
            'iface_col_r_cum_ang': {'zh': '∠Γ', 'en': '∠Γ'},
            'iface_col_t_cum_amp': {'zh': '|τ|', 'en': '|τ|'},
            'iface_col_t_cum_ang': {'zh': '∠τ', 'en': '∠τ'},
            'iface_col_R_loc': {'zh': 'Rₗ', 'en': 'Rₗ'},
            'iface_col_R_cum': {'zh': 'R', 'en': 'R'},
            'iface_chart_ylabel': {'zh': '反射系数幅值 |Γ|', 'en': 'Reflection Magnitude |Γ|'},
            'iface_chart_title': {'zh': '各界面反射系数幅值对比  |  Γₗ = 局部菲涅尔系数,  Γ = 等效累计系数', 'en': 'Interface Reflection Comparison  |  Γₗ = Local Fresnel,  Γ = Cumulative'},
            'iface_bar_local': {'zh': '|Γₗ|  局部菲涅尔反射', 'en': '|Γₗ|  Local Fresnel'},
            'iface_bar_cumul': {'zh': '|Γ|   等效累计反射', 'en': '|Γ|   Cumulative'},
            'iface_local': {'zh': '局部界面反射/透射系数', 'en': 'Local Interface Coefficients'},
            'iface_cumulative': {'zh': '累计反射/透射系数（从入射介质到各层出射面）', 'en': 'Cumulative Coefficients (incident → each exit face)'},
            'iface_interface': {'zh': '界面', 'en': 'Interface'},
            'iface_gamma': {'zh': 'Γ (反射)', 'en': 'Γ (Refl.)'},
            'iface_tau': {'zh': 'τ (透射)', 'en': 'τ (Trans.)'},
            'iface_index': {'zh': '层序号', 'en': 'Layer #'},
            # Structure view
            'struct_title': {'zh': '多层介质结构示意图 (共{}层)', 'en': 'Multi-layer Structure ({} layers)'},
            'struct_xlabel': {'zh': '层深度 (归一化)', 'en': 'Layer Depth (normalized)'},
            'struct_cbar_label': {'zh': '相对介电常数 εr', 'en': 'Relative Permittivity εr'},
            'struct_incident_wave': {'zh': '入射波', 'en': 'Incident Wave'},
            'struct_transmitted_wave': {'zh': '透射波', 'en': 'Transmitted'},
            'struct_reflected_wave': {'zh': '反射波', 'en': 'Reflected'},
            # 2D Waveform
            'wf_title': {'zh': '电磁波逐层传播  |  f = {:.4f} GHz  |  θ = {}°  |  {}', 'en': 'EM Wave Layer Propagation  |  f = {:.4f} GHz  |  θ = {}°  |  {}'},
            'wf_ylabel': {'zh': '场强度 (归一化)', 'en': 'Field Strength (normalized)'},
            'wf_E_envelope': {'zh': '|E| 包络', 'en': '|E| Envelope'},
            'wf_H_envelope': {'zh': '|H|·η₀ 包络', 'en': '|H|·η₀ Envelope'},
            'wf_E_instant': {'zh': '瞬时电场 Re(E)', 'en': 'Instant E Re(E)'},
            'wf_H_instant': {'zh': '瞬时磁场 Re(H·η₀)', 'en': 'Instant H Re(H·η₀)'},
            'wf_ki': {'zh': 'kᵢ', 'en': 'kᵢ'},
            'wf_kr': {'zh': 'kᵣ', 'en': 'kᵣ'},
            'wf_kt': {'zh': 'kₜ', 'en': 'kₜ'},
            'wf_kt_evanescent': {'zh': 'kₜ (倏逝)', 'en': 'kₜ (evanescent)'},
            'wf_refractive_title': {'zh': '各层折射率分布（虚线=层边界）', 'en': 'Refractive Index Profile (dashed=boundary)'},
            'wf_xlabel': {'zh': '空间位置（归一化）', 'en': 'Position (normalized)'},
            'wf_ylabel_n': {'zh': '折射率 n', 'en': 'Refractive Index n'},
            # Data table
            'data_title': {'zh': '数值计算结果汇总', 'en': 'Numerical Results Summary'},
            'data_freq': {'zh': '频率 (GHz)', 'en': 'Freq (GHz)'},
            'data_gamma': {'zh': '|Γ|', 'en': '|Γ|'},
            'data_tau': {'zh': '|τ|', 'en': '|τ|'},
            'data_R_percent': {'zh': '反射率 R', 'en': 'Reflectance R'},
            'data_T_percent': {'zh': '透射率 T', 'en': 'Transmittance T'},
            'data_A_percent': {'zh': '吸收率 A', 'en': 'Absorption A'},
            'data_SWR': {'zh': 'SWR', 'en': 'SWR'},
            'data_gamma_db': {'zh': '|Γ|(dB)', 'en': '|Γ|(dB)'},
            'data_tau_db': {'zh': '|τ|(dB)', 'en': '|τ|(dB)'},
            'data_angle_r': {'zh': '∠Γ (°)', 'en': '∠Γ (°)'},
            'data_angle_t': {'zh': '∠τ (°)', 'en': '∠τ (°)'},
            # Error messages during parsing
            'err_invalid_freq_range': {'zh': '频率范围格式错误，请使用如 0.1-5.0 的格式（单位GHz）', 'en': 'Invalid freq range format. Use e.g. 0.1-5.0 (GHz)'},
            'err_angle_range': {'zh': '入射角应在0到90度之间', 'en': 'Incident angle must be 0~90°'},
            'err_angle_format': {'zh': '入射角度格式错误', 'en': 'Invalid angle format'},
            'err_center_freq_format': {'zh': '中心频率格式错误', 'en': 'Invalid center frequency format'},
            'err_freq_must_positive': {'zh': '频率必须为正数', 'en': 'Frequency must be positive'},
            'err_invalid_points': {'zh': '采样点数必须为整数', 'en': 'Sample points must be integer'},
            'err_layer_eps': {'zh': '第{}行介质 εr 必须为正数', 'en': 'Layer {} εr must be positive'},
            'err_layer_mu': {'zh': '第{}行介质 μr 必须为正数', 'en': 'Layer {} μr must be positive'},
            'err_layer_sigma': {'zh': '第{}行介质 σ 不能为负', 'en': 'Layer {} σ cannot be negative'},
            'err_layer_d': {'zh': '第{}行中间介质厚度必须为正数', 'en': 'Layer {} thickness must be positive'},
            'err_param_parse': {'zh': '参数解析错误', 'en': 'Parameter Parse Error'},
            'err_pec_last': {'zh': '最后一层（出射介质）不能是PEC', 'en': 'Last layer (exit) cannot be PEC'},
            'err_input': {'zh': '输入错误', 'en': 'Input Error'},
            'err_calc': {'zh': '计算错误', 'en': 'Calculation Error'},
            'err_calc_detail': {'zh': '计算过程中出错:\n{}', 'en': 'Error during calculation:\n{}'},
            'warn_validation': {'zh': '验证警告', 'en': 'Validation Warning'},
            'warn_structure_fail': {'zh': '结构验证失败:\n', 'en': 'Structure validation failed:\n'},
            'warn_total_reflection': {'zh': '警告', 'en': 'Warning'},
            'warn_total_reflection_msg': {'zh': '波从第{}层入射到第{}层时发生全反射\n(n_{}={:.4f} > n_{}={:.4f} 且θ₁={:.1f}°>θc={:.1f}°)\n出射区仅存在倏逝波。', 'en': 'Total internal reflection at layer {}→{}\n(n_{}={:.4f} > n_{}={:.4f}, θ₁={:.1f}°>θc={:.1f}°)\nOnly evanescent waves in exit region.'},
            'msg_condition_not_met': {'zh': '条件不满足', 'en': 'Condition Not Met'},
            'msg_cannot_operate': {'zh': '不可操作', 'en': 'Cannot Operate'},
            'msg_cannot_delete': {'zh': '不可删除', 'en': 'Cannot Delete'},
            'msg_incident_undeletable': {'zh': '入射介质不可删除', 'en': 'Incident layer cannot be deleted'},
            'msg_exit_undeletable': {'zh': '出射介质不可删除', 'en': 'Exit layer cannot be deleted'},
            'msg_last_layer_hint': {'zh': '当前已是最后一层（出射介质），没有下一层界面', 'en': 'Already at last layer (exit), no next interface'},
            'msg_n_must_positive': {'zh': '折射率必须为正数', 'en': 'Refractive index must be positive'},
            'msg_select_row_material': {'zh': '请先在表格中点击选中一行，再选择材料', 'en': 'Please select a row in the table first'},
            'msg_select_mid_row': {'zh': '请先在表格中选中一行（非入射介质），点击按钮后自动设置该层参数使其与前一层界面发生全反射/全透射', 'en': 'Select a row (not incident), then click button to auto-set layer params for total reflection/transmission'},
            'msg_select_incident_side': {'zh': '请先在层表格中点击选中一行（代表入射侧介质）', 'en': 'Select a row in the table (incident side layer)'},
            'msg_cannot_locate_row': {'zh': '无法定位选中行', 'en': 'Cannot locate selected row'},
            'msg_prev_layer_invalid': {'zh': '前一层的 εr、μr 无效', 'en': 'Previous layer εr/μr invalid'},
            'msg_delete_mid_hint': {'zh': '请先在表格中选择要删除的中间介质层', 'en': 'Select a middle layer to delete'},
            'msg_semi_thickness': {'zh': '入射和出射介质为半无限空间，厚度不可编辑', 'en': 'Incident/exit layers are semi-infinite, thickness not editable'},
            'msg_incident_first_warn': {'zh': '入射介质是第一行，其前面没有介质层。\n请选中入射介质之后的任意一行。', 'en': 'Incident is first row, no layer before it.\nSelect any row after the incident layer.'},
            'msg_calc_first': {'zh': '请先进行计算', 'en': 'Please calculate first'},
            'msg_single_freq_result': {'zh': '单频点计算结果 (@ {:.4f} GHz)', 'en': 'Single Freq Results (@ {:.4f} GHz)'},
            'msg_multi_freq_result': {'zh': '电磁波多层介质分析结果', 'en': 'EM Wave Multi-layer Analysis Results'},
            # Material names
            'mat_vacuum': {'zh': '真空', 'en': 'Vacuum'},
            'mat_air': {'zh': '空气', 'en': 'Air'},
            'mat_glass': {'zh': '玻璃', 'en': 'Glass'},
            'mat_silicon': {'zh': '硅', 'en': 'Silicon'},
            'mat_germanium': {'zh': '锗', 'en': 'Germanium'},
            'mat_teflon': {'zh': '特氟龙', 'en': 'Teflon'},
            'mat_alumina': {'zh': '氧化铝', 'en': 'Alumina'},
            'mat_water': {'zh': '水', 'en': 'Water'},
            'mat_copper': {'zh': '铜', 'en': 'Copper'},
            'mat_custom': {'zh': '自定义介质', 'en': 'Custom'},
            'mat_pec': {'zh': '理想导体(PEC)', 'en': 'PEC'},
            'mat_incident': {'zh': '入射介质', 'en': 'Incident'},
            'mat_exit': {'zh': '出射介质', 'en': 'Exit'},
            'mat_custom_name': {'zh': '自定义{}', 'en': 'Custom {}'},
            'mat_medium': {'zh': '介质{}', 'en': 'Medium {}'},
            # Save dialog
            'save_file_types': {'zh': [('文本文件', '*.txt'), ('所有文件', '*.*')], 'en': [('Text Files', '*.txt'), ('All Files', '*.*')]},
            'save_file_header': {'zh': '电磁波多层介质分析系统 - 计算结果\n' + '='*50 + '\n', 'en': 'EM Wave Multi-layer Analysis System - Results\n' + '='*50 + '\n'},
            'save_csv_types': {'zh': [('CSV文件', '*.csv'), ('所有文件', '*.*')], 'en': [('CSV Files', '*.csv'), ('All Files', '*.*')]},
            'save_csv_title': {'zh': '导出计算结果', 'en': 'Export Results'},
            # Data table headers in save
            'save_freq_col': {'zh': '频率(GHz)', 'en': 'Freq(GHz)'},
            'save_gamma_col': {'zh': '|Γ|', 'en': '|Γ|'},
            # Free space label (no lambda)
            'free_space': {'zh': '自由空间', 'en': 'Free Space'},
            # Tooltips for interface coefficients
            'tip_gamma_s': {'zh': 'Γₛ — 界面 s 处局部反射系数', 'en': 'Γₛ — Local reflection coefficient at interface s'},
            'tip_tau_s': {'zh': 'τₛ — 界面 s 处局部透射系数', 'en': 'τₛ — Local transmission coefficient at interface s'},
            'tip_gamma_cum': {'zh': 'Γₙᶜᵘᵐ — 从入射介质到第 n 层出射面的累计反射系数', 'en': 'Γₙᶜᵘᵐ — Cumulative reflection coefficient from incident to layer n exit'},
            'tip_tau_cum': {'zh': 'τₙᶜᵘᵐ — 从入射介质到第 n 层出射面的累计透射系数', 'en': 'τₙᶜᵘᵐ — Cumulative transmission coefficient from incident to layer n exit'},
            # Interface coefficient table tooltips
            'tip_iface_name': {'zh': '相邻两层介质的名称', 'en': 'Names of adjacent layers'},
            'tip_r_loc_amp': {'zh': '局部菲涅尔反射系数幅值\nΓₗ = (ηᵢ₊₁−ηᵢ)/(ηᵢ₊₁+ηᵢ)\n仅由该界面两侧阻抗决定', 'en': 'Local Fresnel reflection magnitude\nΓₗ = (ηᵢ₊₁−ηᵢ)/(ηᵢ₊₁+ηᵢ)\nDetermined solely by impedances on both sides'},
            'tip_r_loc_ang': {'zh': '局部菲涅尔反射系数相位\narg(Γₗ) = arg[(ηᵢ₊₁−ηᵢ)/(ηᵢ₊₁+ηᵢ)]', 'en': 'Local Fresnel reflection phase\narg(Γₗ) = arg[(ηᵢ₊₁−ηᵢ)/(ηᵢ₊₁+ηᵢ)]'},
            'tip_t_loc_amp': {'zh': '局部菲涅尔透射系数幅值\nτₗ = 2ηᵢ₊₁/(ηᵢ₊₁+ηᵢ)\n仅由该界面两侧阻抗决定', 'en': 'Local Fresnel transmission magnitude\nτₗ = 2ηᵢ₊₁/(ηᵢ₊₁+ηᵢ)\nDetermined solely by impedances on both sides'},
            'tip_t_loc_ang': {'zh': '局部菲涅尔透射系数相位\narg(τₗ) = arg[2ηᵢ₊₁/(ηᵢ₊₁+ηᵢ)]', 'en': 'Local Fresnel transmission phase\narg(τₗ) = arg[2ηᵢ₊₁/(ηᵢ₊₁+ηᵢ)]'},
            'tip_r_cum_amp': {'zh': '等效反射系数幅值（累计）\n考虑该界面之后所有层的\n相位叠加与多次反射效应', 'en': 'Cumulative reflection magnitude\nConsiders all layers after this interface\nincluding phase superposition and multiple reflections'},
            'tip_r_cum_ang': {'zh': '等效反射系数相位（累计）\n考虑该界面之后所有层的\n传输矩阵连乘结果', 'en': 'Cumulative reflection phase\nConsiders all layers after this interface\nvia transfer matrix multiplication'},
            'tip_t_cum_amp': {'zh': '等效透射系数幅值（累计）\n考虑该界面之后所有层的\n传输矩阵连乘结果', 'en': 'Cumulative transmission magnitude\nConsiders all layers after this interface\nvia transfer matrix multiplication'},
            'tip_t_cum_ang': {'zh': '等效透射系数相位（累计）\n考虑该界面之后所有层的\n传输矩阵连乘结果', 'en': 'Cumulative transmission phase\nConsiders all layers after this interface\nvia transfer matrix multiplication'},
            'tip_R_loc': {'zh': '局部功率反射率\nRₗ = |Γₗ|²\n仅由该界面决定', 'en': 'Local power reflectance\nRₗ = |Γₗ|²\nDetermined solely by this interface'},
            'tip_R_cum': {'zh': '等效功率反射率\nR = |Γ|²\n由该界面后全层决定', 'en': 'Cumulative power reflectance\nR = |Γ|²\nDetermined by all layers after this interface'},
            # 3D axis labels
            '3d_title': {'zh': '3D 电磁波传播  |  f={:.4f} GHz  |  θ={}°  |  {}\nH 场幅值已 ×η₀ 归一化至与 E 场同量级', 'en': '3D EM Wave Propagation  |  f={:.4f} GHz  |  θ={}°  |  {}\nH-field scaled by η₀ for visualization'},
            '3d_xlabel': {'zh': 'E 场 (x)', 'en': 'E Field (x)'},
            '3d_ylabel': {'zh': 'H·η₀ 场 (y)', 'en': 'H·η₀ Field (y)'},
            '3d_zlabel': {'zh': '传播方向 z →', 'en': 'Propagation z →'},
            '3d_E_envelope': {'zh': '|E| 包络', 'en': '|E| Envelope'},
            '3d_H_envelope': {'zh': '|H|·η₀ 包络', 'en': '|H|·η₀ Envelope'},
            '3d_E_instant': {'zh': 'Re(E) 瞬时', 'en': 'Re(E) Instant'},
            '3d_H_instant': {'zh': 'Re(H·η₀) 瞬时', 'en': 'Re(H·η₀) Instant'},
            '3d_H_note': {'zh': 'H 场幅值已 ×η₀ 归一化至与 E 场同量级', 'en': 'H-field scaled by η₀ for visualization'},
            # Help page
            'help_title': {'zh': '电磁波多层介质分析系统 — 使用帮助', 'en': 'EM Wave Multi-layer Analysis System — Help'},
            'help_sec1_title': {'zh': '1. 层结构设置', 'en': '1. Layer Structure Setup'},
            'help_sec2_title': {'zh': '2. 计算参数设置', 'en': '2. Calculation Parameters'},
            'help_sec3_title': {'zh': '3. 频谱响应', 'en': '3. Spectrum Response'},
            'help_sec4_title': {'zh': '4. 层结构图', 'en': '4. Structure View'},
            'help_sec5_title': {'zh': '5. 波形模拟', 'en': '5. Waveform Simulation'},
            'help_sec6_title': {'zh': '6. 3D 视图', 'en': '6. 3D View'},
            'help_sec7_title': {'zh': '7. 界面系数', 'en': '7. Interface Coefficients'},
            'help_sec8_title': {'zh': '8. 数据表格', 'en': '8. Data Table'},
            'help_sec9_title': {'zh': '9. 常用操作流程', 'en': '9. Common Workflow'},
            'help_footer': {'zh': '\n如有疑问，请查阅"关于"页面获取联系方式。', 'en': '\nFor questions, see the "About" page for contact info.'},
            # About page
            'about_title': {'zh': 'EMWave-MultiLayer-Analysis System', 'en': 'EMWave-MultiLayer-Analysis System'},
            'about_subtitle': {'zh': 'Electromagnetic Wave Multi-layer Medium Propagation & Analysis', 'en': 'Electromagnetic Wave Multi-layer Medium Propagation & Analysis'},
            'about_version': {'zh': '版  本', 'en': 'Version'},
            'about_github': {'zh': 'GitHub', 'en': 'GitHub'},
            'about_purpose': {'zh': '用  途', 'en': 'Purpose'},
            'about_purpose_val': {'zh': '仅用于教学演示（Educational Use Only）', 'en': 'Educational Use Only'},
            'about_contact': {'zh': '联系方式', 'en': 'Contact'},
            'about_env': {'zh': '开发环境', 'en': 'Environment'},
            'about_env_val': {'zh': 'Python 3 + Tkinter + Matplotlib + NumPy', 'en': 'Python 3 + Tkinter + Matplotlib + NumPy'},
            'about_opensource': {'zh': '此项目已开源至 GitHub，欢迎 Star ⭐ 和贡献代码！', 'en': 'Open source on GitHub! Star ⭐ and contribute!'},
            'about_tech_title': {'zh': '技术说明', 'en': 'Technical Notes'},
            'about_tech_notes': {
                'zh': [
                    '• 本程序基于传输矩阵法 (Transfer Matrix Method, TMM) 计算多层介质的反射与透射特性。',
                    '• 支持有损介质（σ ≠ 0）和理想导体（PEC）的复介电常数建模。',
                    '• 支持垂直极化和平行极化两种极化模式。',
                    '• 全反射时自动处理倏逝波的指数衰减。',
                    '• 磁场幅值乘以自由空间波阻抗 η₀ ≈ 377 Ω 归一化至与电场同量级显示。',
                ],
                'en': [
                    '• This program uses Transfer Matrix Method (TMM) to compute reflection/transmission of multi-layer media.',
                    '• Supports lossy media (σ ≠ 0) and PEC with complex permittivity modeling.',
                    '• Supports both perpendicular and parallel polarization modes.',
                    '• Automatically handles evanescent wave decay under total internal reflection.',
                    '• H-field magnitude scaled by free-space impedance η₀ ≈ 377 Ω for display.',
                ]
            },
            'about_copyright': {'zh': '© 2025 KidWang-SJ. All Rights Reserved.', 'en': '© 2025 KidWang-SJ. All Rights Reserved.'},
            # Help content lines
            'help_sec1_lines': {
                'zh': [
                    '• 层表格：第一行为入射介质，最后一行为出射介质，中间为可增删的介质层。',
                    '  － 层名：双击可编辑自定义名称。',
                    '  － εr：相对介电常数，双击可修改。',
                    '  － μr：相对磁导率，默认为 1.0。',
                    '  － σ(S/m)：电导率， 0 表示无损耗介质。',
                    '  － d(mm)：介质厚度，入射/出射介质固定为"半无限"。',
                    '  － PEC：双击可切换"是/否"，"是"表示理想导体（内部场为零）。',
                    '• 点击 [＋ 添加介质层] 在入射与出射之间插入一层新介质。',
                    '• 选中中间层后点击 [－ 删除介质层] 可删除该层。',
                    '• 材料预设库：在下拉框选择材料后，点击 [填充到选中行] 自动填写 εr、μr、σ。',
                    '• 全反射设置：选中除入射介质外的某一行，点击 [在此处发生全反射] 按钮，',
                    '  程序自动计算使波从上一介质入射到该介质时发生全反射所需的 εr。',
                    '• 全透射设置：同上，自动计算满足布儒斯特角的 εr。',
                ],
                'en': [
                    '• Layer table: First row = incident, last row = exit, middle rows are editable layers.',
                    '  － Name: Double-click to edit custom name.',
                    '  － εr: Relative permittivity, double-click to edit.',
                    '  － μr: Relative permeability, default 1.0.',
                    '  － σ(S/m): Conductivity, 0 = lossless.',
                    '  － d(mm): Thickness, incident/exit are "semi-inf".',
                    '  － PEC: Double-click to toggle Yes/No (ideal conductor, zero internal field).',
                    '• Click [+ Add Layer] to insert a layer between incident and exit.',
                    '• Select a middle layer and click [- Remove Layer] to delete it.',
                    '• Material Preset: Select material from dropdown, fills εr/μr/σ automatically.',
                    '• Total Reflection: Select a row (not incident), click button to auto-compute εr.',
                    '• Brewster (Total Transmission): Same, auto-computes εr for Brewster angle.',
                ]
            },
            'help_sec2_lines': {
                'zh': [
                    '• 频率(GHz)：入射电磁波的工作频率，范围 0.001 ~ 1000 GHz。',
                    '• 入射角(°)：波矢与分界面法线的夹角，范围 0° ~ 90°。',
                    '  － 0° = 垂直入射，90° = 掠入射。',
                    '• 极化方向：选择垂直极化（电场⟂入射面）或平行极化（电场∥入射面）。',
                    '• 周期数：结构重复次数（仅当勾选"周期重复"时生效），用于模拟 Bragg 反射镜等。',
                    '• 频率扫描点数：用于频谱分析的频率采样点数，越多越平滑但计算量越大。',
                    '• 场采样点数：用于波形显示的物理空间采样点数。',
                    '• [模拟全反射入射角] / [模拟布儒斯特角]：自动计算并设置入射角。',
                ],
                'en': [
                    '• Frequency (GHz): Operating frequency, range 0.001 ~ 1000 GHz.',
                    '• Incident Angle (°): Angle between wave vector and interface normal, 0° ~ 90°.',
                    '  － 0° = normal incidence, 90° = grazing incidence.',
                    '• Polarization: TE (E⟂plane of incidence) or TM (E∥plane of incidence).',
                    '• Periods: Repeat count for periodic structures (e.g., Bragg mirrors).',
                    '• Freq Scan Points: More points = smoother spectrum, but slower.',
                    '• Field Sample Points: Spatial sampling for waveform display.',
                    '• [Set Critical Angle] / [Set Brewster Angle]: Auto-compute and set angle.',
                ]
            },
            'help_sec3_lines': {
                'zh': [
                    '• 显示宽带频率扫描下反射率 |Γ|²、透射率 |τ|²、吸收率和驻波比（SWR）。',
                    '• 下方史密斯圆图显示反射系数 Γ 在复平面上的频率轨迹。',
                    '• 可通过鼠标滚轮上下滚动查看更多内容。',
                ],
                'en': [
                    '• Shows broadband reflectance |Γ|², transmittance |τ|², absorption, and SWR.',
                    '• Smith chart below shows reflection coefficient Γ trajectory in complex plane.',
                    '• Scroll with mouse wheel to see more content.',
                ]
            },
            'help_sec4_lines': {
                'zh': [
                    '• 以彩色矩形直观展示各介质层的相对厚度与排列顺序。',
                    '• 标注每层的 εr、μr、σ 和厚度 d。',
                ],
                'en': [
                    '• Color-coded rectangles show relative thickness and ordering of layers.',
                    '• Labels show εr, μr, σ, and thickness d for each layer.',
                ]
            },
            'help_sec5_lines': {
                'zh': [
                    '• 显示电磁波穿过各层时的 2D 波形（蓝色=电场 |E| 包络，红色=磁场 |H|·η₀ 包络）。',
                    '• 实线为瞬时波形（含时间动画），虚线为幅值包络。',
                    '• 各分界面处绘制波矢箭头 ki（红）、kr（橙）、kt（绿）表示入射/反射/透射方向。',
                    '• 底部控制栏：[▶播放] / [⏸暂停] / [■停止] 控制动画，速度滑块调节播放快慢。',
                    '• 左键点击波形画面可暂停/继续。',
                ],
                'en': [
                    '• Shows 2D waveform across layers (blue=E |E| envelope, red=H |H|·η₀ envelope).',
                    '• Solid lines = instantaneous waveform (animated), dashed = amplitude envelope.',
                    '• Wave vector arrows at interfaces: ki (red), kr (orange), kt (green).',
                    '• Controls: [▶Play] / [⏸Pause] / [■Stop] for animation, speed slider for playback rate.',
                ]
            },
            'help_sec6_lines': {
                'zh': [
                    '• 以三维长方体展示多层介质结构，每种介质用不同颜色半透明块表示。',
                    '• E 场在水平方向（x 轴）振荡，H 场在垂直方向（y 轴）振荡，',
                    '  传播方向为 z 轴，三者满足右手正交关系。',
                    '• 显示幅值包络面和瞬时波形线，支持旋转/拖拽/滚轮缩放。',
                    '• 长条长度滑块（4~25）可调节整体显示比例。',
                    '• 底部控制栏：播放/暂停/停止动画按钮。',
                ],
                'en': [
                    '• 3D blocks show multi-layer structure, each medium in a different semi-transparent color.',
                    '• E-field oscillates along x-axis, H-field along y-axis, propagation along z-axis.',
                    '• Shows amplitude envelopes and instantaneous waveforms, supports rotate/drag/scroll zoom.',
                    '• Length slider (4~25) adjusts overall display scale.',
                    '• Controls: play/pause/reset animation buttons.',
                ]
            },
            'help_sec7_lines': {
                'zh': [
                    '• 列出相邻介质之间的局部反射/透射系数（界面系数）。',
                    '• 列出从入射介质到每层出射面的累计反射/透射系数。',
                    '• 表中使用标准电磁学符号：Γ = 反射系数，τ = 透射系数。',
                    '• 鼠标悬停在表头上可查看符号的物理含义。',
                ],
                'en': [
                    '• Lists local reflection/transmission coefficients between adjacent media.',
                    '• Lists cumulative coefficients from incident medium to each layer exit face.',
                    '• Uses standard EM symbols: Γ = reflection coefficient, τ = transmission coefficient.',
                    '• Hover over column headers for tooltip explanations.',
                ]
            },
            'help_sec8_lines': {
                'zh': [
                    '• 以表格形式列出当前计算的所有数值结果。',
                    '• 包括各级反射率、透射率、驻波比等信息。',
                ],
                'en': [
                    '• Displays all numerical results in table format.',
                    '• Includes reflectance, transmittance, SWR, etc.',
                ]
            },
            'help_sec9_lines': {
                'zh': [
                    '① 在层表格中设置介质参数（或使用材料预设库快速填充）。',
                    '② 设置频率、入射角、极化方向等计算参数。',
                    '③ 点击 [开始计算] → 所有可视化模块同步更新。',
                    '④ 通过 [保存结果] 可将当前参数和结果保存为文本文件。',
                ],
                'en': [
                    '① Set layer parameters in the table (or use material presets).',
                    '② Set frequency, incident angle, polarization, etc.',
                    '③ Click [Calculate] → all visualization modules update simultaneously.',
                    '④ Use [Save Results] to save current parameters and results as a text file.',
                ]
            },
            # CSV header
            'csv_header': {'zh': '频率(GHz),反射率R,透射率T,吸收率A,|r|,|t|,∠r(°),∠t(°),SWR\n', 'en': 'Freq(GHz),ReflectanceR,TransmittanceT,AbsorptionA,|r|,|t|,∠r(°),∠t(°),SWR\n'},
            # Result text labels
            'res_layers': {'zh': '层数', 'en': 'Layers'},
            'res_effective_mid': {'zh': '有效中间层', 'en': 'Effective Mid'},
            'res_pol': {'zh': '偏振', 'en': 'Pol'},
            'res_incident_angle': {'zh': '入射角', 'en': 'Inc. Angle'},
            'res_freq_range': {'zh': '频率范围', 'en': 'Freq Range'},
            'res_at_center': {'zh': '中心频率 {} GHz 处', 'en': 'At Center Freq {} GHz'},
            'res_reflection_coeff': {'zh': '反射系数 |Γ|', 'en': 'Refl Coeff |Γ|'},
            'res_reflection_phase': {'zh': '反射相位 ∠Γ', 'en': 'Refl Phase ∠Γ'},
            'res_transmission_coeff': {'zh': '透射系数 |τ|', 'en': 'Trans Coeff |τ|'},
            'res_transmission_phase': {'zh': '透射相位 ∠τ', 'en': 'Trans Phase ∠τ'},
            'res_power_reflectance': {'zh': '功率反射率 R', 'en': 'Power Refl R'},
            'res_power_transmittance': {'zh': '功率透射率 T', 'en': 'Power Trans T'},
            'res_absorption': {'zh': '吸收率 A', 'en': 'Absorption A'},
            'res_swr': {'zh': '驻波比 SWR', 'en': 'SWR'},
            'res_full_band': {'zh': '全频段', 'en': 'Full Band'},
            'res_R_min': {'zh': 'R_min', 'en': 'R_min'},
            'res_R_max': {'zh': 'R_max', 'en': 'R_max'},
            'res_T_max': {'zh': 'T_max', 'en': 'T_max'},
            'res_wavelength': {'zh': '波长 λ₀', 'en': 'Wavelength λ₀'},
            # TR set messages
            'msg_tr_set': {'zh': '全反射条件：{} → {}\nθ = {}°,  n₁={:.4f},  n₂={:.4f}\n目标 εr ≈ {:.4f}', 'en': 'TR condition: {} → {}\nθ = {}°,  n₁={:.4f},  n₂={:.4f}\ntarget εr ≈ {:.4f}'},
            'msg_tr_condition': {'zh': '全反射需要 n₁ > n₂（光密→光疏）\n当前 n₁={:.4f}, 计算 n₂={:.4f} ≥ n₁', 'en': 'TR requires n₁ > n₂ (dense→rare)\nCurrent n₁={:.4f}, n₂={:.4f} ≥ n₁'},
            'msg_brewster_set': {'zh': '布儒斯特全透射条件：{} → {}\nθ = {}°,  n₁={:.4f},  n₂={:.4f}\n目标 εr ≈ {:.4f}\n⚠ 仅 {} 有效！', 'en': 'Brewster condition: {} → {}\nθ = {}°,  n₁={:.4f},  n₂={:.4f}\ntarget εr ≈ {:.4f}\n⚠ Only {} valid!'},
            'msg_brewster_fail': {'zh': '计算得到的目标折射率非正', 'en': 'Computed target refractive index is non-positive'},
            'msg_critical_set': {'zh': '全反射临界角：\n从 {}(n₁={:.4f}) → {}(n₂={:.4f})\nθc = arcsin({:.4f}/{:.4f}) ≈ {:.2f}°{}', 'en': 'Critical angle:\nFrom {}(n₁={:.4f}) → {}(n₂={:.4f})\nθc = arcsin({:.4f}/{:.4f}) ≈ {:.2f}°{}'},
            'msg_brewster_angle_set': {'zh': '布儒斯特角（平行极化全透射）：\n从 {}(n₁={:.4f}) → {}(n₂={:.4f})\nθB = arctan({:.4f}/{:.4f}) ≈ {:.2f}°\n⚠ 仅平行极化下发生全透射！', 'en': 'Brewster angle (TM full transmission):\nFrom {}(n₁={:.4f}) → {}(n₂={:.4f})\nθB = arctan({:.4f}/{:.4f}) ≈ {:.2f}°\n⚠ Only for TM polarization!'},
            'msg_brewster_angle_invalid': {'zh': '计算得到的布儒斯特角为 {:.2f}°，不合理', 'en': 'Computed Brewster angle {:.2f}° is invalid'},
            'msg_critical_condition': {'zh': '全反射需要 n₁ > n₂（光密→光疏）\n当前：{}(n₁={:.4f})  ≤  {}(n₂={:.4f})', 'en': 'TR requires n₁ > n₂ (dense→rare)\nCurrent: {}(n₁={:.4f}) ≤ {}(n₂={:.4f})'},
            'msg_angle_endpoints': {'zh': '入射角必须在0°~90°之间（不含端点）', 'en': 'Angle must be 0°~90° (exclusive endpoints)'},
            # Additional Brewster string
            'brewster_note': {'zh': '\n布儒斯特角 θB ≈ {:.2f}° ({}全透射)', 'en': '\nBrewster angle θB ≈ {:.2f}° ({} full transmission)'},
        }

        self.lang = 'zh'  # 默认中文

        self.root.title(self._tr('window_title'))

        # 数据存储
        self.layers = [
            {'name': self._tr('mat_air'), 'epsilon': 1.0, 'mu': 1.0, 'd': 0, 'semi': True},  # 入射介质
            {'name': self._tr('mat_medium').format(1), 'epsilon': 4.0, 'mu': 1.0, 'd': 0.1, 'semi': False},
            {'name': self._tr('mat_air'), 'epsilon': 1.0, 'mu': 1.0, 'd': 0, 'semi': True},  # 出射介质
        ]
        self.num_periods = 1  # 周期数
        self.last_results = None
        self.is_repeating = tk.BooleanVar(value=False)  # 是否周期重复
        self._anim_time = 0.0        # 波形动画时间相位
        self._anim_running = False   # 动画播放状态
        self._anim_job_id = None     # after() job id
        self._custom_name_counter = 0  # 全反射/全透射自动命名计数

        self._build_ui()
        self._refresh_layer_table()

    def _tr(self, key, *args):
        """获取翻译文本，支持 format 参数"""
        text = self.TRANS.get(key, {}).get(self.lang, key)
        if args:
            return text.format(*args)
        return text

    def _pol_display(self, pol_code):
        """将内部 TE/TM 代码转为显示文字"""
        return self._tr('pol_TE_short') if pol_code == 'TE' else self._tr('pol_TM_short')

    # ==================== UI构建 ====================
    def _build_ui(self):
        # 顶部标题
        header = tk.Frame(self.root, bg='#2c3e50', height=50)
        header.pack(fill=tk.X)
        tk.Label(header, text=self._tr('header_title'),
                 font=('Microsoft YaHei', 16, 'bold'), bg='#2c3e50', fg='white').pack(pady=10)
        tk.Label(header, text=self._tr('header_subtitle'),
                 font=('Microsoft YaHei', 10), bg='#2c3e50', fg='#bdc3c7').pack()

        # 主内容区
        main_frame = tk.Frame(self.root, bg='#ecf0f1')
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 左侧控制面板（可滚动）
        left_panel = tk.Frame(main_frame, bg='#ecf0f1', width=460)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=5, pady=5)
        left_panel.pack_propagate(False)

        # Canvas + 双滚动条实现上下左右滚动
        self._left_canvas = tk.Canvas(left_panel, bg='#ecf0f1', highlightthickness=0)
        v_scrollbar = ttk.Scrollbar(left_panel, orient="vertical", command=self._left_canvas.yview)
        h_scrollbar = ttk.Scrollbar(left_panel, orient="horizontal", command=self._left_canvas.xview)
        self._left_scroll_frame = tk.Frame(self._left_canvas, bg='#ecf0f1')

        self._left_scroll_frame.bind("<Configure>",
            lambda e: self._left_canvas.configure(
                scrollregion=self._left_canvas.bbox("all")))

        self._left_win_id = self._left_canvas.create_window((0, 0),
            window=self._left_scroll_frame, anchor="nw")

        self._left_canvas.configure(yscrollcommand=v_scrollbar.set,
                                     xscrollcommand=h_scrollbar.set)

        # 布局：canvas + 两个滚动条
        self._left_canvas.grid(row=0, column=0, sticky="nsew")
        v_scrollbar.grid(row=0, column=1, sticky="ns")
        h_scrollbar.grid(row=1, column=0, sticky="ew")
        left_panel.grid_rowconfigure(0, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        # Canvas 大小变化时，同步更新内部 frame 宽度
        def _on_canvas_configure(event):
            self._left_canvas.itemconfig(self._left_win_id, width=event.width)
        self._left_canvas.bind("<Configure>", _on_canvas_configure)

        # 鼠标滚轮绑定（上下滚动）
        def _on_mousewheel(event):
            self._left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        # Shift+滚轮 = 左右滚动
        def _on_shift_mousewheel(event):
            self._left_canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_wheel(e):
            self._left_canvas.bind_all("<MouseWheel>", _on_mousewheel)
            self._left_canvas.bind_all("<Shift-MouseWheel>", _on_shift_mousewheel)
        def _unbind_wheel(e):
            self._left_canvas.unbind_all("<MouseWheel>")
            self._left_canvas.unbind_all("<Shift-MouseWheel>")
        self._left_canvas.bind("<Enter>", _bind_wheel)
        self._left_canvas.bind("<Leave>", _unbind_wheel)

        # 右侧可视化区域 - 使用Notebook
        self.right_panel = ttk.Notebook(main_frame)
        self.right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 语言选择器放在左侧最顶部
        self._build_lang_selector(self._left_scroll_frame)

        self._build_structure_panel(self._left_scroll_frame)
        self._build_param_panel(self._left_scroll_frame)
        self._build_control_panel(self._left_scroll_frame)
        self._build_result_panel(self._left_scroll_frame)

        # 右侧Tab页
        self.tab_spectrum = tk.Frame(self.right_panel, bg='white')
        self.tab_structure_view = tk.Frame(self.right_panel, bg='white')
        self.tab_waveform = tk.Frame(self.right_panel, bg='white')
        self.tab_3d = tk.Frame(self.right_panel, bg='white')
        self.tab_interface = tk.Frame(self.right_panel, bg='white')
        self.tab_data = tk.Frame(self.right_panel, bg='white')
        self.tab_help = tk.Frame(self.right_panel, bg='white')
        self.tab_about = tk.Frame(self.right_panel, bg='white')

        self.right_panel.add(self.tab_spectrum, text=self._tr('tab_spectrum'))
        self.right_panel.add(self.tab_structure_view, text=self._tr('tab_structure'))
        self.right_panel.add(self.tab_waveform, text=self._tr('tab_waveform'))
        self.right_panel.add(self.tab_3d, text=self._tr('tab_3d'))
        self.right_panel.add(self.tab_interface, text=self._tr('tab_interface'))
        self.right_panel.add(self.tab_data, text=self._tr('tab_data'))
        self.right_panel.add(self.tab_help, text=self._tr('tab_help'))
        self.right_panel.add(self.tab_about, text=self._tr('tab_about'))

        # 静态内容页（无需计算即可显示）
        self._build_help_page()
        self._build_about_page()

    def _build_lang_selector(self, parent):
        """语言选择器"""
        frame = tk.Frame(parent, bg='#ecf0f1')
        frame.pack(fill=tk.X, padx=5, pady=(2, 0))
        tk.Label(frame, text=self._tr('language'), bg='#ecf0f1', font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)
        self.lang_var = tk.StringVar(value=self._tr('lang_zh') if self.lang == 'zh' else self._tr('lang_en'))
        lang_combo = ttk.Combobox(frame, textvariable=self.lang_var,
                                  values=[self._tr('lang_zh'), self._tr('lang_en')],
                                  state='readonly', width=10)
        lang_combo.pack(side=tk.LEFT, padx=5)
        lang_combo.bind('<<ComboboxSelected>>', self._on_lang_change)

    def _on_lang_change(self, event=None):
        """切换语言"""
        new_lang = 'zh' if self.lang_var.get() in [self.TRANS['lang_zh']['zh'], self.TRANS['lang_zh']['en']] else 'en'
        if new_lang != self.lang:
            self.lang = new_lang
            self._rebuild_ui()

    def _rebuild_ui(self):
        """重建所有UI以应用新语言"""
        # 更新窗口标题
        self.root.title(self._tr('window_title'))

        # 清除所有标签页内容
        for tab in [self.tab_spectrum, self.tab_structure_view, self.tab_waveform,
                    self.tab_3d, self.tab_interface, self.tab_data]:
            for w in tab.winfo_children():
                w.destroy()
        for w in self.tab_help.winfo_children():
            w.destroy()
        for w in self.tab_about.winfo_children():
            w.destroy()

        # 重建左侧面板
        for w in self._left_scroll_frame.winfo_children():
            w.destroy()

        self._build_lang_selector(self._left_scroll_frame)
        self._build_structure_panel(self._left_scroll_frame)
        self._build_param_panel(self._left_scroll_frame)
        self._build_control_panel(self._left_scroll_frame)
        self._build_result_panel(self._left_scroll_frame)

        # 重建静态标签页
        self._build_help_page()
        self._build_about_page()

        # 更新 notebook tab 文本
        tab_texts = [
            (self.tab_spectrum, 'tab_spectrum'),
            (self.tab_structure_view, 'tab_structure'),
            (self.tab_waveform, 'tab_waveform'),
            (self.tab_3d, 'tab_3d'),
            (self.tab_interface, 'tab_interface'),
            (self.tab_data, 'tab_data'),
            (self.tab_help, 'tab_help'),
            (self.tab_about, 'tab_about'),
        ]
        for tab, key in tab_texts:
            self.right_panel.tab(tab, text=self._tr(key))

        # 重新填充层表格（保持层数据）
        self._refresh_layer_table()

        # 如果之前有计算结果，重新显示占位或当前result_text
        if self.last_results is None:
            for tab in [self.tab_spectrum, self.tab_structure_view, self.tab_waveform, self.tab_3d]:
                lbl = tk.Label(tab, text=self._tr('placeholder_text'), font=('Microsoft YaHei', 12), fg='gray', bg='white')
                lbl.pack(expand=True)
        else:
            # 重新计算显示
            self._display_results()
            self._plot_spectrum()
            self._plot_structure()
            self._plot_waveform()
            self._plot_3d_view()
            self._fill_interface_coefficients()
            self._fill_data_table()

    def _build_structure_panel(self, parent):
        """统一层结构设置面板 - 入射/中间/出射在同一表格"""
        frame = tk.LabelFrame(parent, text=self._tr('structure_title'), bg='#ecf0f1',
                              font=('Microsoft YaHei', 10, 'bold'), padx=5, pady=5)
        frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=2)

        # 周期设置
        row1 = tk.Frame(frame, bg='#ecf0f1')
        row1.pack(fill=tk.X, pady=2)
        tk.Label(row1, text=self._tr('period_count'), bg='#ecf0f1', font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)
        self.period_var = tk.IntVar(value=1)
        self.spin_period = ttk.Spinbox(row1, from_=1, to=50, textvariable=self.period_var,
                                       width=6, command=self._on_period_change)
        self.spin_period.pack(side=tk.LEFT, padx=5)
        self.cb_periodic = ttk.Checkbutton(row1, text=self._tr('periodic_repeat'), variable=self.is_repeating,
                                           command=self._on_periodic_toggle)
        self.cb_periodic.pack(side=tk.LEFT, padx=15)

        # 统一层表格（含入射/中间/出射）
        table_frame = tk.Frame(frame, bg='#ecf0f1')
        table_frame.pack(fill=tk.BOTH, expand=True, pady=3)

        columns = ('idx', 'name', 'eps', 'mu', 'sigma', 'd', 'pec')
        self.layer_tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=6)
        self.layer_tree.heading('idx', text=self._tr('col_#'))
        self.layer_tree.heading('name', text=self._tr('col_name'))
        self.layer_tree.heading('eps', text=self._tr('col_eps'))
        self.layer_tree.heading('mu', text=self._tr('col_mu'))
        self.layer_tree.heading('sigma', text=self._tr('col_sigma'))
        self.layer_tree.heading('d', text=self._tr('col_d'))
        self.layer_tree.heading('pec', text=self._tr('col_pec'))

        self.layer_tree.column('idx', width=28, anchor='center')
        self.layer_tree.column('name', width=65, anchor='center')
        self.layer_tree.column('eps', width=50, anchor='center')
        self.layer_tree.column('mu', width=45, anchor='center')
        self.layer_tree.column('sigma', width=62, anchor='center')
        self.layer_tree.column('d', width=55, anchor='center')
        self.layer_tree.column('pec', width=38, anchor='center')

        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.layer_tree.yview)
        self.layer_tree.configure(yscrollcommand=scrollbar.set)
        self.layer_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.layer_tree.bind('<Double-1>', self._on_edit_cell)

        # + / − 按钮
        btn_row = tk.Frame(frame, bg='#ecf0f1')
        btn_row.pack(fill=tk.X, pady=2)
        tk.Button(btn_row, text=self._tr('btn_add_layer'), command=self._on_add_layer,
                  font=('Microsoft YaHei', 8), bg='#2980b9', fg='white',
                  padx=6).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_row, text=self._tr('btn_remove_layer'), command=self._on_remove_layer,
                  font=('Microsoft YaHei', 8), bg='#c0392b', fg='white',
                  padx=6).pack(side=tk.LEFT, padx=2)
        tk.Label(btn_row, text=self._tr('only_mid_deletable'), bg='#ecf0f1',
                 font=('Microsoft YaHei', 7), fg='gray').pack(side=tk.LEFT, padx=5)

        # 材料预设库
        mat_row = tk.Frame(frame, bg='#ecf0f1')
        mat_row.pack(fill=tk.X, pady=2)
        tk.Label(mat_row, text=self._tr('material_preset'), bg='#ecf0f1',
                 font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)
        self.fill_material_var = tk.StringVar(value='')
        self.fill_material_combo = ttk.Combobox(mat_row, textvariable=self.fill_material_var,
                                                values=list(MATERIAL_DB.keys()),
                                                width=20, state='readonly', font=('Microsoft YaHei', 9))
        self.fill_material_combo.pack(side=tk.LEFT, padx=2)
        self.fill_material_combo.bind('<<ComboboxSelected>>', self._on_fill_material)
        tk.Label(mat_row, text=self._tr('fill_hint'), bg='#ecf0f1',
                 font=('Microsoft YaHei', 7), fg='gray').pack(side=tk.LEFT, padx=3)

        # 全反射/全透射按钮（修改选中行）
        btn_frame2 = tk.Frame(frame, bg='#ecf0f1')
        btn_frame2.pack(fill=tk.X, pady=2)
        tk.Button(btn_frame2, text=self._tr('btn_total_reflection'),
                  command=self._on_total_reflection_set, font=('Microsoft YaHei', 8),
                  bg='#e74c3c', fg='white', padx=4).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_frame2, text=self._tr('btn_brewster'),
                  command=self._on_brewster_set, font=('Microsoft YaHei', 8),
                  bg='#27ae60', fg='white', padx=4).pack(side=tk.LEFT, padx=2)
        tk.Label(btn_frame2, text=self._tr('btn_total_reflection_hint'), bg='#ecf0f1',
                 font=('Microsoft YaHei', 7), fg='gray').pack(side=tk.LEFT, padx=5)

        # 初始化默认：入射+出射
        self._refresh_layer_table()

    def _on_fill_material(self, event=None):
        """将选中材料填充到当前选中的表格行"""
        mat_name = self.fill_material_var.get()
        mat = MATERIAL_DB.get(mat_name)
        if not mat or mat_name == '自定义':
            return
        selection = self.layer_tree.selection()
        if not selection:
            messagebox.showinfo(self._tr('msg_prompt'), self._tr('msg_select_row_material'))
            return
        item = selection[0]
        values = list(self.layer_tree.item(item, 'values'))
        values[1] = mat_name  # 名称
        values[2] = str(mat['epsilon'])  # εr
        values[3] = str(mat['mu'])       # μr
        values[4] = str(mat.get('sigma', 0))  # σ
        self.layer_tree.item(item, values=values)
        self.fill_material_var.set('')  # 重置

    def _on_total_reflection_set(self):
        """选中非入射行 → 自动设置该层 εr 使从前一层到该层发生全反射"""
        prev_info = self._get_prev_layer_info()
        if prev_info is None:
            return
        n_prev, name_prev, sel_item, sel_values, sel_idx, items = prev_info

        try:
            theta = float(self.theta_var.get())
            if theta < 0 or theta > 90:
                messagebox.showwarning(self._tr('msg_angle_error'), self._tr('msg_invalid_angle'))
                return
        except ValueError:
            messagebox.showerror(self._tr('err_input'), self._tr('msg_invalid_angle'))
            return

        n_target = n_prev * np.sin(np.deg2rad(theta))
        if n_target >= n_prev - 1e-10:
            messagebox.showwarning(self._tr('msg_condition_not_met'),
                self._tr('msg_tr_condition').format(n_prev, n_target))
            return

        # 修改选中行的 εr（保持 μr 不变）
        mu_i = float(sel_values[3])
        eps_target = n_target**2 / mu_i
        sel_values[2] = f"{eps_target:.4f}"
        sel_values[4] = "0"  # 无损介质
        sel_values[6] = self._tr('pec_no')
        self._custom_name_counter += 1
        sel_values[1] = self._tr('mat_custom_name').format(self._custom_name_counter)
        self.layer_tree.item(sel_item, values=sel_values)

        name_sel = sel_values[1]
        messagebox.showinfo(self._tr('msg_set'), self._tr('msg_tr_set').format(name_prev, name_sel, theta, n_prev, n_target, eps_target))

    def _on_brewster_set(self):
        """选中非入射行 → 自动设置该层 εr 使从前一层到该层发生布儒斯特全透射"""
        prev_info = self._get_prev_layer_info()
        if prev_info is None:
            return
        n_prev, name_prev, sel_item, sel_values, sel_idx, items = prev_info

        try:
            theta = float(self.theta_var.get())
            if theta <= 0 or theta >= 90:
                messagebox.showwarning(self._tr('msg_angle_error'), self._tr('msg_angle_endpoints'))
                return
        except ValueError:
            messagebox.showerror(self._tr('err_input'), self._tr('msg_invalid_angle'))
            return

        n_target = n_prev * np.tan(np.deg2rad(theta))
        if n_target <= 0:
            messagebox.showwarning(self._tr('msg_condition_not_met'), self._tr('msg_brewster_fail'))
            return

        # 修改选中行的 εr（保持 μr 不变）
        mu_i = float(sel_values[3])
        eps_target = n_target**2 / mu_i
        sel_values[2] = f"{eps_target:.4f}"
        sel_values[4] = "0"  # 无损介质
        sel_values[6] = self._tr('pec_no')
        self._custom_name_counter += 1
        sel_values[1] = self._tr('mat_custom_name').format(self._custom_name_counter)
        self.layer_tree.item(sel_item, values=sel_values)

        name_sel = sel_values[1]
        is_tm = self.pol_var.get() == self._tr('pol_TM')
        pol_label = self._tr('pol_TM_short') if is_tm else self._tr('pol_TE_short')
        messagebox.showinfo(self._tr('msg_set'), self._tr('msg_brewster_set').format(name_prev, name_sel, theta, n_prev, n_target, eps_target, pol_label))

    def _get_prev_layer_info(self):
        """获取选中行及其前一层的信息，用于全反射/全透射设置。
        返回 (n_prev, name_prev, sel_item, sel_values, sel_idx, items) 或 None"""
        selection = self.layer_tree.selection()
        if not selection:
            messagebox.showinfo(self._tr('msg_prompt'), self._tr('msg_select_mid_row'))
            return None

        items = self.layer_tree.get_children()
        sel_item = selection[0]
        try:
            sel_idx = items.index(sel_item)
        except ValueError:
            messagebox.showerror(self._tr('msg_error'), self._tr('msg_cannot_locate_row'))
            return None

        if sel_idx == 0:
            messagebox.showwarning(self._tr('msg_cannot_operate'), self._tr('msg_incident_first_warn'))
            return None

        # 前一行
        prev_item = items[sel_idx - 1]
        prev_values = self.layer_tree.item(prev_item, 'values')
        try:
            n_prev = np.sqrt(float(prev_values[2]) * float(prev_values[3]))
        except ValueError:
            messagebox.showerror(self._tr('err_param_parse'), self._tr('msg_prev_layer_invalid'))
            return None

        sel_values = list(self.layer_tree.item(sel_item, 'values'))
        return (n_prev, prev_values[1], sel_item, sel_values, sel_idx, items)

    def _get_selected_interface_n(self):
        """从选中表格行获取当前层和下一层的折射率（用于角度快速设置）"""
        selection = self.layer_tree.selection()
        if not selection:
            messagebox.showinfo(self._tr('msg_prompt'), self._tr('msg_select_incident_side'))
            return None, None, None, None
        items = self.layer_tree.get_children()
        sel_item = selection[0]
        try:
            sel_idx = items.index(sel_item)
        except ValueError:
            return None, None, None, None

        # 获取当前选中行的 n
        values = self.layer_tree.item(sel_item, 'values')
        try:
            n_cur = np.sqrt(float(values[2]) * float(values[3]))
        except ValueError:
            return None, None, None, None
        name_cur = values[1]

        # 下一行：如果选中行不是最后一行，则下一行是表格中的下一行
        if sel_idx < len(items) - 1:
            next_item = items[sel_idx + 1]
            next_values = self.layer_tree.item(next_item, 'values')
            try:
                n_next = np.sqrt(float(next_values[2]) * float(next_values[3]))
            except ValueError:
                return None, None, None, None
            name_next = next_values[1]
        else:
            # 已是最后一行（出射介质），没有下一层
            messagebox.showinfo(self._tr('msg_prompt'), self._tr('msg_last_layer_hint'))
            return None, None, None, None

        return n_cur, n_next, name_cur, name_next

    def _on_set_critical_angle(self):
        """根据选中界面的两层折射率设置全反射临界角"""
        n_cur, n_next, name_cur, name_next = self._get_selected_interface_n()
        if n_cur is None:
            return
        if n_cur <= n_next:
            messagebox.showwarning(self._tr('msg_condition_not_met'),
                self._tr('msg_critical_condition').format(name_cur, n_cur, name_next, n_next))
            return
        theta_c = np.rad2deg(np.arcsin(n_next / n_cur))
        self.theta_var.set(f"{theta_c:.2f}")

        # 若出射介质无PEC，计算对应的n_out用于全反射展示
        is_tm = self.pol_var.get() == self._tr('pol_TM')
        pol_label = self._tr('pol_TM_short') if is_tm else self._tr('pol_TE_short')
        brewster_str = ""
        if n_next > 0:
            theta_b = np.rad2deg(np.arctan(n_next / n_cur))
            brewster_str = self._tr('brewster_note').format(theta_b, pol_label)

        messagebox.showinfo(self._tr('msg_set'), self._tr('msg_critical_set').format(
            name_cur, n_cur, name_next, n_next, n_next, n_cur, theta_c, brewster_str))

    def _on_set_brewster_angle(self):
        """根据选中界面的两层折射率设置布儒斯特角"""
        n_cur, n_next, name_cur, name_next = self._get_selected_interface_n()
        if n_cur is None:
            return
        if n_cur <= 0 or n_next <= 0:
            messagebox.showerror(self._tr('err_param_parse'), self._tr('msg_n_must_positive'))
            return
        theta_b = np.rad2deg(np.arctan(n_next / n_cur))
        if theta_b <= 0 or theta_b >= 90:
            messagebox.showwarning(self._tr('msg_condition_not_met'), self._tr('msg_brewster_angle_invalid').format(theta_b))
            return
        self.theta_var.set(f"{theta_b:.2f}")
        messagebox.showinfo(self._tr('msg_set'), self._tr('msg_brewster_angle_set').format(
            name_cur, n_cur, name_next, n_next, n_next, n_cur, theta_b))

    def _build_param_panel(self, parent):
        """计算参数设置面板"""
        frame = tk.LabelFrame(parent, text=self._tr('param_title'), bg='#ecf0f1',
                              font=('Microsoft YaHei', 10, 'bold'), padx=5, pady=5)
        frame.pack(fill=tk.X, padx=5, pady=2)

        # 频率设置
        row1 = tk.Frame(frame, bg='#ecf0f1')
        row1.pack(fill=tk.X, pady=2)
        tk.Label(row1, text=self._tr('center_freq'), bg='#ecf0f1', font=('Microsoft YaHei', 9),
                 width=10, anchor='w').pack(side=tk.LEFT)
        self.freq_var = tk.StringVar(value="1.0")
        tk.Entry(row1, textvariable=self.freq_var, width=8, font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)
        tk.Label(row1, text="GHz", bg='#ecf0f1', font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)

        tk.Label(row1, text=self._tr('freq_range'), bg='#ecf0f1', font=('Microsoft YaHei', 9)).pack(side=tk.LEFT, padx=(15, 0))
        self.freq_range_var = tk.StringVar(value="0.1-5.0")
        tk.Entry(row1, textvariable=self.freq_range_var, width=12, font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)
        tk.Label(row1, text="GHz", bg='#ecf0f1', font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)

        # 波长参考
        row1b = tk.Frame(frame, bg='#ecf0f1')
        row1b.pack(fill=tk.X, pady=2)
        tk.Label(row1b, text=self._tr('wavelength_ref'), bg='#ecf0f1', font=('Microsoft YaHei', 9),
                 width=10, anchor='w').pack(side=tk.LEFT)
        self.wavelength_var = tk.StringVar(value="")
        self.wavelength_label = tk.Label(row1b, textvariable=self.wavelength_var,
                                          bg='#ecf0f1', font=('Microsoft YaHei', 9), fg='#2980b9')
        self.wavelength_label.pack(side=tk.LEFT)
        self._update_wavelength_display()

        self.freq_var.trace_add('write', lambda *a: self._update_wavelength_display())

        # 入射角
        row2 = tk.Frame(frame, bg='#ecf0f1')
        row2.pack(fill=tk.X, pady=2)
        tk.Label(row2, text=self._tr('theta'), bg='#ecf0f1', font=('Microsoft YaHei', 9),
                 width=10, anchor='w').pack(side=tk.LEFT)
        self.theta_var = tk.StringVar(value="0")
        tk.Entry(row2, textvariable=self.theta_var, width=8, font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)
        tk.Label(row2, text="°", bg='#ecf0f1', font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)

        # 角度快速设置按钮（单独一行）
        row2b = tk.Frame(frame, bg='#ecf0f1')
        row2b.pack(fill=tk.X, pady=1)
        tk.Label(row2b, text="", width=10, bg='#ecf0f1').pack(side=tk.LEFT)  # 占位对齐
        tk.Button(row2b, text=self._tr('btn_set_critical'),
                  command=self._on_set_critical_angle, font=('Microsoft YaHei', 7),
                  bg='#e74c3c', fg='white', padx=2).pack(side=tk.LEFT, padx=2)
        tk.Button(row2b, text=self._tr('btn_set_brewster_angle'),
                  command=self._on_set_brewster_angle, font=('Microsoft YaHei', 7),
                  bg='#27ae60', fg='white', padx=2).pack(side=tk.LEFT, padx=2)

        # 偏振
        tk.Label(row2, text=self._tr('polarization'), bg='#ecf0f1', font=('Microsoft YaHei', 9)).pack(side=tk.LEFT, padx=(15, 0))
        self.pol_var = tk.StringVar(value=self._tr('pol_TE'))
        pol_combo = ttk.Combobox(row2, textvariable=self.pol_var,
                                 values=[self._tr('pol_TE'),
                                         self._tr('pol_TM')],
                                 width=26, state='readonly', font=('Microsoft YaHei', 9))
        pol_combo.pack(side=tk.LEFT, padx=2)
        tk.Label(row2, text=self._tr('pol_note'), bg='#ecf0f1',
                 font=('Microsoft YaHei', 7), fg='gray').pack(side=tk.LEFT)

        # 频率点数
        tk.Label(row2, text=self._tr('scan_points'), bg='#ecf0f1', font=('Microsoft YaHei', 9)).pack(side=tk.LEFT, padx=(15, 0))
        self.npoints_var = tk.IntVar(value=500)
        ttk.Spinbox(row2, from_=50, to=5000, textvariable=self.npoints_var,
                    width=6).pack(side=tk.LEFT, padx=2)

    def _build_control_panel(self, parent):
        """控制按钮面板"""
        frame = tk.Frame(parent, bg='#ecf0f1')
        frame.pack(fill=tk.X, padx=5, pady=5)

        btn_frame = tk.Frame(frame, bg='#ecf0f1')
        btn_frame.pack()

        self.btn_calc = tk.Button(btn_frame, text=self._tr('btn_calculate'), command=self._calculate,
                                  bg='#27ae60', fg='white', font=('Microsoft YaHei', 11, 'bold'),
                                  padx=20, pady=6, cursor='hand2',
                                  activebackground='#2ecc71', relief=tk.FLAT, bd=0)
        self.btn_calc.pack(side=tk.LEFT, padx=5)

        self.btn_single = tk.Button(btn_frame, text=self._tr('btn_single_calc'), command=self._single_calc,
                                    bg='#2980b9', fg='white', font=('Microsoft YaHei', 10),
                                    padx=15, pady=6, cursor='hand2',
                                    activebackground='#3498db', relief=tk.FLAT, bd=0)
        self.btn_single.pack(side=tk.LEFT, padx=5)

        self.btn_clear = tk.Button(btn_frame, text=self._tr('btn_clear'), command=self._clear_results,
                                   bg='#7f8c8d', fg='white', font=('Microsoft YaHei', 10),
                                   padx=15, pady=6, cursor='hand2',
                                   activebackground='#95a5a6', relief=tk.FLAT, bd=0)
        self.btn_clear.pack(side=tk.LEFT, padx=5)

    def _build_result_panel(self, parent):
        """计算结果概览面板"""
        frame = tk.LabelFrame(parent, text=self._tr('result_title'), bg='#ecf0f1',
                              font=('Microsoft YaHei', 10, 'bold'), padx=5, pady=5)
        frame.pack(fill=tk.X, padx=5, pady=2)

        self.result_text = tk.Text(frame, height=12, font=('Consolas', 10),
                                    bg='#2c3e50', fg='#ecf0f1', wrap=tk.WORD,
                                    relief=tk.FLAT, padx=8, pady=8)
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # 配置tag样式
        self.result_text.tag_configure('title', foreground='#3498db', font=('Consolas', 11, 'bold'))
        self.result_text.tag_configure('subtitle', foreground='#e67e22', font=('Consolas', 10, 'bold'))
        self.result_text.tag_configure('value', foreground='#2ecc71')

    # ==================== 数据管理 ====================
    def _get_effective_layers(self):
        """从统一表格获取有效层列表（考虑周期重复）"""
        items = self.layer_tree.get_children()
        if len(items) < 2:
            # 容错：至少保证入射+出射
            return [
                {'name': self._tr('mat_incident'), 'epsilon': 1.0, 'mu': 1.0, 'sigma': 0, 'pec': False, 'd': 0, 'semi': True},
                {'name': self._tr('mat_exit'), 'epsilon': 1.0, 'mu': 1.0, 'sigma': 0, 'pec': False, 'd': 0, 'semi': True},
            ]

        all_rows = []
        for item in items:
            values = self.layer_tree.item(item, 'values')
            try:
                eps = float(values[2])
                mu = float(values[3])
                sigma = float(values[4])
            except ValueError:
                eps, mu, sigma = 1.0, 1.0, 0

            # d 列：中间层是数值(mm)，入射/出射是 "半无限"
            d_str = values[5]
            try:
                d = float(d_str) * 1e-3  # mm → m
                semi = False
            except ValueError:
                d = 0.0
                semi = True  # "半无限" 标记为 semi

            pec = (values[6] == self._tr('pec_yes') if len(values) > 6 else False)

            all_rows.append({
                'name': values[1],
                'epsilon': eps,
                'mu': mu,
                'sigma': sigma,
                'pec': pec,
                'd': d,
                'semi': semi
            })

        # 分离：第一行=入射, 最后一行=出射, 中间=中间层
        in_layer = all_rows[0]
        in_layer['d'] = 0
        in_layer['semi'] = True
        out_layer = all_rows[-1]
        out_layer['d'] = 0
        out_layer['semi'] = True

        mid_layers = all_rows[1:-1]

        # 周期重复（仅重复中间层）
        n_periods = self.period_var.get() if self.is_repeating.get() else 1
        expanded_mid = mid_layers * n_periods

        return [in_layer] + expanded_mid + [out_layer]

    def _refresh_layer_table(self):
        """刷新统一层表格 - 默认含入射+出射2行"""
        for item in self.layer_tree.get_children():
            self.layer_tree.delete(item)

        # 获取当前已有的行数据（如果有的话），用于保留用户编辑
        existing = []
        for item in self.layer_tree.get_children():
            existing.append(list(self.layer_tree.item(item, 'values')))

        # 默认构建：入射介质 + 出射介质
        rows = [
            ('0', self._tr('mat_incident'), '1.0', '1.0', '0', self._tr('semi_infinite'), self._tr('pec_no')),
            ('1', self._tr('mat_exit'), '1.0', '1.0', '0', self._tr('semi_infinite'), self._tr('pec_no')),
        ]

        for i, row in enumerate(rows):
            self.layer_tree.insert('', 'end', values=row, iid=str(i), tags=('editable',))

    def _on_add_layer(self):
        """在入射和出射之间添加一层中间介质"""
        items = self.layer_tree.get_children()
        n = len(items)

        # 在出射介质之前插入（使用临时 iid 避免冲突）
        insert_pos = n - 1  # 出射介质的位置
        values = (str(insert_pos + 1), self._tr('mat_medium').format(insert_pos), "4.0", "1.0", "0", "0.25", self._tr('pec_no'))
        self.layer_tree.insert('', insert_pos, values=values, tags=('editable',))
        self._reindex_table()

    def _on_remove_layer(self):
        """删除选中的中间介质层（不可删除入射和出射）"""
        selection = self.layer_tree.selection()
        if not selection:
            messagebox.showinfo(self._tr('msg_prompt'), self._tr('msg_delete_mid_hint'))
            return
        items = self.layer_tree.get_children()
        n = len(items)
        sel = selection[0]
        sel_idx = items.index(sel)

        if sel_idx == 0:
            messagebox.showwarning(self._tr('msg_cannot_delete'), self._tr('msg_incident_undeletable'))
            return
        if sel_idx == n - 1:
            messagebox.showwarning(self._tr('msg_cannot_delete'), self._tr('msg_exit_undeletable'))
            return

        self.layer_tree.delete(sel)
        self._reindex_table()

    def _reindex_table(self):
        """重新编号表格行（仅更新 # 显示列，不改 iid）"""
        items = self.layer_tree.get_children()
        for new_idx, item in enumerate(items):
            values = list(self.layer_tree.item(item, 'values'))
            values[0] = str(new_idx + 1)
            self.layer_tree.item(item, values=values)

    def _on_period_change(self):
        pass  # 不需要特别处理

    def _on_periodic_toggle(self):
        pass

    def _update_wavelength_display(self):
        try:
            freq_ghz = float(self.freq_var.get())
            freq_hz = freq_ghz * 1e9
            c = 299792458.0
            wl = c / freq_hz
            self.wavelength_var.set(f"λ0 = {wl*1e3:.4f} mm = {wl*1e6:.2f} μm")
        except:
            self.wavelength_var.set("---")

    def _on_edit_cell(self, event):
        """双击编辑单元格"""
        region = self.layer_tree.identify_region(event.x, event.y)
        if region != 'cell':
            return
        column = self.layer_tree.identify_column(event.x)
        item = self.layer_tree.identify_row(event.y)
        if not item:
            return

        col_idx = int(column.replace('#', '')) - 1
        # 列：0=#, 1=层名, 2=εr, 3=μr, 4=σ, 5=d, 6=PEC
        col_keys = ('idx', 'name', 'eps', 'mu', 'sigma', 'd', 'pec')
        if col_idx < 0 or col_idx >= len(col_keys):
            return
        col_key = col_keys[col_idx]

        # 序号不可编辑
        if col_key == 'idx':
            return

        # 入射和出射的 d 列不可编辑（半无限）
        items = self.layer_tree.get_children()
        sel_idx = items.index(item)
        if col_key == 'd' and (sel_idx == 0 or sel_idx == len(items) - 1):
            messagebox.showinfo(self._tr('msg_prompt'), self._tr('msg_semi_thickness'))
            return

        old_val = self.layer_tree.item(item, 'values')[col_idx]

        x, y, w, h = self.layer_tree.bbox(item, column)
        if col_key == 'pec':
            # PEC 列用下拉选择
            pec_var = tk.StringVar(value=old_val)
            combo = ttk.Combobox(self.layer_tree, textvariable=pec_var,
                                values=[self._tr('pec_no'), self._tr('pec_yes')], width=4, state='readonly')
            combo.place(x=x, y=y, width=w, height=h)

            def save_pec(ev=None):
                values = list(self.layer_tree.item(item, 'values'))
                values[col_idx] = pec_var.get()
                self.layer_tree.item(item, values=values)
                combo.destroy()

            combo.bind('<<ComboboxSelected>>', save_pec)
            combo.bind('<FocusOut>', lambda e: save_pec())
            combo.focus()
        else:
            entry = tk.Entry(self.layer_tree, font=('Microsoft YaHei', 9))
            entry.place(x=x, y=y, width=w, height=h)
            entry.insert(0, old_val)
            entry.select_range(0, tk.END)
            entry.focus()

            def save_edit(ev=None):
                new_val = entry.get()
                values = list(self.layer_tree.item(item, 'values'))
                values[col_idx] = new_val
                self.layer_tree.item(item, values=values)
                entry.destroy()

            entry.bind('<Return>', save_edit)
            entry.bind('<FocusOut>', lambda e: save_edit())
            entry.bind('<Escape>', lambda e: entry.destroy())

    # ==================== 计算逻辑 ====================
    def _parse_inputs(self):
        """解析所有输入参数"""
        # 频率范围
        try:
            freq_range_str = self.freq_range_var.get().strip()
            if '-' in freq_range_str:
                parts = freq_range_str.split('-')
                fmin = float(parts[0]) * 1e9
                fmax = float(parts[1]) * 1e9
            else:
                fc = float(freq_range_str) * 1e9
                fmin = fc * 0.5
                fmax = fc * 2.0
        except:
            messagebox.showerror(self._tr('err_input'), self._tr('err_invalid_freq_range'))
            return None

        # 入射角
        try:
            theta = float(self.theta_var.get())
            if theta < 0 or theta > 90:
                messagebox.showerror(self._tr('err_input'), self._tr('err_angle_range'))
                return None
        except:
            messagebox.showerror(self._tr('err_input'), self._tr('err_angle_format'))
            return None

        # 频率点数
        npoints = self.npoints_var.get()

        # 层结构
        layers = self._get_effective_layers()

        # 偏振 - 从显示文本中提取 TE/TM（垂直=TE, 平行=TM）
        pol_display = self.pol_var.get()
        # 使用短名称匹配
        pol_te_str = self._tr('pol_TE_short')
        pol = 'TE' if pol_te_str in pol_display else 'TM'

        return {
            'fmin': fmin, 'fmax': fmax, 'npoints': npoints,
            'theta': theta, 'layers': layers, 'polarization': pol
        }

    def _calculate(self):
        """频谱扫描计算"""
        params = self._parse_inputs()
        if params is None:
            return

        layers = params['layers']

        # 验证结构
        errors, warnings = EMCalculator.validate_structure(layers)
        if errors:
            msg = self._tr('warn_structure_fail') + "\n".join(f"  ✗ {e}" for e in errors)
            if warnings:
                msg += "\n\n" + self._tr('msg_warning') + ":\n" + "\n".join(f"  ⚠ {w}" for w in warnings)
            messagebox.showwarning(self._tr('warn_validation'), msg)
            if errors:
                return

        # 生成频率数组
        freqs = np.linspace(params['fmin'], params['fmax'], params['npoints'])

        # 计算
        self.btn_calc.config(text=self._tr('btn_calculating'), state=tk.DISABLED)
        self.root.update()

        try:
            r, t = EMCalculator.calc_reflection_transmission(
                layers, freqs, params['theta'], params['polarization']
            )
        except Exception as e:
            messagebox.showerror(self._tr('err_calc'), self._tr('err_calc_detail').format(str(e)))
            self.btn_calc.config(text=self._tr('btn_calculate'), state=tk.NORMAL)
            return

        R = np.abs(r)**2
        T = np.abs(t)**2
        A = 1 - R - T

        self.last_results = {
            'freqs': freqs,
            'r': r, 't': t,
            'R': R, 'T': T, 'A': A,
            'layers': layers,
            'polarization': params['polarization'],
            'theta': params['theta']
        }

        self.btn_calc.config(text=self._tr('btn_calculate'), state=tk.NORMAL)

        # 显示结果
        self._display_results()
        self._plot_spectrum()
        self._plot_structure()
        self._plot_waveform()
        self._plot_3d_view()
        self._fill_interface_coefficients()
        self._fill_data_table()

        messagebox.showinfo(self._tr('msg_success'), self._tr('msg_success_detail'))

    def _single_calc(self):
        """单频点计算"""
        params = self._parse_inputs()
        if params is None:
            return

        layers = params['layers']
        errors, warnings = EMCalculator.validate_structure(layers)
        if errors:
            msg = self._tr('warn_structure_fail') + "\n".join(f"  ✗ {e}" for e in errors)
            messagebox.showwarning(self._tr('warn_validation'), msg)
            return

        try:
            fc = float(self.freq_var.get()) * 1e9
        except:
            messagebox.showerror(self._tr('err_input'), self._tr('err_center_freq_format'))
            return

        try:
            r, t = EMCalculator.calc_reflection_transmission(
                layers, np.array([fc]), params['theta'], params['polarization']
            )
        except Exception as e:
            messagebox.showerror(self._tr('err_calc'), self._tr('err_calc_detail').format(str(e)))
            return

        r0, t0 = r[0], t[0]
        R = np.abs(r0)**2
        T = np.abs(t0)**2
        A = 1 - R - T
        phase_r = np.angle(r0) * 180 / np.pi
        phase_t = np.angle(t0) * 180 / np.pi

        c = 299792458.0
        wl = c / fc

        result = f"""╔══════════════════════════════════════╗
║     {self._tr('msg_single_freq_result').format(fc/1e9)}     ║
╠══════════════════════════════════════╣
║  {self._tr('res_wavelength')} = {wl*1e3:.4f} mm               ║
║  {self._tr('res_pol')} = {self._pol_display(params['polarization'])}  {self._tr('res_incident_angle')} = {params['theta']}°     ║
╠══════════════════════════════════════╣
║  {self._tr('res_reflection_coeff')} = {np.abs(r0):.6f} ∠ {phase_r:.2f}°   ║
║  {self._tr('res_transmission_coeff')} = {np.abs(t0):.6f} ∠ {phase_t:.2f}°   ║
╠══════════════════════════════════════╣
║  {self._tr('res_power_reflectance')} = |Γ|² = {R*100:.4f}%        ║
║  {self._tr('res_power_transmittance')} = |τ|² = {T*100:.4f}%        ║
║  {self._tr('res_absorption')} = {A*100:.4f}%                ║
╠══════════════════════════════════════╣
║  {self._tr('res_swr')} = {((1+np.abs(r0))/(1-np.abs(r0))):.4f}          ║
╚══════════════════════════════════════╝"""

        self.result_text.delete('1.0', tk.END)
        self.result_text.insert('1.0', result)

    def _display_results(self):
        """显示计算结果"""
        if self.last_results is None:
            return

        res = self.last_results
        freqs = res['freqs']
        R = res['R']
        T = res['T']
        A = res['A']

        # 找到中心频率处的结果
        try:
            fc = float(self.freq_var.get()) * 1e9
            fc_idx = np.argmin(np.abs(freqs - fc))
        except:
            fc_idx = len(freqs) // 2

        r_fc = res['r'][fc_idx]
        t_fc = res['t'][fc_idx]
        R_fc = R[fc_idx]
        T_fc = T[fc_idx]
        A_fc = A[fc_idx]

        n_layers = len(res['layers']) - 2
        if self.is_repeating.get():
            n_layers *= self.period_var.get()

        result = f"""╔══════════════════════════════════════════╗
║     {self._tr('msg_multi_freq_result')}                ║
╠══════════════════════════════════════════╣
║  {self._tr('res_layers')}: {len(res['layers'])} ({self._tr('mat_incident')}/{self._tr('mat_exit')})                  ║
║  {self._tr('res_effective_mid')}: {n_layers}                              ║
║  {self._tr('res_pol')}: {self._pol_display(res['polarization'])}  {self._tr('res_incident_angle')}: {res['theta']}°               ║
║  {self._tr('res_freq_range')}: {freqs[0]/1e9:.2f} - {freqs[-1]/1e9:.2f} GHz           ║
╠══════════════════════════════════════════╣
║  {self._tr('res_at_center').format(freqs[fc_idx]/1e9)}:           ║
║  ───────────────────────────────────    ║
║  {self._tr('res_reflection_coeff')} = {np.abs(r_fc):.6f}                ║
║  {self._tr('res_reflection_phase')} = {np.angle(r_fc)*180/np.pi:.2f}°                 ║
║  {self._tr('res_transmission_coeff')} = {np.abs(t_fc):.6f}                ║
║  {self._tr('res_transmission_phase')} = {np.angle(t_fc)*180/np.pi:.2f}°                 ║
║  ───────────────────────────────────    ║
║  {self._tr('res_power_reflectance')} = {R_fc*100:.4f}%                     ║
║  {self._tr('res_power_transmittance')} = {T_fc*100:.4f}%                     ║
║  {self._tr('res_absorption')} = {A_fc*100:.4f}%                         ║
║  {self._tr('res_swr')} = {((1+np.abs(r_fc))/(1-np.abs(r_fc))):.4f}                ║
╠══════════════════════════════════════════╣
║  {self._tr('res_full_band')}:                                ║
║  {self._tr('res_R_min')} = {np.min(R)*100:.4f}% @ {freqs[np.argmin(R)]/1e9:.2f} GHz      ║
║  {self._tr('res_R_max')} = {np.max(R)*100:.4f}% @ {freqs[np.argmax(R)]/1e9:.2f} GHz      ║
║  {self._tr('res_T_max')} = {np.max(T)*100:.4f}% @ {freqs[np.argmax(T)]/1e9:.2f} GHz      ║
╚══════════════════════════════════════════╝"""

        self.result_text.delete('1.0', tk.END)
        self.result_text.insert('1.0', result)

    # ==================== 可视化 ====================
    def _plot_spectrum(self):
        """绘制频谱响应图 + 史密斯圆图（可滚动）"""
        if self.last_results is None:
            return

        for widget in self.tab_spectrum.winfo_children():
            widget.destroy()

        res = self.last_results
        freqs = res['freqs']
        R = res['R']
        T = res['T']
        A = res['A']
        r = res['r']
        t = res['t']

        # ---- 滚动容器（纵向+横向） ----
        canvas_frame = tk.Canvas(self.tab_spectrum, bg='white', highlightthickness=0)
        v_scrollbar = tk.Scrollbar(self.tab_spectrum, orient=tk.VERTICAL, command=canvas_frame.yview)
        h_scrollbar = tk.Scrollbar(self.tab_spectrum, orient=tk.HORIZONTAL, command=canvas_frame.xview)
        scroll_frame = tk.Frame(canvas_frame, bg='white')
        scroll_frame.bind('<Configure>',
                          lambda e: canvas_frame.configure(scrollregion=canvas_frame.bbox('all')))
        canvas_frame.create_window((0, 0), window=scroll_frame, anchor='nw')
        canvas_frame.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)

        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)

        # 鼠标滚轮支持（纵向）
        def _on_mousewheel(event):
            canvas_frame.yview_scroll(int(-1 * (event.delta / 120)), 'units')
        canvas_frame.bind('<Enter>', lambda e: canvas_frame.bind_all('<MouseWheel>', _on_mousewheel))
        canvas_frame.bind('<Leave>', lambda e: canvas_frame.unbind_all('<MouseWheel>'))

        # 内框宽度跟随Canvas，防止横向溢出
        def _on_canvas_width(event):
            try:
                canvas_frame.itemconfig(1, width=event.width)
            except:
                pass
        canvas_frame.bind('<Configure>', _on_canvas_width, add=True)

        # ---- 图1: 频谱响应 (4子图) ----
        fig1 = Figure(figsize=(11, 8), dpi=100)
        fig1.patch.set_facecolor('white')

        ax1 = fig1.add_subplot(221)
        ax1.plot(freqs / 1e9, R * 100, 'b-', linewidth=1.5, label=self._tr('spectrum_reflectance'))
        ax1.plot(freqs / 1e9, T * 100, 'r-', linewidth=1.5, label=self._tr('spectrum_transmittance'))
        if np.any(A > 0.001):
            ax1.plot(freqs / 1e9, A * 100, 'g--', linewidth=1, label=self._tr('spectrum_absorption'))
        ax1.set_xlabel(self._tr('spectrum_freq'))
        ax1.set_ylabel(self._tr('spectrum_power_pct'))
        ax1.set_title(self._tr('spectrum_power_RT').format(self._pol_display(res["polarization"]), res["theta"]))
        ax1.legend(loc='best', fontsize=8)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(-5, 105)

        ax2 = fig1.add_subplot(222)
        R_db = 10 * np.log10(np.maximum(R, 1e-30))
        T_db = 10 * np.log10(np.maximum(T, 1e-30))
        ax2.plot(freqs / 1e9, R_db, 'b-', linewidth=1.5, label=self._tr('spectrum_reflectance') + ' (dB)')
        ax2.plot(freqs / 1e9, T_db, 'r-', linewidth=1.5, label=self._tr('spectrum_transmittance') + ' (dB)')
        ax2.set_xlabel(self._tr('spectrum_freq'))
        ax2.set_ylabel(self._tr('spectrum_amplitude_db'))
        ax2.set_title(self._tr('spectrum_RT_dB'))
        ax2.legend(loc='best', fontsize=8)
        ax2.grid(True, alpha=0.3)

        ax3 = fig1.add_subplot(223)
        phase_r = np.angle(r) * 180 / np.pi
        phase_t = np.angle(t) * 180 / np.pi
        ax3.plot(freqs / 1e9, phase_r, 'b-', linewidth=1.5, label=self._tr('spectrum_ref_phase'))
        ax3.plot(freqs / 1e9, phase_t, 'r-', linewidth=1.5, label=self._tr('spectrum_trans_phase'))
        ax3.set_xlabel(self._tr('spectrum_freq'))
        ax3.set_ylabel(self._tr('spectrum_phase_deg'))
        ax3.set_title(self._tr('spectrum_phase_title'))
        ax3.legend(loc='best', fontsize=8)
        ax3.grid(True, alpha=0.3)

        ax4 = fig1.add_subplot(224)
        swr = (1 + np.abs(r)) / (1 - np.abs(r))
        ax4.plot(freqs / 1e9, swr, 'm-', linewidth=1.5)
        ax4.set_xlabel(self._tr('spectrum_freq'))
        ax4.set_ylabel(self._tr('spectrum_swr'))
        ax4.set_title(self._tr('spectrum_swr_title'))
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim(bottom=1)

        fig1.tight_layout()
        canvas1 = FigureCanvasTkAgg(fig1, scroll_frame)
        canvas1.draw()
        canvas1.get_tk_widget().pack(fill=tk.X, pady=(0, 10))

        # ---- 图2: 史密斯圆图 ----
        fig2 = Figure(figsize=(8, 8), dpi=100)
        fig2.patch.set_facecolor('white')
        ax_smith = fig2.add_subplot(111)

        # 画单位圆 (|Γ| = 1)
        theta_c = np.linspace(0, 2 * np.pi, 300)
        ax_smith.plot(np.cos(theta_c), np.sin(theta_c), 'k-', linewidth=1.2, alpha=0.6)

        # 画等电阻圆 r = 0, 0.2, 0.5, 1, 2, 5
        for rr in [0, 0.2, 0.5, 1, 2, 5]:
            cx = rr / (rr + 1)
            cr = 1 / (rr + 1)
            phi = np.linspace(0, 2 * np.pi, 200)
            x_c = cx + cr * np.cos(phi)
            y_c = cr * np.sin(phi)
            ax_smith.plot(x_c, y_c, 'gray', linewidth=0.5, alpha=0.5)

        # 画等电抗弧 x = 0, ±0.2, ±0.5, ±1, ±2, ±5
        for xx in [0.2, 0.5, 1, 2, 5]:
            for sign in [1, -1]:
                cx = 1.0
                cy = 1.0 / xx
                cr = 1.0 / xx
                # 圆弧从 (1, 0) 出发，角度范围
                angle_center = np.arctan2(-cy, 1 - cx)  # center相对于(1,0)的角
                start_angle = angle_center + np.pi / 2  # 上弧
                end_angle = angle_center - np.pi / 2
                phi_arc = np.linspace(start_angle, end_angle, 200)
                x_a = cx + cr * np.cos(phi_arc)
                y_a = cy + cr * np.sin(phi_arc)
                # 只保留圆内的部分
                r_mask = np.sqrt(x_a**2 + y_a**2) <= 1.01
                if sign < 0:
                    y_a = -y_a
                ax_smith.plot(x_a[r_mask], y_a[r_mask], 'gray', linewidth=0.4, alpha=0.4)

        # 画水平轴
        ax_smith.axhline(0, color='gray', linewidth=0.6, alpha=0.5)
        ax_smith.axvline(0, color='gray', linewidth=0.4, alpha=0.3)

        # 画反射系数轨迹 r(f)
        points = np.column_stack([np.real(r), np.imag(r)])
        # 颜色按频率映射
        f_norm = (freqs - freqs[0]) / (freqs[-1] - freqs[0] + 1e-30)
        for i in range(len(points) - 1):
            ax_smith.plot(points[i:i+2, 0], points[i:i+2, 1],
                         color=plt.cm.jet(f_norm[i]), linewidth=1.5, alpha=0.8)

        # 标记起点和终点
        ax_smith.scatter(*points[0], c='green', s=60, zorder=5, marker='o',
                        label=f'{freqs[0]/1e9:.2f} GHz')
        ax_smith.scatter(*points[-1], c='red', s=60, zorder=5, marker='s',
                        label=f'{freqs[-1]/1e9:.2f} GHz')
        # 中间点
        mid_idx = len(points) // 2
        ax_smith.scatter(*points[mid_idx], c='blue', s=40, zorder=5, marker='D',
                        label=f'{freqs[mid_idx]/1e9:.2f} GHz')

        ax_smith.set_xlim(-1.15, 1.15)
        ax_smith.set_ylim(-1.15, 1.15)
        ax_smith.set_aspect('equal')
        ax_smith.set_xlabel(self._tr('smith_re'))
        ax_smith.set_ylabel(self._tr('smith_im'))
        ax_smith.set_title(self._tr('smith_title').format(self._pol_display(res["polarization"]), res["theta"]))
        ax_smith.legend(loc='upper right', fontsize=7)
        ax_smith.grid(False)

        fig2.tight_layout()
        canvas2 = FigureCanvasTkAgg(fig2, scroll_frame)
        canvas2.draw()
        canvas2.get_tk_widget().pack(fill=tk.X)

    def _plot_structure(self):
        """绘制层结构图"""
        if self.last_results is None:
            return

        for widget in self.tab_structure_view.winfo_children():
            widget.destroy()

        layers = self.last_results['layers']
        fig = Figure(figsize=(9, 6), dpi=100)
        fig.patch.set_facecolor('white')
        ax = fig.add_subplot(111)

        # 计算各层的归一化位置
        total_d = sum(l['d'] for l in layers[1:-1])  # 总厚度
        if total_d == 0:
            total_d = 1.0  # 防止除零

        # 找到最大介电常数用于颜色映射
        eps_max = max(l['epsilon'] for l in layers)
        eps_min = min(l['epsilon'] for l in layers)
        eps_range = eps_max - eps_min if eps_max > eps_min else 1.0

        y_pos = 0.0
        rect_height = 0.6
        y_center = 0.0

        # 入射介质（半无限，用箭头表示）
        eps_in = layers[0]['epsilon']
        color_in = plt.cm.Blues(0.3 + 0.5 * (eps_in - eps_min) / eps_range) if eps_range > 0 else plt.cm.Blues(0.5)
        ax.add_patch(Rectangle((-0.2, -0.5), 0.2, 1.0, facecolor=color_in, edgecolor='black', linewidth=1.5))
        ax.text(-0.1, 0, f"{layers[0]['name']}\nεr={eps_in}", ha='center', va='center', fontsize=9, fontweight='bold')
        # 入射箭头
        ax.annotate('', xy=(-0.05, 0.4), xytext=(-0.35, 0.4),
                    arrowprops=dict(arrowstyle='->', color='red', lw=2))
        ax.text(-0.2, 0.5, self._tr('struct_incident_wave'), ha='center', fontsize=8, color='red')

        # 中间层
        x_start = 0.0
        for i, layer in enumerate(layers):
            if layer['semi'] and i == 0:  # 跳过入射介质
                x_start = 0.0
                continue
            if layer['semi'] and i == len(layers) - 1:  # 出射介质
                w = 0.2
            else:
                w = max(layer['d'] / total_d * 1.0, 0.08) if total_d > 0 else 0.08

            eps = layer['epsilon']
            # 颜色根据介电常数变化
            norm_val = (eps - eps_min) / eps_range if eps_range > 0 else 0.5
            color = plt.cm.viridis(norm_val)
            alpha = 0.7 if not layer.get('semi', False) else 0.4

            ax.add_patch(Rectangle((x_start, -0.5), w, 1.0,
                                    facecolor=color, alpha=alpha,
                                    edgecolor='black', linewidth=1.5))

            label = f"{layer['name']}\nεr={eps}"
            if not layer.get('semi', False) and layer.get('d', 0) > 0:
                label += f"\nd={layer['d']:.3f}λ₀"
            ax.text(x_start + w/2, 0, label, ha='center', va='center', fontsize=8)

            # 层间边界用虚线标注
            if i > 0 and not layer.get('semi', False):
                ax.axvline(x=x_start, color='gray', linestyle='--', linewidth=1, alpha=0.5)

            x_start += w

        # 透射箭头
        ax.annotate('', xy=(x_start + 0.15, 0.4), xytext=(x_start - 0.05, 0.4),
                    arrowprops=dict(arrowstyle='->', color='green', lw=2))
        ax.text(x_start + 0.05, 0.5, self._tr('struct_transmitted_wave'), ha='center', fontsize=8, color='green')

        # 反射箭头
        ax.annotate('', xy=(-0.15, -0.4), xytext=(0.05, -0.4),
                    arrowprops=dict(arrowstyle='->', color='blue', lw=2))
        ax.text(-0.1, -0.5, self._tr('struct_reflected_wave'), ha='center', fontsize=8, color='blue')

        ax.set_xlim(-0.5, x_start + 0.3)
        ax.set_ylim(-0.8, 0.8)
        ax.set_aspect('auto')
        ax.set_title(self._tr('struct_title').format(len(layers)), fontsize=13, fontweight='bold')
        ax.axis('off')

        # 图例
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=eps_min, vmax=eps_max))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.02)
        cbar.set_label(self._tr('struct_cbar_label'), fontsize=9)

        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, self.tab_structure_view)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _plot_waveform(self):
        """绘制全层电场+磁场波形传播图 + 动画控制"""
        if self.last_results is None:
            return

        for widget in self.tab_waveform.winfo_children():
            widget.destroy()

        res = self.last_results
        layers = res['layers']

        # --- 控件面板 ---
        ctrl_frame = tk.Frame(self.tab_waveform, bg='white')
        ctrl_frame.pack(fill=tk.X, padx=5, pady=3)

        self.btn_play = tk.Button(ctrl_frame, text=self._tr('wf_play'), command=self._anim_play,
                                  bg='#27ae60', fg='white', font=('Microsoft YaHei', 9),
                                  padx=12, pady=3, cursor='hand2', relief=tk.FLAT)
        self.btn_play.pack(side=tk.LEFT, padx=3)

        self.btn_pause = tk.Button(ctrl_frame, text=self._tr('wf_pause'), command=self._anim_pause,
                                   bg='#e67e22', fg='white', font=('Microsoft YaHei', 9),
                                   padx=12, pady=3, cursor='hand2', relief=tk.FLAT)
        self.btn_pause.pack(side=tk.LEFT, padx=3)

        tk.Button(ctrl_frame, text=self._tr('wf_reset'), command=self._anim_reset,
                  bg='#7f8c8d', fg='white', font=('Microsoft YaHei', 9),
                  padx=12, pady=3, cursor='hand2', relief=tk.FLAT).pack(side=tk.LEFT, padx=3)

        tk.Label(ctrl_frame, text=self._tr('wf_time_phase'), bg='white',
                 font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)

        self.time_slider = tk.Scale(ctrl_frame, from_=0, to=200, orient=tk.HORIZONTAL,
                                    length=200, bg='white', showvalue=False,
                                    command=self._on_time_slider)
        self.time_slider.set(0)
        self.time_slider.pack(side=tk.LEFT, padx=3)

        # 场显示切换
        tk.Label(ctrl_frame, text=self._tr('wf_display'), bg='white',
                 font=('Microsoft YaHei', 9)).pack(side=tk.LEFT, padx=(15, 0))
        self._wf_show_var = tk.StringVar(value="both")
        for text, val in [(self._tr('wf_show_both'), "both"), (self._tr('wf_show_E'), "E"), (self._tr('wf_show_H'), "H")]:
            tk.Radiobutton(ctrl_frame, text=text, variable=self._wf_show_var, value=val,
                           bg='white', font=('Microsoft YaHei', 8),
                           command=self._anim_redraw).pack(side=tk.LEFT, padx=2)

        # --- Matplotlib 图 ---
        fig = Figure(figsize=(10, 7), dpi=100)
        fig.patch.set_facecolor('white')

        # 获取频率和系数
        try:
            fc = float(self.freq_var.get()) * 1e9
        except:
            fc = res['freqs'][len(res['freqs']) // 2]

        try:
            fc_idx = np.argmin(np.abs(res['freqs'] - fc))
            r0 = res['r'][fc_idx]
            t0 = res['t'][fc_idx]
        except:
            r0, t0 = res['r'][0], res['t'][0]

        # 计算全层场分布（含 E 和 H）
        theta = res.get('theta', 0.0)
        pol = res.get('polarization', 'TE')
        x_arr, E_arr, H_arr, boundaries, l_kz, l_eta = EMCalculator.calc_field_distribution(
            layers, fc, theta, r0, t0, pol
        )

        # 总厚度归一化
        total_d = sum(l['d'] for l in layers[1:-1])
        if total_d <= 0:
            total_d = 1.0

        # 存储绘图所需数据以便动画更新
        self._wf_data = {
            'fig': fig, 'x_arr': x_arr, 'E_arr': E_arr, 'H_arr': H_arr,
            'boundaries': boundaries, 'layers': layers,
            'total_d': total_d, 'fc': fc, 'fc_idx': fc_idx
        }

        omega = 2 * np.pi * fc

        # ---- 上图：电磁场波形 + 包络 ----
        ax1 = fig.add_subplot(211)
        t_phase = self._anim_time

        E_env = np.abs(E_arr)
        H_env = np.abs(H_arr)

        # 绘制 E 场包络
        ax1.fill_between(x_arr, -E_env, E_env, alpha=0.08, color='#e74c3c')
        # 绘制 H 场包络
        ax1.fill_between(x_arr, -H_env, H_env, alpha=0.08, color='#2980b9')

        self._wf_env_E_pos, = ax1.plot(x_arr, E_env, '-', color='#e74c3c', linewidth=0.8,
                                        alpha=0.4, label=self._tr('wf_E_envelope'))
        self._wf_env_E_neg, = ax1.plot(x_arr, -E_env, '-', color='#e74c3c', linewidth=0.8, alpha=0.4)
        self._wf_env_H_pos, = ax1.plot(x_arr, H_env, '-', color='#2980b9', linewidth=0.8,
                                        alpha=0.4, label=self._tr('wf_H_envelope'))
        self._wf_env_H_neg, = ax1.plot(x_arr, -H_env, '-', color='#2980b9', linewidth=0.8, alpha=0.4)

        # 瞬时波形
        E_inst = np.real(E_arr * np.exp(1j * omega * t_phase))
        H_inst = np.real(H_arr * np.exp(1j * omega * t_phase))
        self._wf_line_E, = ax1.plot(x_arr, E_inst, color='#e74c3c', linewidth=1.6,
                                     label=self._tr('wf_E_instant'))
        self._wf_line_H, = ax1.plot(x_arr, H_inst, color='#2980b9', linewidth=1.6,
                                     label=self._tr('wf_H_instant'))

        # 标注层边界
        for bd in boundaries:
            ax1.axvline(x=bd, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

        # 计算幅值范围（需在箭头之前，箭头需要 ylim_top）
        emax = max(np.max(E_env), np.max(H_env))
        ylim_top = max(emax * 1.4, 1.5)
        ylim_bot = -ylim_top

        # ---- 分界面处绘制波矢箭头 ki, kr, kt（非垂直入射时） ----
        if theta != 0 and boundaries:
            angles = EMCalculator.compute_layer_angles(layers, theta)
            y_arrow = ylim_top * 0.88
            arr_len = 0.22
            for i_bd, bd in enumerate(boundaries):
                # 前一层（入射侧）
                th_prev = angles[i_bd]  # i_bd: 0=layer0, 1=layer1, ...
                dx_p = arr_len * np.cos(th_prev)
                dy_p = arr_len * np.sin(th_prev)
                # 后一层（透射侧）
                th_next = angles[i_bd + 1]
                dx_n = arr_len * np.cos(th_next)
                dy_n = arr_len * np.sin(th_next)

                # ki: 入射波矢 — 从左下方指向分界面
                ax1.annotate('', xy=(bd, y_arrow), xytext=(bd - dx_p, y_arrow - dy_p),
                             arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.6))
                ax1.text(bd - dx_p - 0.02, y_arrow - dy_p - 0.04, self._tr('wf_ki'),
                         ha='right', fontsize=7, color='#c0392b', style='italic')

                # kr: 反射波矢 — 从分界面指向左上方
                ax1.annotate('', xy=(bd - dx_p, y_arrow + dy_p), xytext=(bd, y_arrow),
                             arrowprops=dict(arrowstyle='->', color='#e67e22', lw=1.6))
                ax1.text(bd - dx_p - 0.02, y_arrow + dy_p + 0.02, self._tr('wf_kr'),
                         ha='right', fontsize=7, color='#e67e22', style='italic')

                # kt: 透射波矢 — 从分界面指向右上方（非全反射时）
                sin_next = np.sin(th_next)
                if abs(sin_next) < 1.0:
                    ax1.annotate('', xy=(bd + dx_n, y_arrow + dy_n), xytext=(bd, y_arrow),
                                 arrowprops=dict(arrowstyle='->', color='#27ae60', lw=1.6))
                    ax1.text(bd + dx_n + 0.02, y_arrow + dy_n + 0.02, self._tr('wf_kt'),
                             ha='left', fontsize=7, color='#27ae60', style='italic')
                else:
                    # 全反射：kt 沿界面
                    ax1.annotate('', xy=(bd, y_arrow + arr_len), xytext=(bd, y_arrow),
                                 arrowprops=dict(arrowstyle='->', color='#27ae60', lw=1.3,
                                                linestyle=':'))
                    ax1.text(bd + 0.02, y_arrow + arr_len / 2, self._tr('wf_kt_evanescent'),
                             ha='left', fontsize=6, color='#27ae60', style='italic')

        # 层背景色
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(layers)))
        for i, layer in enumerate(layers):
            if i == 0:
                w, x0 = 0.35, -0.35
            elif layer.get('semi', False):
                w, x0 = 0.35, (boundaries[-1] if boundaries else 1.0)
            else:
                if i < len(boundaries):
                    x0 = boundaries[i-1]
                    w = (boundaries[i] if i < len(boundaries) else 0.1) - boundaries[i-1]
                else:
                    continue
            ax1.axvspan(x0, x0 + w, alpha=0.06, color=colors[i], zorder=0)
            ax1.text(x0 + w/2, ylim_top * 0.92, layers[i]['name'], ha='center',
                     fontsize=7, color='gray', alpha=0.7)

        ax1.set_xlim(-0.4, boundaries[-1] + 0.38 if boundaries else 1.4)
        ax1.set_ylim(ylim_bot, ylim_top)
        ax1.set_ylabel(self._tr('wf_ylabel'))
        ax1.set_title(self._tr('wf_title').format(fc/1e9, theta, self._pol_display(pol)))
        ax1.legend(loc='upper right', fontsize=7, ncol=2)
        ax1.grid(True, alpha=0.2)

        # ---- 下图：折射率剖面 ----
        ax2 = fig.add_subplot(212)
        n_vals = []
        x_centers = []
        x_widths = []
        for i, layer in enumerate(layers):
            ni = np.sqrt(layer['epsilon'] * layer.get('mu', 1.0))
            if i == 0:
                x_centers.append(-0.175)
                x_widths.append(0.30)
            elif layer.get('semi', False):
                x_centers.append(boundaries[-1] + 0.175)
                x_widths.append(0.30)
            else:
                x0 = boundaries[i-1]
                w = boundaries[i] - boundaries[i-1]
                x_centers.append(x0 + w/2)
                x_widths.append(w * 0.9)
            n_vals.append(ni)

        bars = ax2.bar(x_centers, n_vals, width=x_widths,
                       color=plt.cm.viridis([(n - min(n_vals)) / max(max(n_vals) - min(n_vals), 1e-10)
                                             for n in n_vals]),
                       edgecolor='black', linewidth=1, alpha=0.85)

        for xi, ni, w in zip(x_centers, n_vals, x_widths):
            ax2.text(xi, ni + max(n_vals)*0.04, f'n={ni:.2f}',
                     ha='center', fontsize=8, fontweight='bold')

        # 层边界
        for bd in boundaries:
            ax2.axvline(x=bd, color='red', linestyle='--', linewidth=1, alpha=0.5)

        ax2.set_xlim(-0.4, boundaries[-1] + 0.38 if boundaries else 1.4)
        ax2.set_xlabel(self._tr('wf_xlabel'))
        ax2.set_ylabel(self._tr('wf_ylabel_n'))
        ax2.set_title(self._tr('wf_refractive_title'))
        ax2.grid(True, alpha=0.3, axis='y')

        fig.tight_layout()

        self._wf_canvas = FigureCanvasTkAgg(fig, self.tab_waveform)
        self._wf_canvas.draw()
        self._wf_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ---- 动画控制 ----
    def _anim_play(self):
        if self._anim_running:
            return
        self._anim_running = True
        self._anim_step()

    def _anim_pause(self):
        self._anim_running = False
        if self._anim_job_id:
            self.root.after_cancel(self._anim_job_id)
            self._anim_job_id = None

    def _anim_reset(self):
        self._anim_pause()
        self._anim_time = 0.0
        self.time_slider.set(0)
        self._anim_redraw()

    def _on_time_slider(self, val):
        if not self._anim_running:
            self._anim_time = float(val) / 200.0 * (2 * np.pi / (2 * np.pi * 1e9)) * 10
            # 将滑块值映射到时间相位
            if hasattr(self, '_wf_data') and self._wf_data:
                omega = 2 * np.pi * self._wf_data['fc']
                period = 2 * np.pi / omega
                self._anim_time = float(val) / 200.0 * period
                self._anim_redraw()

    def _on_time_slider_3d(self, val):
        """3D视图时间滑块回调"""
        if not self._anim_running:
            if hasattr(self, '_3d_data') and self._3d_data:
                omega = self._3d_data['omega']
                period = 2 * np.pi / omega
                self._anim_time = float(val) / 200.0 * period
                self._anim_redraw()

    def _anim_step(self):
        if not self._anim_running:
            return
        if not hasattr(self, '_wf_data') or not self._wf_data:
            return

        omega = 2 * np.pi * self._wf_data['fc']
        period = 2 * np.pi / omega
        dt = period / 40.0  # 每周期40帧
        self._anim_time += dt
        if self._anim_time > period:
            self._anim_time -= period

        # 更新滑块
        slider_val = int(self._anim_time / period * 200)
        self.time_slider.set(slider_val)

        self._anim_redraw()
        self._anim_job_id = self.root.after(40, self._anim_step)

    def _anim_redraw(self):
        """更新 2D 波形线 + 3D 视图线；根据切换按钮显示 E/H/both"""
        updated_2d = False
        updated_3d = False

        # ---- 2D 波形更新 ----
        if hasattr(self, '_wf_data') and self._wf_data:
            wf = self._wf_data
            omega = 2 * np.pi * wf['fc']
            show = getattr(self, '_wf_show_var', None)
            show = show.get() if show else 'both'

            E_inst = np.real(wf['E_arr'] * np.exp(1j * omega * self._anim_time))
            H_inst = np.real(wf['H_arr'] * np.exp(1j * omega * self._anim_time))

            show_E = show in ('both', 'E')
            show_H = show in ('both', 'H')

            if hasattr(self, '_wf_line_E'):
                self._wf_line_E.set_ydata(E_inst if show_E else [np.nan]*len(E_inst))
            if hasattr(self, '_wf_line_H'):
                self._wf_line_H.set_ydata(H_inst if show_H else [np.nan]*len(H_inst))
            if hasattr(self, '_wf_env_E_pos'):
                E_env = np.abs(wf['E_arr'])
                H_env = np.abs(wf['H_arr'])
                if show_E:
                    self._wf_env_E_pos.set_ydata(E_env)
                    self._wf_env_E_neg.set_ydata(-E_env)
                else:
                    self._wf_env_E_pos.set_ydata([np.nan]*len(E_env))
                    self._wf_env_E_neg.set_ydata([np.nan]*len(E_env))
                if show_H:
                    self._wf_env_H_pos.set_ydata(H_env)
                    self._wf_env_H_neg.set_ydata(-H_env)
                else:
                    self._wf_env_H_pos.set_ydata([np.nan]*len(H_env))
                    self._wf_env_H_neg.set_ydata([np.nan]*len(H_env))

            if hasattr(self, '_wf_canvas'):
                self._wf_canvas.draw_idle()
            updated_2d = True

        # ---- 3D 视图更新 ----
        if hasattr(self, '_3d_data') and self._3d_data:
            d3 = self._3d_data
            t = self._anim_time
            E_inst = np.real(d3['Es'] * np.exp(1j * d3['omega'] * t))
            H_inst = np.real(d3['Hs'] * np.exp(1j * d3['omega'] * t))

            # E 场在 x-z 面 (y=0): x=E, y=0, z=zs
            if hasattr(self, '_3d_line_E'):
                self._3d_line_E.set_data(E_inst, d3['zeros'])
                self._3d_line_E.set_3d_properties(d3['zs'])
            # H 场在 y-z 面 (x=0): x=0, y=H, z=zs
            if hasattr(self, '_3d_line_H'):
                self._3d_line_H.set_data(d3['zeros'], H_inst)
                self._3d_line_H.set_3d_properties(d3['zs'])

            if hasattr(self, '_3d_canvas'):
                self._3d_canvas.draw_idle()
            updated_3d = True

        # ---- 时间滑块同步 ----
        slider_val = int(self._anim_time * 1e12 % 200)
        if hasattr(self, 'time_slider') and updated_2d:
            self.time_slider.set(slider_val)
        if hasattr(self, 'time_slider_3d') and updated_3d:
            self.time_slider_3d.set(slider_val)

    def _fill_data_table(self):
        """填充数据表格"""
        if self.last_results is None:
            return

        for widget in self.tab_data.winfo_children():
            widget.destroy()

        res = self.last_results
        freqs = res['freqs']

        # 创建表格
        frame = tk.Frame(self.tab_data, bg='white')
        frame.pack(fill=tk.BOTH, expand=True)

        columns = ('freq', 'R', 'T', 'A', '|r|', '|t|', '∠r(°)', '∠t(°)', 'SWR')
        tree = ttk.Treeview(frame, columns=columns, show='headings', height=20)

        tree.heading('freq', text=self._tr('data_freq'))
        tree.heading('R', text=self._tr('data_R_percent'))
        tree.heading('T', text=self._tr('data_T_percent'))
        tree.heading('A', text=self._tr('data_A_percent'))
        tree.heading('|r|', text=self._tr('data_gamma'))
        tree.heading('|t|', text=self._tr('data_tau'))
        tree.heading('∠r(°)', text=self._tr('data_angle_r'))
        tree.heading('∠t(°)', text=self._tr('data_angle_t'))
        tree.heading('SWR', text=self._tr('data_SWR'))

        for col in columns:
            tree.column(col, width=90, anchor='center')

        # 填充数据（采样显示）
        step = max(1, len(freqs) // 100)
        for i in range(0, len(freqs), step):
            tree.insert('', 'end', values=(
                f"{freqs[i]/1e9:.4f}",
                f"{res['R'][i]*100:.2f}%",
                f"{res['T'][i]*100:.2f}%",
                f"{res['A'][i]*100:.2f}%",
                f"{np.abs(res['r'][i]):.6f}",
                f"{np.abs(res['t'][i]):.6f}",
                f"{np.angle(res['r'][i])*180/np.pi:.2f}",
                f"{np.angle(res['t'][i])*180/np.pi:.2f}",
                f"{(1+np.abs(res['r'][i]))/(1-np.abs(res['r'][i])):.4f}",
            ))

        # 滚动条
        scrollbar_y = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        scrollbar_x = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)

        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        scrollbar_x.pack(side=tk.BOTTOM, fill=tk.X)

        # 导出按钮
        btn_frame = tk.Frame(self.tab_data, bg='white')
        btn_frame.pack(fill=tk.X, pady=5)
        tk.Button(btn_frame, text=self._tr('btn_export_csv'), command=self._export_csv,
                  bg='#2980b9', fg='white', font=('Microsoft YaHei', 9),
                  padx=15, pady=4, cursor='hand2', relief=tk.FLAT).pack(side=tk.LEFT, padx=10)

    def _fill_interface_coefficients(self):
        """填充界面系数表（每层界面局部菲涅耳系数 + 累计系数）"""
        if self.last_results is None:
            return

        for widget in self.tab_interface.winfo_children():
            widget.destroy()

        res = self.last_results
        layers = res['layers']

        try:
            fc = float(self.freq_var.get()) * 1e9
        except:
            fc = res['freqs'][len(res['freqs']) // 2]

        theta = res.get('theta', 0.0)
        pol = res.get('polarization', 'TE')

        # 计算界面系数
        iface_results = EMCalculator.calc_interface_coefficients(
            layers, fc, theta, pol
        )

        # --- 顶部信息栏 ---
        info_frame = tk.Frame(self.tab_interface, bg='#f8f9fa')
        info_frame.pack(fill=tk.X, padx=5, pady=3)
        tk.Label(info_frame, text=self._tr('iface_info').format(fc/1e9, theta, self._pol_display(pol), len(layers), len(iface_results)),
                 font=('Microsoft YaHei', 10, 'bold'), bg='#f8f9fa', fg='#2c3e50').pack(anchor='w', padx=5)

        # --- 表格框架（左右分栏：上半表格 + 下半柱状图） ---
        main_pw = tk.PanedWindow(self.tab_interface, orient=tk.VERTICAL, bg='#dee2e6', sashwidth=4)
        main_pw.pack(fill=tk.BOTH, expand=True)

        # 上半：表格
        table_frame = tk.Frame(main_pw, bg='white')
        main_pw.add(table_frame, stretch='always')

        # 列定义：id, 显示文字, 宽度, 悬停提示
        # 标准符号：Γ=反射系数(Gamma), τ=透射系数(tau), R=功率反射率
        col_specs = [
            ('idx',    '#',       35,  self._tr('iface_col_idx')),
            ('iface',  self._tr('iface_col_iface'),  130, self._tr('tip_iface_name')),
            ('r_loc_amp', self._tr('iface_col_r_loc_amp'),    72,  self._tr('tip_r_loc_amp')),
            ('r_loc_ang', self._tr('iface_col_r_loc_ang'),    72,  self._tr('tip_r_loc_ang')),
            ('t_loc_amp', self._tr('iface_col_t_loc_amp'),    72,  self._tr('tip_t_loc_amp')),
            ('t_loc_ang', self._tr('iface_col_t_loc_ang'),    72,  self._tr('tip_t_loc_ang')),
            ('r_cum_amp', self._tr('iface_col_r_cum_amp'),     72,  self._tr('tip_r_cum_amp')),
            ('r_cum_ang', self._tr('iface_col_r_cum_ang'),     72,  self._tr('tip_r_cum_ang')),
            ('t_cum_amp', self._tr('iface_col_t_cum_amp'),     72,  self._tr('tip_t_cum_amp')),
            ('t_cum_ang', self._tr('iface_col_t_cum_ang'),     72,  self._tr('tip_t_cum_ang')),
            ('R_loc',   self._tr('iface_col_R_loc'),        52,  self._tr('tip_R_loc')),
            ('R_cum',   self._tr('iface_col_R_cum'),         52,  self._tr('tip_R_cum')),
        ]

        columns = [c[0] for c in col_specs]
        tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=10)

        # 绑定悬停提示
        tip = ToolTip(tree)
        for col_id, _, _, tip_text in col_specs:
            tree.heading(col_id, text=col_specs[columns.index(col_id)][1])
            tip.set_column_tip(f"#{columns.index(col_id)+1}", tip_text)

        for col_id, col_text, col_width, _ in col_specs:
            tree.column(col_id, width=col_width, anchor='center')

        scrollbar_y = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar_y.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)

        for item in iface_results:
            tree.insert('', 'end', values=(
                item['index'],
                f"{item['from_layer']} → {item['to_layer']}",
                f"{np.abs(item['r_local']):.6f}",
                f"{np.angle(item['r_local'])*180/np.pi:7.2f}",
                f"{np.abs(item['t_local']):.6f}",
                f"{np.angle(item['t_local'])*180/np.pi:7.2f}",
                f"{np.abs(item['r_cumul']):.6f}",
                f"{np.angle(item['r_cumul'])*180/np.pi:7.2f}",
                f"{np.abs(item['t_cumul']):.6f}",
                f"{np.angle(item['t_cumul'])*180/np.pi:7.2f}",
                f"{item['R_local']*100:5.2f}%",
                f"{item['R_cumul']*100:5.2f}%",
            ))

        # 下半：柱状图
        chart_frame = tk.Frame(main_pw, bg='white')
        main_pw.add(chart_frame, stretch='always')

        fig = Figure(figsize=(10, 3), dpi=100)
        fig.patch.set_facecolor('white')

        labels = [f"{r['from_layer']}\n→{r['to_layer']}" for r in iface_results]
        x = np.arange(len(iface_results))
        w = 0.25

        ax = fig.add_subplot(111)
        bars1 = ax.bar(x - w, [abs(r['r_local']) for r in iface_results], w*1.8,
                       label=self._tr('iface_bar_local'), color='#3498db', edgecolor='white')
        bars2 = ax.bar(x + w, [abs(r['r_cumul']) for r in iface_results], w*1.8,
                       label=self._tr('iface_bar_cumul'), color='#e74c3c', edgecolor='white')

        # 数值标注
        for bar, r in zip(bars1, iface_results):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{abs(r['r_local']):.4f}", ha='center', fontsize=7, color='#2980b9')
        for bar, r in zip(bars2, iface_results):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{abs(r['r_cumul']):.4f}", ha='center', fontsize=7, color='#c0392b')

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(self._tr('iface_chart_ylabel'))
        ax.set_title(self._tr('iface_chart_title'))
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.2, axis='y')
        ax.set_ylim(0, max(1.05, max([abs(r['r_cumul']) for r in iface_results]) * 1.3))

        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _plot_3d_view(self):
        """3D可视化：长条形模型，z轴传播，可调长度，真实比例或波长级显示"""
        if self.last_results is None:
            return

        for widget in self.tab_3d.winfo_children():
            widget.destroy()

        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        res = self.last_results
        layers = res['layers']
        try:
            fc = float(self.freq_var.get()) * 1e9
        except:
            fc = res['freqs'][len(res['freqs']) // 2]
        try:
            fc_idx = np.argmin(np.abs(res['freqs'] - fc))
            r0, t0 = res['r'][fc_idx], res['t'][fc_idx]
        except:
            r0, t0 = res['r'][0], res['t'][0]

        theta = res.get('theta', 0.0)
        pol = res.get('polarization', 'TE')
        x_arr, E_arr, H_arr, boundaries, l_kz, l_eta = EMCalculator.calc_field_distribution(
            layers, fc, theta, r0, t0, pol
        )
        n_layers = len(layers)
        total_mid_d = sum(l['d'] for l in layers[1:-1])
        has_mid = (total_mid_d > 0) and (n_layers > 2)

        # ---- 动画 + 长度控制面板 ----
        ctrl_frame = tk.Frame(self.tab_3d, bg='white')
        ctrl_frame.pack(fill=tk.X, padx=5, pady=3)

        tk.Button(ctrl_frame, text=self._tr('wf_play'), command=self._anim_play,
                  bg='#27ae60', fg='white', font=('Microsoft YaHei', 9),
                  padx=12, pady=3, cursor='hand2', relief=tk.FLAT).pack(side=tk.LEFT, padx=3)
        tk.Button(ctrl_frame, text=self._tr('wf_pause'), command=self._anim_pause,
                  bg='#e67e22', fg='white', font=('Microsoft YaHei', 9),
                  padx=12, pady=3, cursor='hand2', relief=tk.FLAT).pack(side=tk.LEFT, padx=3)
        tk.Button(ctrl_frame, text=self._tr('wf_reset'), command=self._anim_reset,
                  bg='#7f8c8d', fg='white', font=('Microsoft YaHei', 9),
                  padx=12, pady=3, cursor='hand2', relief=tk.FLAT).pack(side=tk.LEFT, padx=3)

        tk.Label(ctrl_frame, text=self._tr('3d_time'), bg='white',
                 font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)
        self.time_slider_3d = tk.Scale(ctrl_frame, from_=0, to=200, orient=tk.HORIZONTAL,
                                       length=150, bg='white', showvalue=False,
                                       command=self._on_time_slider_3d)
        self.time_slider_3d.set(0)
        self.time_slider_3d.pack(side=tk.LEFT, padx=3)

        tk.Label(ctrl_frame, text=self._tr('3d_display_length'), bg='white',
                 font=('Microsoft YaHei', 9)).pack(side=tk.LEFT, padx=(12, 0))
        self._z_total_var = tk.DoubleVar(value=8.0)
        self._z_total_slider = tk.Scale(ctrl_frame, from_=4, to=25, orient=tk.HORIZONTAL,
                                        length=150, bg='white', showvalue=False,
                                        variable=self._z_total_var)
        self._z_total_slider.pack(side=tk.LEFT, padx=3)
        # 松手时才重建，避免拖动时连续重建导致闪烁/复位
        self._z_total_slider.bind('<ButtonRelease-1>', lambda e: self._on_z_total_change(None))
        tk.Label(ctrl_frame, textvariable=self._z_total_var, bg='white',
                 font=('Microsoft YaHei', 8), width=4).pack(side=tk.LEFT)

        tk.Label(ctrl_frame, text=self._tr('3d_drag_hint'), bg='white',
                 font=('Microsoft YaHei', 7), fg='gray').pack(side=tk.LEFT, padx=(15, 0))

        Z_TOTAL = self._z_total_var.get()

        # ---- 物理坐标到显示坐标的映射 ----
        # 为入射/出射半无限区域添加足够的显示空间（各占 Z_TOTAL 的 15%）
        x_min, x_max = x_arr[0], x_arr[-1]
        x_range = x_max - x_min
        if has_mid:
            # 有中间层：边界按物理位置比例映射
            x_bounds = [x_min] + list(boundaries) + [x_max]
            z_edges = [0.0]
            for i in range(1, len(x_bounds)):
                frac = (x_bounds[i] - x_min) / x_range
                z_edges.append(frac * Z_TOTAL)
        else:
            # 全半无限：界面在 x=0，两侧均分
            z_interface = Z_TOTAL * 0.5
            z_edges = [0.0, z_interface, Z_TOTAL]
            x_bounds = [x_min] + list(boundaries) + [x_max]

        # 计算场幅值范围
        env_max = max(np.max(np.abs(E_arr)), np.max(np.abs(H_arr)), 0.01) * 1.25
        half_w = env_max

        # ---- 3D 图 ----
        fig = Figure(figsize=(14, 8), dpi=100)
        fig.patch.set_facecolor('white')
        ax = fig.add_subplot(111, projection='3d')

        # ---- 绘制介质分段（彩色子长方体） ----
        colors_3d = plt.cm.tab20(np.linspace(0.05, 0.95, n_layers))
        for i, (layer, zi, ze) in enumerate(zip(layers, z_edges[:-1], z_edges[1:])):
            x0, x1 = -half_w, half_w
            y0, y1 = -half_w, half_w
            v = np.array([
                [x0, y0, zi], [x1, y0, zi], [x1, y1, zi], [x0, y1, zi],
                [x0, y0, ze], [x1, y0, ze], [x1, y1, ze], [x0, y1, ze]
            ])
            faces = [
                [v[0],v[1],v[2],v[3]], [v[4],v[5],v[6],v[7]],
                [v[0],v[1],v[5],v[4]], [v[2],v[3],v[7],v[6]],
                [v[0],v[3],v[7],v[4]], [v[1],v[2],v[6],v[5]],
            ]
            pc = Poly3DCollection(faces, alpha=0.15, facecolor=colors_3d[i],
                                  edgecolor='gray', linewidth=0.4, zorder=0)
            ax.add_collection3d(pc)

            z_mid = (zi + ze) / 2
            ax.text(0, half_w * 1.08, z_mid, layer['name'],
                    ha='center', fontsize=7.5, color=colors_3d[i], weight='bold')
            ax.text(0, half_w * 0.92, z_mid, f"εr={layer['epsilon']:.1f}",
                    ha='center', fontsize=6, color='gray')

        # ---- 界面分隔线 ----
        for i in range(1, len(z_edges) - 1):
            zbd = z_edges[i]
            ax.plot([-half_w, half_w], [0, 0], [zbd, zbd],
                    color='red', linestyle='--', linewidth=0.6, alpha=0.35)

        # ---- E/H 场 ----
        z_disp = np.interp(x_arr, x_bounds, z_edges)

        n_3d = min(len(z_disp), 300)
        idx_s = np.linspace(0, len(z_disp) - 1, n_3d, dtype=int)
        zs3 = z_disp[idx_s]
        Es3 = E_arr[idx_s]
        Hs3 = H_arr[idx_s]
        E_env3 = np.abs(E_arr[idx_s])
        H_env3 = np.abs(H_arr[idx_s])
        zeros3 = np.zeros(n_3d)

        # E 场包络 — x-z 面 (y=0)
        ax.plot(E_env3, zeros3, zs3, color='#e74c3c', linewidth=1.2,
                alpha=0.35, label=self._tr('3d_E_envelope'), zorder=3)
        ax.plot(-E_env3, zeros3, zs3, color='#e74c3c', linewidth=1.2, alpha=0.35, zorder=3)

        # H 场包络 — y-z 面 (x=0)
        ax.plot(zeros3, H_env3, zs3, color='#2980b9', linewidth=1.2,
                alpha=0.35, label=self._tr('3d_H_envelope'), zorder=3)
        ax.plot(zeros3, -H_env3, zs3, color='#2980b9', linewidth=1.2, alpha=0.35, zorder=3)

        # 瞬时波形
        omega = 2 * np.pi * fc
        E_inst = np.real(Es3 * np.exp(1j * omega * self._anim_time))
        H_inst = np.real(Hs3 * np.exp(1j * omega * self._anim_time))

        self._3d_line_E, = ax.plot(E_inst, zeros3, zs3, color='#c0392b', linewidth=2.0,
                                     label=self._tr('3d_E_instant'), zorder=6)
        self._3d_line_H, = ax.plot(zeros3, H_inst, zs3, color='#1a6daa', linewidth=2.0,
                                     linestyle='--', label=self._tr('3d_H_instant'), zorder=6)

        # ---- 波矢箭头 ki, kr, kt 在每个分界面（非垂直入射时） ----
        self._3d_k_arrows = []
        if theta != 0 and len(z_edges) >= 3:
            angles = EMCalculator.compute_layer_angles(layers, theta)
            k_scale = Z_TOTAL * 0.06
            for i in range(1, len(z_edges) - 1):
                z_bd = z_edges[i]
                th_prev = angles[i - 1]
                th_next = angles[i]
                # ki: 入射 — 在 x-z 面
                dx_p = k_scale * np.sin(th_prev)
                dz_p = k_scale * np.cos(th_prev)
                a_ki = ax.quiver(0, 0, z_bd, dx_p, 0, dz_p,
                                 color='#c0392b', linewidth=2.0, arrow_length_ratio=0.3, zorder=9)
                self._3d_k_arrows.append(a_ki)
                # kr: 反射 — 反方向
                a_kr = ax.quiver(0, 0, z_bd, -dx_p, 0, dz_p,
                                 color='#e67e22', linewidth=2.0, arrow_length_ratio=0.3, zorder=9)
                self._3d_k_arrows.append(a_kr)
                # kt: 透射
                sin_next_clip = np.clip(np.sin(th_next), -1.0, 1.0)
                if abs(sin_next_clip) < 1.0:
                    dx_n = k_scale * np.sin(th_next)
                    dz_n = k_scale * np.cos(th_next)
                    a_kt = ax.quiver(0, 0, z_bd, dx_n, 0, dz_n,
                                     color='#27ae60', linewidth=2.0, arrow_length_ratio=0.3, zorder=9)
                    self._3d_k_arrows.append(a_kt)

        # ---- 坐标轴 ----
        ax.set_xlabel(self._tr('3d_xlabel'))
        ax.set_ylabel(self._tr('3d_ylabel'))
        ax.set_zlabel(self._tr('3d_zlabel'))
        ax.set_title(self._tr('3d_title').format(fc/1e9, theta, self._pol_display(pol)))
        ax.legend(fontsize=7, loc='upper right')
        ax.view_init(elev=22, azim=-50)

        ax.set_xlim(-half_w, half_w)
        ax.set_ylim(-half_w, half_w)
        ax.set_zlim(0, Z_TOTAL)
        ax.set_box_aspect((2 * half_w, 2 * half_w, Z_TOTAL))

        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, self.tab_3d)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._3d_canvas = canvas

        # ---- 滚轮缩放 ----
        def _on_3d_scroll(event):
            if event.inaxes != ax:
                return
            s = 0.9 if event.button == 'up' else 1.1
            for lim in ['set_xlim', 'set_ylim', 'set_zlim']:
                lo, hi = getattr(ax, f'get_{lim[4:]}')()
                mid = (lo + hi) / 2
                rng = (hi - lo) * s / 2
                getattr(ax, lim)(mid - rng, mid + rng)
            canvas.draw_idle()
        canvas.mpl_connect('scroll_event', _on_3d_scroll)

        # ---- 存储动画数据 ----
        self._3d_data = {
            'zs': zs3, 'zeros': zeros3,
            'Es': Es3, 'Hs': Hs3, 'omega': omega,
            'fig': fig, 'ax': ax,
            'env_max': env_max, 'half_w': half_w,
            'z_edges': z_edges, 'x_bounds': x_bounds,
            'layers': layers, 'x_arr': x_arr,
            'E_arr': E_arr, 'H_arr': H_arr,
        }

    def _on_z_total_change(self, val):
        """显示长度滑块回调 — 松手时重建3D视图"""
        if val is not None:
            return  # 忽略 Scale command 的自动调用，只响应 ButtonRelease
        self._anim_pause()
        self._plot_3d_view()

    def _export_csv(self):
        """导出数据为CSV文件"""
        if self.last_results is None:
            messagebox.showwarning(self._tr('msg_no_data'), self._tr('msg_calc_first'))
            return

        from tkinter import filedialog
        filepath = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=self._tr('save_csv_types'),
            title=self._tr('save_csv_title')
        )
        if not filepath:
            return

        res = self.last_results
        with open(filepath, 'w', encoding='utf-8-sig') as f:
            f.write(self._tr('csv_header'))
            for i in range(len(res['freqs'])):
                f.write(f"{res['freqs'][i]/1e9:.6f},{res['R'][i]:.8f},{res['T'][i]:.8f},"
                        f"{res['A'][i]:.8f},{np.abs(res['r'][i]):.8f},{np.abs(res['t'][i]):.8f},"
                        f"{np.angle(res['r'][i])*180/np.pi:.4f},{np.angle(res['t'][i])*180/np.pi:.4f},"
                        f"{(1+np.abs(res['r'][i]))/(1-np.abs(res['r'][i])):.4f}\n")

        messagebox.showinfo(self._tr('msg_export_success'), self._tr('msg_data_exported') + filepath)

    def _clear_results(self):
        self._anim_pause()  # 停止动画
        self.last_results = None
        self.result_text.delete('1.0', tk.END)

        # 清除缓存的动画数据
        self._wf_data = None
        self._3d_data = None
        self._3d_line_E = None
        self._3d_line_H = None

        for tab in [self.tab_spectrum, self.tab_structure_view, self.tab_waveform,
                     self.tab_3d, self.tab_interface, self.tab_data]:
            for widget in tab.winfo_children():
                widget.destroy()

        # 在各tab显示占位文字
        for tab in [self.tab_spectrum, self.tab_structure_view, self.tab_waveform, self.tab_3d]:
            lbl = tk.Label(tab, text=self._tr('placeholder_text'),
                          font=('Microsoft YaHei', 12), fg='gray', bg='white')
            lbl.pack(expand=True)

    def _build_help_page(self):
        """帮助页面 — 功能介绍与操作方法"""
        canvas = tk.Canvas(self.tab_help, bg='white', highlightthickness=0)
        scrollbar = tk.Scrollbar(self.tab_help, orient=tk.VERTICAL, command=canvas.yview)
        help_frame = tk.Frame(canvas, bg='white')
        help_frame.bind('<Configure>',
                        lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=help_frame, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        def _on_mw(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

        canvas.bind('<Enter>', lambda e: canvas.bind_all('<MouseWheel>', _on_mw))
        canvas.bind('<Leave>', lambda e: canvas.unbind_all('<MouseWheel>'))

        # 内框宽度跟随 Canvas
        def _set_width(event):
            canvas.itemconfig(1, width=event.width)

        canvas.bind('<Configure>', _set_width)

        # 标题
        tk.Label(help_frame, text=self._tr('help_title'),
                 font=('Microsoft YaHei', 14, 'bold'), bg='white', fg='#2c3e50').pack(
            anchor='w', pady=(10, 15))

        sections = [
            (self._tr('help_sec1_title'), self._tr('help_sec1_lines')),
            (self._tr('help_sec2_title'), self._tr('help_sec2_lines')),
            (self._tr('help_sec3_title'), self._tr('help_sec3_lines')),
            (self._tr('help_sec4_title'), self._tr('help_sec4_lines')),
            (self._tr('help_sec5_title'), self._tr('help_sec5_lines')),
            (self._tr('help_sec6_title'), self._tr('help_sec6_lines')),
            (self._tr('help_sec7_title'), self._tr('help_sec7_lines')),
            (self._tr('help_sec8_title'), self._tr('help_sec8_lines')),
            (self._tr('help_sec9_title'), self._tr('help_sec9_lines')),
        ]

        for title, lines in sections:
            tk.Label(help_frame, text=title,
                     font=('Microsoft YaHei', 11, 'bold'), bg='white',
                     fg='#2980b9').pack(anchor='w', pady=(12, 4))
            for line in lines:
                tk.Label(help_frame, text=line,
                         font=('Microsoft YaHei', 9), bg='white',
                         fg='#2c3e50', justify=tk.LEFT, wraplength=580).pack(
                    anchor='w', padx=15)

        tk.Label(help_frame, text=self._tr('help_footer'),
                 font=('Microsoft YaHei', 9, 'italic'), bg='white',
                 fg='#7f8c8d').pack(anchor='w', pady=(10, 15))

    def _build_about_page(self):
        """关于页面 — 版本与作者信息（可选中复制）"""
        about_frame = tk.Frame(self.tab_about, bg='#f5f7fa')
        about_frame.pack(fill=tk.BOTH, expand=True)

        # 垂直居中 + 水平居中容器
        outer = tk.Frame(about_frame, bg='#f5f7fa')
        outer.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        # 标题
        tk.Label(outer, text=self._tr('about_title'),
                 font=('Microsoft YaHei', 18, 'bold'), bg='#f5f7fa',
                 fg='#2c3e50').pack(pady=(0, 10))

        tk.Label(outer, text=self._tr('about_subtitle'),
                 font=('Microsoft YaHei', 10, 'italic'), bg='#f5f7fa',
                 fg='#7f8c8d').pack(pady=(0, 15))

        # 可复制文本区域
        text_widget = tk.Text(outer, font=('Microsoft YaHei', 10),
                              bg='#ffffff', fg='#2c3e50',
                              width=56, height=18, relief=tk.FLAT,
                              borderwidth=0, padx=12, pady=10,
                              wrap=tk.WORD, state=tk.NORMAL)
        text_widget.pack(pady=(0, 10))

        # 配置标签样式
        text_widget.tag_configure('bold', font=('Microsoft YaHei', 10, 'bold'))
        text_widget.tag_configure('green', foreground='#27ae60',
                                  font=('Microsoft YaHei', 10, 'bold'))
        text_widget.tag_configure('tech_title', foreground='#2980b9',
                                  font=('Microsoft YaHei', 10, 'bold'))
        text_widget.tag_configure('gray', foreground='#95a5a6')
        text_widget.tag_configure('link', foreground='#2980b9',
                                  font=('Consolas', 9))
        text_widget.tag_configure('italic', font=('Microsoft YaHei', 9,
                                  'italic'), foreground='#7f8c8d')

        # 构建文本
        lines = [
            (self._tr('about_version') + "：v1.0", 'bold'),
            (self._tr('about_github') + "：KidWang-SJ", 'bold'),
            (self._tr('about_purpose') + "：" + self._tr('about_purpose_val'), ''),
            (self._tr('about_contact') + "：wsj1151947456@gmail.com", ''),
            (self._tr('about_env') + "：" + self._tr('about_env_val'), ''),
            ("", ''),
            (self._tr('about_opensource'), 'green'),
            ("https://github.com/KidWang-SJ", 'link'),
            ("", ''),
            ("─── " + self._tr('about_tech_title') + " ───", 'tech_title'),
        ]
        for note in self._tr('about_tech_notes'):
            lines.append(("• " + note, ''))

        lines.append(("", ''))
        lines.append((self._tr('about_copyright'), 'gray'))

        for text, tag in lines:
            if text:
                text_widget.insert(tk.END, text + '\n', tag)
            else:
                text_widget.insert(tk.END, '\n')

        text_widget.configure(state=tk.DISABLED)  # 设为只读但可复制


def main():
    root = tk.Tk()

    # 设置窗口图标（如果有的话）
    try:
        root.iconbitmap(default='')
    except:
        pass

    app = EMWaveApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
