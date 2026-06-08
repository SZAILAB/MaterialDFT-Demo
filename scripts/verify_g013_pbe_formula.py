from __future__ import annotations

import ctypes
import math
from pathlib import Path

import mpmath as mp

import materialdft_cpp_core


PI = math.pi
MP_PI = mp.pi
LIBXC_SO = Path("/home/xiaozhou/.local/lib/libxc.so")
BOHR_TO_ANG = 0.529177210903
SC_A_ANG = 10.0 * BOHR_TO_ANG


def pbe_static_request() -> dict:
    return {
        "case_id": "g013_pbe_formula_smoke",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[SC_A_ANG, 0.0, 0.0], [0.0, SC_A_ANG, 0.0], [0.0, 0.0, SC_A_ANG]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "H", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": {
                "xc": "PBE",
                "encut_ev": 6.0 * 27.211386245988,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1e-6,
                "ismear": 0,
                "nelm": 40,
                "mix_beta": 0.4,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }


def gcor(a: float, a1: float, b1: float, b2: float, b3: float, b4: float, rtrs: float) -> tuple[float, float]:
    q0 = -2.0 * a * (1.0 + a1 * rtrs * rtrs)
    q1 = 2.0 * a * rtrs * (b1 + rtrs * (b2 + rtrs * (b3 + b4 * rtrs)))
    q2 = math.log(1.0 + 1.0 / q1)
    gg = q0 * q2
    q3 = a * (b1 / rtrs + 2.0 * b2 + rtrs * (3.0 * b3 + 4.0 * b4 * rtrs))
    ggrs = -2.0 * a * a1 * q2 - q0 * q3 / (q1 * (1.0 + q1))
    return gg, ggrs


def mp_gcor(a: str, a1: str, b1: str, b2: str, b3: str, b4: str, rtrs: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    aa = mp.mpf(a)
    aa1 = mp.mpf(a1)
    bb1 = mp.mpf(b1)
    bb2 = mp.mpf(b2)
    bb3 = mp.mpf(b3)
    bb4 = mp.mpf(b4)
    q0 = -2 * aa * (1 + aa1 * rtrs * rtrs)
    q1 = 2 * aa * rtrs * (bb1 + rtrs * (bb2 + rtrs * (bb3 + bb4 * rtrs)))
    q2 = mp.log(1 + 1 / q1)
    gg = q0 * q2
    q3 = aa * (bb1 / rtrs + 2 * bb2 + rtrs * (3 * bb3 + 4 * bb4 * rtrs))
    ggrs = -2 * aa * aa1 * q2 - q0 * q3 / (q1 * (1 + q1))
    return gg, ggrs


def pbe_exchange_terms(density: float, grad: float) -> tuple[float, float, float]:
    ax = -0.738558766382022405884230032680836
    mu = 0.2195149727645171
    kappa = 0.8040
    n13 = density ** (1.0 / 3.0)
    kf = (3.0 * PI * PI * density) ** (1.0 / 3.0)
    s = grad / (2.0 * kf * density) if density > 1.0e-10 else 0.0
    denom = 1.0 + (mu / kappa) * s * s
    fx = 1.0 + kappa - kappa / denom
    dfx_ds = 2.0 * mu * s / (denom * denom)
    eps_lda = ax * n13
    energy_ry = 2.0 * eps_lda * (fx - 1.0)
    local_ry = 2.0 * eps_lda * (4.0 / 3.0) * ((fx - 1.0) - s * dfx_ds)
    grad_ry = 2.0 * ax * dfx_ds / (2.0 * (3.0 * PI * PI) ** (1.0 / 3.0))
    return energy_ry, local_ry, grad_ry


def pbe_correlation_terms(density: float, grad: float) -> tuple[float, float, float]:
    gamma = 0.03109069086965489503494086371273
    beta = 0.06672455060314922
    n13 = density ** (1.0 / 3.0)
    rs = (0.75 / PI) ** (1.0 / 3.0) / n13
    kf = (3.0 * PI * PI) ** (1.0 / 3.0) * n13
    ks = math.sqrt(4.0 * kf / PI)
    t = grad / (2.0 * ks * density) if density > 1.0e-10 else 0.0
    ec, ecrs = gcor(0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, math.sqrt(rs))
    beta_over_gamma = beta / gamma
    a_pbe = beta_over_gamma / math.expm1(-ec / gamma)
    t2 = t * t
    t4 = t2 * t2
    denom = 1.0 + a_pbe * t2 + a_pbe * a_pbe * t4
    h = gamma * math.log1p(beta_over_gamma * t2 * (1.0 + a_pbe * t2) / denom)
    response = denom * denom + beta_over_gamma * t2 * (1.0 + a_pbe * t2) * denom
    dh_dt_over_t = 2.0 * beta * (1.0 + 2.0 * a_pbe * t2) / response
    dh_da = -beta * a_pbe * t4 * t2 * (2.0 + a_pbe * t2) / response
    da_dec = a_pbe * a_pbe * (beta_over_gamma / a_pbe + 1.0) / beta
    dh_drs = -(rs / 3.0) * dh_da * da_dec * ecrs
    local = h + dh_drs - (7.0 / 6.0) * t2 * dh_dt_over_t
    grad_derivative = 0.5 * t * dh_dt_over_t / ks
    return h, local, grad_derivative


def mp_pbe_correlation_h(density: mp.mpf, grad: mp.mpf) -> mp.mpf:
    gamma = mp.mpf("0.03109069086965489503494086371273")
    beta = mp.mpf("0.06672455060314922")
    rs = (mp.mpf("0.75") / MP_PI) ** (mp.mpf(1) / 3) / (density ** (mp.mpf(1) / 3))
    kf = (3 * MP_PI * MP_PI) ** (mp.mpf(1) / 3) * density ** (mp.mpf(1) / 3)
    ks = mp.sqrt(4 * kf / MP_PI)
    t = grad / (2 * ks * density) if density > mp.mpf("1e-10") else mp.mpf("0")
    ec, _ = mp_gcor("0.0310907", "0.21370", "7.5957", "3.5876", "1.6382", "0.49294", mp.sqrt(rs))
    beta_over_gamma = beta / gamma
    a_pbe = beta_over_gamma / mp.expm1(-ec / gamma)
    t2 = t * t
    denom = 1 + a_pbe * t2 + a_pbe * a_pbe * t2 * t2
    return gamma * mp.log1p(beta_over_gamma * t2 * (1 + a_pbe * t2) / denom)


class Libxc:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL(str(LIBXC_SO))
        self.lib.xc_func_alloc.restype = ctypes.c_void_p
        self.lib.xc_func_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.xc_func_end.argtypes = [ctypes.c_void_p]
        self.lib.xc_func_free.argtypes = [ctypes.c_void_p]
        self.lib.xc_gga_exc_vxc.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.xc_lda_exc_vxc.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.funcs = [self._init(fid) for fid in (101, 1)]

    def _init(self, functional_id: int) -> int:
        ptr = self.lib.xc_func_alloc()
        rc = self.lib.xc_func_init(ptr, functional_id, 1)
        if rc != 0:
            raise RuntimeError(f"xc_func_init failed for {functional_id}: {rc}")
        return ptr

    def gga_x_pbe(self, density: float, grad: float) -> tuple[float, float]:
        rho = (ctypes.c_double * 1)(density)
        sigma = (ctypes.c_double * 1)(grad * grad)
        zk = (ctypes.c_double * 1)()
        vrho = (ctypes.c_double * 1)()
        vsigma = (ctypes.c_double * 1)()
        self.lib.xc_gga_exc_vxc(self.funcs[0], 1, rho, sigma, zk, vrho, vsigma)
        return zk[0], vrho[0]

    def lda_x(self, density: float) -> tuple[float, float]:
        rho = (ctypes.c_double * 1)(density)
        zk = (ctypes.c_double * 1)()
        vrho = (ctypes.c_double * 1)()
        self.lib.xc_lda_exc_vxc(self.funcs[1], 1, rho, zk, vrho)
        return zk[0], vrho[0]

    def close(self) -> None:
        for ptr in self.funcs:
            self.lib.xc_func_end(ptr)
            self.lib.xc_func_free(ptr)


def main() -> None:
    mp.mp.dps = 80
    density_cases = [1.0e-5, 1.0e-3, 2.0e-2, 2.0e-1, 2.0]
    gradient_cases = [1.0e-7, 1.0e-4, 3.0e-2, 7.0e-1]

    libxc = Libxc()
    max_exchange_eps = 0.0
    max_exchange_vrho = 0.0
    max_corr_local = 0.0
    max_corr_grad = 0.0
    try:
        for density in density_cases:
            for grad in gradient_cases:
                ex_energy_ry, ex_local_ry, _ = pbe_exchange_terms(density, grad)
                lib_gga_eps, lib_gga_v = libxc.gga_x_pbe(density, grad)
                lib_lda_eps, lib_lda_v = libxc.lda_x(density)
                max_exchange_eps = max(
                    max_exchange_eps,
                    abs(0.5 * ex_energy_ry - (lib_gga_eps - lib_lda_eps)),
                )
                max_exchange_vrho = max(
                    max_exchange_vrho,
                    abs(0.5 * ex_local_ry - (lib_gga_v - lib_lda_v)),
                )

                _, corr_local, corr_grad = pbe_correlation_terms(density, grad)
                density_mp = mp.mpf(str(density))
                grad_mp = mp.mpf(str(grad))
                mp_local = mp.diff(
                    lambda n: n * mp_pbe_correlation_h(n, grad_mp),
                    density_mp,
                )
                mp_grad = mp.diff(
                    lambda g: density_mp * mp_pbe_correlation_h(density_mp, g),
                    grad_mp,
                )
                max_corr_local = max(max_corr_local, abs(corr_local - float(mp_local)))
                max_corr_grad = max(max_corr_grad, abs(corr_grad - float(mp_grad)))
    finally:
        libxc.close()

    smoke = materialdft_cpp_core.execute_case(pbe_static_request())
    status = smoke["output"]["status"]
    if status != "ok":
        raise SystemExit(f"compiled PBE smoke failed: {status}")
    run_meta = smoke["run_meta"]
    smooth_delta = abs(float(run_meta["smooth_pbe_xcenc_delta_vs_libxc_unshifted_ha"]))

    print("G013 PBE formula verification")
    print(f"density_cases={density_cases}")
    print(f"gradient_cases={gradient_cases}")
    print(f"max_exchange_eps_vs_libxc_ha={max_exchange_eps:.17e}")
    print(f"max_exchange_vrho_vs_libxc_ha={max_exchange_vrho:.17e}")
    print(f"max_correlation_local_vs_mpmath_ha={max_corr_local:.17e}")
    print(f"max_correlation_grad_vs_mpmath={max_corr_grad:.17e}")
    print(f"compiled_smoke_status={status}")
    print(f"compiled_smoke_xc_functional={run_meta['xc_functional']}")
    print(f"compiled_smoke_smooth_xcenc_delta_vs_libxc_ha={smooth_delta:.17e}")
    threshold = 1.0e-12
    if max(max_exchange_eps, max_exchange_vrho, max_corr_local, max_corr_grad, smooth_delta) > threshold:
        raise SystemExit("FAIL")
    print("PASS threshold=1e-12")


if __name__ == "__main__":
    main()
