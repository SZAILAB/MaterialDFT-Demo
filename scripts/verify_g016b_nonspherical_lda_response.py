from __future__ import annotations


def main() -> None:
    import materialdft_cpp_core

    out = materialdft_cpp_core.test_nonspherical_lda_xc_response_surface()
    print("G016b nonspherical LDA XC response verification")
    for key in [
        "rho_points",
        "lm_components",
        "independent_lm_linear_residual_max",
        "lm_independence_residual_max",
        "monopole_back_response_projection_residual_max",
        "monopole_back_response_rotation_residual_max",
        "local_monopole_response_status",
        "low_density_response_finite",
        "ae_ps_contract_residual_max",
        "linear_kernel_finite",
        "curvature_kernel_finite",
    ]:
        print(f"{key}={out[key]}")

    if out["local_monopole_response_status"] != "implemented_local_second_order_projection":
        raise SystemExit("FAIL local monopole response status")
    for key in [
        "independent_lm_linear_residual_max",
        "lm_independence_residual_max",
        "monopole_back_response_projection_residual_max",
        "monopole_back_response_rotation_residual_max",
        "ae_ps_contract_residual_max",
    ]:
        if abs(float(out[key])) > 1.0e-12:
            raise SystemExit(f"FAIL {key}")
    if not bool(out["low_density_response_finite"]):
        raise SystemExit("FAIL low-density finite response")
    if not bool(out["linear_kernel_finite"]) or not bool(out["curvature_kernel_finite"]):
        raise SystemExit("FAIL finite LDA response kernels")
    print("PASS abs_threshold=1e-12")


if __name__ == "__main__":
    main()
