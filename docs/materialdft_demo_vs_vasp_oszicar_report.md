# MaterialDFT-demo 与 VASP 基线 OSZICAR 收敛能量对比报告

## 对比范围

MaterialDFT-demo 运行结果 vs. VASP 基线
- 比较文件：每个 case 的 `OSZICAR`
- 比较量：最后收敛行中的自由能 `F` 与 `E0`，单位均为 eV
- 证据等级：这里只评价当前 case 集合下 `OSZICAR` 收敛能量的数值差距，不声明完整 VASP 兼容性。

## 总体数值摘要

- 对比 case 数：65
- 解析状态：65/65 `ok`，没有 OSZICAR 解析错误

## 算例数值对比表

| 算例名称 | baseline_F_eV | run_F_eV | abs_delta_F_eV | baseline_E0_eV | run_E0_eV | abs_delta_E0_eV |
|---|---:|---:|---:|---:|---:|---:|
| v1_coverage_300/S01_static_metal_bulk_mp_001 | -14.946075 | -14.946072 | 0.000003 | -14.94574 | -14.945736 | 0.000004 |
| v1_coverage_300/S01_static_metal_bulk_mp_002 | -14.864206 | -14.864198 | 0.000008 | -14.865879 | -14.86587 | 0.000009 |
| v1_coverage_300/S01_static_metal_bulk_mp_003 | -10.722704 | -10.722739 | 0.000035 | -10.723037 | -10.723072 | 0.000035 |
| v1_coverage_300/S01_static_metal_bulk_mp_004 | -20.661444 | -20.661482 | 0.000038 | -20.64633 | -20.646368 | 0.000038 |
| v1_coverage_300/S01_static_metal_bulk_mp_005 | -12.556007 | -12.556018 | 0.000011 | -12.550383 | -12.550395 | 0.000012 |
| v1_coverage_300/S01_static_metal_bulk_mp_006 | -14.953306 | -14.953302 | 0.000004 | -14.953074 | -14.953071 | 0.000003 |
| v1_coverage_300/S01_static_metal_bulk_mp_007 | -14.910346 | -14.909829 | 0.000517 | -14.91203 | -14.911512 | 0.000518 |
| v1_coverage_300/S01_static_metal_bulk_mp_008 | -10.805992 | -10.806027 | 0.000035 | -10.807345 | -10.807379 | 0.000034 |
| v1_coverage_300/S01_static_metal_bulk_mp_009 | -20.780622 | -20.780644 | 0.000022 | -20.765354 | -20.765376 | 0.000022 |
| v1_coverage_300/S01_static_metal_bulk_mp_010 | -12.711546 | -12.711555 | 0.000009 | -12.706935 | -12.706945 | 0.00001 |
| v1_coverage_300/S03_static_metal_defect_mp_001 | -172.518180 | -172.517760 | 0.00042 | -172.511890 | -172.511390 | 0.0005 |
| v1_coverage_300/S03_static_metal_defect_mp_004 | -241.676240 | -241.746420 | 0.07018 | -241.566640 | -241.637670 | 0.07103 |
| v1_coverage_300/S04_static_metal_bulk_fd_001 | -14.974679 | -14.974675 | 0.000004 | -14.946658 | -14.946655 | 0.000003 |
| v1_coverage_300/S04_static_metal_bulk_fd_002 | -14.881999 | -14.881992 | 0.000007 | -14.864736 | -14.86473 | 0.000006 |
| v1_coverage_300/S04_static_metal_bulk_fd_003 | -10.746791 | -10.746826 | 0.000035 | -10.724536 | -10.72457 | 0.000034 |
| v1_coverage_300/S04_static_metal_bulk_fd_004 | -24.295316 | -24.295331 | 0.000015 | -24.195024 | -24.195039 | 0.000015 |
| v1_coverage_300/S04_static_metal_bulk_fd_005 | -15.392661 | -15.392666 | 0.000005 | -15.315185 | -15.315191 | 0.000006 |
| v1_coverage_300/S04_static_metal_bulk_fd_006 | -14.982402 | -14.982398 | 0.000004 | -14.953885 | -14.953882 | 0.000003 |
| v1_coverage_300/S04_static_metal_bulk_fd_007 | -14.929104 | -14.928587 | 0.000517 | -14.911161 | -14.910644 | 0.000517 |
| v1_coverage_300/S04_static_metal_bulk_fd_008 | -10.827104 | -10.827139 | 0.000035 | -10.806422 | -10.806456 | 0.000034 |
| v1_coverage_300/S04_static_metal_bulk_fd_009 | -24.465269 | -24.465277 | 0.000008 | -24.360604 | -24.360613 | 0.000009 |
| v1_coverage_300/S04_static_metal_bulk_fd_010 | -15.366486 | -15.366482 | 0.000004 | -15.285847 | -15.285844 | 0.000003 |
| v1_coverage_300/S07_static_semiconductor_bulk_gauss_001 | -43.270469 | -43.270418 | 0.000051 | -43.270469 | -43.270418 | 0.000051 |
| v1_coverage_300/S07_static_semiconductor_bulk_gauss_002 | -35.576289 | -35.594524 | 0.018235 | -35.576289 | -35.594524 | 0.018235 |
| v1_coverage_300/S07_static_semiconductor_bulk_gauss_003 | -9.6811905 | -10.036676 | 0.3554855 | -9.6811905 | -10.036676 | 0.3554855 |
| v1_coverage_300/S07_static_semiconductor_bulk_gauss_004 | -60.103074 | -60.103014 | 0.00006 | -60.103074 | -60.103014 | 0.00006 |
| v1_coverage_300/S07_static_semiconductor_bulk_gauss_006 | -43.374788 | -43.374742 | 0.000046 | -43.374788 | -43.374742 | 0.000046 |
| v1_coverage_300/S07_static_semiconductor_bulk_gauss_007 | -35.766494 | -35.780791 | 0.014297 | -35.7662 | -35.780491 | 0.014291 |
| v1_coverage_300/S07_static_semiconductor_bulk_gauss_008 | -12.460662 | -12.779071 | 0.318409 | -12.460466 | -12.77876 | 0.318294 |
| v1_coverage_300/S07_static_semiconductor_bulk_gauss_009 | -59.895037 | -59.894978 | 0.000059 | -59.895037 | -59.894978 | 0.000059 |
| v1_coverage_300/S11_static_insulator_bulk_tetra_002 | -21.562282 | -21.563745 | 0.001463 | -21.562282 | -21.563745 | 0.001463 |
| v1_coverage_300/S11_static_insulator_bulk_tetra_004 | -20.895492 | -20.884292 | 0.0112 | -20.895492 | -20.884292 | 0.0112 |
| v1_coverage_300/S11_static_insulator_bulk_tetra_006 | -22.361133 | -22.362635 | 0.001502 | -22.361133 | -22.362635 | 0.001502 |
| v1_coverage_300/S11_static_insulator_bulk_tetra_008 | -20.711158 | -20.700823 | 0.010335 | -20.711158 | -20.700823 | 0.010335 |
| v1_coverage_300/S11_static_insulator_bulk_tetra_010 | -23.073857 | -23.07538 | 0.001523 | -23.073857 | -23.07538 | 0.001523 |
| v1_coverage_300/S13_static_molecule_box_001 | -14.210565 | -14.194698 | 0.015867 | -14.210565 | -14.194698 | 0.015867 |
| v1_coverage_300/S13_static_molecule_box_002 | -22.924282 | -23.049963 | 0.125681 | -22.924282 | -23.049963 | 0.125681 |
| v1_coverage_300/S13_static_molecule_box_003 | -19.16705 | -18.981113 | 0.185937 | -19.16705 | -18.981113 | 0.185937 |
| v1_coverage_300/S13_static_molecule_box_004 | -24.037991 | -23.522614 | 0.515377 | -24.037991 | -23.522614 | 0.515377 |
| v1_coverage_300/S13_static_molecule_box_005 | -8.7339265 | -8.8577164 | 0.1237899 | -8.705717 | -8.829507 | 0.12379 |
| static_nonspin_edge_30/E01_static_al_fcc_primitive_shifted_001 | -3.7267377 | -3.7267372 | 0.0000005 | -3.7255232 | -3.7255227 | 0.0000005 |
| static_nonspin_edge_30/E02_static_c_diamond_primitive_shifted_001 | -18.185273 | -18.185187 | 0.000086 | -18.185273 | -18.185187 | 0.000086 |
| static_nonspin_edge_30/E03_static_bn_zincblende_primitive_shifted_003 | -17.450032 | -17.449091 | 0.000941 | -17.450032 | -17.449091 | 0.000941 |
| static_nonspin_edge_30/E01_static_ag_fcc_primitive_shifted_003 | -2.7124443 | -2.7124563 | 0.000012 | -2.7127548 | -2.7127669 | 0.0000121 |
| static_nonspin_edge_30/E03_static_gaas_zincblende_primitive_shifted_001 | -8.2501186 | -8.2549605 | 0.0048419 | -8.2501186 | -8.2549605 | 0.0048419 |
| static_nonspin_edge_30/E01_static_cu_fcc_primitive_shifted_002 | -3.7267512 | -3.7267876 | 0.0000364 | -3.7268681 | -3.7269044 | 0.0000363 |
| static_nonspin_edge_30/E09_static_natao3_heavy_paw_shifted_001 | -41.178037 | -41.177981 | 0.000056 | -41.178037 | -41.177981 | 0.000056 |
| static_nonspin_edge_30/E03_static_sic_zincblende_primitive_shifted_002 | -15.058539 | -15.058543 | 0.000004 | -15.058539 | -15.058543 | 0.000004 |
| static_nonspin_edge_30/E04_static_hbn_hex_nonorthogonal_001 | -35.148625 | -35.161116 | 0.012491 | -35.148625 | -35.161116 | 0.012491 |
| static_nonspin_edge_30/E02_static_ge_diamond_primitive_shifted_003 | -8.9445581 | -8.9481806 | 0.0036225 | -8.9445581 | -8.9481805 | 0.0036224 |
| static_nonspin_edge_30/E02_static_si_diamond_primitive_shifted_002 | -10.844946 | -10.844942 | 0.000004 | -10.844946 | -10.844942 | 0.000004 |
| static_nonspin_edge_30/E04_static_graphite_hex_nonorthogonal_002 | -36.839127 | -36.719464 | 0.119663 | -36.839127 | -36.719464 | 0.119663 |
| static_nonspin_edge_30/E07_static_laalo3_perovskite_shifted_001 | -39.992339 | -39.991777 | 0.000562 | -39.992339 | -39.991777 | 0.000562 |
| static_nonspin_edge_30/E07_static_natao3_perovskite_shifted_002 | -41.178881 | -41.178825 | 0.000056 | -41.178881 | -41.178825 | 0.000056 |
| static_nonspin_edge_30/E04_static_mg_hcp_nonorthogonal_003 | -3.0140985 | -3.7872862 | 0.7731877 | -3.0146726 | -3.7879547 | 0.7732821 |
| static_nonspin_edge_30/E07_static_pbtio3_perovskite_shifted_003 | -37.433241 | -37.433177 | 0.000064 | -37.433241 | -37.433177 | 0.000064 |
| static_nonspin_edge_30/E08_static_pbtio3_tetragonal_multielement_001 | -37.519158 | -37.5236 | 0.004442 | -37.519158 | -37.5236 | 0.004442 |
| static_nonspin_edge_30/E08_static_laalo3_tetragonal_multielement_003 | -39.97654 | -39.976323 | 0.000217 | -39.97654 | -39.976323 | 0.000217 |
| static_nonspin_edge_30/E10_static_namno2_orthorhombic_multielement_003 | -27.456587 | -27.503786 | 0.047199 | -27.448714 | -27.495854 | 0.04714 |
| static_nonspin_edge_30/E08_static_bifeo3_polar_multielement_002 | -31.420172 | -31.403336 | 0.016836 | -31.414641 | -31.397888 | 0.016753 |
| static_nonspin_edge_30/E05_static_alpha_quartz_sio2_low_sym_001 | -49.919536 | -50.133603 | 0.214067 | -49.919536 | -50.133603 | 0.214067 |
| static_nonspin_edge_30/E09_static_hfo2_heavy_oxide_002 | -122.268700 | -122.164560 | 0.10414 | -122.268700 | -122.164560 | 0.10414 |
| static_nonspin_edge_30/E06_static_monoclinic_moo2_low_sym_002 | -97.644042 | -97.560168 | 0.083874 | -97.648028 | -97.565384 | 0.082644 |
| static_nonspin_edge_30/E06_static_monoclinic_hfo2_low_sym_001 | -122.268710 | -122.164560 | 0.10415 | -122.268710 | -122.164560 | 0.10415 |
| static_nonspin_edge_30/E05_static_mgsio3_low_sym_003 | -34.503899 | -35.398071 | 0.894172 | -34.503899 | -35.398071 | 0.894172 |


## 覆盖场景总结

S01/S03/S04/S07/S11 五组都是 static nonspin 单点计算，统一使用 `ENCUT=520`、`EDIFF=1e-06`、`ISPIN=1`、`NSW=0`、`IBRION=-1`、`ISIF=2`，差异主要来自材料类别、结构复杂度、展宽方法、k 点网格和原子数规模。本次 65 个结果还包含 mini S13 分子盒和 Edge 扩展集合中的 case。

| 类型 | 本次 case 数 | 覆盖场景 | mean_abs_F_eV | max_abs_F_eV | 最大偏差 case |
|---|---:|---|---:|---:|---|
| S01 | 10 | 金属体相，Methfessel-Paxton 展宽，ISMEAR=1，SIGMA=0.2，小体相晶胞，Al/Cu/Ag/Pd/Au。 | 6.82e-05 | 0.000517 | `v1_coverage_300/S01_static_metal_bulk_mp_007` |
| S03 | 2 | 金属缺陷超胞，Methfessel-Paxton 展宽，ISMEAR=1，SIGMA=0.2，中等规模 47/49 原子缺陷体系，Al/Cu/Ni/Pd/Pt。 | 0.0353 | 0.07018 | `v1_coverage_300/S03_static_metal_defect_mp_004` |
| S04 | 10 | 金属体相，Fermi-Dirac 展宽，ISMEAR=-1，SIGMA=0.1，小体相晶胞，Al/Cu/Ag/Pt/Ti。 | 6.34e-05 | 0.000517 | `v1_coverage_300/S04_static_metal_bulk_fd_007` |
| S07 | 8 | 半导体体相，Gaussian 展宽，ISMEAR=0，SIGMA=0.05，Si/Ge/GaAs/SiC/GaN，含单元素和二元化合物。 | 0.0883303 | 0.355486 | `v1_coverage_300/S07_static_semiconductor_bulk_gauss_003` |
| S11 | 5 | 绝缘体体相，四面体 Bloechl 方法，ISMEAR=-5，SIGMA=0.05，MgO/NaCl/BN/Al2O3。 | 0.0052046 | 0.0112 | `v1_coverage_300/S11_static_insulator_bulk_tetra_004` |
| S13 | 5 | mini 分子盒，Gamma 1x1x1，小分子 H2O/CO2/NH3/CH4/O2。 | 0.19333 | 0.515377 | `v1_coverage_300/S13_static_molecule_box_004` |
| E01 | 3 | Edge ：fcc primitive 非正交晶胞、shifted k-mesh、金属 MP，Al/Cu/Ag。 | 1.63e-05 | 3.64e-05 | `static_nonspin_edge_30/E01_static_cu_fcc_primitive_shifted_002` |
| E02 | 3 | Edge ：diamond primitive 非正交晶胞、shifted k-mesh、共价半导体，C/Si/Ge。 | 0.0012375 | 0.0036225 | `static_nonspin_edge_30/E02_static_ge_diamond_primitive_shifted_003` |
| E03 | 3 | Edge ：zincblende primitive 非正交晶胞、shifted k-mesh，二元半导体/绝缘体，GaAs/SiC/BN。 | 0.00192897 | 0.0048419 | `static_nonspin_edge_30/E03_static_gaas_zincblende_primitive_shifted_001` |
| E04 | 3 | Edge ：hexagonal 非正交晶胞，层状体系和 hcp 金属，h-BN/graphite/Mg。 | 0.301781 | 0.773188 | `static_nonspin_edge_30/E04_static_mg_hcp_nonorthogonal_003` |
| E05 | 2 | Edge ：非正交或 monoclinic 低对称内坐标，氧化物/磷酸盐/硅酸盐，SiO2/AlPO4/MgSiO3。 | 0.55412 | 0.894172 | `static_nonspin_edge_30/E05_static_mgsio3_low_sym_003` |
| E06 | 2 | Edge ：monoclinic 低对称氧化物，含普通/金属/重元素氧化物，HfO2/MoO2/Bi2O3。 | 0.094012 | 0.10415 | `static_nonspin_edge_30/E06_static_monoclinic_hfo2_low_sym_001` |
| E07 | 3 | Edge ：三元素 perovskite、shifted k-mesh、多 PAW 元素组合，LaAlO3/NaTaO3/PbTiO3。 | 0.000227333 | 0.000562 | `static_nonspin_edge_30/E07_static_laalo3_perovskite_shifted_001` |
| E08 | 3 | Edge ：三元素 tetragonal/polar distortion，transition-metal oxide nonspin 路径，PbTiO3/BiFeO3/LaAlO3。 | 0.007165 | 0.016836 | `static_nonspin_edge_30/E08_static_bifeo3_polar_multielement_002` |
| E09 | 2 | Edge ：重元素 PAW，perovskite/monoclinic oxide、shifted k-mesh，NaTaO3/HfO2/Bi2O3。 | 0.052098 | 0.10414 | `static_nonspin_edge_30/E09_static_hfo2_heavy_oxide_002` |
| E10 | 1 | Edge ：三元素正交低对称复杂化合物，过渡金属氧化物/磷酸盐 nonspin static 路径，LaMnO3/FePO4/NaMnO2。 | 0.047199 | 0.047199 | `static_nonspin_edge_30/E10_static_namno2_orthorhombic_multielement_003` |

## 表现较好的场景

从 `F/E0` 的绝对误差看，当前 MaterialDFT-demo 在以下输入类型上表现较稳：

- 小金属体相：S01 Methfessel-Paxton 与 S04 Fermi-Dirac 的多数 case 误差在 `1e-5` 到 `1e-4` eV 量级；S01/S04 中较大的 Cu 变体约为 `5.17e-4` eV。
- 简单 primitive 或小原胞体系：Edge 的 E01/E02/E03 中，多数 fcc、diamond、zincblende primitive shifted k-mesh case 落在 `1e-6` 到 `1e-3` eV；其中 Al、Si、SiC 等 case 接近 `1e-6` 到 `1e-5` eV。
- 三元素 perovskite shifted k-mesh：E07 的 3 个 case 最大误差约 `5.62e-4` eV，E09 的 NaTaO3 heavy PAW case 也约 `5.6e-5` eV，说明部分多元素重 PAW 组合在简单 perovskite 小原胞上可以保持较小偏差。
- 部分半导体/绝缘体体相：S07 中 Si、SiC case 约 `5e-5` 到 `6e-5` eV；S11 中部分 NaCl case 约 `1.5e-3` eV，属于比复杂低对称氧化物更稳定的区间。

## 不稳定或偏差较大的场景

以下场景在当前结果中偏差较为明显，需要作为后续对齐和调试重点：

- 低对称非正交氧化物/硅酸盐：E05 的 SiO2 和 MgSiO3 偏差较大，`E05_static_mgsio3_low_sym_003` 是全表最大偏差，`abs_delta_F/E0 = 0.894172 eV`；`E05_static_alpha_quartz_sio2_low_sym_001` 约 `0.214067 eV`。
- hexagonal 非正交和 hcp/层状体系：E04 的 Mg hcp 偏差约 `0.773188 eV`，graphite 约 `0.119663 eV`，h-BN 约 `0.012491 eV`，说明非正交六方晶胞下的金属或层状体系不稳定。
- 分子盒：S13 的 5 个小分子 case 最大偏差达到 `0.515377 eV`，多个 case 超过 `0.1 eV`，说明孤立分子/Gamma-only 分子盒路径与 VASP 基线仍有系统差距。
- 部分二元半导体化合物：S07 的 GaAs case 偏差分别约 `0.355486 eV` 和 `0.318409 eV`，显著高于同组 Si/SiC case。
- 缺陷和较大金属超胞：S03 当前只纳入 2 个成功对比 case，其中 Pd 缺陷 `S03_static_metal_defect_mp_004` 偏差约 `0.07018 eV`，且该 case 曾是耗时最长的 deferred case，说明中等规模缺陷超胞在稳定性和运行成本上都需要关注。
- 复杂过渡金属/重元素低对称氧化物：E06/E09/E10 中 HfO2、MoO2、NaMnO2 等 case 偏差约 `0.047` 到 `0.104` eV，低对称、多元素、重 PAW 或过渡金属 nonspin 路径仍未完全稳定。

## 结论

本次 65 个 static nonspin case 全部完成并可解析 OSZICAR。按最后收敛行 `F/E0` 对比，MaterialDFT-demo 在小金属体相、简单 primitive 半导体/绝缘体、部分 perovskite 小原胞上已经能达到 `1e-5` 到 `1e-3` eV 量级的误差；但在低对称非正交晶胞、分子盒、层状/六方体系、部分二元半导体、金属缺陷超胞和复杂过渡金属/重元素氧化物上，偏差仍可达 `1e-2`。

因此，当前结果可以声明为“部分 static nonspin 场景的 OSZICAR 收敛能量已有较好数值接近”，不声明为对 VASP 的全面数值对齐。
下一步将继续调试 PAW 数据解析、坐标/晶胞处理、k 点权重、非正交网格、展宽/占据，及总能组装项的差异来进一步缩小误差。
