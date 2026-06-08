# Quantum ESPRESSO 对 VASP ISMEAR=-5 的第三方实现证据

访问日期: 2026-05-29
第三方源码根目录: `/home/gpu-test/vasp_project/q-e`
第三方源码版本: `956b8c053`
结论: Quantum ESPRESSO 实现了与 VASP `ISMEAR=-5` 语义对应的四面体法, 即带 Bloechl correction 的 tetrahedron method。QE 输入侧名称不是 `ISMEAR=-5`, 而是 `occupations='tetrahedra'`。

## 用户接口映射

VASP Wiki 对 `ISMEAR=-5` 的定义是 "Tetrahedron method with Bloechl corrections without smearing"。在 QE 中对应的输入选项是:

```fortran
occupations = 'tetrahedra'
```

证据:

- `INPUT_PW.def` 将 `occupations='tetrahedra'` 明确定义为 "Tetrahedron method, Bloechl's version", 并引用 P. E. Bloechl, PRB 49, 16223 (1994)。该选项要求自动生成的均匀 k 点网格, 更适合 DOS, 不太适合力/优化/动力学。
- `set_occupations.f90` 中 `CASE('tetrahedra')` 设置 `ltetra=.true.`, `tetra_type=0`, `smearing='none'`, `degauss=0.0_dp`。因此这是无展宽的四面体占据路径, 不是 Gaussian/Fermi/Methfessel-Paxton smearing。
- `tetra.f90` 模块注释说明实现了三种四面体版本: Linear, Optimized, Bloechl。其中 `tetra_type=0` 注释为 "Bloechl's correction"。

## 调用路径

1. `PW/src/input.f90` 调用 `set_occupations(...)`, 将输入字符串转成运行时标志 `ltetra` 和 `tetra_type`。
2. `PW/src/setup.f90` 在 `ltetra` 为真时初始化四面体。若 `tetra_type==0`, 调用 `tetra_init(...)`; 否则调用 optimized/linear 版本的 `opt_tetra_init(...)`。
3. `PW/src/weights.f90` 在 `ltetra` 为真时收集全部本征值 `et_col`。若 `tetra_type==0`, 注释为 "Bloechl's tetrahedra", 并调用 `tetra_weights(...)`; 否则调用 optimized/linear 路径 `opt_tetra_weights(...)`。
4. `PW/src/tetra.f90` 中 `tetra_weights(...)` 先调用 `efermit(...)` 求 Fermi energy, 再调用 `tetra_weights_only(...)` 计算每个 band/k-point 的权重 `wg`。
5. `PW/src/efermit.f90` 使用 `sumkt(...)` 对四面体积分态数做二分, 找到使积分电子数等于 `nelec` 的 Fermi energy。

## Bloechl correction 的实现要点

`tetra_weights_only(...)` 对每个 band、每个四面体执行如下步骤:

- 取四面体四个顶点处的本征值 `etetra(1:4)`。
- 排序为 `e1 < e2 < e3 < e4`, 并记录排序后顶点对应的 irreducible k 点 `kp1` 到 `kp4`。
- 按 Fermi energy `ef` 落在 `[e1,e2]`, `[e2,e3]`, `[e3,e4]`, 或 `ef>=e4` 的分段公式累加 `wg`。
- 在三个部分占据区间中, 权重公式不仅包含普通线性四面体权重项, 还包含:

```fortran
dosef * (e1 + e2 + e3 + e4 - 4.d0 * et(ibnd, kpX)) / 40.d0
```

这一项是 Bloechl correction 的特征修正项。`dosef` 是该四面体在 Fermi 面处的 DOS 因子, 分段由 `ef` 与 `e1..e4` 的相对位置给出。最终代码对 MPI image 内各进程的四面体贡献做 `mp_sum(wg, intra_image_comm)`, 并在非自旋极化情形乘以 2 做自旋简并归一化。

## 与 VASP ISMEAR=-5 的等价边界

可以作为实现参考的等价点:

- 无 smearing 宽度: QE 将 `degauss=0` 且 `smearing='none'`。
- 四面体类型: QE `tetra_type=0` 即 Bloechl correction。
- Fermi energy: 通过四面体积分态数 `sumkt` 的二分求解。
- 占据权重: 由 Bloechl 四面体分段公式直接给出, 用于后续密度构造。

需要注意的非等价/约束点:

- QE 输入名不是 `ISMEAR=-5`; 映射关系仅在算法语义上成立。
- QE 文档要求 `occupations='tetrahedra'` 使用自动生成的均匀 k 点网格。
- QE 自身提示四面体法不太适合力、优化和动力学; VASP/QE 在力和应力上的处理细节不能仅凭该实现视为完全等价。
- QE 同时还有 `tetrahedra_lin` 与 `tetrahedra_opt`; 这两者不是 VASP `ISMEAR=-5` 的直接对应项。

## 已归档源码

- `INPUT_PW.def`: QE 用户输入文档, `occupations='tetrahedra'` 的 Bloechl 说明。
- `set_occupations.f90`: 输入选项到 `ltetra/tetra_type` 的映射。
- `setup.f90`: `ltetra` 初始化路径; `tetra_type==0` 调用 `tetra_init(...)`。
- `weights.f90`: `tetra_type==0` 时调用 Bloechl tetrahedra 权重路径。
- `tetra.f90`: `ktetra` 模块, Bloechl correction 四面体初始化与权重公式。
- `efermit.f90`: 四面体法 Fermi energy 求解。
- `sumkt.f90`: 四面体积分态数函数。
