# Spherical Bessel Moment Identity Used by MaterialDFT

Source basis: `docs/kb_sources/math_refs/dlmf_spherical_bessel_recurrences.md`
Access date: 2026-05-20
Original format: local derivation from archived DLMF recurrence formulas
Conversion method: authored local derivation for the MaterialDFT Phase 1.5 index.

## Target Identity

For integer `L >= 0`:

```text
integral_0^a u^(L+2) j_L(u) du = a^(L+2) j_{L+1}(a)
```

## Derivation from DLMF Recurrences

Start from the derivative of the proposed antiderivative:

```text
d/du [u^(L+2) j_{L+1}(u)]
= (L+2) u^(L+1) j_{L+1}(u) + u^(L+2) j'_{L+1}(u)
```

Using DLMF 10.51.E2b with index `L+1`:

```text
j'_{L+1}(u) = -j_{L+2}(u) + ((L+1)/u) j_{L+1}(u)
```

Substitution gives:

```text
d/du [u^(L+2) j_{L+1}(u)]
= u^(L+1) [(2L+3) j_{L+1}(u) - u j_{L+2}(u)]
```

Using DLMF 10.51.E1a with index `L+1`:

```text
j_L(u) + j_{L+2}(u) = ((2L+3)/u) j_{L+1}(u)
```

so the bracket equals `u*j_L(u)`. Therefore:

```text
d/du [u^(L+2) j_{L+1}(u)] = u^(L+2) j_L(u)
```

Integrating from `0` to `a` yields the target identity. The lower endpoint
vanishes for regular spherical Bessel functions and `L >= 0`.

## MaterialDFT Substitution

For the MaterialDFT helper, set:

```text
u = x_zero * r / rc_bohr
```

Then:

```text
dr = rc_bohr / x_zero du
r^(L+2) = (rc_bohr / x_zero)^(L+2) u^(L+2)
```

The radial moment becomes:

```text
integral_0^rc r^(L+2) j_L(x_zero*r/rc) dr
= rc^(L+3) / x_zero^(L+3) * integral_0^x_zero u^(L+2) j_L(u) du
= rc^(L+3) / x_zero * j_{L+1}(x_zero)
```
