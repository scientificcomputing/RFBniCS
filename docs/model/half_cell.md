# The half-cell

A {py:class}`half-cell <rfbnics.cells.HalfCell>` is one porous electrode of a
redox flow battery, with its electrolyte and its couple. Its model is the
macro-homogeneous porous-electrode model of RFBniCS {footcite}`Aghabarari2026`.
The model holds for any couple of dissolved ions, any electrolyte, and the
negative or the positive half-cell.

## The couple and its concentrations

A redox {py:class}`couple <rfbnics.materials.RedoxCouple>` is a pair of
dissolved ions, a reduced ion and an oxidized ion. Oxidation turns the reduced
ion into the oxidized one and releases $n$ electrons, and reduction reverses
it:

```{math}
:label: redox-couple-reaction

\begin{aligned}
  \mathrm{Red} &\rightleftharpoons \mathrm{Ox} + n \, \mathrm{e}^-.
\end{aligned}
```

Other species may take part, e.g. water and protons in the positive couple of
the vanadium battery, $\mathrm{VO^{2+} + H_2O \rightleftharpoons VO_2^+ + 2
H^+ + e^-}$. The coefficient $\nu_k$ of each ion in the oxidation is negative
for a reactant, positive for a product and zero for an ion that takes no part.

In the pores, the reduced and the oxidized ion have the bulk concentrations
$c_\text{red}$ and $c_\text{ox}$, two of the concentrations $c_k$ of the
electrolyte. They react at the surface of the fibers, at the surface
concentrations $c_\text{red}^s$ and $c_\text{ox}^s$.

## Charge and ions are conserved in the electrode

The unknowns are the potential $\phi_s$ of the solid and $\phi_l$ of the
electrolyte, and the concentrations $c_k$. In the porous electrode, of porosity
$\varepsilon$ and specific area $a$ in 1/m, charge is conserved in the solid
and the electrolyte, which exchange the current $a i$ of the reaction, and each
ion is stored, transported and produced:

```{math}
:label: redox-half-cell

\begin{aligned}
  -\nabla \cdot (\sigma_\text{eff} \nabla \phi_s) + a i &= 0, \\
  \nabla \cdot \mathbf{i}_l - a i &= 0, \\
  \varepsilon \frac{\partial c_k}{\partial t}
    + \nabla \cdot \mathbf{N}_k &= \nu_k \frac{a i}{n F}, \\
  \sum_k z_k c_k &= 0.
\end{aligned}
```

The terms are

- $\sigma_\text{eff}$, the
  {py:meth}`effective conductivity <rfbnics.materials.PorousElectrode.effective_conductivity>`
  of the solid, in S/m;
- $\mathbf{i}_l$, the current density of the electrolyte,
  {eq}`electrolyte-current`;
- $\mathbf{N}_k$, the Nernst-Planck flux of ion $k$, {eq}`nernst-planck-flux`;
- $i$, the interfacial current density of the couple, in A/m², which the
  section on the kinetics gives;
- $\nu_k$ and $n$, the coefficient of ion $k$ in the oxidation and the number
  of electrons, {eq}`redox-couple-reaction`.

At most one ion, the balanced ion, has no concentration of its own:
electroneutrality, the last equation, gives it. In free channels,
$\varepsilon = 1$ and there is no reaction or solid.

The charge equation of the electrolyte, the second equation of
{eq}`redox-half-cell`, follows from the balances of the ions, the third. We
multiply the balance of each ion $k$ by $z_k F$ and sum over all ions:

```{math}
:label: redox-half-cell-weighted-sum

\begin{aligned}
  \sum_k z_k F \varepsilon \frac{\partial c_k}{\partial t}
    + \sum_k z_k F \nabla \cdot \mathbf{N}_k
    &= \sum_k z_k \nu_k \frac{a i}{n}.
\end{aligned}
```

The porosity does not change in time, so the first sum of
{eq}`redox-half-cell-weighted-sum` is the change of the charge density, which
electroneutrality, the last equation of {eq}`redox-half-cell`, holds at zero:

```{math}
:label: redox-half-cell-storage-sum

\begin{aligned}
  \sum_k z_k F \varepsilon \frac{\partial c_k}{\partial t}
    &= F \varepsilon \frac{\partial}{\partial t} \sum_k z_k c_k = 0.
\end{aligned}
```

The second sum of {eq}`redox-half-cell-weighted-sum` is the divergence of
the current that the ions carry, {eq}`ion-current`:

```{math}
:label: redox-half-cell-flux-sum

\begin{aligned}
  \sum_k z_k F \nabla \cdot \mathbf{N}_k &= \nabla \cdot \mathbf{i}_l.
\end{aligned}
```

The oxidation conserves charge: the charges of its products exceed those of
its reactants by the $n$ electrons that it releases, {eq}`redox-couple-reaction`:

```{math}
:label: redox-half-cell-reaction-charge

\begin{aligned}
  \sum_k z_k \nu_k &= n.
\end{aligned}
```

The right-hand side of {eq}`redox-half-cell-weighted-sum` is therefore the
current $a i$ of the reaction, and the weighted balances of all ions sum to the
charge equation:

```{math}
:label: redox-half-cell-charge-sum

\begin{aligned}
  \sum_k z_k F \left( \varepsilon \frac{\partial c_k}{\partial t}
    + \nabla \cdot \mathbf{N}_k - \nu_k \frac{a i}{n F} \right)
    &= \nabla \cdot \mathbf{i}_l - a i.
\end{aligned}
```

The half-cell solves no balance of the balanced ion, as electroneutrality gives
its concentration. Its balance holds nonetheless: the half-cell solves the
charge equation and the balances of the other ions, and by
{eq}`redox-half-cell-charge-sum` these imply it.

## The couple reacts by Butler-Volmer kinetics

The kinetics take the smooth positive part of each bulk concentration, with a
small floor $c_\text{floor}$, so that a concentration that undershoots zero
neither reverses the reaction nor enters a logarithm:

```{math}
:label: positive-part

\begin{aligned}
  c^+ &= \frac{1}{2} \left( c + \sqrt{c^2 + c_\text{floor}^2} \right).
\end{aligned}
```

The interfacial current density $i$ of {eq}`redox-half-cell` follows the
Butler-Volmer equation:

```{math}
:label: butler-volmer-couple

\begin{aligned}
  i &= n F \left( k_a c_\text{red}^s - k_c c_\text{ox}^s \right), \\
  k_a &= k_0 e^{\alpha_a n F \eta / (R T)}, \\
  k_c &= k_0 e^{-\alpha_c n F \eta / (R T)}, \\
  \eta &= \phi_s - \phi_l - E_0.
\end{aligned}
```

Here $k_0$ is the standard rate constant in m/s, $\alpha_a$ and $\alpha_c$ are
the transfer coefficients, and $E_0$ is the formal potential in V. Without mass
transfer, the surface concentrations are the positive parts of the bulk ones,
$c^s = c^+$. With mass transfer, of the coefficients $m_\text{red}$ and
$m_\text{ox}$ in m/s, the transfer from the bulk balances the reaction
{footcite}`Aghabarari2026`:

```{math}
:label: mass-transfer-balance

\begin{aligned}
  m_\text{red} \left( c_\text{red}^+ - c_\text{red}^s \right)
    &= k_a c_\text{red}^s - k_c c_\text{ox}^s, \\
  m_\text{ox} \left( c_\text{ox}^s - c_\text{ox}^+ \right)
    &= k_a c_\text{red}^s - k_c c_\text{ox}^s.
\end{aligned}
```

The two equations are linear in the surface concentrations, and the kinetics
solve them in closed form. The coefficients follow from a
{py:class}`Sherwood correlation <sumfem.electrochemistry.FiberCorrelation>`,
$\mathrm{Sh} = A \, \mathrm{Re}^q$ with a factor $A$ and an exponent $q$, of
the flow past fibers of diameter $d$ {footcite}`Krishnamurthy2011`:

```{math}
:label: mass-transfer-correlation

\begin{aligned}
  m_\text{red} &= \mathrm{Sh} \frac{D_\text{red}}{d}, \\
  m_\text{ox} &= \mathrm{Sh} \frac{D_\text{ox}}{d}, \\
  \mathrm{Re} &= \frac{\rho |\mathbf{u}| d}{\mu},
\end{aligned}
```

with the {ref}`superficial velocity <superficial-velocity>` $\mathbf{u}$.
Without flow, the ions diffuse over the mean distance $\delta$ between the
fibers, with the
{py:class}`piston velocities <sumfem.electrochemistry.PistonVelocity>` of Shah
et al. {footcite}`Shah2008`:

```{math}
:label: piston-velocity

\begin{aligned}
  m_\text{red} &= \frac{D_\text{red}}{\delta}, \\
  m_\text{ox} &= \frac{D_\text{ox}}{\delta}.
\end{aligned}
```

## The boundary conditions of the half-cell

### The current enters at the collector and leaves at the membrane

By default, the half-cell is galvanostatic, with the current density $j$ of the
battery through the membrane, in A/m², positive on discharge. We write $s = 1$
for the negative half-cell and $s = -1$ for the positive one: on discharge, the
first oxidizes its couple and the second reduces it. With the outward normal
$\mathbf{n}$, the current enters the solid at the current collector and leaves
the electrolyte at the membrane:

```{math}
:label: redox-half-cell-boundary

\begin{aligned}
  \sigma_{\text{eff}} \nabla \phi_s \cdot \mathbf{n} &= s j r
    && \text{at the current collector}, \\
  \mathbf{i}_l \cdot \mathbf{n} &= s j
    && \text{at the membrane}.
\end{aligned}
```

The {py:meth}`ratio <rfbnics.cells.HalfCell.balance_currents>` $r$ of the
membrane area to the collector area makes the total currents equal. No current
crosses the rest of the boundary of the solid or of the electrolyte:

```{math}
:label: redox-half-cell-insulation

\begin{aligned}
  \sigma_{\text{eff}} \nabla \phi_s \cdot \mathbf{n} &= 0
    && \text{elsewhere on the boundary of the solid}, \\
  \mathbf{i}_l \cdot \mathbf{n} &= 0
    && \text{elsewhere on the boundary of the electrolyte}.
\end{aligned}
```

### The ions enter at the inlet and leave at the outlet

A reservoir feeds the inlet with the concentrations $c_k^\text{in}$, and the
flow carries the ions out of an outlet without diffusion:

```{math}
:label: redox-half-cell-inlet-outlet

\begin{aligned}
  c_k &= c_k^\text{in}
    && \text{at the inlet}, \\
  (\mathbf{N}_k - \mathbf{u} c_k) \cdot \mathbf{n} &= 0
    && \text{at an outlet}.
\end{aligned}
```

The {py:class}`continuous half-cell <rfbnics.cells.RedoxHalfCell>` holds the
inlet concentrations strongly. The
{py:class}`discontinuous half-cells <rfbnics.cells.DiscontinuousHalfCell>`
impose them through the fluxes of the inlet facets.

The flow does not cross the current collector, the walls and the membrane,
$\mathbf{u} \cdot \mathbf{n} = 0$. No ion crosses them either, except the
protons of a proton flux, which carry the current of the membrane:

```{math}
:label: redox-half-cell-closed

\begin{aligned}
  \mathbf{N}_k \cdot \mathbf{n} &= 0
    && \text{at the collector, the walls and the membrane}, \\
  \mathbf{N}_\text{H} \cdot \mathbf{n} &= \frac{s j}{z_\text{H} F}
    && \text{at the membrane, with a proton flux}.
\end{aligned}
```

At the collector and the walls, the electrolyte carries no current. We take
the potential $\phi_l$ to have no normal derivative there. The zero flux
{eq}`nernst-planck-flux` of an ion is then a zero normal derivative of its
concentration.

### At the membrane, diffusion balances migration

Because the electrolyte carries the current $s j$ through the membrane, the
potential $\phi_l$ has a normal derivative there. The zero flux of an ion
then balances its diffusion against its migration:

```{math}
:label: redox-half-cell-membrane-balance

\begin{aligned}
  \nabla c_k \cdot \mathbf{n} &= -\frac{z_k F}{R T} c_k \nabla \phi_l \cdot \mathbf{n}
    && \text{at the membrane}.
\end{aligned}
```

The ions that do not cross the membrane therefore accumulate or deplete in a
layer next to it. When a current sets in, this layer is thin, and the first
time steps have to resolve it.

In an {ref}`excess of supporting electrolyte <electrolyte-supported>`, the ions
of the couple do not migrate, {eq}`supported-flux`. Their balance
{eq}`redox-half-cell-membrane-balance` then becomes a zero normal derivative:

```{math}
:label: redox-half-cell-membrane-supported

\begin{aligned}
  \nabla c_k \cdot \mathbf{n} &= 0
    && \text{at the membrane}.
\end{aligned}
```

Because the supporting ions have no balances, the model imposes no condition
on them. They carry the current of the membrane, {eq}`redox-half-cell-boundary`,
through Ohm's law {eq}`supported-current`. The supported model therefore has
no layer at the membrane, and its concentrations there differ from those of
the full model.

The {py:class}`finite volume half-cell <rfbnics.cells.FiniteVolumeHalfCell>`
fits a gradient to each concentration by least squares. On the boundary, the
fit takes the normal derivatives of these conditions: zero at the collector,
the walls and an outlet, and {eq}`redox-half-cell-membrane-balance` at the
membrane. A cell at the membrane may have all its neighbours along the
membrane. The fit then finds the normal component of the cell's gradient only
from the condition at the membrane.

### A gauge or an applied voltage fixes the potentials

The conditions of a galvanostatic half-cell determine the potentials up to a
common constant. In two and three dimensions, the mean of $\phi_l$ over the
membrane $\Gamma_m$ fixes this constant:

```{math}
:label: redox-half-cell-gauge

\begin{aligned}
  \int_{\Gamma_m} \phi_l \,\mathrm{d}s &= 0.
\end{aligned}
```

A {py:attr}`Lagrange multiplier <rfbnics.cells.HalfCell.gauge>`, a Real field
on the facets of the membrane, holds this condition. In one dimension,
RFBniCS has no gauge yet.

With an applied voltage $V$, the half-cell is potentiostatic instead
{footcite}`Aghabarari2026`. The solid is grounded at the current collector,
and the electrolyte is held at the membrane:

```{math}
:label: redox-half-cell-potentiostatic

\begin{aligned}
  \phi_s &= 0 && \text{at the current collector}, \\
  \phi_l &= -V && \text{at the membrane}.
\end{aligned}
```

These conditions replace {eq}`redox-half-cell-boundary` and the gauge. The
{py:meth}`current <rfbnics.cells.HalfCell.current_density>` then follows from
the solution.

## References

```{footbibliography}
```
