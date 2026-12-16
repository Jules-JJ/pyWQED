# Overview

`pyWQED` is a library used for doing WQED simulations with an Optical Nanofiber coupled to two-level atoms.

The analytical electric Dyadic Green’s function of an optical fiber ( = dielectric infinite cylinder
of radius $a$) id given by:

```math
\mathbf{G}(\vec{r}, \vec{r}', \omega) = \mathbf{G}^{(g)}(\vec{r}, \vec{r}', \omega) + \mathbf{G}^{(r)}(\vec{r}, \vec{r}',
\omega)
```

`pyWQED` is build using many functions and algorithms of the `scipy` package. 

**Note:** The details and explicit forms of $`\mathbf{G}^{(g)}`$ and $`\mathbf{G}^{(r)}`$ are given in the theory section document (document name).
