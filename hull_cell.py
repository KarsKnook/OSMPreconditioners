# Note: Following Van-Brunt et al. section 16.1,
# - Subscripts 0, o, p and n denote the solvents (EMC and EC), cation (Li+) and anion (PF6-) species
# - Subscripts 0, o and e denote the solvents (EMC and EC) and salt (LiPF6) components

import sys
from firedrake import *
from firedrake.output import VTKFile
from firedrake.petsc import PETSc
from pyop2.mpi import MPI
import argparse
import functools
import numpy as np

Print = PETSc.Sys.Print


class FixAtPointBC(DirichletBC):
   r'''A special BC object for pinning a function at a point.

   :arg V: the :class:`.FunctionSpace` on which the boundary condition should be applied.
   :arg g: the boundary condition value.
   :arg bc_point: the point at which to pin the function.
       The location of the finite element DOF nearest to bc_point is actually used.
   '''
   def __init__(self, V, g, bc_point):
       super().__init__(V, g, bc_point)

   @functools.cached_property
   def nodes(self):
       V = self.function_space()
       if V.mesh().ufl_coordinate_element().degree() != 1:  # don't need this if statement in newest firedrake
           # Ensure a P1 mesh
           coordinates = V.mesh().coordinates
           P1 = coordinates.function_space().reconstruct(degree=1)
           P1_mesh = Mesh(Function(P1).interpolate(coordinates))
           V = V.reconstruct(mesh=P1_mesh)

       point = [tuple(self.sub_domain)]
       vom = VertexOnlyMesh(V.mesh(), point)
       P0 = FunctionSpace(vom, "DG", 0)
       Fvom = Cofunction(P0.dual()).assign(1)

       # Take the basis function with the largest abs value at bc_point
       v = TestFunction(V)
       F = assemble(Interpolate(inner(v, v), Fvom))
       with F.dat.vec as Fvec:
           max_index, _ = Fvec.max()
       nodes = V.dof_dset.lgmap.applyInverse([max_index])
       nodes = nodes[nodes >= 0]
       return nodes


parser = argparse.ArgumentParser(
   description="""Solve the hull cell test problem.""",
   formatter_class=argparse.ArgumentDefaultsHelpFormatter,
   add_help=False)

parser.add_argument("--help", action="help", default=argparse.SUPPRESS, help=argparse._('Show this help message and exit.'))
parser.add_argument("--levels", type=int, help="Number of geometric mg levels.", required=True)
parser.add_argument("--degree", type=int, help="FEM degree.", required=True)
parser.add_argument("--gamma", type=float, default=1, help="Mass-average constraint augmentation parameter.")
parser.add_argument("--pc", type=str, choices=("AL_smoother", "vanka", "AL"), default="AL_smoother", help="Preconditioner.")
parser.add_argument('--plot', action="store_true", help="Save plot.")
args = parser.parse_known_args()[0]
Print(args)

k = args.degree
gamma = Constant(args.gamma)
pc = args.pc

# ---------------------- Parameters for the numerics --------------------------

maxh = 1                            # Maximum cell diameter for mesh
deg_max = 2*k+4                            # Maximum quadrature degree

outfolder = "out"
outfile = VTKFile(f"{outfolder}/sln.pvd")   # The solution output file

# ----------------------------- Physical parameters ---------------------------

# Generic constants
d = 2                                       # Spatial dimension, dimensionless
T = Constant(298.15)                        # Ambient temperature, K
RT = Constant(8.314 * T)                    # Ideal gas constant times temperature, J / mol
F = Constant(9.6485332123310 * 1e4)         # Faraday's constant, C / mol
L_ref = Constant(1e-3)                      # Reference length, m

# Constants for the species and components
M_0 = Constant(0.104105)                    # Molar mass of EMC, kg / mol
M_o = Constant(0.088062)                    # Molar mass of EC, kg / mol
M_p = Constant(0.006935)                    # Molar mass of cation, kg / mol
M_n = Constant(0.14497)                     # Molar mass of anion, kg / mol

MM_vec = as_vector([M_0, M_o, M_p, M_n])    # Vector of species molar masses, kg / mol

z_p = Constant(1.0)                         # Equivalent charge of cation, dimensionless
z_n = Constant(-1.0)                        # Equivalent charge of anion, dimensionless
z_norm = sqrt((z_p ** 2) + (z_n ** 2))      # Equivalent charge vector norm, dimensionless

sc = Constant(2.0)                          # Total stoichiometric coefficient, dimensionless
sc_p = -(sc * z_n) / (z_p - z_n)            # Stoichiometric coefficient of cation, dimensionless
sc_n = (sc * z_p) / (z_p - z_n)             # Stoichiometric coefficient of cation, dimensionless

# Salt-charge change of basis matrices, dimensionless
Z = as_matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, sc_p, sc_n], [0, 0, z_p / z_norm, z_n / z_norm]])
Z_inv = as_matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, z_n / z_norm, -sc_n], [0, 0, -z_p / z_norm, sc_p]])
Z_inv *= z_norm / ((sc_p * z_n) - (sc_n * z_p))

MM_Z_vec = Z * MM_vec                       # Vector of component molar masses, kg / mol

# Constants describing the initial conditions
y_0_mean = Constant(0.509)                  # The prescribed mean mole fraction of EMC, dimensionless
y_e_mean = Constant(0.077)                  # The prescribed mean mole fraction of salt, dimensionless

y_0_ref = y_0_mean                          # Value of y_0 to use for calculating reference quantities
y_e_ref = y_e_mean                          # Value of y_e to use for calculating reference quantities

# Constants describing the boundary conditions
# Note that changing these changes the reference (advective) timescale, but not the diffusion timescale
V_p = Constant(1e-1)                        # Applied voltage at positive electrode, V
V_n = Constant(0)                           # Applied voltage at negative electrode, V

i0_ref = Constant(1e4)                      # Reference exchange current density, A / m^2

# -------------- Thermodynamic properties as functions of pressure and composition --------------

# Actual density used in the simulation, kg / m^3
def rho(y_0, y_e):

    # Form salt molality m_ and EMC cosolvent fraction f_
    y_o = 1 - y_0 - (sc * y_e)

    m_ = y_e / ((MM_Z_vec[0] * y_0) + (MM_Z_vec[1] * y_o))
    f_ = (MM_Z_vec[1] * y_o) / ((MM_Z_vec[0] * y_0) + (MM_Z_vec[1] * y_o))

    # Empirical parameters
    A_0 = 1368.4
    A_1 = 94.479
    A_2 = 276.06
    A_3 = -29.056
    A_4 = -6.4893

    B_0 = -1.2118
    B_1 = 0.1313
    B_2 = 0.2865

    # The empirical density fitting function
    A = A_0 + (A_1 * m_) + (A_2 * f_) + (A_3 * m_ * f_) + (A_4 * (m_ ** 2))
    B = B_0 + (B_1 * f_) + (B_2 * (f_ ** 4) * (m_ ** 2))

    return A + (B * T)

# --------------------- Quantities for non-dimensionalization -----------------

# Quantities used for OSM
rho_ref = Constant(rho(y_0_ref, y_e_ref))   # Reference density, kg / m^3
M_ref = M_0                                 # Reference molar mass, kg / mol
c_ref = rho_ref / M_ref                     # Reference concentration, mol / m^3

calD_ref = Constant(1e-10)          # Reference diffusivity, m^2 / s
kappa_ref = Constant(1.0)           # Reference ionic conductivity, S / m

Phi_ref = V_p - V_n                     # Reference potential, V
i_ref = kappa_ref * Phi_ref / L_ref     # Reference current density, A / m^2
N_ref = i_ref / F                       # Reference molar flux, mol / (m^2 * s)

Pe = (L_ref * i_ref) / (c_ref * calD_ref * F)   # Dimensionless constant (Peclet number)

PETSc.Sys.Print(f"Dimensionless constants are Pe {float(Pe)}")

# ------------- Matrices used in the electroneutral OSM problem ---------------

# Matrix containing thermodynamic factors (we assume it's ideal)
def mat_X(y_0, y_e, p):

    y_o = 1 - y_0 - (sc * y_e)

    X_1 = 1
    X_2 = 1
    X_3 = sc
    X_4 = z_norm

    return as_matrix([[X_1, 0, 0, 0], [0, X_2, 0, 0], [0, 0, X_3, 0], [0, 0, 0, X_4]])

# Electroneutral transport matrix
def mat_M(y_0, y_e, p):

    # Non-dimensionalized Stefan--Maxwell diffusivities (order of indices is: EMC, EC, Li+, PF6-)
    D_12 = Constant(4.785 * 1e-10) / calD_ref
    D_13 = Constant(1.074 * 1e-10) / calD_ref
    D_14 = Constant(4.217 * 1e-10) / calD_ref
    D_23 = Constant(1.649 * 1e-10) / calD_ref
    D_24 = Constant(1.691 * 1e-10) / calD_ref
    D_34 = Constant(3.839 * 1e-11) / calD_ref

    D = as_matrix([[0, D_12, D_13, D_14],
                   [D_12, 0, D_23, D_24],
                   [D_13, D_23, 0, D_34],
                   [D_14, D_24, D_34, 0]])

    # Form the total concentration
    y_o = 1 - y_0 - (sc * y_e)
    rho_ND = rho(y_0, y_e) / rho_ref
    c_T_ND = rho_ND / ((MM_Z_vec[0] * y_0) + (MM_Z_vec[1] * y_o) + (MM_Z_vec[2] * y_e))

    # Form the non-transformed mole fractions
    y_Z = as_vector([y_0, y_o, y_e, 0])
    y_  = transpose(Z) * y_Z

    # Form the non-transformed transport matrix
    def M_ij_func(i, j):
        if i != j:
            return -1 / (D[i, j] * c_T_ND)
        else:
            return sum((y_[k] / ((D[i, k]) * c_T_ND * (y_[j]))) for k in range(0, 4) if k != i)

    M = [[None] * 4 for i in range(0, 4)]
    for i in range(0, 4):
        for j in range(0, 4):
            M[i][j] = M_ij_func(i, j)

    # Return the transformed transport matrix
    return Pe * Z * as_matrix(M) * transpose(Z)

# ----------------- (Linearized) Butler-Volmer BC function --------------------

# Butler-Volmer normal component of (normalized) current density
def in_butler_volmer(p, y_0, y_e, phi):

    in_p = ((phi * Phi_ref) - V_p) * (F / RT) * (i0_ref / i_ref)
    in_n = ((phi * Phi_ref) - V_n) * (F / RT) * (i0_ref / i_ref)

    return in_p, in_n

# ----------------------------- Build the mesh --------------------------------
# Note: The "inlet" is the positive electrode and the "outlet" the negative electrode

def create_mesh():

    import netgen.occ as ngocc

    wp = ngocc.WorkPlane()
    wp.MoveTo(0, 0)
    wp.LineTo(10, 0)
    wp.LineTo(5, 5)
    wp.LineTo(0, 5)
    wp.LineTo(0, 0)

    shape = wp.Face()
    shape.edges.Min(ngocc.X).name = "inlet"
    shape.edges.Max(ngocc.X).name = "outlet"

    shape.vertices.maxh = maxh / 10

    ngmesh = ngocc.OCCGeometry(shape, dim=2).GenerateMesh(maxh=maxh)
    distribution_parameters = {"partition": True, "overlap_type": (DistributedMeshOverlapType.VERTEX, 2 if pc == "vanka" else 1)}
    mesh = Mesh(ngmesh, distribution_parameters=distribution_parameters)
    mesh_hierarchy = MeshHierarchy(mesh, args.levels - 1, distribution_parameters=distribution_parameters)
    mesh = mesh_hierarchy[-1]
    VTKFile(f"{outfolder}/mesh.pvd").write(mesh)

    inlet_ids = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(dim=1)) if name == "inlet"]
    outlet_ids = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(dim=1)) if name == "outlet"]
    walls_ids = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(dim=1)) if name == ""]

    assert len(inlet_ids) == 1
    assert len(outlet_ids) == 1
    assert len(walls_ids) == 2

    #aux_pt_mesh = [10.0, 0.0]
    aux_pt_mesh = [2.0, 2.0]
    PETSc.Sys.Print("Auxillary BC point is: " + str(aux_pt_mesh))

    return mesh, mesh_hierarchy, inlet_ids[0], outlet_ids[0], walls_ids, aux_pt_mesh

mesh, mesh_hierarchy, inlet_id, outlet_id, walls_ids, aux_pt_mesh = create_mesh()
aux_point = Constant(aux_pt_mesh)

ds = ds(degree=deg_max)
dx = dx(degree=deg_max)

# ----------------- Solver parameters used for projections -----------------
project_solver_parameters = {"ksp_type" : "gmres",
                             "ksp_max_it" : 3,
                             "ksp_convergence_test" : "skip",
                             "pc_type" : "lu",
                             "pc_factor_mat_solver_type" : "mumps",
                             "mat_mumps_icntl_14": 120}

project_fc_parameters = {"quadrature_degree" : deg_max}

# Utility projection function with custom settings
def project_util(expr, space, bcs=None):
    return project(expr, space, bcs=bcs, solver_parameters=project_solver_parameters, form_compiler_parameters=project_fc_parameters)

# ---------------------- Set up the function spaces ---------------------------

W_h_1 = FunctionSpace(mesh, "RT", k)                                                    # EMC excess molar flux space
W_h_2 = FunctionSpace(mesh, "RT", k)                                                    # EC excess molar flux space
W_h_3 = FunctionSpace(mesh, "RT", k)                                                    # Salt excess molar flux space
W_h_4 = FunctionSpace(mesh, "RT", k)                                                    # Current density space
U_h_1 = FunctionSpace(mesh, "DG", k - 1)          # Log EMC molar fraction space
U_h_2 = FunctionSpace(mesh, "DG", k - 1)          # Log EC molar fraction space
U_h_3 = FunctionSpace(mesh, "DG", k - 1)          # Log Salt molar fraction space
U_h_4 = FunctionSpace(mesh, "DG", k - 1)          # Salt charge potential space
L_h = FunctionSpace(mesh, "R", 0)                                                       # Lagrange multiplier space

Z_h = W_h_1 * W_h_2 * W_h_3 * W_h_4 * U_h_1 * U_h_2 * U_h_3 * U_h_4 * L_h * L_h * L_h

total_cells = mesh.comm.allreduce(mesh.cell_set.size, op=MPI.SUM)
ndofs = Z_h.dim()
ndofs_coarse = Z_h.reconstruct(mesh=mesh_hierarchy[0]).dim()
nranks = COMM_WORLD.size
Print(f"Number of cores: {nranks}")
Print(f"Degrees of freedom (fine): {ndofs}")
Print(f"Degrees of freedom (coarse): {ndofs_coarse}")
Print(f"Degrees of freedom per core (fine): {int(ndofs/nranks)}")
Print(f"Degrees of freedom per core (coarse): {int(ndofs_coarse/nranks)} ")

# ---------------------- Set up the residual form -----------------------------

def set_up_residual_form(sln):

    # Trial and test functions
    N_0, N_o, N_e, i, ln_y_0, ln_y_o, ln_y_e, phi, l_0, l_o, l_e = split(sln)
    W_0, W_o, W_e, j, x_0, x_o, x_e, psi, t_0, t_o, t_e = TestFunctions(Z_h)

    # Recover the mole fractions from their logarithms (the "chemical potentials")
    y_0 = exp(ln_y_0 + l_0)
    y_o = exp(ln_y_o + l_o)
    y_e = exp(ln_y_e + l_e)

    # Normalized component fractions
    y_0_nm = y_0 / (y_0 + y_o + (sc * y_e))
    y_o_nm = y_o / (y_0 + y_o + (sc * y_e))
    y_e_nm = y_e / (y_0 + y_o + (sc * y_e))

    # Form the OSM matrices using the continuous, normalized salt molar fraction
    X = mat_X(y_0_nm, y_e_nm, 0)
    M_OSM = mat_M(y_0_nm, y_e_nm, 0)

    Ns = [N_0, N_o, N_e, i / z_norm]        # List of the "flux" trial functions
    Ks = [W_0, W_o, W_e, j]                 # List of the "flux" test functions

    ys = [ln_y_0, ln_y_o, ln_y_e, phi * Phi_ref / (RT / F)]      # List of the "component" trial functions
    xs = [x_0, x_o, x_e, psi]                           # List of the "component" test functions

    # The augmentation terms (corresponding to zero mole-average solvent velocity)
    rho_ND = rho(y_0_nm, y_e_nm) / rho_ref
    c_T_ND = rho_ND / ((MM_Z_vec[0] * y_0_nm) + (MM_Z_vec[1] * y_o_nm) + (MM_Z_vec[2] * y_e_nm))
    c_0_ND = c_T_ND * y_0_nm
    c_o_ND = c_T_ND * y_o_nm
    c_0o_ND = c_0_ND + c_o_ND

    tot_res = -gamma * inner(Constant(as_vector([0, 0])) - ((N_0 + N_o) / c_0o_ND), (W_0 + W_o) / c_0o_ND) * dx

    # Variational formulation of the OSM problem
    for k in range(0, 4):
        for l in range(0, 4):
            tot_res -= inner(div(X[k, l] * Ks[k]), ys[l]) * dx(mesh)
            tot_res += inner(Ks[k], M_OSM[k, l] * Ns[l]) * dx

    # enforce linearised Butler-Volmer bc weakly
    nml = FacetNormal(mesh)
    tot_res += inner(F/RT * (dot(i, nml) * (i_ref/i0_ref) * (RT/F) + V_p), X[3,3]*dot(Ks[3], nml)) * ds(inlet_id)
    tot_res += inner(F/RT * (dot(i, nml) * (i_ref/i0_ref) * (RT/F) + V_n), X[3,3]*dot(Ks[3], nml)) * ds(outlet_id)

    # Variational formulation of the continuity equation
    for k in range(0, 4):
        tot_res += inner(div(Ns[k]), xs[k]) * dx

    # The constraints
    tot_res += inner(y_0_nm - y_0_mean, t_0) * dx
    tot_res += inner(y_e_nm - y_e_mean, t_e) * dx
    tot_res += inner(y_0 + y_o + sc*y_e - 1.0, t_o) * dx

    return tot_res

# ---------------------- Set up the boundary conditions -----------------------
def set_up_bcs(sln):

    # Auxiliary BCs on the scalar fields at a point
    aux_bcs = [FixAtPointBC(Z_h.sub(4), Constant(0.0), aux_point),
               FixAtPointBC(Z_h.sub(5), Constant(0.0), aux_point),
               FixAtPointBC(Z_h.sub(6), Constant(0.0), aux_point)]

    # Physical BCs
    nml = FacetNormal(mesh)

    N_0, N_o, N_e, i, ln_y_0, ln_y_o, ln_y_e, phi, l_0, l_o, l_e = split(sln)
    W_0, W_o, W_e, j, x_0, x_o, x_e, psi, t_0, t_o, t_e = TestFunctions(Z_h)

    # No flux BCs on the walls (and electrodes for the solvent)
    N_0_no_flux_bc = DirichletBC(Z_h.sub(0), Constant(as_vector([0.0, 0.0])), walls_ids + [inlet_id, outlet_id])
    N_o_no_flux_bc = DirichletBC(Z_h.sub(1), Constant(as_vector([0.0, 0.0])), walls_ids + [inlet_id, outlet_id])
    N_e_no_flux_bc = DirichletBC(Z_h.sub(2), Constant(as_vector([0.0, 0.0])), walls_ids)
    i_no_flux_bc = DirichletBC(Z_h.sub(3), Constant(as_vector([0.0, 0.0])), walls_ids)

    # Butler-Volmer BCs for current density
    #in_p, in_n = in_butler_volmer(0, y_0_nm, y_e_nm, phi)

    #i_bv_bc_p = EquationBC(inner(dot(i, nml) - in_p, dot(j, nml)) * ds(inlet_id) == 0, sln, inlet_id, V=Z_h.sub(3))
    #i_bv_bc_n = EquationBC(inner(dot(i, nml) - in_n, dot(j, nml)) * ds(outlet_id) == 0, sln, outlet_id, V=Z_h.sub(3))

    # Salt Flux BCs on the electrodes
    N_e_flux_bc = EquationBC(inner(dot(N_e - (0.5 * i), nml), dot(W_e, nml)) * (ds(inlet_id) + ds(outlet_id)) == 0, \
                             sln, [inlet_id, outlet_id], V=Z_h.sub(2))

    # Return all of the BCs
    #physical_bcs = [N_0_no_flux_bc, N_o_no_flux_bc, N_e_no_flux_bc, i_no_flux_bc, i_bv_bc_p, i_bv_bc_n, N_e_flux_bc]
    physical_bcs = [N_0_no_flux_bc, N_o_no_flux_bc, N_e_no_flux_bc, i_no_flux_bc, N_e_flux_bc]

    return physical_bcs + aux_bcs

# -------------------------- The Newton solver -------------------------------

def set_up_newton_solver(sln, tot_res, bcs, appctx={}, pre_function_callback=None):
    star_sp = {
            "ksp_type": "preonly",
            "ksp_convergence_test": "skip",
            "ksp_max_it": 1,
            "pc_type": "fieldsplit",
            "pc_fieldsplit_type": "additive",
            "fieldsplit": {
                "pc_type": "python",
                "pc_python_type": "firedrake.AssembledPC",
                "assembled_pc_type": "python",
                "assembled_pc_python_type": "firedrake.ASMStarPC",
                "assembled_pc_star": {
                    "backend": "tinyasm",
                    "construct_dim": 0,
                    },
                },
            }

    mass_sp = {
            "ksp_type": "preonly",
            "ksp_convergence_test": "skip",
            "ksp_max_it": 1,
            "pc_type": "python",
            "pc_python_type": __name__ + ".Mass",
            "aux_pc_type": "python",
            "aux_pc_python_type": "firedrake.AssembledPC",
            "aux_assembled": {
                "pc_type": "bjacobi",
                "sub_pc_type": "ilu",
                },
            }

    scale = 1
    AL_smoother_sp = {
            "mat_type": "matfree",
            "snes_monitor": None,
            "snes_converged_reason": None,
            "snes_view": ":snes_view.log",
            "snes_linesearch_type" : "l2",
            "snes_ksp_ew": None,
            "snes_ksp_ew_rtolmax": 1e-3,
            "ksp_type": "fgmres",
            "ksp_monitor": None,
            "ksp_converged_rate": None,
            "ksp_atol": 1e-8,
            "pc_type": "mg",
            "mg_coarse": {
                "ksp_type": "preonly",
                "ksp_max_it": 1,
                "pc_type": "fieldsplit",
                "pc_fieldsplit_type": "schur",
                "pc_fieldsplit_schur_fact_type": "full",
                "pc_fieldsplit_0_fields": "0,1,2,3,4,5,6,7,",
                "pc_fieldsplit_1_fields": "8,9,10",
                "fieldsplit_0": {
                    "ksp_type": "preonly",
                    "pc_type": "python",
                    "pc_python_type": "firedrake.AssembledPC",
                    "assembled_pc_type": "lu",
                    "assembled_pc_factor_mat_solver_type": "mumps",
                    },
                "fieldsplit_1": {
                    "ksp_type": "gmres",
                    "ksp_max_it": 3,
                    "ksp_convergence_test": "skip",
                    "pc_type": "none"
                    },
                },
            "mg_levels": {
                "ksp_type": "chebyshev",
                "ksp_chebyshev_esteig": ",".join(map(str, (1-3*scale/4, scale/4, scale/4, 1+scale/4))),
                "esteig_ksp_type": "gmres",
                "esteig_ksp_max_it": 30,
                "esteig_ksp_norm_type": "preconditioned",
                "esteig_ksp_convergence_test": "skip",
                "ksp_convergence_test": "skip",
                "ksp_max_it": 1,
                "pc_type": "fieldsplit",
                "pc_fieldsplit_type": "additive",
                "pc_fieldsplit_0_fields": "0,1,2,3",
                "pc_fieldsplit_1_fields": "4,5,6,7",
                "pc_fieldsplit_2_fields": "8,9,10",
                "fieldsplit_0": star_sp,
                "fieldsplit_1": mass_sp,
                "fieldsplit_2": {
                    "ksp_type": "gmres",
                    "ksp_convergence_test": "skip",
                    "ksp_max_it": 3,
                    "pc_type": "none"
                    },
                },
            }

    vertex_vanka_sp = {"mat_type": "matfree",
          "snes_monitor": None,
          "snes_converged_reason": None,
          "snes_view": ":snes_view.log",
          "snes_linesearch_type" : "l2",
          "snes_ksp_ew": None,
          "snes_ksp_ew_rtolmax": 1e-3,
          "ksp_monitor": None,
          "ksp_converged_reason": None,
          "ksp_converged_rate": None,
          "ksp_type": "fgmres",
          "pc_type": "mg",
          "mg_coarse": {
              "ksp_type": "preonly",
              "ksp_max_it": 1,
              "pc_type": "fieldsplit",
              "pc_fieldsplit_type": "schur",
              "pc_fieldsplit_schur_fact_type": "full",
              "pc_fieldsplit_0_fields": "0,1,2,3,4,5,6,7",
              "pc_fieldsplit_1_fields": "8,9,10",
              "fieldsplit_0": {
                  "ksp_type": "preonly",
                  "ksp_max_it": 1,
                  "pc_type": "python",
                  "pc_python_type": "firedrake.AssembledPC",
                  "assembled": {
                      "pc_type": "lu",
                      "pc_factor_mat_solver_type": "mumps",
                      },
                  },
              "fieldsplit_1": {
                  "ksp_type": "gmres",
                  "ksp_max_it": 3,
                  "ksp_convergence_test": "skip",
                  "pc_type": "none",
                  },
              },
          "mg_levels": {
              "ksp_type": "chebyshev",
              "ksp_chebyshev_esteig": ",".join(map(str, (1-3*scale/4, scale/4, scale/4, 1+scale/4))),
              "esteig_ksp_type": "gmres",
              "esteig_ksp_max_it": 30,
              "esteig_ksp_norm_type": "preconditioned",
              "esteig_ksp_convergence_test": "skip",
              "ksp_max_it": 1,
              "ksp_convergence_test": "skip",
              "pc_type": "fieldsplit",
              "pc_fieldsplit_type": "additive",
              "pc_fieldsplit_0_fields": "0,1,2,3,4,5,6,7,",
              "pc_fieldsplit_1_fields": "8,9,10",
              "fieldsplit_0": {
                  "ksp_type": "preonly",
                  "ksp_max_it": 1,
                  "pc_type": "python",
                  "pc_python_type": "firedrake.AssembledPC",
                  "assembled_pc_type": "python",
                  "assembled_pc_python_type": "firedrake.ASMVankaPC",
                  "assembled_pc_vanka": {
                      "backend": "tinyasm",
                      "construct_dim": 0,
                      },
                  },
              "fieldsplit_1": {
                  "ksp_type": "gmres",
                  "ksp_max_it": 3,
                  "ksp_convergence_test": "skip",
                  "pc_type": "none",
                  },
              },
          }

    if pc == "AL_smoother":
        sp = AL_smoother_sp
    if pc == "vanka":
        sp = vertex_vanka_sp

    # Define the nonlinear problem and solver
    newton_problem = NonlinearVariationalProblem(tot_res, sln, bcs=bcs)
    newton_solver = NonlinearVariationalSolver(newton_problem, solver_parameters=sp, appctx=appctx, pre_function_callback=pre_function_callback)
    return newton_solver

# ------------------------ Set up the initial guess ---------------------------

# Start with a uniform mixture, zero fluxes and pressure
def set_up_initial_guess(sln):

    N_0, N_o, N_e, i, ln_y_0, ln_y_o, ln_y_e, phi, l_0, l_o, l_e = sln.subfunctions

    l_0.interpolate(ln(y_0_mean))
    l_o.interpolate(ln(1 - y_0_mean - (sc * y_e_mean)))
    l_e.interpolate(ln(y_e_mean))

sln = Function(Z_h)
set_up_initial_guess(sln)

# -------------------------- Set up the problem -------------------------------

tot_res = set_up_residual_form(sln)

def AL(sln, tot_res):
    appctx = {}
    pre_function_callback = None

    # Trial and test functions
    N_0, N_o, N_e, i, ln_y_0, ln_y_o, ln_y_e, phi, l_0, l_o, l_e = split(sln)
    W_0, W_o, W_e, j, x_0, x_o, x_e, psi, t_0, t_o, t_e = TestFunctions(Z_h)

    # Recover the mole fractions from their logarithms (the "chemical potentials")
    y_0 = exp(ln_y_0 + l_0)
    y_o = exp(ln_y_o + l_o)
    y_e = exp(ln_y_e + l_e)

    # Normalized component fractions
    y_0_nm = y_0 / (y_0 + y_o + (sc * y_e))
    y_o_nm = y_o / (y_0 + y_o + (sc * y_e))
    y_e_nm = y_e / (y_0 + y_o + (sc * y_e))

    # Form the OSM matrices using the continuous, normalized salt molar fraction
    X = mat_X(y_0_nm, y_e_nm, 0)
    M_OSM = mat_M(y_0_nm, y_e_nm, 0)

    Ns = [N_0, N_o, N_e, i / z_norm]        # List of the "flux" trial functions
    Ks = [W_0, W_o, W_e, j]                 # List of the "flux" test functions

    ys = [ln_y_0, ln_y_o, ln_y_e, phi * Phi_ref / (RT / F)]      # List of the "component" trial functions
    xs = [x_0, x_o, x_e, psi]                           # List of the "component" test functions

    # approximate Schur complement
    class Mass(AuxiliaryOperatorPC):
        def form(self, pc, xs, ys_dim):
            FS = ys_dim.function_space()
            appctx = self.get_appctx(pc)
            AL_param = appctx["AL_param"]
            a = sum(inner(X[i,i] * ys_dim[i] / AL_param[i], xs[i]) * dx for i in range(3))
            a += inner(X[3,3] * ys_dim[3] * Phi_ref / (RT / F) / AL_param[3], xs[3]) * dx  # provide correct nondimensionalisation
            bcs = [FixAtPointBC(FS.sub(0), Constant(0.0), aux_point),
                   FixAtPointBC(FS.sub(1), Constant(0.0), aux_point),
                   FixAtPointBC(FS.sub(2), Constant(0.0), aux_point),]
            return (a, bcs)

    # defining pre function callback for NLVS
    AL_param = Constant([1,1,1,1])
    appctx["AL_param"] = AL_param
    def update_AL_params(current_solution):
        # finding correct mesh in hierarchy
        mesh = Z_h.mesh()
        mh,level = firedrake.mg.utils.get_level(mesh)
        for m in mh:
            Zcur = Z_h.reconstruct(mesh=m)
            if Zcur.dim() == current_solution.getSize():
                break

        # copying current solution vector into function
        cursol = Function(Zcur)
        with cursol.dat.vec_wo as v:
            current_solution.copy(v)

        # interpolating current M_gamma
        N_0_, N_o_, N_e_, i_, ln_y_0_, ln_y_o_, ln_y_e_, phi_, l_0_, l_o_, l_e_ = split(sln)

        y_0_ = exp(ln_y_0_ + l_0_)
        y_o_ = exp(ln_y_o_ + l_o_)
        y_e_ = exp(ln_y_e_ + l_e_)

        y_0_nm_ = y_0_ / (y_0_ + y_o_ + (sc * y_e_))
        y_o_nm_ = y_o_ / (y_0_ + y_o_ + (sc * y_e_))
        y_e_nm_ = y_e_ / (y_0_ + y_o_ + (sc * y_e_))

        M_OSM = mat_M(y_0_nm_, y_e_nm_, 0)

        rho_ND_ = rho(y_0_nm_, y_e_nm_) / rho_ref
        c_T_ND_ = rho_ND_ / ((MM_Z_vec[0] * y_0_nm_) + (MM_Z_vec[1] * y_o_nm_) + (MM_Z_vec[2] * y_e_nm_))
        c_0_ND_ = c_T_ND_ * y_0_nm_
        c_o_ND_ = c_T_ND_ * y_o_nm_
        c_0o_ND_ = c_0_ND_ + c_o_ND_

        M_gamma = M_OSM + gamma/c_0o_ND_**2 * as_matrix([[1,1,0,0],[1,1,0,0],[0,0,0,0],[0,0,0,0]])
        shape = M_gamma.ufl_shape
        Q = TensorFunctionSpace(Z_h.mesh().unique(), "DG", degree=k, shape=shape)
        q = Function(Q).interpolate(M_gamma)

        # finding min and max values of M_gamma
        M_gamma_max = []
        M_gamma_min = []
        M_gamma_avg = []
        for i in range(np.prod(shape)):
            with q.dat.vec as qvec:
                qmax = qvec.strideMax(i)[1]
                qmin = qvec.strideMin(i)[1]
                qavg = qvec.strideSum(i)/(qvec.getSize()/np.prod(shape))
            M_gamma_max.append(qmax)
            M_gamma_min.append(qmin)
            M_gamma_avg.append(qavg)
        M_gamma_max = np.reshape(M_gamma_max, shape)
        M_gamma_min = np.reshape(M_gamma_min, shape)
        M_gamma_avg = np.reshape(M_gamma_avg, shape)

        def signif(x, p):  # utility function for printing min and max values of M_gamma
            x = np.asarray(x)
            x_positive = np.where(np.isfinite(x) & (x != 0), np.abs(x), 10**(p-1))
            mags = 10 ** (p - 1 - np.floor(np.log10(x_positive)))
            return np.round(x * mags) / mags

        # printing min and max values of M_gamma
        Print(f"Max value of entries of M_gamma currently are \n {signif(M_gamma_max, 3)}")
        Print(f"Min value of entries of M_gamma currently are \n {signif(M_gamma_min, 3)}")
        Print(f"Avg value of entries of M_gamma currently are \n {signif(M_gamma_avg, 3)}")

        #AL_param.assign(0.1*np.diag(M_gamma_avg))
        AL_param.assign(0.025*np.max(np.abs(np.array(M_gamma_avg)), axis=1))

    # augmented Lagrangian term
    tot_res += sum(AL_param[i] * inner(div(Ns[i]), div(Ks[i])) * dx for i in range(4))
    pre_function_callback = update_AL_params

    return tot_res, Mass, pre_function_callback, appctx

if pc != "vanka":
    tot_res, Mass, pre_function_callback, appctx = AL(sln, tot_res)

bcs = set_up_bcs(sln)

if pc != "vanka":
    newton_solver = set_up_newton_solver(sln, tot_res, bcs, appctx, pre_function_callback)
else:
    newton_solver = set_up_newton_solver(sln, tot_res, bcs)

# ------------------ Function to process a continuation step ------------------
F_h = FunctionSpace(mesh, "DG", k + 2)

def process_step():

    sln_copy = sln.copy(deepcopy=True)
    N_0, N_o, N_e, i, ln_y_0, ln_y_o, ln_y_e, phi, l_0, l_o, l_e = sln_copy.subfunctions

    ln_y_0 += Constant(l_0)
    ln_y_o += Constant(l_o)
    ln_y_e += Constant(l_e)

    y_0 = exp(ln_y_0)
    y_o = exp(ln_y_o)
    y_e = exp(ln_y_e)

    cfs_err = Function(U_h_1)
    cfs_err.interpolate(y_0 + y_o + (sc * y_e) - 1.0)

    y_0_nm = y_0 / (y_0 + y_o + (sc * y_e))
    y_o_nm = y_o / (y_0 + y_o + (sc * y_e))
    y_e_nm = y_e / (y_0 + y_o + (sc * y_e))

    rho_ND = rho(y_0_nm, y_e_nm) / rho_ref
    c_T_ND = rho_ND / ((MM_Z_vec[0] * y_0_nm) + (MM_Z_vec[1] * y_o_nm) + (MM_Z_vec[2] * y_e_nm))
    c_0_ND = c_T_ND * y_0_nm
    c_o_ND = c_T_ND * y_o_nm
    c_0o_ND = c_0_ND + c_o_ND

    solvent_mole_avg_velocity = (N_0 + N_o) / c_0o_ND

    solvent_mole_avg_velocity_err_norm = np.sqrt(assemble(inner(solvent_mole_avg_velocity, solvent_mole_avg_velocity) * dx))
    cfs_err_norm = np.sqrt(assemble(inner(y_0 + y_o + (sc * y_e) - 1.0, y_0 + y_o + (sc * y_e) - 1.0) * dx))

    PETSc.Sys.Print("Solvent velocity error %.2e, component fraction error %.2e" % (solvent_mole_avg_velocity_err_norm, cfs_err_norm))

    # ---------------- Output the results for visualisation -------------------
    if args.plot:
        rho_ = Function(F_h)
        eta_ = Function(F_h)

        rho_.interpolate(rho(y_0_nm, y_e_nm))

        N_0.rename("N0")
        N_o.rename("No")
        N_e.rename("Ne")
        i.rename("i")
        ln_y_0.rename("ln_y0")
        ln_y_o.rename("ln_yo")
        ln_y_e.rename("ln_ye")
        phi.rename("phi")
        cfs_err.rename("cfserror")
        rho_.rename("rho")
        eta_.rename("eta")

        N_0_physical = N_0.copy(deepcopy=True)
        N_o_physical = N_o.copy(deepcopy=True)
        N_e_physical = N_e.copy(deepcopy=True)
        i_physical = i.copy(deepcopy=True)
        phi_physical = phi.copy(deepcopy=True)

        N_0_physical *= N_ref
        N_o_physical *= N_ref
        N_e_physical *= N_ref
        i_physical *= i_ref
        phi_physical *= Phi_ref

        N_0_physical.rename("physicalN0")
        N_o_physical.rename("physicalNo")
        N_e_physical.rename("physicalNe")
        i_physical.rename("physicali")
        phi_physical.rename("physicalphi")

        y_0_out = Function(U_h_1, name="y0").interpolate(y_0)
        y_o_out = Function(U_h_1, name="yo").interpolate(y_o)
        y_e_out = Function(U_h_1, name="ye").interpolate(y_e)

        outfile.write(N_0, N_o, N_e, i, ln_y_0, ln_y_o, ln_y_e, y_0_out, y_o_out, y_e_out, phi, cfs_err,
                    N_0_physical, N_o_physical, N_e_physical, i_physical, phi_physical, rho_, eta_)

# ------------------------------ The steady solve -----------------------------

PETSc.Sys.Print(f"Doing the Newton solve")
t0 = MPI.Wtime()
newton_solver.solve()
t1 = MPI.Wtime()

nonlin_its = newton_solver.snes.getIterationNumber()
tot_lin_its = newton_solver.snes.getLinearSolveIterations()
solve_time = round(t1 - t0, ndigits=2)

process_step()

Print(f"Number of Newton steps: {nonlin_its}")
Print(f"Total number of GMRES iterations: {tot_lin_its}")
Print(f"Average number of GMRES iterations per Newton iteration: {np.round(tot_lin_its/nonlin_its, decimals=2)}")
Print(f"Solve time: {solve_time}")
