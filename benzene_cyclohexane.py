# Run using, e.g.: mpiexec -n 16 python3 benzene_cyclohexane.py --levels 2 --degree 2 | tee solve.log

from firedrake import *
from firedrake.petsc import PETSc
import firedrake.utils as firedrake_utils
from pyop2.mpi import MPI
import argparse
import numpy as np
import netgen
from netgen.occ import *
from ngsPETSc import NetgenHierarchy
from netgen.geom2d import SplineGeometry
import functools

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


# parsing command-line arguments
parser = argparse.ArgumentParser(
   description="""Solve the gas separation chamber test problem.""",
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

degree = args.degree
gamma = Constant(args.gamma)
pc = args.pc
ncomp = 2

dx = dx(degree=2*degree+4)
ds = ds(degree=2*degree+4)

# Generic constants
RT = Constant(8.314 * 298.15)               # Ideal gas constant times temperature, J / mol
eta = Constant(6e-4)                        # Shear viscosity, Pa s
zeta = Constant(1e-7)                       # Bulk viscosity, Pa s
D_sm = Constant(2.1e-9)                     # Stefan--Maxwell diffusivity, m^2 / s
L_ref = Constant(2e-3)                      # Reference length, m

# Constants for the pure species
M_1 = Constant(0.078)                   # Molar mass of Benzene, kg / mol
M_2 = Constant(0.084)                   # Molar mass of Cyclohexane, kg / mol

rho_pure_1 = Constant(876)              # Density of pure Benzene, kg / m^3
rho_pure_2 = Constant(773)              # Density of pure Cyclohexane, kg / m^3

c_pure_1 = rho_pure_1 / M_1     # Concentration of pure Benzene, mol / m^3
c_pure_2 = rho_pure_2 / M_2     # Concentration of pure Cyclohexane, mol / m^3

# Constants for the equimolar mixture
c_equi_tot = (c_pure_1 * c_pure_2) / ((0.5 * c_pure_2) + (0.5 * c_pure_1))      # Total equimolar concentration, mol / m^3

c_equi_1 = 0.5 * c_equi_tot                     # Equimolar concentration of Benzene, mol / m^3
c_equi_2 = 0.5 * c_equi_tot                     # Equimolar concentration of Cyclohexane, mol / m^3

rho_equi = (M_1 * c_equi_1) + (M_2 * c_equi_2)  # Equimolar density, kg / m^3

# Reference density and related constants
rho_ref = rho_equi                              # Reference density, kg / m^3
c_ref = c_equi_tot                              # Reference concentration, mol / m^3
M_ref = rho_ref / c_ref                         # Reference molar mass, kg / mol

# Reference convective velocities
lam_cont = Constant(1.0)                        # Continuation parameter used when applying Newton's method, dimensionless
v_ref_1 = lam_cont * Constant(1e-6)             # Reference inflow velocity of Benzene, m / s
v_ref_2 = (c_pure_1 / c_pure_2) * v_ref_1       # Reference inflow velocity of Cyclohexane, m / s
v_ref = 0.5 * (v_ref_1 + v_ref_2)               # Reference velocity, m / s

J_ref = M_ref*c_ref*v_ref

# Derived quantities
v_sm_ref = D_sm / L_ref                 # Reference diffusion velocity, m / s
p_ref = eta * v_ref / L_ref             # Reference pressure, Pa

dim = 3                                 # Spatial dimension, dimensionless
lame_ND = (zeta / eta) - (2.0 / dim)    # Non-dimensionalized Lame parameter, dimensionless

Pe = v_ref / v_sm_ref                   # Peclet number, dimensionless
Me = p_ref / (RT * c_ref)               # Pressure diffusion number, dimensionless

Me_1 = p_ref / (RT * c_pure_1)          # Non-dimensionalized partial molar volume of Benzene, dimensionless
Me_2 = p_ref / (RT * c_pure_2)          # Non-dimensionalized partial molar volume of Cyclohexane, dimensionless

M_1_ND = M_1 / M_ref                    # Non-dimensionalized molar mass of Benzene, dimensionless
M_2_ND = M_2 / M_ref                    # Non-dimensionalized molar mass of Cyclohexane, dimensionless

# Margules model parameters
A_12 = Constant(0.4498)                 # Dimensionless
A_21 = Constant(0.4952)                 # Dimensionless

# creating mesh
Print(f"Loading base mesh...")
if COMM_WORLD.rank == 0:
    Cy1 = Cylinder(Pnt(-0.5, 0.25, 0.0), X, r=0.25, h=0.5)
    Cy1.faces.Min(X).bc("inlet_1")
    Cy2 = Cylinder(Pnt(1.0, -0.9 / np.sqrt(2), 0.9 / np.sqrt(2)), (-Y + Z), r=0.25, h=0.6)
    Cy2.faces.Min(Y).bc("inlet_2")
    Cy3 = Cylinder(Pnt(0.0, 0.0, 0.0), X, r=1.0, h=2.5)
    Cn4 = Cone(gp_Ax2(Pnt(2.5, 0.0, 0.0), X), r1=1.0, r2=0.25, h=1.0, angle=2*np.pi)
    Cy5 = Cylinder(Pnt(3.5, 0.0, 0.0), X, r=0.25, h=2.0)
    Cy5.faces.Max(X).bc("outlet")

    body = Cy1 + Cy2 + Cy3 + Cn4 + Cy5
    body = body.MakeFillet(((body.edges[-0.1 < X])[X < 2.4])[-0.8 < Y], 0.2)
    body = body.MakeFillet((body.edges[2.4 < X])[X < 3.6], 0.75)
    body.faces.maxh = 10  # 0.1125

    geo = OCCGeometry(body)
    ngmesh = geo.GenerateMesh(maxh=10)  # 0.25)

    inlet_1_ids = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(dim=2)) if name == "inlet_1"]
    inlet_2_ids = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(dim=2)) if name == "inlet_2"]
    outlet_ids = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(dim=2)) if name == "outlet"]
    walls_ids = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(dim=2)) if name in ["default", "fillet"]]

    aux_pt_mesh = [5.5, np.inf, np.inf]
    for p in ngmesh.Points():
        if abs(p[0] - 5.5) < 1e-12:
            if (p[1] - 0.0)**2 + (p[2] - 0.0)**2 < (aux_pt_mesh[1] - 0.0)**2 + (aux_pt_mesh[2] - 0.0)**2:
                aux_pt_mesh[0] = p[0]
                aux_pt_mesh[1] = p[1]
                aux_pt_mesh[2] = p[2]
else:
    ngmesh = netgen.libngpy._meshing.Mesh(3)
    inlet_1_ids = None
    inlet_2_ids = None
    outlet_ids = None
    walls_ids = None
    aux_pt_mesh = None

distribution_parameters = {"partition": True,
                       "overlap_type": (DistributedMeshOverlapType.VERTEX, 2)}
mesh = Mesh(ngmesh, distribution_parameters=distribution_parameters)

Print(f"Creating mesh hierarchy...")
mesh_hierarchy = MeshHierarchy(mesh, args.levels - 1, distribution_parameters=distribution_parameters)
#mesh_hierarchy = NetgenHierarchy(ngmesh, args.levels - 1, flags={"degree": 5}, distribution_parameters=distribution_parameters)
mesh = mesh_hierarchy[-1]

inlet_1_ids = COMM_WORLD.bcast(inlet_1_ids, root=0)
inlet_2_ids = COMM_WORLD.bcast(inlet_2_ids, root=0)
outlet_ids = COMM_WORLD.bcast(outlet_ids, root=0)
walls_ids = COMM_WORLD.bcast(walls_ids, root=0)

aux_pt_mesh = COMM_WORLD.bcast(aux_pt_mesh, root=0)
aux_point = Constant(aux_pt_mesh)

inlet_1_id = inlet_1_ids[0]
inlet_2_id = inlet_2_ids[0]
outlet_id = outlet_ids[0]

x_sc, y_sc, z_sc = SpatialCoordinate(mesh)
normal = FacetNormal(mesh)
volume = assemble(Constant(1.0)*dx(mesh))

# Inflow and outflow data
_p = as_vector([1.0, -0.9 / np.sqrt(2), 0.9 / np.sqrt(2)])
_n = as_vector([0, -1.0 / np.sqrt(2), 1.0 / np.sqrt(2)])

_x = as_vector([x_sc, y_sc, z_sc])
_dist_sq = dot((_x - _p) - (dot(_x - _p, _n) * _n), (_x - _p) - (dot(_x - _p, _n) * _n))

J_1_inflow_bc_func = -M_1_ND * (((y_sc - 0.25) / 0.25)**2 + ((z_sc - 0.0) / 0.25)**2 - 1.0) * (v_ref_1 / v_ref) * (c_pure_1 / c_ref) * as_vector([1.0, 0.0, 0.0])
J_2_inflow_bc_func = -M_2_ND * ((_dist_sq / (0.25**2)) - 1.0) * (v_ref_2 / v_ref) * (c_pure_2 / c_ref) * as_vector([0.0, 1.0 / np.sqrt(2), -1.0 / np.sqrt(2)])
rho_v_inflow_1_bc_func = J_1_inflow_bc_func
rho_v_inflow_2_bc_func = J_2_inflow_bc_func

T_1 = Constant(1.0)     # To exactly satisfy the compatibility condition at the discrete level
T_2 = Constant(1.0)     # To exactly satisfy the compatibility condition at the discrete level

J_1_outflow_bc_func = -M_1_ND * (((y_sc - 0.0) / 0.25)**2 + ((z_sc - 0.0) / 0.25)**2 - 1.0) * (v_ref_1 / v_ref) * (c_pure_1 / c_ref) * as_vector([1.0, 0.0, 0.0]) * T_1
J_2_outflow_bc_func = -M_2_ND * (((y_sc - 0.0) / 0.25)**2 + ((z_sc - 0.0) / 0.25)**2 - 1.0) * (v_ref_2 / v_ref) * (c_pure_2 / c_ref) * as_vector([1.0, 0.0, 0.0]) * T_2
rho_v_outflow_bc_func = J_1_outflow_bc_func + J_2_outflow_bc_func

# Defining Stokes problem
Print(f"Creating Stokes problem")
cell = mesh.ufl_cell()
e_velocity = FiniteElement("CG", cell=cell, degree=degree)
e_pressure = FiniteElement("CG", cell=cell, degree=degree-1)
V_velocity = VectorFunctionSpace(mesh, e_velocity, dim=dim)
W_pressure = FunctionSpace(mesh, e_pressure)
Z_stokes = V_velocity*W_pressure
Print(f"Degrees of freedom Stokes problem: {Z_stokes.dim()}")

v, p = TrialFunctions(Z_stokes)
u, q = TestFunctions(Z_stokes)

A_visc = 2.0 * inner(sym(grad(v)), sym(grad(u))) * dx
A_visc += lame_ND * inner(div(v), div(u)) * dx
B_blf = - inner(p, div(u)) * dx
BT_blf = - inner(q, div(v)) * dx

a_stokes = A_visc + B_blf + BT_blf
l_stokes = 0

bcs_stokes = [DirichletBC(Z_stokes.sub(0), J_1_inflow_bc_func, inlet_1_id),
              DirichletBC(Z_stokes.sub(0), J_2_inflow_bc_func, inlet_2_id),
              DirichletBC(Z_stokes.sub(0), J_1_outflow_bc_func + J_2_outflow_bc_func, outlet_id),
              DirichletBC(Z_stokes.sub(0), 0, walls_ids),
              FixAtPointBC(Z_stokes.sub(1), 0, aux_point),]

lu_sp = {
        "ksp_type": "preonly",
        "ksp_convergence_test": "skip",
        "ksp_max_it": 1,
        "pc_type": "python",
        "pc_python_type": "firedrake.AssembledPC",
        "assembled": {
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            },
        }

stokes_sp = {
        "mat_type": "matfree",
        "ksp_type": "gmres",
        "ksp_monitor": None,
        "snes_monitor": None,
        "ksp_converged_rate": None,
        "pc_type": "mg",
        "mg_coarse": lu_sp,
        "mg_levels": {
            "ksp_type": "chebyshev",
            "esteig_ksp_max_it": 30,
            "ksp_convergence_test": "skip",
            "ksp_max_it": 2,
            "pc_type": "python",
            "pc_python_type": "firedrake.AssembledPC",
            "assembled_pc_type": "python",
            "assembled_pc_python_type": "firedrake.ASMVankaPC",
            "assembled_pc_vanka": {
                "backend": "tinyasm",
                "construct_dim": 0,
                "exclude_subspaces": "1",
                },
            },
        }

sol_stokes = Function(Z_stokes)
LVP_stokes = LinearVariationalProblem(a_stokes, l_stokes, sol_stokes, bcs=bcs_stokes)
LVS_stokes = LinearVariationalSolver(LVP_stokes, solver_parameters=stokes_sp)

JT, p = sol_stokes.subfunctions

# defining discretisation OSM
Print(f"Creating function space...")
e1 = FiniteElement("RT", cell=cell, degree=degree)
e2 = FiniteElement("DG", cell=cell, degree=degree-1)
e3 = FiniteElement("CG", cell=cell, degree=degree-1)
e = MixedElement(e1, e1, e2, e2, e2, e2, e3)
V = FunctionSpace(mesh, e)
W = FunctionSpace(mesh, "R", 0)
Z = V
for j in range(ncomp):
    Z *= W

ndofs = Z.dim()
ndofs_coarse = Z.reconstruct(mesh=mesh_hierarchy[0]).dim()
nranks = COMM_WORLD.size
Print(f"Number of cores: {nranks}")
Print(f"Degrees of freedom (fine): {ndofs}")
Print(f"Degrees of freedom (coarse): {ndofs_coarse}")
Print(f"Degrees of freedom per core (fine): {int(ndofs/nranks)}")
Print(f"Degrees of freedom per core (coarse): {int(ndofs_coarse/nranks)} ")

sln = Function(Z)
mm_1, mm_2, mu_aux_1, mu_aux_2, x_1, x_2, rho_inv, lambda_1, lambda_2 = split(sln)
mu_1 = mu_aux_1 + lambda_1
mu_2 = mu_aux_2 + lambda_2
u_1, u_2, w_1, w_2, y_1, y_2, r, s_1, s_2 = TestFunctions(Z)

# bulk velocity
v = JT * rho_inv

# Volumetric equation of state, assuming constant partial molar volumes
def conc_relation(x_1, x_2):

    x_1_nm = x_1 / (x_1 + x_2)  # normalisation
    x_2_nm = x_2 / (x_1 + x_2)  # normalisation

    c_tot = 1.0 / ((x_1_nm * (c_ref / c_pure_1)) + (x_2_nm * (c_ref / c_pure_2)))
    c_1 = x_1_nm * c_tot
    c_2 = x_2_nm * c_tot

    return (c_tot, c_1, c_2)

c_tot, c_1, c_2 = conc_relation(x_1, x_2)

# The augmented Onsager transport matrix terms
A_osm = Pe * (1.0 / c_tot) * ((c_2 / (M_1_ND * M_1_ND * c_1)) * inner(mm_1, u_1) \
        + (c_1 / (M_2_ND * M_2_ND * c_2)) * inner(mm_2, u_2) \
        - (1.0 / (M_1_ND * M_2_ND)) * (inner(mm_1, u_2) + inner(mm_2, u_1))) * dx
A_osm += Pe * gamma * inner(v - (rho_inv * (mm_1 + mm_2)), - (rho_inv * (u_1 + u_2))) * dx

# The diffusion driving force terms and Stokes pressure term
B_blf = ((Me * inner(p, div(rho_inv * (u_1 + u_2))))) * dx
B_blf -= ((1.0 / M_1_ND) * inner(mu_1, div(u_1)) + (1.0 / M_2_ND) * inner(mu_2, div(u_2))) * dx

# The continuity equation terms
BT_blf = -((1.0 / M_1_ND) * inner(w_1, div(mm_1)) + (1.0 / M_2_ND) * inner(w_2, div(mm_2))) * dx

# The total residual
tot_res = A_osm + B_blf + BT_blf

# The thermodynamic constitutive relation and density reciprocal terms
def mu_relation(x_1, x_2, p):  # Margules model for chemical potentials, assuming constant partial molar volumes
    mu_1 = (Me_1 * p) + ln(x_1) \
           + (x_2 ** 2) * (A_12 + (2.0 * (A_21 - A_12) * x_1))
    mu_2 = (Me_2 * p) + ln(x_2) \
           + (x_1 ** 2) * (A_21 + (2.0 * (A_12 - A_21) * x_2))

    return (mu_1, mu_2)
mu_1_cr, mu_2_cr = mu_relation(x_1, x_2, p)
tot_res += (inner(mu_1 - mu_1_cr, y_1) + inner(mu_2 - mu_2_cr, y_2)) * dx

tot_res += inner(1.0 / rho_inv, r) * dx
tot_res -= inner((M_1_ND * c_1) + (M_2_ND * c_2), r) * dx

# Constraints
tot_res += inner(x_1 + x_2 - 1, s_1) * dx
tot_res += inner(M_1_ND * c_1 - M_2_ND * c_2, s_2) * ds(outlet_id)

Print("Building nonlinear variational problem...")
appctx = {}
pre_function_callback = None

if pc != "vanka":
    def get_M_gamma_tilde(x_1, x_2, rho_inv):  # utility function for constructing M_gamma_tilde
        c_tot, c_1, c_2 = conc_relation(x_1, x_2)

        M_tilde = Pe * (1.0 / c_tot) * as_matrix([[c_2 / (M_1_ND * M_1_ND * c_1),
                                                         - (1.0 / (M_1_ND * M_2_ND))],
                                                        [- (1.0 / (M_1_ND * M_2_ND)),
                                                         c_1 / (M_2_ND * M_2_ND * c_2)]])
        M_gamma_tilde = M_tilde + Pe * gamma * rho_inv**2 * as_matrix([[1,1], [1,1]])

        return M_gamma_tilde

    # approximate Schur complement
    class Mass(AuxiliaryOperatorPC):
        def form(self, pc, w, mu_aux):
            FS = mu_aux.function_space()
            appctx = self.get_appctx(pc)
            AL_param = appctx["AL_param"]
            a = -sum(inner(mu_aux[i]/AL_param[i], w[i]) * dx for i in range(ncomp))
            bcs = [FixAtPointBC(FS.sub(0), Constant(0.0), aux_point),
                   FixAtPointBC(FS.sub(1), Constant(0.0), aux_point)]
            return (a, bcs)

    # defining pre function callback for NLVS
    AL_param = Constant(np.zeros((ncomp,)))
    appctx["AL_param"] = AL_param
    def update_AL_params(current_solution):
        # finding correct mesh in hierarchy
        mesh = Z.mesh()
        mh,level = firedrake.mg.utils.get_level(mesh)
        for m in mh:
            Zcur = Z.reconstruct(mesh=m)
            if Zcur.dim() == current_solution.getSize():
                break

        # copying current solution vector into function
        cursol = Function(Zcur)
        with cursol.dat.vec_wo as v:
            current_solution.copy(v)

        # interpolating current M_gamma_tilde
        (mm_1_, mm_2_, mu_aux_1_, mu_aux_2_, x_1_, x_2_, rho_inv_, lambda_1_, lambda_2_) = split(cursol)
        M_gamma_tilde = get_M_gamma_tilde(x_1_, x_2_, rho_inv_)
        shape = M_gamma_tilde.ufl_shape
        Q = TensorFunctionSpace(Z.mesh().unique(), "DG", degree=degree, shape=shape)
        q = Function(Q).interpolate(M_gamma_tilde)

        # finding min and max values of M_gamma_tilde
        M_gamma_tilde_max = []
        M_gamma_tilde_min = []
        M_gamma_tilde_avg = []
        for i in range(np.prod(shape)):
            with q.dat.vec as qvec:
                qmax = qvec.strideMax(i)[1]
                qmin = qvec.strideMin(i)[1]
                qavg = qvec.strideSum(i)/(qvec.getSize()/np.prod(shape))
            M_gamma_tilde_max.append(qmax)
            M_gamma_tilde_min.append(qmin)
            M_gamma_tilde_avg.append(qavg)
        M_gamma_tilde_max = np.reshape(M_gamma_tilde_max, shape)
        M_gamma_tilde_min = np.reshape(M_gamma_tilde_min, shape)
        M_gamma_tilde_avg = np.reshape(M_gamma_tilde_avg, shape)

        def signif(x, p):  # utility function for printing min and max values of M_gamma_tilde
            x = np.asarray(x)
            x_positive = np.where(np.isfinite(x) & (x != 0), np.abs(x), 10**(p-1))
            mags = 10 ** (p - 1 - np.floor(np.log10(x_positive)))
            return np.round(x * mags) / mags

        # printing min and max values of M_gamma_tilde
        Print(f"Max value of entries of M_gamma_tilde currently are \n {signif(M_gamma_tilde_max, 3)}")
        Print(f"Min value of entries of M_gamma_tilde currently are \n {signif(M_gamma_tilde_min, 3)}")
        Print(f"Avg value of entries of M_gamma_tilde currently are \n {signif(M_gamma_tilde_avg, 3)}")

        AL_param.assign(0.01*np.diag(M_gamma_tilde_avg))

    # augmented Lagrangian term
    tot_res += AL_param[0] * inner(div(mm_1) / M_1_ND, div(u_1) / M_1_ND) * dx
    tot_res += AL_param[1] * inner(div(mm_2) / M_2_ND, div(u_2) / M_2_ND) * dx
    pre_function_callback = update_AL_params

# The boundary conditions on the fluxes
flux_bcs = [DirichletBC(Z.sub(0), J_1_inflow_bc_func, inlet_1_id),
            DirichletBC(Z.sub(0), J_1_outflow_bc_func, outlet_id),
            DirichletBC(Z.sub(0), as_vector([0.0, 0.0, 0.0]), inlet_2_id),
            DirichletBC(Z.sub(0), as_vector([0.0, 0.0, 0.0]), walls_ids),
            DirichletBC(Z.sub(1), J_2_inflow_bc_func, inlet_2_id),
            DirichletBC(Z.sub(1), J_2_outflow_bc_func, outlet_id),
            DirichletBC(Z.sub(1), as_vector([0.0, 0.0, 0.0]), inlet_1_id),
            DirichletBC(Z.sub(1), as_vector([0.0, 0.0, 0.0]), walls_ids),
            ]

# Modify T_1 and T_2 to exactly satisfy the compatibility condition at the discrete level
cc_aux_func = Function(Z)
for bc in flux_bcs[0:8]:
    bc.apply(cc_aux_func)

J_aux_1 = cc_aux_func.subfunctions[0]
J_aux_2 = cc_aux_func.subfunctions[1]

nml = FacetNormal(mesh)
T_1.assign(-assemble(inner(J_aux_1, nml) * ds(inlet_1_id)) / assemble(inner(J_aux_1, nml) * ds(outlet_id)))
T_2.assign(-assemble(inner(J_aux_2, nml) * ds(inlet_2_id)) / assemble(inner(J_aux_2, nml) * ds(outlet_id)))

PETSc.Sys.Print(f"Compatibility condition on fluxes - T_1 is: {float(T_1)}", flush=True)
PETSc.Sys.Print(f"Compatibility condition on fluxes - T_2 is: {float(T_2)}", flush=True)

# The auxiliary constraints on the chemical potentials and pressure
aux_point_bcs = [FixAtPointBC(Z.sub(2), Constant(0.0), aux_point),
                 FixAtPointBC(Z.sub(3), Constant(0.0), aux_point)]

bcs = flux_bcs + aux_point_bcs

NLVP = NonlinearVariationalProblem(tot_res, sln, bcs=bcs)

# solving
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
        "aux_assembled_pc_type": "bjacobi",
        "aux_assembled_sub_pc_type": "ilu",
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
        "pc_type": "mg",
        "mg_coarse": {
            "ksp_type": "preonly",
            "ksp_max_it": 1,
            "pc_type": "fieldsplit",
            "pc_fieldsplit_type": "schur",
            "pc_fieldsplit_schur_fact_type": "full",
            "pc_fieldsplit_0_fields": "0,1,2,3,4,5,6",
            "pc_fieldsplit_1_fields": "7,8",
            "fieldsplit_0": lu_sp,
            "fieldsplit_1": {
                "ksp_type": "gmres",
                "ksp_convergence_test": "skip",
                "ksp_max_it": ncomp,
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
            "pc_fieldsplit_0_fields": "0,1",
            "pc_fieldsplit_1_fields": "2,3",
            "pc_fieldsplit_2_fields": "4,5",
            "pc_fieldsplit_3_fields": "6",
            "pc_fieldsplit_4_fields": "7,8",
            "fieldsplit_0": star_sp,
            "fieldsplit_1": mass_sp,
            "fieldsplit_2": {  # cell star is equivalent to direct solve
               "ksp_type": "preonly",
               "ksp_max_it": 1,
               "pc_type": "python",
               "pc_python_type": "firedrake.AssembledPC",
               "assembled": {
                   "ksp_type": "preonly",
                   "ksp_max_it": 1,
                   "pc_type": "python",
                   "pc_python_type": "firedrake.ASMStarPC",
                   "pc_star": {
                       "backend": "tinyasm",
                       "construct_dim": 3,
                       },
                   },
               },
            "fieldsplit_3": {  # after linearisation it is a weighted CG mass matrix
               "ksp_type": "chebyshev",
               "ksp_max_it": 10,
               "ksp_convergence_test": "skip",
               "pc_type": "jacobi",
                },
            "fieldsplit_4": {
                "ksp_type": "richardson",
                "ksp_richardson_scale": 0,
                "ksp_max_it": 1,
                "pc_type": "none"
                },
            },
        }

vertex_vanka_sp = {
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
        "pc_type": "mg",
        "mg_coarse": {
            "ksp_type": "preonly",
            "ksp_max_it": 1,
            "pc_type": "fieldsplit",
            "pc_fieldsplit_type": "schur",
            "pc_fieldsplit_schur_fact_type": "full",
            "pc_fieldsplit_0_fields": "0,1,2,3,4,5,6",
            "pc_fieldsplit_1_fields": "7,8",
            "fieldsplit_0": lu_sp,
            "fieldsplit_1": {
                "ksp_type": "gmres",
                "ksp_convergence_test": "skip",
                "ksp_max_it": ncomp,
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
            "pc_fieldsplit_0_fields": "0,1,2,3,4,5,6",
            "pc_fieldsplit_1_fields": "7,8",
            "fieldsplit_0": {
                "ksp_type": "preonly",
                "ksp_convergence_test": "skip",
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
                "ksp_type": "richardson",
                "ksp_richardson_scale": 0,
                "ksp_max_it": 1,
                "pc_type": "none"
                },
            },
        }

AL_sp = {
        "mat_type": "matfree",
        "snes_monitor": None,
        "snes_converged_reason": None,
        "snes_view": ":snes_view.log",
        "snes_max_it": 20,
        "snes_linesearch_type" : "l2",
        "snes_ksp_ew": None,
        "snes_ksp_ew_rtolmax": 1e-3,
        "ksp_type": "gmres",
        "ksp_monitor": None,
        "ksp_converged_rate": None,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "additive",
        "pc_fieldsplit_0_fields": "0,1",
        "pc_fieldsplit_1_fields": "2,3",
        "pc_fieldsplit_2_fields": "4,5",
        "pc_fieldsplit_3_fields": "6",
        "pc_fieldsplit_4_fields": "7,8",
        "fieldsplit_0": {
            "ksp_type": "preonly",
            "ksp_convergence_test": "skip",
            "ksp_max_it": 1,
            "pc_type": "mg",
            "mg_coarse": lu_sp,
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
                "fieldsplit": {
                    "ksp_type": "preonly",
                    "ksp_convergence_test": "skip",
                    "ksp_max_it": 1,
                    "pc_type": "python",
                    "pc_python_type": "firedrake.AssembledPC",
                    "assembled_pc_type": "python",
                    "assembled_pc_python_type": "firedrake.ASMStarPC",
                    "assembled_pc_star": {
                        "backend": "tinyasm",
                        "construct_dim": 0,
                        },
                    },
                },
            },
        "fieldsplit_1": mass_sp,
        "fieldsplit_2": {  # cell star is equivalent to direct solve
           "ksp_type": "preonly",
           "ksp_max_it": 1,
           "pc_type": "python",
           "pc_python_type": "firedrake.AssembledPC",
           "assembled": {
               "ksp_type": "preonly",
               "ksp_max_it": 1,
               "pc_type": "python",
               "pc_python_type": "firedrake.ASMStarPC",
               "pc_star": {
                   "backend": "tinyasm",
                   "construct_dim": 3,
                   },
               },
           },
        "fieldsplit_3": {  # after linearisation it is a weighted CG mass matrix
           "ksp_type": "chebyshev",
           "ksp_max_it": 10,
           "ksp_convergence_test": "skip",
           "pc_type": "jacobi",
            },
        "fieldsplit_4": {
            "ksp_type": "preonly",
            "pc_type": "none"
            },
        }

if pc == "AL_smoother":
    sp = AL_smoother_sp
if pc == "vanka":
    sp = vertex_vanka_sp
if pc == "AL":
    sp = AL_sp

NLVS = NonlinearVariationalSolver(NLVP, solver_parameters=sp, appctx=appctx, pre_function_callback=pre_function_callback)

# initial guess
mm_1, mm_2, mu_aux_1, mu_aux_2, x_1, x_2, rho_inv, lambda_1, lambda_2 = sln.subfunctions
x_1.interpolate(Constant(0.5))
x_2.interpolate(Constant(0.5))
rho_inv.interpolate(1.0 / ((M_1_ND * c_1) + (M_2_ND * c_2)))
mu_aux_1.interpolate(mu_1_cr)
mu_aux_2.interpolate(mu_2_cr)

# plotting
if args.plot:
    file = VTKFile(f"output/benzene_cyclohexane_levels{args.levels}_degree{degree}.pvd")

def write(sln, JT, p):
    V_velocity = VectorFunctionSpace(mesh, e_velocity, dim=dim)
    JT_out = Function(V_velocity, name="JT").interpolate(J_ref*JT)
    p.rename("p")

    V = FunctionSpace(mesh, e1)
    Q = FunctionSpace(mesh, e2)
    P = FunctionSpace(mesh, e3)

    sln_write = sln.copy(deepcopy=True)
    mm_1, mm_2, mu_aux_1, mu_aux_2, x_1, x_2, rho_inv, lambda_1, lambda_2 = sln_write.subfunctions
    mm_1.rename("mm_1")
    mm_2.rename("mm_2")
    x_1.rename("x_1")
    x_2.rename("x_2")
    rho_inv.rename("rho_inv")

    mu_1 = Function(Q, name="mu_1").interpolate(mu_aux_1 + lambda_1)
    mu_2 = Function(Q, name="mu_2").interpolate(mu_aux_2 + lambda_2)
    v = Function(V, name="v").interpolate(JT * rho_inv)
    rho_out = Function(P, name="rho").interpolate(1.0 / rho_inv)
    c_tot_out = Function(Q, name="c_tot").interpolate(c_tot)
    c_1_out = Function(Q, name="c_1").interpolate(c_1)
    c_2_out = Function(Q, name="c_2").interpolate(c_2)
    v_1_out = Function(V, name="v_1").assign(assemble(project(mm_1 / (M_1_ND * c_1), V)))
    v_2_out = Function(V, name="v_2").assign(assemble(project(mm_2 / (M_2_ND * c_2), V)))
    mavg_out = Function(V, name="mavg").assign(assemble(project(v - rho_inv * (mm_1 + mm_2), V)))

    file.write(JT_out, p, mm_1, mm_2, v, mu_1, mu_2, x_1, x_2, rho_inv, \
                  rho_out, c_tot_out, c_1_out, c_2_out, v_1_out, v_2_out, mavg_out, time=i)

Print("Solving...")
lam_cont_vals = [1, 2.5, 5, 7.5, 10]
n_cont = len(lam_cont_vals)
lam_cont.assign(lam_cont_vals[0])

nonlin_its = []
tot_lin_its = []
solve_times = []

for i in range(0, n_cont):
    lam_cont.assign(lam_cont_vals[i])

    # solving Stokes
    PETSc.Sys.Print(f"Computing rho*v, number of dofs = {Z_stokes.dim()}", flush=True)
    LVS_stokes.solve()
    p -= assemble(p*dx)/assemble(1*dx(mesh))

    # solving OSM
    PETSc.Sys.Print("Do the Newton solve with continuation parameter i=%d" % i, flush=True)
    PETSc.Sys.Print(f"The Peclet number is {float(v_ref / v_sm_ref)}", flush=True)
    PETSc.Sys.Print(f"The Reynolds number is {float(rho_ref * v_ref * L_ref / eta)}", flush=True)

    t0 = MPI.Wtime()
    NLVS.solve()
    t1 = MPI.Wtime()

    nonlin_its.append(NLVS.snes.getIterationNumber())
    tot_lin_its.append(NLVS.snes.getLinearSolveIterations())
    solve_times.append(round(t1 - t0, ndigits=2))

    # plotting solution
    if args.plot:
        write(sln, JT, p)

    # Compute the mass average and mole fraction errors in the L^2 norm
    mavg_out = Function(V_velocity, name="mavg").assign(assemble(project(v - rho_inv * (mm_1 + mm_2), V_velocity)))
    mavg_error = sqrt(assemble(inner(mavg_out, mavg_out) * dx))
    mf_error = sqrt(assemble(inner(x_1 + x_2 - 1.0, x_1 + x_2 - 1.0) * dx))
    Print(f"The mass average error is {mavg_error}")
    Print(f"The mole fraction error is {mf_error}")

Print(f"Newton steps per continuation step: {nonlin_its}")
Print(f"Average number of Newton steps: {np.round(sum(nonlin_its)/len(nonlin_its), decimals=2)}")
Print(f"Total GMRES iterations per continuation step: {tot_lin_its}")
Print(f"Average number of GMRES iterations per continuation step: {[round(tot_lin_its[i]/nonlin_its[i], ndigits=2) for i in range(len(nonlin_its))]}")
Print(f"Average number of GMRES iterations per Newton iteration: {np.round(sum(tot_lin_its)/sum(nonlin_its), decimals=2)}")
Print(f"Solve times: {solve_times}")
Print(f"Total solve time: {sum(solve_times)}")

