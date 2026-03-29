# Run using, e.g.: mpiexec -n 16 python3 picard_MMS.py --dim 2 --levels 2 --degree 2 | tee solve.log

from firedrake import *
from firedrake.petsc import PETSc
from pyop2.mpi import MPI
import argparse
import numpy as np

Print = PETSc.Sys.Print


# parsing command-line arguments
parser = argparse.ArgumentParser(
   description="""Solve a manufactured solution problem for the OSM equations.""",
   formatter_class=argparse.ArgumentDefaultsHelpFormatter,
   add_help=False)

parser.add_argument("--help", action="help", default=argparse.SUPPRESS, help=argparse._('Show this help message and exit.'))
parser.add_argument("--dim", type=int, help="Dimension of problem.", required=True)
parser.add_argument("--N_coarse", type=int, default=2, help="Number of cells along each edge of the coarse mesh.")
parser.add_argument("--levels", type=int, help="Number of geometric mg levels.", required=True)
parser.add_argument("--degree", type=int, help="FEM degree.", required=True)
parser.add_argument("--gamma", type=float, default=1, help="Mass-average constraint augmentation parameter.")
parser.add_argument("--pc", type=str, choices=("AL_smoother", "vanka", "AL"), default="AL_smoother", help="Preconditioner.")
args = parser.parse_known_args()[0]
Print(args)

dim = args.dim
N_coarse = args.N_coarse
degree = args.degree
gamma = Constant(args.gamma)
pc = args.pc

dx = dx(degree=2*degree+4)
ds = ds(degree=2*degree+4)


# creating mesh
distribution_parameters = {"partition": True, "overlap_type": (DistributedMeshOverlapType.VERTEX, 2 if pc == "vanka" else 1)}

Print(f"Creating base mesh...")
if dim == 2:
    mesh = UnitSquareMesh(N_coarse, N_coarse, distribution_parameters=distribution_parameters)
if dim == 3:
    mesh = UnitCubeMesh(N_coarse, N_coarse, N_coarse, distribution_parameters=distribution_parameters)

Print(f"Creating mesh hierarchy...")
mesh_hierarchy = MeshHierarchy(mesh, args.levels - 1, distribution_parameters=distribution_parameters)
mesh = mesh_hierarchy[-1]
x = SpatialCoordinate(mesh)
normal = FacetNormal(mesh)

# defining problem parameters
ncomp = 4
R = Constant(1)
T = Constant(1)
D = Constant([[1, 2, 1, 1], [2, 1, 1, 1], [1, 1, 1, 3], [1, 1, 3, 1]])
mass = Constant(ncomp*[1])
pref = Constant(1)
mu_ref = Constant(ncomp*[0])

# creating manufactured solution
if dim == 2:
    k1 = exp(8 * x[0] * x[1] * (1 - x[0]) * (1 - x[1])) / 2
    k2 = sin(pi * x[0]) * sin(pi * x[1]) / 2
    JT_exact = Constant([0, 1])
if dim == 3:
    k1 = exp(8 * x[0] * x[1] * x[2] * (1 - x[0]) * (1 - x[1]) * (1 - x[2])) / 2
    k2 = sin(pi * x[0]) * sin(pi * x[1]) * sin(pi * x[2]) / 2
    JT_exact = Constant([0, 1, 0])
K1 = Constant(1)
K2 = Constant(1)
c_exact = as_vector([k1 + K1, -k1 + K1, k2 + K2, -k2 + K2])
cT_exact = sum(c_exact)

rho_exact = inner(mass, c_exact)
vbulk_exact = JT_exact/rho_exact

beta1 = 2 * K1 * (1 / D[0,1] + 1 / D[0,3])
beta2 = 2 * K2 * (1 / D[2,3] + 1 / D[0,3])
v1_exact = -(cT_exact / (beta1)) * grad(c_exact[0]) / c_exact[0] + JT_exact / (cT_exact)
v2_exact = -(cT_exact / (beta1)) * grad(c_exact[1]) / c_exact[1] + JT_exact / (cT_exact)
v3_exact = -(cT_exact / (beta2)) * grad(c_exact[2]) / c_exact[2] + JT_exact / (cT_exact)
v4_exact = -(cT_exact / (beta2)) * grad(c_exact[3]) / c_exact[3] + JT_exact / (cT_exact)
v_exact = as_vector([v1_exact, v2_exact, v3_exact, v4_exact])
r = div(as_vector([c_exact[i]*v_exact[i] for i in range(ncomp)]))

# defining discretisation
Print(f"Creating function space...")
cell = mesh.ufl_cell()
e1 = FiniteElement("RT", cell=cell, degree=degree)
e2 = FiniteElement("DG", cell=cell, degree=degree-1)
e = MixedElement(e1, e1, e1, e1, e2, e2, e2, e2)
Z = FunctionSpace(mesh, e)

ndofs = Z.dim()
ndofs_coarse = Z.reconstruct(mesh=mesh_hierarchy[0]).dim()
nranks = COMM_WORLD.size
Print(f"Number of cores: {nranks}")
Print(f"Degrees of freedom (fine): {ndofs}")
Print(f"Degrees of freedom (coarse): {ndofs_coarse}")
Print(f"Degrees of freedom per core (fine): {int(ndofs/nranks)}")
Print(f"Degrees of freedom per core (coarse): {int(ndofs_coarse/nranks)} ")

z = Function(Z)
(J1, J2, J3, J4, mu1, mu2, mu3, mu4) = split(z)
J = as_vector([J1, J2, J3, J4])
mu = as_vector([mu1, mu2, mu3, mu4])
(tau1, tau2, tau3, tau4, w1, w2, w3, w4) = split(TestFunction(Z))
tau = as_vector([tau1, tau2, tau3, tau4])
w = as_vector([w1, w2, w3, w4])

W = FunctionSpace(mesh, MixedElement(e2, e2, e2, e2))
c = Function(W)
v = as_vector([J[i]/(mass[i]*c[i]) for i in range(ncomp)])
cT = sum(c)
rho = sum(mass[i]*c[i] for i in range(ncomp))
omega = as_vector([mass[i]*c[i]/rho for i in range(ncomp)])
JT = sum(J[i] for i in range(ncomp))
vbulk = JT/rho

frac = R*T/cT * elem_div(outer(c, c), D)
sum_frac = sum(frac[i, :] for i in range(ncomp))
M = diag(sum_frac) - frac
M_gamma = M + gamma*outer(omega, omega)
M_gamma_tilde = elem_div(elem_div(M_gamma, outer(c, c)), outer(mass, mass))

# defining variational problem
augmented_OSM_LHS = (
        + inner(elem_div(mu, mass), div(tau))*dx
        - sum(inner((R * T * ln(R * T / pref * c_exact[i]) + mu_ref[i]) / mass[i], dot(tau[i], normal)) for i in range(ncomp)) * ds
        + gamma / rho * sum(inner(vbulk_exact, tau[i]) for i in range(ncomp)) * dx
        )
augmented_OSM_RHS = (
        + inner(dot(M_gamma_tilde, J), tau) * dx
        )
continuity_LHS = (
        + inner(elem_div(div(J), mass), w)*dx
        )
continuity_RHS = (
        + inner(r, w)*dx(mesh)
        )

# multiply with -1 such that the A00 block is SPD
F = -augmented_OSM_LHS + augmented_OSM_RHS - continuity_LHS + continuity_RHS

Print("Building nonlinear variational problem...")
appctx = {}
pre_function_callback = None

if pc != "vanka":
    def get_M_gamma_tilde(mu):  # utility function for constructing M_gamma_tilde
        c = as_vector([exp((mu[i] - mu_ref[i]) / (R * T)) * pref / (R * T) for i in range(ncomp)])
        cT = sum(c)
        rho = sum(mass[i]*c[i] for i in range(ncomp))
        omega = as_vector([mass[i]*c[i]/rho for i in range(ncomp)])

        frac = R*T/cT * elem_div(outer(c, c), D)
        sum_frac = sum(frac[i, :] for i in range(ncomp))
        M = diag(sum_frac) - frac
        M_gamma = M + gamma*outer(omega, omega)
        M_gamma_tilde = elem_div(elem_div(M_gamma, outer(c, c)), outer(mass, mass))
        return M_gamma_tilde

    # approximate Schur complement
    class Mass(AuxiliaryOperatorPC):
        def form(self, pc, w, mu):
            appctx = self.get_appctx(pc)
            AL_param = appctx["AL_param"]
            a = -sum(inner(mu[i]/AL_param[i], w[i])*dx for i in range(ncomp))
            bcs = None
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
        (J1_, J2_, J3_, J4_, mu1_, mu2_, mu3_, mu4_) = split(cursol)
        mu_ = as_vector([mu1_, mu2_, mu3_, mu4_])
        M_gamma_tilde = get_M_gamma_tilde(mu_)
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

        L_ref = 1
        AL_param.assign(10*mass**2*L_ref**2*np.max(np.abs(np.array(M_gamma_tilde_avg)), axis=1))

    # augmented Lagrangian term
    F += inner(elem_mult(elem_div(div(J), mass) - r, AL_param), elem_div(div(tau), mass)) * dx
    pre_function_callback = update_AL_params

NLVP = NonlinearVariationalProblem(F, z)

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

scale = 1
AL_smoother_sp = {
        "mat_type": "matfree",
        "snes_monitor": None,
        "snes_converged_reason": None,
        "snes_view": ":snes_view.log",
        "snes_max_it": 1,
        "snes_convergence_test": "skip",
        "ksp_type": "gmres",
        "ksp_monitor": None,
        "ksp_converged_rate": None,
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
            "pc_fieldsplit_0_fields": "0,1,2,3",
            "pc_fieldsplit_1_fields": "4,5,6,7",
            "fieldsplit_0": star_sp,
            "fieldsplit_1": mass_sp,
            },
        }

vertex_vanka_sp = {
        "mat_type": "matfree",
        "snes_monitor": None,
        "snes_converged_reason": None,
        "snes_view": ":snes_view.log",
        "snes_max_it": 1,
        "snes_convergence_test": "skip",
        "ksp_type": "gmres",
        "ksp_monitor": None,
        "ksp_converged_rate": None,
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
            "pc_type": "python",
            "pc_python_type": "firedrake.AssembledPC",
            "assembled_pc_type": "python",
            "assembled_pc_python_type": "firedrake.ASMVankaPC",
            "assembled_pc_vanka": {
                "backend": "tinyasm",
                "construct_dim": 0,
                },
            },
        }

AL_sp = {
        "mat_type": "matfree",
        "snes_monitor": None,
        "snes_converged_reason": None,
        "snes_view": ":snes_view.log",
        "snes_max_it": 1,
        "snes_convergence_test": "skip",
        "ksp_type": "gmres",
        "ksp_monitor": None,
        "ksp_converged_rate": None,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "additive",
        "pc_fieldsplit_0_fields": "0",
        "pc_fieldsplit_1_fields": "1",
        "pc_fieldsplit_2_fields": "2",
        "pc_fieldsplit_3_fields": "3",
        "pc_fieldsplit_4_fields": "4,5,6,7",
        "fieldsplit": lu_sp,
        "fieldsplit_gmg": {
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
        "fieldsplit_4": mass_sp,
        }

if pc == "AL_smoother":
    sp = AL_smoother_sp
if pc == "vanka":
    sp = vertex_vanka_sp
if pc == "AL":
    sp = AL_sp

NLVS = NonlinearVariationalSolver(NLVP, solver_parameters=sp, appctx=appctx, pre_function_callback=pre_function_callback)

Print("Solving...")
difference = 1
c.assign(project(as_vector([cT_exact/ncomp for i in range(ncomp)]), W))  # initialise c
z_old = Function(Z)
nonlin_its = 0
tot_lin_its = 0

t0 = MPI.Wtime()
while difference > 1e-9:
    Print(f"------------------------------------------")
    Print(f"Picard step {nonlin_its + 1}")
    NLVS.solve()

    # post-process the concentrations
    (J1_new, J2_new, J3_new, J4_new, mu1_new, mu2_new, mu3_new, mu4_new) = z.subfunctions
    mu_new = [mu1_new, mu2_new, mu3_new, mu4_new]
    c_new = as_vector([exp((mu_new[i] - mu_ref[i]) / (R * T)) * pref / (R * T) for i in range(ncomp)])
    c_new = as_vector([c_new[i]*cT_exact/(sum(c_new)) for i in range(ncomp)])  # normalisation such that sum(c)=c_T
    c.assign(project(c_new, W))

    # compute error
    difference = norm(z_old - z)
    Print(f"Difference between Picard iterates: {difference}")
    z_old.assign(z)

    nonlin_its += 1
    tot_lin_its += NLVS.snes.getLinearSolveIterations()
t1 = MPI.Wtime()

Print(f"Picard steps: {nonlin_its}")
Print(f"Total GMRES iterations: {tot_lin_its}")
Print(f"Average number of GMRES iterations: {np.round(tot_lin_its/nonlin_its, decimals=2)}")
Print(f"Solver time: {np.round(t1 - t0, decimals=2)}")

