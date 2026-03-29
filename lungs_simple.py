# Run using, e.g.: mpiexec -n 16 python3 lungs_simple.py --levels 2 --degree 2 | tee solve.log

from firedrake import *
from firedrake.petsc import PETSc
from pyop2.mpi import MPI
import argparse
import numpy as np
from netgen.occ import *
from netgen.geom2d import SplineGeometry
from ngsPETSc import NetgenHierarchy

Print = PETSc.Sys.Print


# parsing command-line arguments
parser = argparse.ArgumentParser(
   description="""Solve a multicomponent diffusion problem in the lungs (simple geometry).""",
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

dx = dx(degree=2*degree+4)
ds = ds(degree=2*degree+4)


# creating mesh
Print(f"Creating base mesh...")
L_r = 0.15
cyl1 = Cylinder(Pnt(0,0,0), Z, r=0.01/L_r, h=0.1/L_r, mantle="side", top="inlet")
cyl2 = Cylinder(Pnt(0,0,0), X, r=0.01/L_r, h=0.1/L_r, mantle="side", top="outlet")
cyl2 = cyl2.Rotate(Axis((0,0,0), Y), 30)
cyl3 = Cylinder(Pnt(-0.1/L_r,0,0), X, r=0.01/L_r, h=0.1/L_r, mantle="side", bottom="outlet")
cyl3 = cyl3.Rotate(Axis((0,0,0), Y), -30)
lungs = cyl1 + cyl2 + cyl3
geo = OCCGeometry(lungs, dim=3)
ngmesh = geo.GenerateMesh(maxh=0.01/L_r)
label_side = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(codim=1)) if name in ["side"]]
label_inlet = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(codim=1)) if name in ["inlet"]]
label_outlet = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(codim=1)) if name in ["outlet"]]

distribution_parameters = {"partition": True, "overlap_type": (DistributedMeshOverlapType.VERTEX, 2 if pc == "vanka" else 1)}
mesh = Mesh(ngmesh, distribution_parameters=distribution_parameters)

Print(f"Creating mesh hierarchy...")
mesh_hierarchy = MeshHierarchy(mesh, args.levels - 1, distribution_parameters=distribution_parameters)
# Should have a curved mesh hierarchy here once it becomes available
mesh = mesh_hierarchy[-1]
x = SpatialCoordinate(mesh)
normal = FacetNormal(mesh)

# defining reference values for nondimensionalisation
pref_r = Constant(101325)
R_r = Constant(8.31446261815324)
T_r = Constant(298)
D_r = Constant(19.49e-6)
mass_r = Constant(30.5/1000)
c_r = pref_r/(R_r * T_r)
v_r = D_r / L_r
J_r = mass_r * c_r * v_r

# defining problem parameters
ncomp = 4
R = Constant(8.31446261815324)
T = Constant(298)
D = Constant([[1, 21.87, 16.63, 23.15], [21.87, 1, 16.40, 22.85], [16.63, 16.40, 1, 16.02],[23.15, 22.85, 16.02, 1]]) / 1e6
mass = Constant([28, 32, 44, 18])/1000
pref = Constant(101325)
mu_ref = Constant(ncomp*[0])

# nondimensionalisation
R = R/R_r
T = T/T_r
D = D/D_r
mass = mass/mass_r
pref = pref/pref_r

# given fields and bcs
vbulk_exact = Constant([0, 0, 0])
r = Constant(ncomp*[0])
chi_inlet = Constant([0.7409, 0.1967, 0.0004, 0.0620])
chi_outlet = Constant([0.7490, 0.1360, 0.0530, 0.0620])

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

c = as_vector([exp((mu[i] - mu_ref[i]) / (R * T)) * pref / (R * T) for i in range(ncomp)])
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
        - sum(inner((R * T * ln(chi_inlet[i]) + mu_ref[i]) / mass[i], dot(tau[i], normal)) for i in range(ncomp)) * ds(*label_inlet)
        - sum(inner((R * T * ln(chi_outlet[i]) + mu_ref[i]) / mass[i], dot(tau[i], normal)) for i in range(ncomp)) * ds(tuple(label_outlet))
        + gamma / rho * sum(inner(vbulk_exact, tau[i]) for i in range(ncomp)) * dx(mesh)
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
            a = -sum(inner(mu[i]/AL_param[i], w[i]) * dx for i in range(ncomp))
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

        # after nondimensionalisation L_ref term disappears
        AL_param.assign(mass**2*np.max(np.abs(np.array(M_gamma_tilde_avg)), axis=1))

    # augmented Lagrangian term
    F += inner(elem_mult(elem_div(div(J), mass) - r, AL_param), elem_div(div(tau), mass)) * dx
    pre_function_callback = update_AL_params

bcs = [DirichletBC(Z.sub(0), 0, label_side),
       DirichletBC(Z.sub(1), 0, label_side),
       DirichletBC(Z.sub(2), 0, label_side),
       DirichletBC(Z.sub(3), 0, label_side)]
NLVP = NonlinearVariationalProblem(F, z, bcs=bcs)

# solving
star_sp = {
        "ksp_type": "preonly",
        "ksp_convergence_test": "skip",
        "ksp_max_it": 1,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "additive",
        "fieldsplit": {
            "ksp_type": "preonly",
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
        "snes_max_it": 20,
        "snes_ksp_ew": None,
        "snes_ksp_ew_rtolmax": 1e-3,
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
        "snes_max_it": 20,
        "snes_ksp_ew": None,
        "snes_ksp_ew_rtolmax": 1e-3,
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
        "snes_max_it": 20,
        "snes_ksp_ew": None,
        "snes_ksp_ew_rtolmax": 1e-3,
        "ksp_type": "gmres",
        "ksp_monitor": None,
        "ksp_converged_rate": None,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "additive",
        "pc_fieldsplit_0_fields": "0,1,2,3",
        "pc_fieldsplit_1_fields": "4,5,6,7",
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
        }

if pc == "AL_smoother":
    sp = AL_smoother_sp
if pc == "vanka":
    sp = vertex_vanka_sp
if pc == "AL":
    sp = AL_sp

NLVS = NonlinearVariationalSolver(NLVP, solver_parameters=sp, appctx=appctx, pre_function_callback=pre_function_callback)

# providing better initial guess using Fick's law
chi_initial = chi_outlet + (x[2]*L_r + 0.05)/0.15 * (chi_inlet - chi_outlet)
c_initial = chi_initial * pref / (R * T)
for i in range(ncomp):
    # providing a divergence free initial guess, e.g. 0, is actually better than an initial guess based on Fick's law
    #z.sub(i).interpolate(-mass[i]*grad(c_initial[i]))  # approximate ND diffusion coef to be 1 for each species
    z.sub(i+4).interpolate(R * T * ln(R * T / pref * c_initial[i]) + mu_ref[i])

Print("Solving...")
t0 = MPI.Wtime()
NLVS.solve()
t1 = MPI.Wtime()

nonlin_its = NLVS.snes.getIterationNumber()
tot_lin_its = NLVS.snes.getLinearSolveIterations()

Print(f"Newton steps: {nonlin_its}")
Print(f"Total GMRES iterations: {tot_lin_its}")
Print(f"Average number of GMRES iterations: {np.round(tot_lin_its/nonlin_its, decimals=2)}")
Print(f"Solver time: {np.round(t1 - t0, decimals=2)}")

# plotting solution
if args.plot:
    V = FunctionSpace(mesh, e1)
    Q = FunctionSpace(mesh, e2)

    v_out = []
    c_out = []
    chi_out = []
    for i in range(ncomp):
        v_out.append(Function(V, name=f"v{i+1}").interpolate(v_r*v[i]))
        c_out.append(Function(Q, name=f"c{i+1}").interpolate(c_r*c[i]))
        chi_out.append(Function(Q, name=f"chi{i+1}").interpolate(c[i]/cT))
    cT_out = Function(Q, name="cT").interpolate(c_r*cT)

    J1, J2, J3, J4, mu1, mu2, mu3, mu4 = z.subfunctions
    J = [J1, J2, J3, J4]
    mu = [mu1, mu2, mu3, mu4]
    for i in range(ncomp):
        J[i] *= J_r
        J[i].rename(f"J{i+1}")
        mu[i] *= R_r*T_r
        mu[i].rename(f"mu{i+1}")

    file = VTKFile(f"output/lungs_simple_levels{args.levels}_degree{degree}.pvd")
    file.write(J[0], J[1], J[2], J[3],
               mu[0], mu[1], mu[2], mu[3],
               *v_out, *c_out, *chi_out, cT_out)

