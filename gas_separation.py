# Run using, e.g.: mpiexec -n 16 python3 gas_separation.py --levels 2 --degree 2 | tee solve.log

from firedrake import *
from firedrake.petsc import PETSc
import firedrake.utils as firedrake_utils
from pyop2.mpi import MPI
import argparse
import numpy as np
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

dx = dx(degree=2*degree+4)
ds = ds(degree=2*degree+4)

# defining reference values for nondimensionalisation
L_r = Constant(0.13)
p_r = Constant(101325)
R_r = Constant(8.31446261815324)
T_r = Constant(300)
D_r = Constant(0.562*0.01**2)
mass_r = Constant(42.58/1000)
kmix_r = Constant(613)
A_r = Constant(0.1952*0.01**2)
q_r = Constant(500/(np.pi*0.04**2))  # total heat input divided by area of heated wall
v0_r = q_r / p_r  # follows from relation between q and v0
c_r = p_r / (R_r * T_r)
v_r = D_r / L_r
J_r = mass_r * c_r * v_r

# dimensionless constants
ND1 = (L_r * p_r * v0_r) / (T_r * kmix_r)
ND2 = (A_r * p_r) / (T_r * kmix_r)
ND3 = (A_r * L_r * p_r * v0_r) / (D_r * T_r * kmix_r)
ND4 = (A_r**2 * p_r) / (D_r * T_r * kmix_r)

# creating mesh
Print(f"Loading base mesh...")
geo = SplineGeometry()
pnts = [(0.04,0), (0.04,0.025), (0.14,0.025), (0.14,0), (0.18,0), (0.18,0.08), (0.14,0.08), (0.14, 0.055), (0.04, 0.055), (0.04, 0.08), (0, 0.08), (0, 0)]
pnts = [(pnt[0]/L_r, pnt[1]/L_r) for pnt in pnts]
p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12 = [geo.AppendPoint(*pnt) for pnt in pnts]
curves = [[["line", p1, p2], "insulated"],
          [["line", p2, p3], "insulated"],
          [["line", p3, p4], "insulated"],
          [["line", p4, p5], "insulated"],
          [["line", p5, p6], "heated"],
          [["line", p6, p7], "insulated"],
          [["line", p7, p8], "insulated"],
          [["line", p8, p9], "insulated"],
          [["line", p9, p10], "insulated"],
          [["line", p10, p11], "cooled"],
          [["line", p11, p12], "cooled"],
          [["line", p12, p1], "cooled"]]
[geo.Append(c, bc=bc) for c, bc in curves]
ngmesh = geo.GenerateMesh(maxh=0.02/L_r)
label_heated = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(codim=1)) if name in ["heated"]]
label_cooled = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(codim=1)) if name in ["cooled"]]
label_insulated = [i+1 for i, name in enumerate(ngmesh.GetRegionNames(codim=1)) if name in ["insulated"]]

distribution_parameters = {"partition": True, "overlap_type": (DistributedMeshOverlapType.VERTEX, 2 if pc == "vanka" else 1)}
mesh = Mesh(ngmesh, distribution_parameters=distribution_parameters)

Print(f"Creating mesh hierarchy...")
mesh_hierarchy = MeshHierarchy(mesh, args.levels - 1, distribution_parameters=distribution_parameters)
mesh = mesh_hierarchy[-1]
x = SpatialCoordinate(mesh)
normal = FacetNormal(mesh)
volume = assemble(Constant(1.0)*dx(mesh))

# defining problem parameters
ncomp = 3
R = Constant(8.31446261815324)
D = Constant([[1, 0.7560, 0.6653], [0.7560, 1, 0.2647], [0.6653, 0.2647, 1]])*0.01**2
mass = Constant([4.00, 39.95, 83.80])/1000
k_He, k_Ar, k_Kr = Constant(1566), Constant(178), Constant(95)
A = Constant([[0, -0.2910, -0.2906], [0.2910, 0, 0.004], [0.2906, -0.004, 0]])*0.01**2

# nondimensionalisation
R = R/R_r
D = D/D_r
mass = mass/mass_r
k_He, k_Ar, k_Kr = k_He/kmix_r, k_Ar/kmix_r, k_Kr/kmix_r
A = A/A_r

# given fields and bcs
vbulk_exact = Constant([0, 0])
r = Constant(ncomp*[0])
r0 = Constant(0)

# compute total number of moles
nT = assemble(inner(1, 1)*dx(mesh)) # after nondimensionalisation p, R, T are all 1 before heating

# defining discretisation
Print(f"Creating function space...")
cell = mesh.ufl_cell()
e1 = FiniteElement("RT", cell=cell, degree=degree)
e2 = FiniteElement("DG", cell=cell, degree=degree-1)
e = MixedElement(e1, e1, e1, e1, e2, e2, e2, e2)
V = FunctionSpace(mesh, e)
W = FunctionSpace(mesh, "R", 0)
Z = V
for j in range(ncomp+1): # 1 extra for the pressure space
    Z *= W

ndofs = Z.dim()
ndofs_coarse = Z.reconstruct(mesh=mesh_hierarchy[0]).dim()
nranks = COMM_WORLD.size
Print(f"Number of cores: {nranks}")
Print(f"Degrees of freedom (fine): {ndofs}")
Print(f"Degrees of freedom (coarse): {ndofs_coarse}")
Print(f"Degrees of freedom per core (fine): {int(ndofs/nranks)}")
Print(f"Degrees of freedom per core (coarse): {int(ndofs_coarse/nranks)} ")

z = Function(Z)
(v0, J1, J2, J3, T, chi_aux1, chi_aux2, chi_aux3, lambda1, lambda2, lambda3, p) = split(z)
J = as_vector([J1, J2, J3])
chi_aux = as_vector([chi_aux1, chi_aux2, chi_aux3])
lambda_ = as_vector([lambda1, lambda2, lambda3])
test = TestFunction(Z)
(tau0, tau1, tau2, tau3, w0, w1, w2, w3, s1, s2, s3, s4) = split(test)
tau = as_vector([tau1, tau2, tau3])
w = as_vector([w1, w2, w3])
s = as_vector([s1, s2, s3])

# define mole fractions
chi = as_vector([chi_aux[i] + lambda_[i] for i in range(ncomp)])

# normalise mole fractions
cT = p / (R*T)
chiT = sum(chi)
chi_normalised = as_vector([chi[i]/chiT for i in range(ncomp)]) # ensures c always sums to cT
c = as_vector([cT*chi_normalised[i] for i in range(ncomp)])

# define the rest of the variables
rho = sum(mass[i]*c[i] for i in range(ncomp))
omega = as_vector([mass[i]*c[i]/rho for i in range(ncomp)])
v = as_vector([J[i]/(mass[i]*c[i]) for i in range(ncomp)])
JT = sum(mass[i]*c[i]*v[i] for i in range(ncomp))
vbulk = JT/rho

# define isothermal Onsager transport matrix
frac = R*T/cT * elem_div(outer(c, c), D)
sum_frac = sum(frac[i, :] for i in range(ncomp))
M = diag(sum_frac) - frac
M_gamma = M + gamma*outer(omega, omega)

# define nonisothermal components of Onsager transport matrix
kmix = (0.5 * (k_He*k_Ar*k_Kr)/(chi[0]*k_Ar*k_Kr + chi[1]*k_He*k_Kr + chi[2]*k_He*k_Ar)
        + 0.5 * (k_He*chi[0] + k_Ar*chi[1] + k_Kr*chi[2])
        )
M_tilde00 = (5/2 * p)**2 / (T * kmix)

mathcal_D = [0 for i in range(ncomp)]
for i in range(ncomp):
    mathcal_D[i] = sum(A[i,j]*mass[j]*c[j] for j in range(ncomp)) / rho

m_tilde0 = [0 for i in range(ncomp)]
for i in range(ncomp):
    m_tilde0[i] = - 5/2 * p / (T * kmix) * sum(M[i,j] * mathcal_D[j] for j in range(ncomp))

# diffusion driving force balance
augmented_OSM_LHS = (
        + inner(chi, div(p*tau))*dx
        + gamma * sum(inner(omega[i]*vbulk_exact, tau[i]) for i in range(ncomp)) * dx(mesh)
        )
for i in range(ncomp):
    if i == 0:
        augmented_OSM_RHS = inner(
                + ND3 * m_tilde0[i] * v0
                + sum(M_gamma[i,j]*v[j,:] for j in range(ncomp))
                + ND4 * sum(m_tilde0[i]*m_tilde0[j]/M_tilde00 * v[j,:] for j in range(ncomp))
                , tau[i]) * dx
    else:
        augmented_OSM_RHS += inner(
                + ND3 * m_tilde0[i] * v0
                + sum(M_gamma[i,j]*v[j,:] for j in range(ncomp))
                + ND4 * sum(m_tilde0[i]*m_tilde0[j]/M_tilde00 * v[j,:] for j in range(ncomp))
                , tau[i]) * dx
# OSM continuity equation
continuity_LHS = (
        + inner(elem_div(div(J), mass), w)*dx
        )
continuity_RHS = (
        + inner(r, w)*dx(mesh)
        )
# thermal driving force balance
heat_OSM_LHS = (
        + 5/2 * R * inner(T, div(tau0)) * dx
        - 5/2 * R * inner(1, dot(tau0, normal)) * ds(tuple(label_cooled)) # after nondimensionalisation T=1 in the cooling bath
        )
heat_OSM_RHS = (
        + ND1 * inner(M_tilde00/cT * v0, tau0) * dx
        + ND2 * sum(inner(m_tilde0[i]/cT * v[i,:], tau0) for i in range(ncomp)) * dx
        )
# heat balance equation
heat_continuity_LHS = (
        -5/2 * inner(div(p * v0), w0) * dx
        )
heat_continuity_RHS = (
        + inner(r0, w0) * dx
        )
# concentration constraints
concentration_constraint_LHS = (
        + inner(c[0], s[0]) * dx
        + inner(c[1], s[1]) * dx
        + inner(chiT, s[2]) * dx
        )
concentration_constraint_RHS = (
        + inner(nT/(3*volume), s[0]) * dx
        + inner(nT/(3*volume), s[1]) * dx
        + inner(1, s[2]) * dx
        )
# constraint coming from integrating the volumetric equation of state
pressure_constraint_LHS = (
        + inner(p/T, s4) * dx
        )
pressure_constraint_RHS = (
        + inner(R*nT/volume, s4) * dx
        )

# multiply first 4 equations with -1 such that the A00 block is SPD
F = (- augmented_OSM_LHS + augmented_OSM_RHS
     - continuity_LHS + continuity_RHS
     - heat_OSM_LHS + heat_OSM_RHS
     - heat_continuity_LHS + heat_continuity_RHS
     + concentration_constraint_LHS - concentration_constraint_RHS
     + pressure_constraint_LHS - pressure_constraint_RHS
     )

Print("Building nonlinear variational problem...")
appctx = {}
pre_function_callback = None

if pc != "vanka":
    def get_M_RHS(T, chi, p):  # utility function for constructing the components of RHS matrix
        cT = p / (R*T)
        chiT = sum(chi)
        chi_normalised = as_vector([chi[i]/chiT for i in range(ncomp)])
        c = as_vector([cT*chi_normalised[i] for i in range(ncomp)])
        rho = sum(mass[i]*c[i] for i in range(ncomp))
        omega = as_vector([mass[i]*c[i]/rho for i in range(ncomp)])
        v = as_vector([J[i]/(mass[i]*c[i]) for i in range(ncomp)])

        frac = R*T/cT * elem_div(outer(c, c), D)
        sum_frac = sum(frac[i, :] for i in range(ncomp))
        M = diag(sum_frac) - frac
        M_gamma = M + gamma*outer(omega, omega)

        kmix = (0.5 * (k_He*k_Ar*k_Kr)/(chi[0]*k_Ar*k_Kr + chi[1]*k_He*k_Kr + chi[2]*k_He*k_Ar)
                + 0.5 * (k_He*chi[0] + k_Ar*chi[1] + k_Kr*chi[2])
                )
        M_tilde00 = (5/2 * p)**2 / (T * kmix)

        mathcal_D = [0 for i in range(ncomp)]
        for i in range(ncomp):
            mathcal_D[i] = sum(A[i,j]*mass[j]*c[j] for j in range(ncomp)) / rho

        m_tilde0 = [0 for i in range(ncomp)]
        for i in range(ncomp):
            m_tilde0[i] = - 5/2 * p / (T * kmix) * sum(M[i,j] * mathcal_D[j] for j in range(ncomp))

        return M_gamma, M_tilde00, m_tilde0

    # approximate Schur complement
    class Mass(AuxiliaryOperatorPC):
        def form(self, pc, test, trial):
            Z = test.function_space()
            (w0, w1, w2, w3) = split(test)
            w = as_vector([w1, w2, w3])
            (T, chi_aux1, chi_aux2, chi_aux3) = split(trial)
            chi_aux = as_vector([chi_aux1, chi_aux2, chi_aux3])

            AL_param0 = appctx["AL_param0"]
            AL_param = appctx["AL_param"]
            p_constant = appctx["p_constant"]

            a = (sum(-p_constant*inner(chi_aux[i]/AL_param[i], w[i])*dx for i in range(ncomp))
                 + 5/2 * R / AL_param0 * inner(T, w0) * dx)
            bcs = [FixAtPointBC(Z.sub(1), 0, Constant([0,0])),
                   FixAtPointBC(Z.sub(2), 0, Constant([0,0])),
                   FixAtPointBC(Z.sub(3), 0, Constant([0,0])),]
            return (a, bcs)

    # defining pre function callback for NLVS
    p_constant = Constant(0)
    appctx["p_constant"] = p_constant
    AL_param0 = Constant(0)
    appctx["AL_param0"] = AL_param0
    AL_param = Constant(ncomp*[0])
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

        # interpolating current M_RHS
        (v0_, J1_, J2_, J3_, T_, chi_aux1_, chi_aux2_, chi_aux3_, lambda1_, lambda2_, lambda3_, p_) = split(cursol)
        chi_aux_ = as_vector([chi_aux1_, chi_aux2_, chi_aux3_])
        lambda__ = as_vector([lambda1_, lambda2_, lambda3_])
        chi_ = as_vector([chi_aux_[i] + lambda__[i] for i in range(ncomp)])
        M_gamma, M_tilde00, m_tilde0 = get_M_RHS(T_, chi_, p_)
        Q00 = FunctionSpace(Z.mesh().unique(), "DG", degree=degree)
        Q01 = VectorFunctionSpace(Z.mesh().unique(), "DG", degree=degree, dim=len(m_tilde0))
        Q11 = TensorFunctionSpace(Z.mesh().unique(), "DG", degree=degree, shape=M_gamma.ufl_shape)
        q00 = Function(Q00).interpolate(ND1*M_tilde00/cT)
        q01 = Function(Q01).interpolate(as_vector([ND2*m_tilde0[i]/(cT*mass[i]*c[i]) for i in range(ncomp)]))
        q10 = Function(Q01).interpolate(ND3*as_vector(m_tilde0))
        q11 = Function(Q11).interpolate(as_vector([[(M_gamma[i,j] + ND4*m_tilde0[i]*m_tilde0[j]/M_tilde00)/(mass[j]*c[j]) for i in range(ncomp)] for j in range(ncomp)]))

        # finding min and max values of M_gamma_tilde
        M_RHS_max = np.zeros((ncomp+1, ncomp+1))
        M_RHS_min = np.zeros((ncomp+1, ncomp+1))
        M_RHS_avg = np.zeros((ncomp+1, ncomp+1))

        with q00.dat.vec as qvec:
            qmax = qvec.max()[1]
            qmin = qvec.min()[1]
            qavg = qvec.sum()/(qvec.getSize())
        M_RHS_max[0,0] = qmax
        M_RHS_min[0,0] = qmin
        M_RHS_avg[0,0] = qavg

        for i in range(ncomp):
            with q01.dat.vec as qvec:
                qmax = qvec.strideMax(i)[1]
                qmin = qvec.strideMin(i)[1]
                qavg = qvec.strideSum(i)/(qvec.getSize()/ncomp)
            M_RHS_max[0, i+1] = qmax
            M_RHS_min[0, i+1] = qmin
            M_RHS_avg[0, i+1] = qavg

        for i in range(ncomp):
            with q10.dat.vec as qvec:
                qmax = qvec.strideMax(i)[1]
                qmin = qvec.strideMin(i)[1]
                qavg = qvec.strideSum(i)/(qvec.getSize()/ncomp)
            M_RHS_max[i+1, 0] = qmax
            M_RHS_min[i+1, 0] = qmin
            M_RHS_avg[i+1, 0] = qavg

        for i in range(ncomp):
            for j in range(ncomp):
                with q11.dat.vec as qvec:
                    qmax = qvec.strideMax(3*i+j)[1]
                    qmin = qvec.strideMin(3*i+j)[1]
                    qavg = qvec.strideSum(3*i+j)/(qvec.getSize()/np.prod(M_gamma.ufl_shape))
                M_RHS_max[i+1, j+1] = qmax
                M_RHS_min[i+1, j+1] = qmin
                M_RHS_avg[i+1, j+1] = qavg

        def signif(x, p):  # utility function for printing min and max values of M_gamma_tilde
            x = np.asarray(x)
            x_positive = np.where(np.isfinite(x) & (x != 0), np.abs(x), 10**(p-1))
            mags = 10 ** (p - 1 - np.floor(np.log10(x_positive)))
            return np.round(x * mags) / mags

        # printing min and max values of M_gamma_tilde
        Print(f"Max value of entries of M_RHS currently are \n {signif(M_RHS_max, 3)}")
        Print(f"Min value of entries of M_RHS currently are \n {signif(M_RHS_min, 3)}")
        Print(f"Avg value of entries of M_RHS currently are \n {signif(M_RHS_avg, 3)}")

        AL_param.assign(0.1*np.diag(M_RHS_avg)[1:])
        AL_param0.assign(0.0025*np.diag(M_RHS_avg)[0])
        p_constant.assign(Constant(cursol.subfunctions[-1]))

    # augmented Lagrangian term
    F += inner((5/2 * div(p*v0) + r0) * AL_param0, div(tau0)) * dx
    F += inner(elem_mult(elem_div(div(J), mass) - r, AL_param), div(tau)) * dx
    pre_function_callback = update_AL_params

bcs = [EquationBC(inner(dot(as_vector([-1, 0]),normal) - dot(5/2*p*v0, normal), dot(tau0, normal)) * ds(tuple(label_heated)) == 0, z, label_heated, V=Z.sub(0)), # boundary condition on thermal velocity on heated wall, q is 1 after nondimensionalising
       DirichletBC(Z.sub(0), 0, label_insulated),
       DirichletBC(Z.sub(1), 0, label_insulated),
       DirichletBC(Z.sub(1), 0, label_heated),
       DirichletBC(Z.sub(1), 0, label_cooled),
       DirichletBC(Z.sub(2), 0, label_insulated),
       DirichletBC(Z.sub(2), 0, label_heated),
       DirichletBC(Z.sub(2), 0, label_cooled),
       DirichletBC(Z.sub(3), 0, label_insulated),
       DirichletBC(Z.sub(3), 0, label_heated),
       DirichletBC(Z.sub(3), 0, label_cooled),
       FixAtPointBC(Z.sub(5), 0, Constant([0,0])),
       FixAtPointBC(Z.sub(6), 0, Constant([0,0])),
       FixAtPointBC(Z.sub(7), 0, Constant([0,0])),
       ]
NLVP = NonlinearVariationalProblem(F, z, bcs=bcs)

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
        "snes_ksp_ew": None,
        "snes_ksp_ew_rtolmax": 1e-3,
        "ksp_atol": 1e-9,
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
            "pc_fieldsplit_0_fields": "0,1,2,3,4,5,6,7",
            "pc_fieldsplit_1_fields": "8,9,10,11",
            "fieldsplit_0": lu_sp,
            "fieldsplit_1": {
                "ksp_type": "gmres",
                "ksp_convergence_test": "skip",
                "ksp_max_it": ncomp + 1,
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
            "pc_fieldsplit_2_fields": "8,9,10,11",
            "fieldsplit_0": star_sp,
            "fieldsplit_1": mass_sp,
            "fieldsplit_2": {
                "ksp_type": "gmres",
                "ksp_atol": 1e-12,
                "pc_type": "none"
                },
            },
        }

vertex_vanka_sp = {
        "mat_type": "matfree",
        "snes_monitor": None,
        "snes_converged_reason": None,
        "snes_view": ":snes_view.log",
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
            "pc_fieldsplit_0_fields": "0,1,2,3,4,5,6,7",
            "pc_fieldsplit_1_fields": "8,9,10,11",
            "fieldsplit_0": lu_sp,
            "fieldsplit_1": {
                "ksp_type": "gmres",
                "ksp_convergence_test": "skip",
                "ksp_max_it": ncomp + 1,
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
            "pc_fieldsplit_0_fields": "0,1,2,3,4,5,6,7",
            "pc_fieldsplit_1_fields": "8,9,10,11",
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
                "ksp_type": "gmres",
                "ksp_atol": 1e-12,
                "pc_type": "none"
                },
            },
        }

AL_sp = {  # doesn't work yet because of a MG-EquationBC bug
        "mat_type": "matfree",
        "snes_monitor": None,
        "snes_converged_reason": None,
        "snes_view": ":snes_view.log",
        "snes_max_it": 20,
        "snes_ksp_ew": None,
        "snes_ksp_ew_rtolmax": 1e-3,
        "ksp_type": "fgmres",
        "ksp_monitor": None,
        "ksp_converged_rate": None,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "additive",
        "pc_fieldsplit_0_fields": "0",
        "pc_fieldsplit_1_fields": "1",
        "pc_fieldsplit_2_fields": "2",
        "pc_fieldsplit_3_fields": "3",
        "pc_fieldsplit_4_fields": "4,5,6,7",
        "pc_fieldsplit_5_fields": "8,9,10,11",
        "fieldsplit": {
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
        "fieldsplit_4": mass_sp,
        "fieldsplit_5": {
            "ksp_type": "gmres",
            "ksp_max_it": ncomp,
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
(v0, J1, J2, J3, T, chi_aux1, chi_aux2, chi_aux3, lambda1, lambda2, lambda3, p) = z.subfunctions
v0.interpolate(Constant([-2/5, 0]))
T.interpolate(Constant(1))
p.interpolate(Constant(1))
lambda1.interpolate(Constant(1/3))
lambda2.interpolate(Constant(1/3))
lambda3.interpolate(Constant(1/3))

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

    J = [J1, J2, J3]
    v_out = []
    c_out = []
    chi_out = []
    for i in range(ncomp):
        J[i].rename(f"J{i+1}")
        v_out.append(Function(V, name=f"v{i+1}").interpolate(v[i]))
        c_out.append(Function(Q, name=f"c{i+1}").interpolate(c[i]))
        chi_out.append(Function(Q, name=f"chi{i+1}").interpolate(chi[i]))
    cT_out = Function(Q, name="cT").interpolate(cT)
    chiT_out = Function(Q, name="chiT").interpolate(chiT)
    q_out = assemble(project(5/2*cT*R*T*v0, V))
    q_out.rename("q")
    mavg = Function(V, name="mavg").interpolate(vbulk - vbulk_exact)
    mf = Function(Q, name="mf").interpolate(chiT - 1)
    T.rename("T")
    v0.rename("v0")
    p.rename("p")

    file = VTKFile(f"output/gas_separation_levels{args.levels}_degree{degree}.pvd")
    file.write(mf, mavg, q_out, v0,
               J[0], J[1], J[2],
               T, *v_out, *c_out, *chi_out,
               chiT_out, cT_out, p)

