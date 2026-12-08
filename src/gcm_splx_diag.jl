module gcm_splx_diag

# External packages
using LinearAlgebra

# Package files
include("Atoms.jl")
include("Kernels.jl")
include("Quadrature.jl")
include("Optimization.jl")

# Exported public API
export S_int, T_int, Vn_int, Vee_int, h_int, GridIntegralCache, build_grid_cache,
       AbstractKernel, GumbelKernel, AsGumbelKernel, nparams, eval_kernel, eval_basis_matrix,
       even_tempered_grid, calc_Sg_uv, calc_hg_uv, calc_Veeg_uvmn,
       build_matrices, solve_lin_coef, evaluate_gcm, objective_energy

end # module