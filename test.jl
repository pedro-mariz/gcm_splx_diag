using Pkg
Pkg.activate(".")

using Revise
using Optim
using gcm_splx_diag

# Malha e cache da quadratura (montados uma única vez)
grid, weights = even_tempered_grid(-7.0, 18.0, 35)
cache = build_grid_cache(grid, weights; Z=2.0)

p0 = [0.8, 1.0, 1.3, 2.1, 2.5, -1.5, -0.4, 1.1, 1.7, 3.0]
# p0 = [1.0, 1.3, 2.1, -0.4, 1.1, 1.7]

opts = Optim.Options(
    iterations = 300,
    f_reltol = 1e-7,
    x_abstol = 1e-6,
    show_trace = true,
    show_every = 1
)

n_evals_base = Ref(0)
scf_iters_base = Ref(0)

function obj(p)
    n_evals_base[] += 1
    E, _ = evaluate_gcm(p, cache; scf_iters=scf_iters_base)
    return E
end

# Otimização
res_base = optimize(
    p -> obj(p),
    p0,
    NelderMead(),
    opts
)

res_base = optimize(
    p -> obj(p),
    res_base.minimizer,
    NelderMead(),
    opts
)

res_base = optimize(
    p -> obj(p),
    res_base.minimizer,
    NelderMead(),
    opts
)

c_state = Ref{Union{Nothing, Vector{Float64}}}(nothing)
n_evals_warm = Ref(0)
scf_iters_warm = Ref(0)

function obj_with_cinit(p)
    n_evals_warm[] += 1
    E, c_out = evaluate_gcm(p, cache; c_init = c_state[], scf_iters=scf_iters_warm)
    if isfinite(E) && E < 1e5
        c_state[] = c_out
    end
    return E
end

res_warm = optimize(
    obj_with_cinit,
    p0,
    NelderMead(),
    opts
)

res_warm = optimize(
    obj_with_cinit,
    res_warm.minimizer,
    NelderMead(),
    opts
)

res_warm = optimize(
    obj_with_cinit,
    res_warm.minimizer,
    NelderMead(),
    opts
)

println("Sem c_init | E = ", Optim.minimum(res_base), " | iters = ", Optim.iterations(res_base), " | evals = ", n_evals_base[], " | scf/evals = ", scf_iters_base[]/n_evals_base[])
println("Com c_init | E = ", Optim.minimum(res_warm), " | iters = ", Optim.iterations(res_warm), " | evals = ", n_evals_warm[], " | scf/evals = ", scf_iters_warm[]/n_evals_warm[])