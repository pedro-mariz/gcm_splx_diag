using Pkg
Pkg.activate(".")

using Revise
using Optim
using gcm_splx_diag

# Malha e cache da quadratura (montados uma única vez)
grid, weights = even_tempered_grid(-9.0, 25.0, 50)
cache = build_grid_cache(grid, weights; Z=2.0)

# p0 = [ 0.8,  1.0,  1.2,  1.4,  2.0,  2.2,  2.4,  2.6,  2.8,
#       -2.0, -1.0, -0.5,  0.0,  1.0,  2.0,  3.0,  4.0,  5.0]
p0 = [  0.9,  1.1,  1.3
       -0.3,  0.9,  1.2]

opts = Optim.Options(
    iterations = 300,
    f_abstol = 1e-12,
    x_abstol = 1e-8,
    show_trace = true,
    show_every = 50
)

function obj(p)
    # n_evals_base[] += 1
    E, _ = evaluate_gcm(p, cache)
    return E
end

# Otimização
res = let p_init = p0, E_iter = [], r = nothing
    for i in 1:10
        r = optimize(
            p -> obj(p),
            p_init,
            NelderMead(),
            opts
        )
        push!(E_iter, r.minimum)
        p_init = r.minimizer
    end
    (E_iter, r)
end

En = let En = []
    for n in 8:70
        grid, weights = even_tempered_grid(-7.0, 18.0, n)
        cache = build_grid_cache(grid, weights; Z=2.0)
        try 
            E, _ = evaluate_gcm(res[2].minimizer, cache)
            push!(En, E)
        catch e
            push!(En, e)
        end
    end
    En
end