using Pkg
Pkg.activate(".")

using Revise
using Optim
using gcm_splx_diag

function get_output_params(result, cache)
    params = result.minimizer
    if size(p0_fixed, 1) > 0
        params = reshape([reshape(p0_fixed, :, 2); reshape(params, :, 2)], :, 1)[:]
    end
    c = evaluate_gcm(params, cache)[2]
    params = [c reshape(params, :, 2)]
    p = sortperm(@view params[:, end])
    return params[p, :]
end

# Malha e cache da quadratura (montados uma única vez)
grid, weights = even_tempered_grid(-9.0, 30.0, 70)
cache = build_grid_cache(grid, weights; Z=2.0)

# p0 = [ 0.8,  1.0,  1.2,  1.4,  2.0,  2.2,  2.4,  2.6,  2.8,
#       -2.0, -1.0, -0.5,  0.0,  1.0,  2.0,  3.0,  4.0,  5.0]
p0_fixed = []
p0 = [ 0.0, 0.489987, -0.190943, -0.348586, 0.0473221, 0.0723706, 0.00625, 0.329678,
        -1.475, -0.465471, 0.387518, 0.68806, 1.63096, 2.45811, 5.275, 7.0]
opts = Optim.Options(
    iterations = 300,
    f_abstol = 1e-12,
    x_abstol = 1e-10,
    show_trace = true,
    show_every = 50
)

function obj(p)
    # n_evals_base[] += 1
    if size(p0_fixed, 1) > 0
        p = reshape([reshape(p0_fixed, :, 2); reshape(p, :, 2)], :, 1)[:]
    end
    E, _ = evaluate_gcm(p, cache, scf_tol=1e-14)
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