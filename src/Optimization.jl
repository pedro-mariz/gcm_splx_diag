using LinearAlgebra

# Build matrices for SCF
function build_matrices(a::Vector{Float64}, b::Vector{Float64}, cache::GridIntegralCache)
    # Número de funções Gumbel
    Ng = length(a)

    Sg = Matrix{Float64}(undef, Ng, Ng)
    hg = Matrix{Float64}(undef, Ng, Ng)
    Veeg = Array{Float64, 4}(undef, Ng, Ng, Ng, Ng)

    # Building S and h blocks using diagonal symmetry
    for u in 1:Ng, v in 1:u
        Sg_val = calc_Sg_uv(a[u], b[u], a[v], b[v], cache)
        hg_val = calc_hg_uv(a[u], b[u], a[v], b[v], cache)

        # Assing to both diagonals
        Sg[u, v], Sg[v, u] = Sg_val, Sg_val
        hg[u, v], hg[v, u] = hg_val, hg_val
    end # uv

    for u in 1:Ng, v in 1:u
        # Triangular index for (u,v), same as counting up all pairs such that v <= u.
        # Its a geometric series for the number of elements in each line (below the diagonal):
        # [sum up to (u - 1)] (number of elements in lines before) plus [v] (number of elements in the current line)
        uv = (u * (u - 1)) ÷ 2 + v

        for m in 1:Ng, n in 1:m
            # Triangular index for (m,n)
            mn = (m * (m - 1)) ÷ 2 + n

            # Calculate only if it is the upper diagonal block of tensor
            if uv >= mn
                veeg_val = calc_Veeg_uvmn(
                    a[u], b[u], a[v], b[v],
                    a[m], b[m], a[n], b[n],
                    cache
                )

                # Assing all symmetric elements
                Veeg[u, v, m, n] = veeg_val
                # m|n permutation
                Veeg[u, v, n, m] = veeg_val
                # u|v permutations
                Veeg[v, u, m, n] = veeg_val
                Veeg[v, u, n, m] = veeg_val
                # uv|mn permutations
                Veeg[m, n, u, v] = veeg_val
                Veeg[n, m, u, v] = veeg_val
                Veeg[m, n, v, u] = veeg_val
                Veeg[n, m, v, u] = veeg_val
            end # uv >= mn
        end # mn
    end # uv

    return Sg, hg, Veeg
end

build_matrices(a::Vector{Float64}, b::Vector{Float64}, grid, weights; Z=2.0) =
    build_matrices(a, b, build_grid_cache(grid, weights; Z=Z))

function solve_lin_coef(Sg, hg, Veeg; max_iters=100, tol=1e-8)
    N = size(hg, 1)

    # Initial guess: Fg = hg
    Fg = copy(hg)

    # Solve the equation Fg*c = Sg*c*e
    E_val, C = eigen(Fg, Sg)
    
    # Get 1s coeficients and density matrix
    c = C[:, 1]
    c ./= sqrt(c' * Sg * c)
    P = 2.0 * (c * c')

    E_total_old = 0.0

    # Start SCF loop
    for iter in 1:max_iters
        # calculate new Fg
        Fg .= hg
        for u in 1:N, v in 1:N
            g_uv = 0.0
            for m in 1:N, n in 1:N
                g_uv += P[m, n] * (Veeg[u, v, m, n] - 0.5 * Veeg[u, m, v, n])
            end
            Fg[u, v] += g_uv
        end

        # Solve de equation for new c
        E_val, C = eigen(Fg, Sg)
        c = C[:, 1]
        c ./= sqrt(c' * Sg * c)
        P = 2.0 * (c * c')

        # Calculate energy
        E_total = 0.5 * sum(P .* (hg + Fg))

        # Convergence check
        if abs(E_total - E_total_old) < tol
            return E_total, c
        end

        E_total_old = E_total
    end

    @warn "SCF did not converge after $max_iters iterations!"
    return E_total_old, c
end

function evaluate_gcm(params::Vector{Float64}, cache::GridIntegralCache)
    Ng = length(params) ÷ 2
    a = params[1:Ng]
    b = params[Ng+1:end]

    if any(a .<= 1e-4)
        return 1e6, zeros(Ng)
    end

    Sg, hg, Veeg = build_matrices(a, b, cache)
    return solve_lin_coef(Sg, hg, Veeg)
end

evaluate_gcm(params::Vector{Float64}, grid, weights; Z=2.0) =
    evaluate_gcm(params, build_grid_cache(grid, weights; Z=Z))

objective_energy(params::Vector{Float64}, cache::GridIntegralCache) =
    first(evaluate_gcm(params, cache))

objective_energy(params::Vector{Float64}, grid, weights; Z=2.0) =
    first(evaluate_gcm(params, grid, weights; Z=Z))