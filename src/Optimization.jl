using LinearAlgebra

function contract_veeg(WG::AbstractMatrix{Float64}, Vee_grid::Array{Float64, 4})
    N, Ng = size(WG)
    
    # Contraction of first dimension: WG(N,Ng) * V(N,N,N,N) => C1(Ng,N,N,N)
    M1 = reshape(Vee_grid, N, N^3)                  # V(N,N,N,N) => M1(N,N^3)
    C1 = Matrix{Float64}(undef, Ng, N^3)
    mul!(C1, WG', M1)                               # WG'(Ng,N) * M1(N,N^3) => C1(Ng, N^3)
    R1 = reshape(C1, Ng, N, N, N)                   # C1(Ng,N^3) => R1(Ng,N,N,N)

    # Contracion of second dimension: WG(N,Ng) * R1(Ng,N,N,N) => R1(Ng,N,N,Ng)
    P2 = permutedims(R1, (2, 3, 4, 1))             # R1(Ng,N,N,N) => P2(N,N,N,Ng)
    M2 = reshape(P2, N, N * N * Ng)                 # P2(N,N,N,Ng) => M2(N,N^2*Ng)
    C2 = Matrix{Float64}(undef, Ng, N * N * Ng)
    mul!(C2, WG', M2)                               # WG'(Ng,N) * M2(N,N^2*Ng) => C2(Ng, N^2*Ng)
    R2 = reshape(C2, Ng, N, N, Ng)                  # C2(Ng,N^2*Ng) => R2(Ng,N,N,Ng)

    # Contracion of second dimension: WG(N,Ng) * R2(Ng,N,N,Ng) => R3(Ng,N,Ng,Ng)
    P3 = permutedims(R2, (2, 3, 4, 1))             # R2(Ng,N,N,Ng) => P3(N,N,Ng,Ng)
    M3 = reshape(P3, N, N * Ng * Ng)                # P3(N,N,Ng,Ng) => M3(N,N*Ng^2)
    C3 = Matrix{Float64}(undef, Ng, N * Ng * Ng)
    mul!(C3, WG', M3)                               # WG'(Ng,N) * M3(N,N*Ng^2) => C3(Ng, N*Ng^2)
    R3 = reshape(C3, Ng, N, Ng, Ng)                 # C3(Ng,N*Ng^2) => R3(Ng,N,Ng,Ng)

    # Contracion of second dimension: WG(N,Ng) * R3(Ng,N,Ng,Ng) => R4(Ng,Ng,Ng,Ng)
    P4 = permutedims(R3, (2, 3, 4, 1))             # R3(Ng,N,Ng,Ng) => P4(N,Ng,Ng,Ng)
    M4 = reshape(P4, N, Ng * Ng * Ng)               # P4(N,Ng,Ng,Ng) => M4(N,Ng^3)
    C4 = Matrix{Float64}(undef, Ng, Ng * Ng * Ng)
    mul!(C4, WG', M4)                               # WG'(Ng,N) * M4(N,Ng^3) => C4(Ng, N*Ng^3)
    R4 = reshape(C4, Ng, Ng, Ng, Ng)                # C4(Ng,Ng^3) => R4(Ng,Ng,Ng,Ng)

    # Permute to go back to start
    P5 = permutedims(R4, (2, 3, 4, 1))             # R4(Ng,Ng,Ng,Ng) => P5(Ng,Ng,Ng,Ng)

    return P5
end

function build_matrices(a::AbstractVector{Float64}, b::AbstractVector{Float64}, cache::GridIntegralCache; use_tensor::Bool=true)
    if use_tensor
        return build_matrices_tensor(a, b, cache)
    else
        return build_matrices_loops(a, b, cache)
    end
end

function build_matrices_tensor(a::AbstractVector{Float64}, b::AbstractVector{Float64}, cache::GridIntegralCache)
    Ng = length(a)
    G = eval_gumbel_matrix(a, b, cache.grid)
    WG = cache.weights .* G

    tmp = Matrix{Float64}(undef, size(cache.S_grid, 1), Ng)

    Sg = Matrix{Float64}(undef, Ng, Ng)
    mul!(tmp, cache.S_grid, WG)
    mul!(Sg, WG', tmp)

    hg = Matrix{Float64}(undef, Ng, Ng)
    mul!(tmp, cache.h_grid, WG)
    mul!(hg, WG', tmp)

    Veeg = contract_veeg(WG, cache.Vee_grid)
    return Sg, hg, Veeg
end

# Build matrices for SCF
function build_matrices_loops(a::AbstractVector{Float64}, b::AbstractVector{Float64}, cache::GridIntegralCache)
    # Número de funções Gumbel
    Ng = length(a)
    G = eval_gumbel_matrix(a, b, cache.grid)

    Sg = Matrix{Float64}(undef, Ng, Ng)
    hg = Matrix{Float64}(undef, Ng, Ng)
    Veeg = Array{Float64, 4}(undef, Ng, Ng, Ng, Ng)

    # Building S and h blocks using diagonal symmetry
    for u in 1:Ng, v in 1:u
        Sg_val = calc_Sg_uv(u, v, G, cache)
        hg_val = calc_hg_uv(u, v, G, cache)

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
                veeg_val = calc_Veeg_uvmn(u, v, m, n, G, cache)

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

build_matrices(a::AbstractVector{Float64}, b::AbstractVector{Float64}, grid, weights; Z=2.0) =
    build_matrices(a, b, build_grid_cache(grid, weights; Z=Z))

function solve_lin_coef(Sg, hg, Veeg; c_init=nothing, max_iters=100, tol=1e-13, scf_iters=nothing, scf_tol=nothing)
    scf_tol = isnothing(scf_tol) ? 1e-8 : Float64(scf_tol)
    N = size(hg, 1)

    # Initial guess: Fg = hg
    Fg = copy(hg)
    P = Matrix{Float64}(undef, N, N)

    if c_init === nothing
        _, C = eigen(Symmetric(Fg), Symmetric(Sg))
        c = C[:, 1]
    else
        c = copy(c_init)
    end

    c ./= sqrt(c' * Sg * c)
    P .= 2.0 .* (c * c')

    E_total_old = 0.0

    # Start SCF loop
    for iter in 1:max_iters
        if scf_iters !== nothing
            scf_iters[] += 1
        end
        # calculate new Fg
        Fg .= hg
        @inbounds for u in 1:N, v in 1:N
            g_uv = 0.0
            for m in 1:N, n in 1:N
                g_uv += P[m, n] * (Veeg[u, v, m, n] - 0.5 * Veeg[u, m, v, n])
            end
            Fg[u, v] += g_uv
        end

        # Solve de equation for new c
        _, C = eigen(Symmetric(Fg), Symmetric(Sg))
        c = C[:, 1]
        c ./= sqrt(c' * Sg * c)
        P .= 2.0 .* (c * c')

        # Calculate energy
        E_total = 0.5 * sum(P .* (hg + Fg))

        # Convergence check
        if abs(E_total - E_total_old) < scf_tol
            return E_total, c
        end

        E_total_old = E_total
    end

    @warn "SCF did not converge after $max_iters iterations!"
    return E_total_old, c
end

function evaluate_gcm(params::Vector{Float64}, cache::GridIntegralCache; c_init=nothing, scf_iters=nothing, scf_tol=nothing)
    Ng = length(params) ÷ 2
    @views begin
        a = params[1:Ng]
        b = params[Ng+1:end]
    end

    # if any(x -> x <= 1e-4, a)
    #     return 1e6, zeros(Ng)
    # end

    Sg, hg, Veeg = build_matrices(a, b, cache, use_tensor=true)
    return solve_lin_coef(Sg, hg, Veeg; c_init=c_init, scf_iters=scf_iters)
end

evaluate_gcm(params::Vector{Float64}, grid, weights; Z=2.0, c_init=nothing, scf_iters=nothing, scf_tol=nothing) =
    evaluate_gcm(params, build_grid_cache(grid, weights; Z=Z); c_init=c_init, scf_iters=scf_iters, scf_tol=scf_tol)

objective_energy(params::Vector{Float64}, cache::GridIntegralCache; c_init=nothing, scf_iters=nothing, scf_tol=nothing) =
    first(evaluate_gcm(params, cache; c_init=c_init, scf_iters=scf_iters, scf_tol=scf_tol))

objective_energy(params::Vector{Float64}, grid, weights; Z=2.0, c_init=nothing, scf_iters=nothing, scf_tol=nothing) =
    first(evaluate_gcm(params, grid, weights; Z=Z, c_init=c_init, scf_iters=scf_iters, scf_tol=scf_tol))