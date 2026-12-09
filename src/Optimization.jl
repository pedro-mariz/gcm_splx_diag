using LinearAlgebra

function _jacobi_eigen_generic(A::AbstractMatrix{T};
                               max_sweeps::Int=120,
                               tol::T=T(eps(T))^2) where {T<:AbstractFloat}
    n = size(A, 1)
    D = Matrix{T}(A)
    V = Matrix{T}(I, n, n)
    two = T(2.0)
    one_t = one(T)
    zero_t = zero(T)

    for _ in 1:max_sweeps
        max_val = zero_t
        p, q = 1, 2
        for i in 1:(n - 1), j in (i + 1):n
            val = abs(D[i, j])
            if val > max_val
                max_val = val
                p, q = i, j
            end
        end
        if max_val <= tol
            break
        end

        app, aqq, apq = D[p, p], D[q, q], D[p, q]
        τ = (aqq - app) / (two * apq)
        t = τ >= zero_t ? inv(τ + sqrt(one_t + τ^2)) : -inv(-τ + sqrt(one_t + τ^2))
        c = inv(sqrt(one_t + t^2))
        s = t * c

        for k in 1:n
            if k != p && k != q
                dkp, dkq = D[k, p], D[k, q]
                D[k, p] = D[p, k] = c * dkp - s * dkq
                D[k, q] = D[q, k] = s * dkp + c * dkq
            end
        end
        D[p, p] = app - t * apq
        D[q, q] = aqq + t * apq
        D[p, q] = D[q, p] = zero_t

        for k in 1:n
            vkp, vkq = V[k, p], V[k, q]
            V[k, p] = c * vkp - s * vkq
            V[k, q] = s * vkp + c * vkq
        end
    end

    vals = diag(D)
    order = sortperm(vals)
    return vals[order], V[:, order]
end

function _gen_eigen_lowest(F::AbstractMatrix{T}, S::AbstractMatrix{T}) where {T<:LinearAlgebra.BlasFloat}
    _, C = eigen(Symmetric(F), Symmetric(S))
    return C[:, 1]
end

function _gen_eigen_lowest(F::AbstractMatrix{T}, S::AbstractMatrix{T}) where {T<:AbstractFloat}
    L = cholesky(Symmetric(Matrix{T}(S))).L
    F_tilde = Matrix{T}((L \ Matrix{T}(F)) / L')
    _, vecs_tilde = _jacobi_eigen_generic(F_tilde)
    return L' \ vecs_tilde[:, 1]
end

function contract_veeg(WG::AbstractMatrix{T1}, Vee_grid::AbstractArray{T2, 4}) where {T1<:Real, T2<:Real}
    T = float(promote_type(T1, T2))
    WG_t = Matrix{T}(WG)
    V_t = Array{T, 4}(Vee_grid)
    N, Ng = size(WG_t)
    
    # Contraction of first dimension: WG(N,Ng) * V(N,N,N,N) => C1(Ng,N,N,N)
    M1 = reshape(V_t, N, N^3)                       # V(N,N,N,N) => M1(N,N^3)
    C1 = Matrix{T}(undef, Ng, N^3)
    mul!(C1, WG_t', M1)                             # WG'(Ng,N) * M1(N,N^3) => C1(Ng, N^3)
    R1 = reshape(C1, Ng, N, N, N)                   # C1(Ng,N^3) => R1(Ng,N,N,N)

    # Contracion of second dimension: WG(N,Ng) * R1(Ng,N,N,N) => R1(Ng,N,N,Ng)
    P2 = permutedims(R1, (2, 3, 4, 1))              # R1(Ng,N,N,N) => P2(N,N,N,Ng)
    M2 = reshape(P2, N, N * N * Ng)                 # P2(N,N,N,Ng) => M2(N,N^2*Ng)
    C2 = Matrix{T}(undef, Ng, N * N * Ng)
    mul!(C2, WG_t', M2)                             # WG'(Ng,N) * M2(N,N^2*Ng) => C2(Ng, N^2*Ng)
    R2 = reshape(C2, Ng, N, N, Ng)                  # C2(Ng,N^2*Ng) => R2(Ng,N,N,Ng)

    # Contracion of second dimension: WG(N,Ng) * R2(Ng,N,N,Ng) => R3(Ng,N,Ng,Ng)
    P3 = permutedims(R2, (2, 3, 4, 1))              # R2(Ng,N,N,Ng) => P3(N,N,Ng,Ng)
    M3 = reshape(P3, N, N * Ng * Ng)                # P3(N,N,Ng,Ng) => M3(N,N*Ng^2)
    C3 = Matrix{T}(undef, Ng, N * Ng * Ng)
    mul!(C3, WG_t', M3)                             # WG'(Ng,N) * M3(N,N*Ng^2) => C3(Ng, N*Ng^2)
    R3 = reshape(C3, Ng, N, Ng, Ng)                 # C3(Ng,N*Ng^2) => R3(Ng,N,Ng,Ng)

    # Contracion of second dimension: WG(N,Ng) * R3(Ng,N,Ng,Ng) => R4(Ng,Ng,Ng,Ng)
    P4 = permutedims(R3, (2, 3, 4, 1))              # R3(Ng,N,Ng,Ng) => P4(N,Ng,Ng,Ng)
    M4 = reshape(P4, N, Ng * Ng * Ng)               # P4(N,Ng,Ng,Ng) => M4(N,Ng^3)
    C4 = Matrix{T}(undef, Ng, Ng * Ng * Ng)
    mul!(C4, WG_t', M4)                             # WG'(Ng,N) * M4(N,Ng^3) => C4(Ng, N*Ng^3)
    R4 = reshape(C4, Ng, Ng, Ng, Ng)                # C4(Ng,Ng^3) => R4(Ng,Ng,Ng,Ng)

    # Permute to go back to start
    P5 = permutedims(R4, (2, 3, 4, 1))              # R4(Ng,Ng,Ng,Ng) => P5(Ng,Ng,Ng,Ng)

    return P5
end

function build_matrices(kernel::AbstractKernel,
                        params::AbstractVector{<:Real},
                        cache::GridIntegralCache;
                        use_tensor::Bool=true)
    if use_tensor
        return build_matrices_tensor(kernel, params, cache)
    else
        return build_matrices_loops(kernel, params, cache)
    end
end

function build_matrices_tensor(kernel::AbstractKernel,
                               params::AbstractVector{<:Real},
                               cache::GridIntegralCache)
    G = eval_basis_matrix(kernel, params, cache.grid)
    T = promote_type(eltype(G), eltype(cache.weights), eltype(cache.S_grid),
                     eltype(cache.h_grid), eltype(cache.Vee_grid))
    G_t = Matrix{T}(G)
    Ng = size(G_t, 2)
    WG = cache.weights .* G_t

    tmp = Matrix{T}(undef, size(cache.S_grid, 1), Ng)

    Sg = Matrix{T}(undef, Ng, Ng)
    mul!(tmp, Matrix{T}(cache.S_grid), WG)
    mul!(Sg, WG', tmp)

    hg = Matrix{T}(undef, Ng, Ng)
    mul!(tmp, Matrix{T}(cache.h_grid), WG)
    mul!(hg, WG', tmp)

    Veeg = contract_veeg(WG, cache.Vee_grid)
    return Sg, hg, Veeg
end

# Build matrices for SCF
function build_matrices_loops(kernel::AbstractKernel,
                              params::AbstractVector{<:Real},
                              cache::GridIntegralCache)
    G = eval_basis_matrix(kernel, params, cache.grid)
    T = promote_type(eltype(G), eltype(cache.weights), eltype(cache.S_grid),
                     eltype(cache.h_grid), eltype(cache.Vee_grid))
    G_t = Matrix{T}(G)
    Ng = size(G, 2)

    Sg = Matrix{T}(undef, Ng, Ng)
    hg = Matrix{T}(undef, Ng, Ng)
    Veeg = Array{T, 4}(undef, Ng, Ng, Ng, Ng)

    # Building S and h blocks using diagonal symmetry
    for u in 1:Ng, v in 1:u
        Sg_val = T(calc_Sg_uv(u, v, G, cache))
        hg_val = T(calc_hg_uv(u, v, G, cache))

        Sg[u, v], Sg[v, u] = Sg_val, Sg_val
        hg[u, v], hg[v, u] = hg_val, hg_val
    end

    for u in 1:Ng, v in 1:u
        # Triangular index for (u,v), same as counting up all pairs such that v <= u.
        # Its a geometric series for the number of elements in each line (below the diagonal):
        # [sum up to (u - 1)] (number of elements in lines before) plus [v] (number of elements in the current line)
        uv = (u * (u - 1)) ÷ 2 + v
        for m in 1:Ng, n in 1:m
            # Triangular index for (m,n)

            # Calculate only if it is the upper diagonal block of tensor
            mn = (m * (m - 1)) ÷ 2 + n
            if uv >= mn
                veeg_val = T(calc_Veeg_uvmn(u, v, m, n, G_t, cache))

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
            end
        end
    end

    return Sg, hg, Veeg
end

function solve_lin_coef(Sg::AbstractMatrix{<:Real},
                        hg::AbstractMatrix{<:Real},
                        Veeg::AbstractArray{<:Real, 4};
                        c_init=nothing, max_iters::Int=100,
                        scf_iters=nothing, scf_tol=nothing)
    T = float(promote_type(eltype(Sg), eltype(hg), eltype(Veeg)))
    Sg_t = Matrix{T}(Sg)
    hg_t = Matrix{T}(hg)
    Veeg_t = Array{T, 4}(Veeg)

    scf_tol_eff = isnothing(scf_tol) ? 1e-8 : Float64(scf_tol)
    N = size(hg_t, 1)

    # Initial guess: Fg = hg
    Fg = copy(hg_t)
    P = Matrix{T}(undef, N, N)
    two_t = T(2.0)
    half_t = T(0.5)

    c = if c_init === nothing
        _gen_eigen_lowest(Fg, Sg_t)
    else
        Vector{T}(c_init)
    end

    c ./= sqrt(real(dot(c, Sg_t * c)))
    P .= two_t .* (c * c')

    E_total_old = zero(T)

    # Start SCF loop
    for _ in 1:max_iters
        if scf_iters !== nothing
            scf_iters[] += 1
        end
        # calculate new Fg
        Fg .= hg_t
        @inbounds for u in 1:N, v in 1:N
            g_uv = zero(T)
            for m in 1:N, n in 1:N
                g_uv += P[m, n] * (Veeg_t[u, v, m, n] - half_t * Veeg_t[u, m, v, n])
            end
            Fg[u, v] += g_uv
        end

        # Solve de equation for new c
        c = _gen_eigen_lowest(Fg, Sg_t)
        c ./= sqrt(real(dot(c, Sg_t * c)))
        P .= two_t .* (c * c')

        # Calculate energy
        E_total = half_t * sum(P .* (hg_t + Fg))

        # Convergence check
        if abs(E_total - E_total_old) < scf_tol_eff
            return E_total, c
        end

        E_total_old = E_total
    end

    @warn "SCF did not converge after $max_iters iterations!"
    return E_total_old, c
end

function evaluate_gcm(params::AbstractVector{<:Real}, cache::GridIntegralCache;
                      kernel::AbstractKernel=GumbelKernel(),
                      c_init=nothing, scf_iters=nothing, scf_tol=nothing,
                      use_tensor::Bool=true)
    Sg, hg, Veeg = build_matrices(kernel, params, cache; use_tensor=use_tensor)
    E, c = solve_lin_coef(Sg, hg, Veeg; c_init=c_init, scf_iters=scf_iters, scf_tol=scf_tol)
    return E, c
end

objective_energy(params::AbstractVector{<:Real}, cache::GridIntegralCache;
                 kernel::AbstractKernel=GumbelKernel(),
                 c_init=nothing, scf_iters=nothing, scf_tol=nothing,
                 use_tensor::Bool=true) =
    first(evaluate_gcm(params, cache; kernel=kernel, c_init=c_init,
                       scf_iters=scf_iters, scf_tol=scf_tol, use_tensor=use_tensor))