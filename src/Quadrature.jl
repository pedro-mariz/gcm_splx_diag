# Creating integral Cache
struct GridIntegralCache{T<:AbstractFloat,
                        V<:AbstractVector{T},
                        W<:AbstractVector{T},
                        A<:AbstractVector{T},
                        M<:AbstractMatrix{T},
                        Arr4<:AbstractArray{T,4}}
    grid::V
    weights::W
    α::A
    S_grid::M
    h_grid::M
    Vee_grid::Arr4
end

"""
Monta a matriz G (N × Ng) avaliando `kernel` na malha `grid`.
`params` deve ter comprimento `nparams(kernel) * Ng`.
"""
function eval_basis_matrix(kernel::AbstractKernel,
                           params::AbstractVector{<:Real},
                           grid::AbstractVector{<:Real})
    K = nparams(kernel)
    @assert length(params) % K == 0 "length(params) ($(length(params))) não é múltiplo de nparams(kernel) ($K)."
    Ng = length(params) ÷ K
    N = length(grid)

    T = float(promote_type(eltype(params), eltype(grid)))
    P = reshape(params, K, Ng)
    G = Matrix{T}(undef, N, Ng)

    @inbounds for u in 1:Ng
        θu = @view P[:, u]
        for i in 1:N
            G[i, u] = T(eval_kernel(kernel, T(grid[i]), θu))
        end
    end
    return G
end

# Even-tempered quadrature
function even_tempered_grid(β_min, β_max, N)
    T = float(promote_type(typeof(β_min), typeof(β_max)))
    a, b = T(β_min), T(β_max)
    Δβ = (b - a) / T(N - 1)
    grid = range(a, b, length=N)
    weights = fill(Δβ, N)
    return grid, weights
end

# Calculation of Sg matrix elements
function calc_Sg_uv(u::Int, v::Int, G::AbstractMatrix, cache::GridIntegralCache)
    T = promote_type(eltype(G), eltype(cache.weights), eltype(cache.S_grid))
    Sg_uv = zero(T)
    w = cache.weights
    S_grid = cache.S_grid

    @inbounds for i in axes(G, 1), j in axes(G, 1)
        Sg_uv += T(w[i]) * T(w[j]) * T(G[i, u]) * T(G[j, v]) * T(S_grid[i, j])
    end
    return Sg_uv
end

# Calculation of hg matrix elements
function calc_hg_uv(u::Int, v::Int, G::AbstractMatrix, cache::GridIntegralCache)
    T = promote_type(eltype(G), eltype(cache.weights), eltype(cache.h_grid))
    hg_uv = zero(T)
    w = cache.weights
    h_grid = cache.h_grid

    @inbounds for i in axes(G, 1), j in axes(G, 1)
        hg_uv += T(w[i]) * T(w[j]) * T(G[i, u]) * T(G[j, v]) * T(h_grid[i, j])
    end
    return hg_uv
end

# Calculation of Veeg tensor elements
function calc_Veeg_uvmn(u::Int, v::Int, m::Int, n::Int,
                        G::AbstractMatrix, cache::GridIntegralCache)
    T = promote_type(eltype(G), eltype(cache.weights), eltype(cache.Vee_grid))
    Veeg_uvmn = zero(T)
    w = cache.weights
    Vee_grid = cache.Vee_grid

    @inbounds for i in axes(G, 1), j in axes(G, 1), k in axes(G, 1), l in axes(G, 1)
        Veeg_uvmn += T(w[i]) * T(w[j]) * T(w[k]) * T(w[l]) *
                     T(G[i, u]) * T(G[j, v]) * T(G[k, m]) * T(G[l, n]) * T(Vee_grid[i, j, k, l])
    end
    return Veeg_uvmn
end

function build_grid_cache(grid::AbstractVector{<:Real},
                          weights::AbstractVector{<:Real};
                          Z::Real=2.0)
    T = float(promote_type(eltype(grid), eltype(weights), typeof(Z)))
    grid_t = T.(grid)
    weights_t = T.(weights)
    Z_t = T(Z)

    N = length(grid_t)
    α = exp.(grid_t)

    S_grid = Matrix{T}(undef, N, N)
    h_grid = Matrix{T}(undef, N, N)
    for j in 1:N, i in 1:N
        S_grid[i, j] = T(S_int(α[i], α[j]))
        h_grid[i, j] = T(h_int(α[i], α[j]; Z=Z_t))
    end

    Vee_grid = Array{T,4}(undef, N, N, N, N)
    for l in 1:N, k in 1:N, j in 1:N, i in 1:N
        Vee_grid[i, j, k, l] = T(Vee_int(α[i], α[j], α[k], α[l]))
    end

    return GridIntegralCache(grid_t, weights_t, α, S_grid, h_grid, Vee_grid)
end