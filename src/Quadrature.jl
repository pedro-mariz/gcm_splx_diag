# Creating integral Cache
struct GridIntegralCache{V<:AbstractVector{Float64}, W<:AbstractVector{Float64},
                       M<:AbstractMatrix{Float64}, T<:AbstractArray{Float64,4}}
    grid::V
    weights::W
    α::Vector{Float64}
    S_grid::M
    h_grid::M
    Vee_grid::T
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

    P = reshape(params, K, Ng)
    G = Matrix{Float64}(undef, N, Ng)

    @inbounds for u in 1:Ng
        θu = @view P[:, u]
        for i in 1:N
            G[i, u] = Float64(eval_kernel(kernel, grid[i], θu))
        end
    end
    return G
end

# Even-tempered quadrature
function even_tempered_grid(β_min, β_max, N)
    Δβ = (β_max - β_min) / (N - 1)
    grid = range(β_min, β_max, length=N)
    weights = fill(Δβ, N)
    return grid, weights
end

# Calculation of Sg matrix elements
function calc_Sg_uv(u::Int, v::Int, G::AbstractMatrix{Float64}, cache::GridIntegralCache)
    Sg_uv = 0.0
    w = cache.weights
    S_grid = cache.S_grid

    @inbounds for i in axes(G, 1), j in axes(G, 1)
        Sg_uv += w[i] * w[j] * G[i, u] * G[j, v] * S_grid[i, j]
    end
    return Sg_uv
end

# Calculation of hg matrix elements
function calc_hg_uv(u::Int, v::Int, G::AbstractMatrix{Float64}, cache::GridIntegralCache)
    hg_uv = 0.0
    w = cache.weights
    h_grid = cache.h_grid

    @inbounds for i in axes(G, 1), j in axes(G, 1)
        hg_uv += w[i] * w[j] * G[i, u] * G[j, v] * h_grid[i, j]
    end
    return hg_uv
end

# Calculation of Veeg tensor elements
function calc_Veeg_uvmn(u::Int, v::Int, m::Int, n::Int,
                        G::AbstractMatrix{Float64}, cache::GridIntegralCache)
    Veeg_uvmn = 0.0
    w = cache.weights
    Vee_grid = cache.Vee_grid

    @inbounds for i in axes(G, 1), j in axes(G, 1), k in axes(G, 1), l in axes(G, 1)
        Veeg_uvmn += w[i] * w[j] * w[k] * w[l] *
                     G[i, u] * G[j, v] * G[k, m] * G[l, n] * Vee_grid[i, j, k, l]
    end
    return Veeg_uvmn
end

function build_grid_cache(grid, weights; Z=2.0)
    N = length(grid)
    α = exp.(grid)

    S_grid = Matrix{Float64}(undef, N, N)
    h_grid = Matrix{Float64}(undef, N, N)
    for j in 1:N, i in 1:N
        S_grid[i, j] = S_int(α[i], α[j])
        h_grid[i, j] = h_int(α[i], α[j]; Z=Z)
    end

    Vee_grid = Array{Float64,4}(undef, N, N, N, N)
    for l in 1:N, k in 1:N, j in 1:N, i in 1:N
        Vee_grid[i, j, k, l] = Vee_int(α[i], α[j], α[k], α[l])
    end

    return GridIntegralCache(grid, weights, α, S_grid, h_grid, Vee_grid)
end