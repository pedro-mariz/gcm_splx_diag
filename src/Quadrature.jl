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

function eval_gumbel_matrix(a::AbstractVector{Float64}, b::AbstractVector{Float64}, grid)
    N = length(grid)
    Ng = length(a)
    G = Matrix{Float64}(undef, N, Ng)
    @inbounds for u in 1:Ng, i in eachindex(grid)
        G[i, u] = gumbel(grid[i], a[u], b[u])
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

calc_Sg_uv(au, bu, av, bv, grid, weights; Z=2.0) =
    calc_Sg_uv(1, 2, eval_gumbel_matrix([au, av], [bu, bv], grid), build_grid_cache(grid, weights; Z=Z))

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

calc_hg_uv(au, bu, av, bv, grid, weights; Z=2.0) =
    calc_hg_uv(1, 2, eval_gumbel_matrix([au, av], [bu, bv], grid), build_grid_cache(grid, weights; Z=Z))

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

calc_Veeg_uvmn(au, bu, av, bv, am, bm, an, bn, grid, weights; Z=2.0) =
    calc_Veeg_uvmn(1, 2, 3, 4,
                   eval_gumbel_matrix([au, av, am, an], [bu, bv, bm, bn], grid),
                   build_grid_cache(grid, weights; Z=Z))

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

