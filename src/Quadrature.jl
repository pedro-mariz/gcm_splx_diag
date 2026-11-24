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

# Even-tempered quadrature
function even_tempered_grid(β_min, β_max, N)
    Δβ = (β_max - β_min) / (N - 1)

    grid = range(β_min, β_max, length=N)

    weights = fill(Δβ, N)

    return grid, weights
end

# Calculation of Sg matrix elements
function calc_Sg_uv(au, bu, av, bv, cache::GridIntegralCache)
    Sg_uv = 0.0
    grid = cache.grid
    w = cache.weights
    S_grid = cache.S_grid

    for i in eachindex(grid), j in eachindex(grid)
        Giu = gumbel(grid[i], au, bu)
        Gjv = gumbel(grid[j], av, bv)
        Sg_uv += w[i] * w[j] * Giu * Gjv * S_grid[i, j]
    end
    return Sg_uv
end

calc_Sg_uv(au, bu, av, bv, grid, weights; Z=2.0) =
    calc_Sg_uv(au, bu, av, bv, build_grid_cache(grid, weights; Z=Z))

# Calculation of hg matrix elements
function calc_hg_uv(au, bu, av, bv, cache::GridIntegralCache)
    hg_uv = 0.0
    grid = cache.grid
    w = cache.weights
    h_grid = cache.h_grid
    
    for i in eachindex(grid), j in eachindex(grid)
        Giu = gumbel(grid[i], au, bu)
        Gjv = gumbel(grid[j], av, bv)
        hg_uv += w[i] * w[j] * Giu * Gjv * h_grid[i, j]
    end
    return hg_uv
end

calc_hg_uv(au, bu, av, bv, grid, weights; Z=2.0) =
    calc_hg_uv(au, bu, av, bv, build_grid_cache(grid, weights; Z=Z))

# Calculation of Veeg tensor elements
function calc_Veeg_uvmn(au, bu, av, bv, am, bm, an, bn, cache::GridIntegralCache)
    Veeg_uvmn = 0.0
    grid = cache.grid
    w = cache.weights
    Vee_grid = cache.Vee_grid

    for i in eachindex(grid), j in eachindex(grid), k in eachindex(grid), l in eachindex(grid)
        Giu = gumbel(grid[i], au, bu)
        Gjv = gumbel(grid[j], av, bv)
        Gkm = gumbel(grid[k], am, bm)
        Gln = gumbel(grid[l], an, bn)

        Veeg_uvmn += w[i] * w[j] * w[k] * w[l] *
                     Giu * Gjv * Gkm * Gln * Vee_grid[i, j, k, l]
    end
    return Veeg_uvmn
end

calc_Veeg_uvmn(au, bu, av, bv, am, bm, an, bn, grid, weights; Z=2.0) =
    calc_Veeg_uvmn(au, bu, av, bv, am, bm, an, bn, build_grid_cache(grid, weights; Z=Z))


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

