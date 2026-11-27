using Pkg
Pkg.activate(".")

using Revise
using gcm_splx_diag

grid, weights = even_tempered_grid(-7.0, 18.0, 35)
cache = build_grid_cache(grid, weights; Z=2.0)

a = collect(range(0.5, 1.2, length=7))
b = collect(range(-1.5, 1.5, length=7))

Sg_ref, hg_ref, Veeg_ref = build_matrices(a, b, cache)
Sg_ten, hg_ten, Veeg_ten = build_matrices_tensor(a, b, cache)

println("Max diff Sg:   ", maximum(abs.(Sg_ref .- Sg_ten)))
println("Max diff hg:   ", maximum(abs.(hg_ref .- hg_ten)))
println("Max diff Veeg: ", maximum(abs.(Veeg_ref .- Veeg_ten)))

println("\n--- Laços atuais (Ng = 7) ---")
@time build_matrices(a, b, cache);
@time build_matrices(a, b, cache);

println("\n--- Contração matricial mul! (Ng = 7) ---")
@time build_matrices_tensor(a, b, cache);
@time build_matrices_tensor(a, b, cache);