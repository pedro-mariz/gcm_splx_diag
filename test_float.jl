using Pkg
Pkg.activate(".")

using LinearAlgebra
using gcm_splx_diag
using Optim

# Suponha que você já tenha `params_best`, `grid`, `weights`, `Z`, `kernel` e `E_f64`
# (a energia obtida em Float64 nesse ponto)

# 1. Opcional: aumentar ou manter a precisão padrão do BigFloat (ex.: 256 bits ~ 77 dígitos decimais)
setprecision(BigFloat, 256)

params_best = [
     -0.212605
 -1.68356
 -0.212605
 -0.669625
 -0.212605
 -0.365446
 -0.212605
  0.348476
 -0.212605
  1.91392
 -0.212605
  3.03602
 -0.212605
  5.77136
]

grid, weights = even_tempered_grid(-7.0, 20.0, 50);
cache = build_grid_cache(grid, weights; Z=2.0);
Z = 2.0;
kernel = GumbelKernel()

p_big = BigFloat.(params_best)
grid_big = BigFloat.(grid)
w_big = BigFloat.(weights)
Z_big = BigFloat(Z)

# Se quiser testar a sensibilidade do SCF e do autovalor generalizado em alta precisão
# a partir das matrizes Sg, hg, Veeg já construídas (ou reconstruídas em BigFloat):
Sg_f64, hg_f64, Veeg_f64 = build_matrices(kernel, params_best, cache)

Sg_big = BigFloat.(Sg_f64)
hg_big = BigFloat.(hg_f64)
Veeg_big = BigFloat.(Veeg_f64)

function jacobi_eigen_bigfloat(A::AbstractMatrix{BigFloat}; max_sweeps=100, tol=BigFloat("1e-50"))
    n = size(A, 1)
    D = Matrix{BigFloat}(A)
    V = Matrix{BigFloat}(I, n, n)

    for _ in 1:max_sweeps
        # Acha maior elemento fora da diagonal
        max_val = zero(BigFloat)
        p, q = 1, 2
        for i in 1:n-1, j in i+1:n
            val = abs(D[i, j])
            if val > max_val
                max_val = val
                p, q = i, j
            end
        end
        if max_val < tol
            break
        end

        app, aqq, apq = D[p, p], D[q, q], D[p, q]
        τ = (aqq - app) / (BigFloat(2.0) * apq)
        t = τ >= 0 ? inv(τ + sqrt(one(BigFloat) + τ^2)) : -inv(-τ + sqrt(one(BigFloat) + τ^2))
        c = inv(sqrt(one(BigFloat) + t^2))
        s = t * c

        # Atualiza D e V
        for k in 1:n
            if k != p && k != q
                dkp, dkq = D[k, p], D[k, q]
                D[k, p] = D[p, k] = c * dkp - s * dkq
                D[k, q] = D[q, k] = s * dkp + c * dkq
            end
        end
        D[p, p] = app - t * apq
        D[q, q] = aqq + t * apq
        D[p, q] = D[q, p] = zero(BigFloat)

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

function gen_eigen_bigfloat(F::AbstractMatrix{BigFloat}, S::AbstractMatrix{BigFloat})
    L = cholesky(Symmetric(S)).L
    F_tilde = Matrix{BigFloat}((L \ F) / L')
    vals, vecs_tilde = jacobi_eigen_bigfloat(F_tilde)
    c = L' \ vecs_tilde[:, 1]
    return vals, c
end

# Rodando o laço SCF em BigFloat com tolerância bem apertada
function scf_bigfloat(Sg, hg, Veeg; max_iters=200, tol=BigFloat("1e-30"))
    N = size(hg, 1)
    Fg = copy(hg)
    P = Matrix{BigFloat}(undef, N, N)

    _, c = gen_eigen_bigfloat(Symmetric(Fg), Symmetric(Sg))
    # c = C[:, 1]
    c ./= sqrt(c' * Sg * c)
    P .= BigFloat(2.0) .* (c * c')

    E_old = zero(BigFloat)
    for iter in 1:max_iters
        Fg .= hg
        for u in 1:N, v in 1:N
            g_uv = zero(BigFloat)
            for m in 1:N, n in 1:N
                g_uv += P[m, n] * (Veeg[u, v, m, n] - BigFloat(0.5) * Veeg[u, m, v, n])
            end
            Fg[u, v] += g_uv
        end

        _, c = gen_eigen_bigfloat(Symmetric(Fg), Symmetric(Sg))
        # c = C[:, 1]
        c ./= sqrt(c' * Sg * c)
        P .= BigFloat(2.0) .* (c * c')

        E_total = BigFloat(0.5) * sum(P .* (hg + Fg))
        if abs(E_total - E_old) < tol
            return E_total, c, iter
        end
        E_old = E_total
    end
    return E_old, c, max_iters
end

E_big, c_big, iters_big = scf_bigfloat(Sg_big, hg_big, Veeg_big)

E_f64, c_f64 = evaluate_gcm(params_best, cache, kernel=kernel)

println("E (Float64)  = ", E_f64)
println("E (BigFloat) = ", E_big)
println("Diferença    = ", abs(BigFloat(E_f64) - E_big))
println("cond(Sg)     = ", cond(Symmetric(Sg_f64)))

@time begin
    E_f64, c_f64 = evaluate_gcm(params_best, cache, kernel=kernel);
end

@time begin
    Sg_big = BigFloat.(Sg_f64)
    hg_big = BigFloat.(hg_f64)
    Veeg_big = BigFloat.(Veeg_f64)
    E_big, c_big, iters_big = scf_bigfloat(Sg_big, hg_big, Veeg_big)
end

opts = Optim.Options(
    iterations = 150,
    f_abstol = 1e-16,
    x_abstol = 1e-10,
    show_trace = false,
)

function objective_bigfloat(p::Vector{BigFloat}; scf_tol=BigFloat("1e-20"))
    Sg, hg, Veeg = build_matrices(GumbelKernel(), p, cache)
    E_big, _, _ = scf_bigfloat(
        BigFloat.(Sg),
        BigFloat.(hg),
        BigFloat.(Veeg);
        tol=scf_tol,
    )
    return E_big
end

res = optimize(
    objective_bigfloat,
    BigFloat.(params_best),
    NelderMead(),
    opts,
);

res = optimize(
    objective_bigfloat,
    res.minimizer,
    NelderMead(),
    opts,
);