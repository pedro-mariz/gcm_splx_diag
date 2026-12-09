abstract type AbstractKernel end

"""
Retorna o número de parâmetros por função de base para o `kernel`.
"""
nparams(::AbstractKernel) = error("nparams não implementado para o kernel.")

"""
Avalia o `kernel` no ponto `β` dado o vetor de parâmetros `θ` da função de base.
"""
eval_kernel(::AbstractKernel, β::Real, θ::AbstractVector{<:Real}) =
    error("eval_kernel não implementado para o kernel.")

# Normalized Gumbel, used in multiple Kernels
function _gumbel_norm(β::Real, a::Real, b::Real)
    T = float(promote_type(typeof(β), typeof(a), typeof(b)))
    β_t, a_t, b_t = T(β), T(a), T(b)
    log2_t = log(T(2))
    inv_ea = exp(-a_t)
    b_cor = b_t - inv_ea * ( a_t + log2_t )
    N = exp( T(0.5) * inv_ea * (a_t + log2_t + one(T) ) )
    z = β_t - b_cor
    return N * exp(-T(0.5) * z - exp(- z/inv_ea))
end

# Kernel Gumbel padrão (2 parâmetros por função de base: [a, b])
struct GumbelKernel <: AbstractKernel end

nparams(::GumbelKernel) = 2

function eval_kernel(::GumbelKernel, β::Real, θ::AbstractVector{<:Real})
    T = float(promote_type(typeof(β), eltype(θ)))
    return _gumbel_norm(T(β), T(θ[1]), T(θ[2]))
end

# Kernel Gumbe assimétrico (2 parâmeotros de escala e 1 de posição [a1, a2, b])
struct AsGumbelKernel <: AbstractKernel end

nparams(::AsGumbelKernel) = 3

function eval_kernel(::AsGumbelKernel, β::Real, θ::AbstractVector{<:Real})
    T = float(promote_type(typeof(β), eltype(θ)))
    β_t = T(β)
    a1, a2, b = T(θ[1]), T(θ[2]), T(θ[3])
    a = β_t < b ? a1 : a2
    return _gumbel_norm(β_t, a, b)
end