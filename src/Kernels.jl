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
    inv_ea = exp(-a)
    b_cor = b - inv_ea * ( a + log(2.0) )
    N = exp( 0.5 * inv_ea * (a + log(2.0) + 1.0) )
    z = β - b_cor
    return N * exp(-0.5 * z - exp(- z/inv_ea))
end

# Kernel Gumbel padrão (2 parâmetros por função de base: [a, b])
struct GumbelKernel <: AbstractKernel end

nparams(::GumbelKernel) = 2

function eval_kernel(::GumbelKernel, β::Real, θ::AbstractVector{<:Real})
    a = θ[1]
    b = θ[2]
    return _gumbel_norm(β, a, b)
end

# Kernel Gumbe assimétrico (2 parâmeotros de escala e 1 de posição [a1, a2, b])
struct AsGumbelKernel <: AbstractKernel end

nparams(::AsGumbelKernel) = 3

function eval_kernel(::AsGumbelKernel, β::Real, θ::AbstractVector{<:Real})
    a1 = θ[1]
    a2 = θ[2]
    b  = θ[3]
    a  = β < b ? a1 : a2
    return _gumbel_norm(β, a, b)
end