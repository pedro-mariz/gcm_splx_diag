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

# Kernel Gumbel padrão (2 parâmetros por função de base: [a, b])
struct GumbelKernel <: AbstractKernel end

nparams(::GumbelKernel) = 2

function eval_kernel(::GumbelKernel, β::Real, θ::AbstractVector{<:Real})
    a = θ[1]
    b = θ[2]
    inv_ea = exp(-a)
    b_cor = b - inv_ea * ( a + log(2.0) )
    N = exp( 0.5 * inv_ea * (a + log(2.0) + 1.0) )
    z = β - b_cor
    return N * exp(-1/2*z - exp(- z/inv_ea))
end