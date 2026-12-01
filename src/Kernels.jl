# Gumbel Kernel
# function gumbel(β, a, b)
#     z = (β - b) / a
#     return (1.0 / a) * exp(-z - exp(-z))
# end

# function gumbel(β, a, b)
#     z = exp(a)*(β - b)
#     return exp(-1/2*β - exp(-z))
# end

function gumbel(β, a, b)
    inv_ea = exp(-a)
    b_cor = b - inv_ea * ( a + log(2.0) )
    N = exp( 0.5 * inv_ea * (a + log(2.0) + 1.0) )
    z = β - b_cor
    return N * exp(-1/2*z - exp(- z/inv_ea))
end

# function gumbel(β, a, b)
#     inv_ea = exp(-a)
#     b_cor = b - inv_ea * ( a + log(2.0) )
#     N = exp( 0.5 * inv_ea * (a + log(2.0) + 1.0) )
#     z = β - b_cor
#     return N * exp(-1/2*z - exp(- z/inv_ea))
# end