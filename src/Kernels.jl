# Gumbel Kernel
# function gumbel(β, a, b)
#     z = (β - b) / a
#     return (1.0 / a) * exp(-z - exp(-z))
# end

function gumbel(β, a, b)
    z = a * (β - b)
    return a * exp(-1/2*β - exp(-z))
end