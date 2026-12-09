# Superposition S (ss)
function S_int(αi::Real, αj::Real)
    T = float(promote_type(typeof(αi), typeof(αj)))
    return (T(π) / (T(αi) + T(αj))) ^ T(1.5)
end

# Kinetic term T (ss)
function T_int(αi::Real, αj::Real)
    T = float(promote_type(typeof(αi), typeof(αj)))
    a1, a2 = T(αi), T(αj)
    return T(3.0) * (a1 * a2) / (a1 + a2) * S_int(a1, a2)
end

# Nuclear attraction Vn (ss)
function Vn_int(αi::Real, αj::Real; Z::Real=2.0)
    T = float(promote_type(typeof(αi), typeof(αj), typeof(Z)))
    return -T(2.0) * T(π) * T(Z) / (T(αi) + T(αj))
end

# Electron repulsion Vee (ssss)
function Vee_int(αi::Real, αj::Real, αk::Real, αl::Real)
    T = float(promote_type(typeof(αi), typeof(αj), typeof(αk), typeof(αl)))
    a1, a2, a3, a4 = T(αi), T(αj), T(αk), T(αl)
    return T(2.0) * (T(π) ^ T(2.5)) / (a1 + a2) / (a3 + a4) / sqrt(a1 + a2 + a3 + a4)
end

# Hamiltonian for single electron
function h_int(αi::Real, αj::Real; Z::Real=2.0)
    T = float(promote_type(typeof(αi), typeof(αj), typeof(Z)))
    a1, a2, z_t = T(αi), T(αj), T(Z)
    return T_int(a1, a2) + Vn_int(a1, a2; Z=z_t)
end