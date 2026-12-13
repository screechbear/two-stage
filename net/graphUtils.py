def get_R(i, U, R, K, batch_size):
    t = U + R
    return i + batch_size * t

def get_K(i, U, R, K, batch_size):
    t = U + R
    return i + R + batch_size * t

def get_L(i, U, R, K, batch_size):
    t = U + R
    return i + R + K + batch_size * t


def get_R_2(i, U, R, K, batch_size):
    return i + batch_size * R
def get_K_2(i, U, R, K, batch_size):
    return i + batch_size * U

def get_L_2(i, U, R, K, batch_size):
    return i + K + batch_size * U

def get_edge_R2K(a, b, U, R, K, batch_size):
    return [get_R(a, U, R, K, batch_size), get_K(b, U, R, K, batch_size)], b * R + a + U * R * batch_size

def get_edge_K2R(a, b, U, R, K, batch_size):
    return [get_K(a, U, R, K, batch_size), get_R(b, U, R, K, batch_size)], a * R + b + U * R * batch_size

def get_edge_R2L(a, b, U, R, K, batch_size):
    return [get_R(a, U, R, K, batch_size), get_L(b, U, R, K, batch_size)], (b + K) * R + a + U * R * batch_size

def get_edge_L2R(a, b, U, R, K, batch_size):
    return [get_L(a, U, R, K, batch_size), get_R(b, U, R, K, batch_size)], (a + K) * R + b + U * R * batch_size

def get_edge_K2L(a, b, U, R, K, batch_size):
    return [get_K_2(a, U, R, K, batch_size), get_L_2(b, U, R, K, batch_size)]

def get_edge_L2K(a, b, U, R, K, batch_size):
    return [get_L_2(a, U, R, K, batch_size), get_K_2(b, U, R, K, batch_size)]

def get_edge_K2K(a, b, U, R, K, batch_size):
    return [get_K_2(a, U, R, K, batch_size), get_K_2(b, U, R, K, batch_size)]
def get_edge_R2R(a, b, U, R, K, batch_size):
    return [get_R_2(a, U, R, K, batch_size), get_R_2(b, U, R, K, batch_size)]

def get_edge_L2L(a, b, U, R, K, batch_size):
    return [get_L_2(a, U, R, K, batch_size), get_L_2(b, U, R, K, batch_size)]

