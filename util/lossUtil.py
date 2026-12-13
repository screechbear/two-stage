import torch
def db2num(db):
    return 10 ** (db / 10)


def num2db(num):
    return 10 * torch.log10(num)


def dbm2num(dbm):
    return 10 ** ((dbm / 10) - 3)

def normalize(w, z, p_max):
    """
    :param w:[batch_size, Nt, K]
    :param z:[batch_size, Nt, L(1)]
    :return: normal_w, normal_z
    """
    batch_size = w.shape[0]
    p_t = get_p_t(w, z)
    flag = torch.max(p_max, p_t)
    para = torch.sqrt(p_max / flag).reshape((batch_size, 1, 1))
    w = w * para
    z = z * para
    return w, z

def get_w_w(x):
    """
    对于每个batch_size求每个用户的波束赋形向量2范式之和
    :param x:[batch_size, N_t, K]
    :return: s[batch_size, 1]
    """
    # 向量化
    res = (torch.conj(x) * x).sum(axis=1)
    res = res.sum(axis=1).reshape(-1, 1)
    return res.real

def get_hg_wz(hg, wz):
    """
    求每个信道与波束赋形向量的内积的平方
    :param hg: h:[batch_size, Nt, K] or g:[batch_size, Nt, L(1)]
    :param wz: w:[batch_size, Nt, K] or z:[batch_size, Nt, L(1)]
    :return:res: [batch_size, K or L(1), K or L(1)] 前对后
    """
    # 向量化
    hg = hg.transpose(1, 2)
    batch_size = hg.shape[0]
    n = hg.shape[2]
    m = wz.shape[2]

    hg_conj = hg  # 前文已取过

    hg_transpose = hg_conj.transpose(1, 2)  # [batch_size, K, Nt]
    wz_transpose = wz.transpose(1, 2)  # [batch_size, L, Nt]

    hg_repeat = hg_transpose.repeat(1, 1, m).reshape(batch_size, m * n, -1)  # [batch_size, K * L, Nt]
    wz_repeat = wz_transpose.repeat(1, n, 1)  # [batch_size, L * K, Nt]
    res = (hg_repeat * wz_repeat).sum(axis=2)

    res = torch.conj(res) * res
    res = res.reshape(batch_size, n, m)

    return res.real

def get_p_t(w, z):
    """

    :param w: [batch_size, Nt, K]
    :param z: [batch_size, Nt, L]
    :return: [batch_size, 1]
    """
    return get_w_w(w) + get_w_w(z)

def get_r_user(h_w, h_z, noise):
    """
    :param h_w: [batch_size, K, K]
    :param h_z: [batch_size, K, L]
    :return:res: [batch_size, K]
    """

    # 向量化(奇怪的取对角方式)
    s = torch.diagonal(h_w, dim1=-2, dim2=-1)
    i_n = h_w.sum(axis=2) + h_z.sum(axis=2) + noise
    i_n -= s
    res = s / i_n

    res = torch.log2(1 + res)
    return res

def get_r_eve(g_w, g_z, noise):
    """
    :param g_w: [batch_size, L, K]
    :param g_z: [batch_size, L, L]
    :return:res: [batch_size, L, K]
    """

    # 向量化
    s = g_w
    i_n = (g_w.sum(axis=2) + g_z.sum(axis=2) + noise).reshape(s.shape[0], s.shape[1], 1).repeat(1, 1, s.shape[2]) - s
    res = s / i_n

    res = torch.log2(1 + res)
    return res

def get_r_sec(r_user, r_eve, gama, device, test=False):
    """
    :param r_user: [batch_size, K]
    :param r_eve: [batch_size, L, K]
    :return: res[batch_size, K]
    """
    batch_size = r_user.shape[0]
    n = r_user.shape[1]
    res = torch.zeros(batch_size, n).to(device)
    res += r_user
    t, _ = r_eve.max(axis=1)
    if test:
        res = res - t
    else:
        # res = res - t
        res = torch.where(res < t, res - gama * t, res - t)
    # res = res - t
    return res


def get_see(r_sec, p_t):
    """
    :param r_sec:[batch_size, K]
    :param p_t: [batch_size, 1]
    :return: res
    """
    res = r_sec.sum(axis=1).reshape(p_t.shape) / p_t
    return res


def get_ssr(r_sec):
    """
    :param r_sec:[batch_size,K]
    :return: res
    """
    res = r_sec.sum(axis=1)
    return res

def get_hk_fl(s_k, r_k, phi, H):
    s_k_conj_trans = torch.conj(s_k).transpose(1, 2)
    r_k_conj_trans = torch.conj(r_k).transpose(1, 2)
    return s_k_conj_trans + torch.bmm(torch.bmm(r_k_conj_trans, phi), H)


def get_w(h, alpha, p, large):
    # h[batch_size, K, N_T]
    # alpha[batch_size, K, 1]
    # p[batch_size, K, 1]
    G = h
    if large:
        v = torch.transpose(get_v_2(G), -1, -2)
    else:
        v = torch.transpose(get_v(G), -1, -2)
    # v[batch_size, K, N_T]
    # t = torch.matmul(h, get_v(G))
    b, k, n = v.shape
    v = v / torch.norm(v, dim=-1).reshape(b, k, 1)
    h = h / torch.norm(h, dim=-1).reshape(b, k, 1)
    w = alpha * v + (1 - alpha) * h
    w = w / torch.norm(w, dim=-1).reshape(b, k, 1) * pow(p, 0.5)
    # w[batch_size, K, N_T]
    return torch.transpose(w, -1, -2)

def get_z(h, g, alpha, p, large):
    # h[batch_size, K, N_T]
    # g[batch_size, L, N_T]
    # alpha[batch_size, L, 1]
    # p[batch_size, L, 1]
    b, l, n = g.shape
    G = get_eve_G(h, g)
    # G[batch_size, L, K + 1, N_T]
    if large:
        v = get_v_2(G)
    else:
        v = get_v(G)
    # t = torch.matmul(G, get_v(G))
    # v[batch_size, L, N_T, K + 1]
    v = v[:, :, :, -1].reshape(b, l, n)
    v = v / torch.norm(v, dim=-1).reshape(b, l, 1)
    g = g / torch.norm(g, dim=-1).reshape(b, l, 1)
    z = alpha * v + (1 - alpha) * g
    z = z / torch.norm(z, dim=-1).reshape(b, l, 1) * pow(p, 0.5)
    # z[batch_size, L, N_T]
    return torch.transpose(z, -1, -2)

def get_eve_G(h, g):
    # h[batch_size, K, N_T]
    # g[batch_size, L, N_T]
    b, k, n = h.shape
    b, l, n = g.shape
    h = h.reshape(b, 1, k, n).repeat(1, l, 1, 1)
    g = g.reshape(b, l, 1, n)
    G = torch.cat((h, g), dim=2)
    return G

def get_v(G):
    G_H = torch.conj(torch.transpose(G, -1, -2))
    v = torch.matmul(G_H, torch.linalg.inv(torch.matmul(G, G_H)))
    return v

def get_v_2(G):
    G_H = torch.conj(torch.transpose(G, -1, -2))
    v = torch.matmul(torch.linalg.inv(torch.matmul(G_H, G)), G_H)
    return v

def secLoss_see(H, s_u, r_u, w, z, phi, K, L, p_c, noise, gama, device, test=False, mean=True, zero_K=0, zero_L=0):
    if zero_K > 0:
        s_u = torch.cat((s_u[:, :K - zero_K, :], s_u[:, K:, :]), dim=1)
        r_u = torch.cat((r_u[:, :K - zero_K, :], r_u[:, K:, :]), dim=1)
        w = w[:, :, :K - zero_K]
        K = K - zero_K
    if zero_L > 0:
        s_u = torch.cat((s_u[:, :K, :], s_u[:, K:K + L - zero_L, :]), dim=1)
        r_u = torch.cat((r_u[:, :K, :], r_u[:, K:K + L - zero_L, :]), dim=1)
        z = z[:, :, :L - zero_L]
        L = L - zero_L
    # H[batch_size, R, N_t]
    # s_u[batch_size, U, N_t]
    # r_u[batch_size, U, R]
    # phi[batch_size, R, N_t]
    s_k = s_u[:, :K, :].transpose(1, 2)
    s_l = s_u[:, K:L + K, :].transpose(1, 2)
    r_k = r_u[:, :K, :].transpose(1, 2)
    r_l = r_u[:, K:L + K, :].transpose(1, 2)
    h_k = get_hk_fl(s_k, r_k, phi, H)  # [batch_size, K, N_t]
    f_l = get_hk_fl(s_l, r_l, phi, H)  # [batch_size, L, N_t]

    # w[batch_size, N_t, K]
    # z[batch_size, N_t, L]
    # s_k[batch_size, N_t, K]
    # s_l[batch_size, N_t, L]
    # r_k[batch_size, R, K]

    # r_l[batch_size, R, L]
    p_t = get_p_t(w, z) + p_c


    h_w = get_hg_wz(h_k, w)
    h_z = get_hg_wz(h_k, z)
    f_w = get_hg_wz(f_l, w)
    f_z = get_hg_wz(f_l, z)

    res_k = get_r_user(h_w, h_z, noise)
    res_l = get_r_eve(f_w, f_z, noise)
    res_sec = get_r_sec(res_k, res_l, gama, device, test)
    see = get_see(res_sec, p_t)
    if mean:
        see = torch.mean(see)
    loss = - see
    return loss

def secLoss_see2(H, s_u, r_u, res_list, phi, n_t, K, L, p_c, noise, gama, device, test=False, mean=True):
    # H[batch_size, R, N_t]
    # s_u[batch_size, U, N_t]
    # r_u[batch_size, U, R]

    # phi[batch_size, R, N_t]
    s_k = s_u[:, :K, :].transpose(1, 2)
    s_l = s_u[:, K:L + K, :].transpose(1, 2)
    r_k = r_u[:, :K, :].transpose(1, 2)
    r_l = r_u[:, K:L + K, :].transpose(1, 2)
    h_k = get_hk_fl(s_k, r_k, phi, H)  # [batch_size, K, N_t]
    f_l = get_hk_fl(s_l, r_l, phi, H)  # [batch_size, L, N_t]
    # z = torch.zeros(z.shape).to(device)
    w = get_w(h_k, res_list[0], res_list[2], K > n_t)
    z = get_z(h_k, f_l, res_list[1], res_list[3], K > n_t)
    # w[batch_size, N_t, K]
    # z[batch_size, N_t, L]
    # s_k[batch_size, N_t, K]
    # s_l[batch_size, N_t, L]
    # r_k[batch_size, R, K]

    # r_l[batch_size, R, L]
    p_t = get_p_t(w, z) + p_c


    h_w = get_hg_wz(h_k, w)
    h_z = get_hg_wz(h_k, z)
    f_w = get_hg_wz(f_l, w)
    f_z = get_hg_wz(f_l, z)

    res_k = get_r_user(h_w, h_z, noise)
    res_l = get_r_eve(f_w, f_z, noise)
    res_sec = get_r_sec(res_k, res_l, gama, device, test)
    see = get_see(res_sec, p_t)
    if mean:
        see = torch.mean(see)
    loss = - see
    return loss







