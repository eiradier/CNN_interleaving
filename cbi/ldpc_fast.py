"""Decodificador BP (sum-product, flooding) para LDPC 5G compilado con numba.

Mismo algoritmo que ``sionna.phy.fec.ldpc.LDPC5GDecoder`` con su
configuración por defecto (cn_update="boxplus-phi" (regla tanh exacta; aquí se evalúa con tanh/atanh, matemáticamente idéntica), vn_update="sum",
planificación flooding, llr_max = 20) y ``num_iter`` iteraciones como
máximo, con dos diferencias de implementación:

* Parada anticipada: un codeword deja de iterar cuando sus decisiones duras
  cumplen todas las ecuaciones de paridad. Una vez en un codeword válido, BP
  casi nunca lo abandona, así que el BLER no cambia de forma apreciable
  (test de equivalencia con Sionna); el coste medio baja mucho.
* Corre en CPU con numba (paralelo por codeword). El decodificador de Sionna
  en CPU tarda ~0,1-0,2 s por CB, inasumible para curvas de BLER.

La matriz de paridad, el reensamblado de la palabra (2Z perforados, fillers,
circular buffer) y la poda de nodos de grado 1 perforados se toman de/igual
que en Sionna.
"""
from __future__ import annotations

import numba as nb
import numpy as np
import torch

LLR_MAX = 20.0
T_MIN = 1e-7                   # |tanh| menor -> mensaje nulo
T_MAX = 1.0 - 1e-7             # |c2v| <= 2 atanh(T_MAX) ~ 16,8 (como el recorte phi de Sionna)


@nb.njit(cache=True, parallel=True, fastmath=True)
def _bp_decode(llr, row_ptr, edge_vn, n_iter, n_out, iters_used):
    """llr [N, n_vn] en convenio log p(0)/p(1). Devuelve bits duros [N, n_out]."""
    N, n_vn = llr.shape
    n_chk = row_ptr.shape[0] - 1
    n_e = edge_vn.shape[0]
    out = np.zeros((N, n_out), np.uint8)
    for b in nb.prange(N):
        c2v = np.zeros(n_e, np.float32)
        v2c = np.empty(n_e, np.float32)
        tot = np.empty(n_vn, np.float32)
        it = 0
        for it in range(1, n_iter + 1):
            # VN: total = canal + suma c2v
            for v in range(n_vn):
                tot[v] = llr[b, v]
            for e in range(n_e):
                tot[edge_vn[e]] += c2v[e]
            for e in range(n_e):
                v2c[e] = tot[edge_vn[e]] - c2v[e]
            # CN: regla exacta (tanh), con tratamiento explícito de mensajes nulos
            for c in range(n_chk):
                prod = 1.0
                nz = 0
                zpos = -1
                for e in range(row_ptr[c], row_ptr[c + 1]):
                    t = np.tanh(0.5 * v2c[e])
                    if abs(t) < T_MIN:
                        nz += 1
                        zpos = e
                        v2c[e] = 0.0
                    else:
                        if t > T_MAX:
                            t = T_MAX
                        elif t < -T_MAX:
                            t = -T_MAX
                        prod *= t
                        v2c[e] = t
                for e in range(row_ptr[c], row_ptr[c + 1]):
                    if nz == 0:
                        c2v[e] = 2.0 * np.arctanh(prod / v2c[e])
                    elif nz == 1 and e == zpos:
                        c2v[e] = 2.0 * np.arctanh(prod)
                    else:
                        c2v[e] = 0.0
            # decisión dura y síndrome
            for v in range(n_vn):
                tot[v] = llr[b, v]
            for e in range(n_e):
                tot[edge_vn[e]] += c2v[e]
            ok = True
            for c in range(n_chk):
                par = 0
                for e in range(row_ptr[c], row_ptr[c + 1]):
                    if tot[edge_vn[e]] < 0:
                        par ^= 1
                if par:
                    ok = False
                    break
            if ok:
                break
        iters_used[b] = it
        for v in range(n_out):
            out[b, v] = 1 if tot[v] < 0 else 0
    return out


class FastLDPC5GDecoder:
    """Decodificador para un ``LDPC5GEncoder`` de Sionna cuyo ``n`` es la
    longitud del circular buffer comprimido (rv0) o menor.

    :param n_tx: número de posiciones del buffer que llevan LLR (las demás
        son borrados); se usa para podar nodos de paridad perforados.
    """

    def __init__(self, encoder, num_iter: int = 20, n_tx: int | None = None):
        self.enc = encoder
        self.k, self.z = encoder.k, encoder.z
        self.k_ldpc, self.n_ldpc = encoder.k_ldpc, encoder.n_ldpc
        self.k_filler = self.k_ldpc - self.k
        self.n_buf = encoder.n
        self.num_iter = num_iter
        n_tx = self.n_buf if n_tx is None else min(n_tx, self.n_buf)
        pcm = encoder.pcm.tocsc()
        # columna del codeword de cada posición del buffer
        j = np.arange(self.n_buf)
        nsys = self.k - 2 * self.z
        col = np.where(j < nsys, 2 * self.z + j, self.k_ldpc + (j - nsys))
        last_tx_col = int(col[n_tx - 1]) if n_tx > 0 else 0
        dv = np.asarray(pcm.sum(0)).ravel()
        last_pos = self.n_ldpc
        for idx in range(self.n_ldpc - 1, 0, -1):
            if dv[idx] == 1:
                last_pos = idx
            else:
                break
        n_keep = max(last_tx_col + 1, last_pos)
        pcm = pcm.tocsr()
        # quitar checks que contienen columnas podadas (son de grado 1)
        pruned_cols = np.arange(n_keep, self.n_ldpc)
        rows_bad = np.unique(pcm[:, pruned_cols].nonzero()[0]) if len(pruned_cols) else np.array([], int)
        keep_rows = np.setdiff1d(np.arange(pcm.shape[0]), rows_bad)
        h = pcm[keep_rows][:, :n_keep].tocsr()
        h.sort_indices()
        self.n_vn = n_keep
        self.row_ptr = h.indptr.astype(np.int64)
        self.edge_vn = h.indices.astype(np.int64)
        self.buf_col = col
        self.last_iters = None

    def __call__(self, llr_buf: torch.Tensor) -> torch.Tensor:
        """llr_buf [..., n_buf] (convenio Sionna: log p(1)/p(0)) -> bits de info [..., k]."""
        shape = llr_buf.shape
        x = -llr_buf.reshape(-1, shape[-1]).detach().cpu().numpy().astype(np.float32)
        x = np.clip(x, -LLR_MAX, LLR_MAX)
        N = x.shape[0]
        full = np.zeros((N, self.n_ldpc), np.float32)
        full[:, self.buf_col] = x
        full[:, self.k:self.k_ldpc] = LLR_MAX        # fillers: bit 0 conocido
        full = np.ascontiguousarray(full[:, :self.n_vn])
        iters = np.zeros(N, np.int64)
        bits = _bp_decode(full, self.row_ptr, self.edge_vn, self.num_iter, self.k, iters)
        self.last_iters = iters
        return torch.as_tensor(bits, dtype=torch.float32).reshape(*shape[:-1], self.k)
