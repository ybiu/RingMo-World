# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Hypergraph correlation module of the WR-Model encoder.

Implements the formulation of RingMo-World, Method section "Hypergraph
Correlation Module":

    S_ij = exp( -||v_i - v_j||^2 / tau )                              (similarity)
    X'   = sigma( D_v^-1 H W_e D_e^-1 H^T X Theta )                   (HGNN+ conv)

Tokens of the encoder output are the nodes of the hypergraph. For every node a
KNN search over ``S`` collects its ``K`` nearest neighbours, and that group of
nodes forms one hyperedge, so the incidence matrix ``H`` has one column per
node. The incidence entries carry the similarity ``S_ij``, which keeps the
temperature ``tau`` differentiable through the propagation. ``W_e`` is a
learnable diagonal matrix of hyperedge weights, ``D_v`` / ``D_e`` the node and
hyperedge degree matrices, and ``Theta`` a learnable linear map.

The module is appended on top of the encoder output. It is only updated in the
second pre-training stage (see ``set_stage`` in ``vision_transformer.py``).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def knn_hyperedges(sim, k, self_index=None):
    """Build hyperedge membership from a similarity matrix.

    :param sim: tensor of shape ``[B, n, N]`` with ``sim[b, i, j] = S_ij`` for
        query node ``i`` against every node ``j``.
    :param k: number of nodes each hyperedge connects. Every node is a member of
        its own hyperedge, so ``k`` counts the node itself.
    :param self_index: optional ``[B, n]`` tensor giving, for every query node,
        the column of ``sim`` that corresponds to the node itself. Required when
        ``n < N``, i.e. when ``sim`` only covers a chunk of the query nodes.
    :return: ``(index, weight)`` where ``index`` is ``[B, n, k]`` holding, for
        every hyperedge, the node ids it connects, and ``weight`` is ``[B, n, k]``
        holding the corresponding ``S_ij`` values.
    """
    B, n, N = sim.shape
    k = int(min(k, N))
    if self_index is None:
        self_index = torch.arange(n, device=sim.device).unsqueeze(0).expand(B, n)

    # -- S_ii = exp(0) = 1 is already the row maximum, but ties with other
    #    perfectly similar tokens could drop the node itself; nudge it on top.
    boost = torch.zeros_like(sim)
    boost.scatter_(-1, self_index.unsqueeze(-1), 2.0)
    weight, index = torch.topk(sim + boost, k=k, dim=-1)
    # -- undo the nudge so the returned weights are the true S_ij
    self_mask = (index == self_index.unsqueeze(-1)).to(sim.dtype)
    weight = weight - self_mask * 2.0
    return index, weight


class HypergraphCorrelation(nn.Module):
    """Hypergraph correlation module (HGNN+ propagation over KNN hyperedges).

    :param dim: feature dimension of the encoder tokens.
    :param k: nodes per hyperedge, i.e. ``K`` of the KNN search.
    :param learnable_temperature: whether ``tau`` is a learnable parameter.
    :param temperature: initial value of ``tau``.
    :param residual: add the module output to its input. The manuscript appends
        the module on top of the encoder output; the residual form keeps the
        encoder representation intact at initialisation, where ``Theta`` is
        zero and the module is an exact no-op.
    :param norm_layer: normalisation applied to the module output in the
        residual form.
    :param act_layer: the nonlinearity ``sigma``.
    :param chunk_size: number of query nodes handled at once when computing the
        similarity matrix, to bound peak memory for long token sequences.
    """

    def __init__(
        self,
        dim,
        k=8,
        learnable_temperature=True,
        temperature=1.0,
        residual=True,
        chunk_size=4096,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
    ):
        super().__init__()
        self.dim = dim
        self.k = int(k)
        self.residual = residual
        self.chunk_size = int(chunk_size)

        # -- tau, kept positive through softplus
        raw = torch.log(torch.expm1(torch.tensor(float(temperature))))
        if learnable_temperature:
            self.raw_tau = nn.Parameter(raw)
        else:
            self.register_buffer('raw_tau', raw)

        # -- Theta: learnable linear map applied to the node features
        self.theta = nn.Linear(dim, dim, bias=False)
        # -- W_e: learnable hyperedge weight (diagonal, shared across edges)
        self.edge_weight = nn.Parameter(torch.ones(1))
        # -- sigma
        self.act = act_layer()
        self.norm = norm_layer(dim) if residual else nn.Identity()

        # -- zero-init Theta so the module starts as an exact no-op
        nn.init.zeros_(self.theta.weight)

    @property
    def tau(self):
        """The temperature ``tau`` of the similarity kernel."""
        return F.softplus(self.raw_tau)

    def _similarity_block(self, xq, sq_q, sq_all, x_all):
        """Similarity of the query nodes ``xq`` against every node.

        :param xq: ``[B, n, D]`` float query features.
        :param sq_q: ``[B, n]`` squared norms of the query features.
        :param sq_all: ``[B, N]`` squared norms of all node features.
        :param x_all: ``[B, N, D]`` float node features.
        :return: ``[B, n, N]`` similarities.
        """
        d2 = sq_q.unsqueeze(-1) + sq_all.unsqueeze(-2) - 2.0 * (xq @ x_all.transpose(-1, -2))
        return torch.exp(-d2.clamp_min(0.0) / self.tau)

    def similarity(self, x):
        """Pairwise similarity ``S_ij = exp(-||v_i - v_j||^2 / tau)``.

        :param x: tensor of shape ``[B, N, D]``.
        :return: tensor of shape ``[B, N, N]``.
        """
        x = x.float()
        sq = (x * x).sum(dim=-1)                              # [B, N]
        return self._similarity_block(x, sq, sq, x)

    def forward(self, x):
        """Propagate node features over the hypergraph.

        :param x: tensor of shape ``[B, N, D]`` (encoder output tokens).
        :return: tensor of shape ``[B, N, D]``.
        """
        B, N, D = x.shape
        k = int(min(self.k, N))

        # -- X Theta
        h = self.theta(x)                                     # [B, N, D]

        out = h.new_zeros(B, N, D)
        d_v = h.new_zeros(B, N)
        xf = x.float()
        sq_all = (xf * xf).sum(dim=-1)                         # [B, N]
        for start in range(0, N, self.chunk_size):
            stop = min(start + self.chunk_size, N)
            self_index = torch.arange(start, stop, device=x.device).unsqueeze(0).expand(B, stop - start)
            # -- similarity of the query nodes against all nodes
            xq = xf[:, start:stop]                            # [B, n, D]
            sq_q = (xq * xq).sum(dim=-1)                      # [B, n]
            sim = self._similarity_block(xq, sq_q, sq_all, xf)  # [B, n, N]

            index, weight = knn_hyperedges(
                sim, k, self_index=self_index)                # [B, n, k]

            # -- H^T X Theta : gather the members of every hyperedge and sum.
            #    The incidence entries carry the similarity S_ij, so the
            #    temperature tau has a gradient path into the propagation.
            gathered = torch.gather(
                h.unsqueeze(1).expand(B, stop - start, N, D), 2,
                index.unsqueeze(-1).expand(B, stop - start, k, D),
            )                                                 # [B, n, k, D]
            # -- the similarity is computed in fp32; cast it to the feature
            #    dtype so the scatter below stays consistent under autocast
            w = weight.to(h.dtype)
            e = (gathered * w.unsqueeze(-1)).sum(dim=2)        # [B, n, D]

            # -- W_e D_e^-1 : hyperedge degree = sum of its incidence weights
            d_e = w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            e = e * (self.edge_weight.to(h.dtype) / d_e)

            # -- H ( ... ) : scatter every hyperedge back onto its member nodes
            scatter_index = index.reshape(B, -1)              # [B, n*k]
            scatter_src = (e.unsqueeze(2) * w.unsqueeze(-1)).reshape(B, -1, D)
            out = out.scatter_add(1, scatter_index.unsqueeze(-1).expand(B, -1, D), scatter_src)

            # -- accumulate D_v : node degree = sum of incidence weights
            d_v = d_v.scatter_add(1, scatter_index, w.reshape(B, -1))

        # -- D_v^-1
        out = out / d_v.clamp_min(1e-6).unsqueeze(-1)

        # -- sigma
        out = self.act(out)

        if self.residual:
            return x + self.norm(out)
        return out
