use crate::config::ArchConfig;
use crate::ops::{
    apply_partial_rope_inplace, dot_f32, rms_norm, rms_norm_inplace, sigmoid, silu, softmax_inplace,
    QLinear,
};
use crate::safetensors::SafeTensors;

pub struct V4Attention {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub gated_attn: bool,
    pub in_proj: QLinear,
    pub out_proj: QLinear,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// Pre-computed `sigmoid(v_res_logit)` per kv head (`[num_kv_heads]`), for layers > 0.
    pub v_res_lam: Option<Vec<f32>>,
    pub return_v: bool,
}

pub struct V4TransformerLayer {
    pub norm1: Vec<f32>,
    pub norm1_post: Option<Vec<f32>>,
    pub self_attn: V4Attention,
    pub norm2: Vec<f32>,
    pub norm2_post: Option<Vec<f32>>,
    pub linear1: QLinear,
    pub linear2: QLinear,
}

pub struct KvCache {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub capacity: usize,
    pub len: usize,
    /// Per-layer K cache: `[num_kv_heads, capacity, head_dim]`
    pub k: Vec<Vec<f32>>,
    /// Per-layer V cache: `[num_kv_heads, capacity, head_dim]`
    pub v: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(num_layers: usize, num_kv_heads: usize, head_dim: usize, capacity: usize) -> Self {
        let per_layer = num_kv_heads * capacity * head_dim;
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            capacity,
            len: 0,
            k: (0..num_layers).map(|_| vec![0.0f32; per_layer]).collect(),
            v: (0..num_layers).map(|_| vec![0.0f32; per_layer]).collect(),
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn ensure_capacity(&mut self, needed: usize) {
        if needed <= self.capacity {
            return;
        }
        let new_cap = ((needed + 255) / 256) * 256;
        let old_cap = self.capacity;
        let d = self.head_dim;
        for l in 0..self.num_layers {
            let mut new_k = vec![0.0f32; self.num_kv_heads * new_cap * d];
            let mut new_v = vec![0.0f32; self.num_kv_heads * new_cap * d];
            for h in 0..self.num_kv_heads {
                let old_off = h * old_cap * d;
                let new_off = h * new_cap * d;
                let copy_len = self.len * d;
                new_k[new_off..new_off + copy_len].copy_from_slice(&self.k[l][old_off..old_off + copy_len]);
                new_v[new_off..new_off + copy_len].copy_from_slice(&self.v[l][old_off..old_off + copy_len]);
            }
            self.k[l] = new_k;
            self.v[l] = new_v;
        }
        self.capacity = new_cap;
    }
}

/// Reusable scratch buffers for zero-allocation single-step decoding.
pub struct StepScratch {
    pub norm_buf: Vec<f32>,
    pub proj_buf: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub ffn_buf: Vec<f32>,
    pub ffn_act: Vec<f32>,
    pub v0_buf: Vec<f32>,
    pub scores: Vec<f32>,
}

impl StepScratch {
    pub fn new(arch: &ArchConfig) -> Self {
        let kv_dim = arch.num_kv_heads * arch.head_dim();
        let proj_dim = 2 * arch.d_model + 2 * kv_dim;
        Self {
            norm_buf: vec![0.0; arch.d_model],
            proj_buf: vec![0.0; proj_dim],
            attn_out: vec![0.0; arch.d_model],
            proj_out: vec![0.0; arch.d_model],
            ffn_buf: vec![0.0; 2 * arch.dim_feedforward],
            ffn_act: vec![0.0; arch.dim_feedforward],
            v0_buf: vec![0.0; kv_dim],
            scores: Vec::with_capacity(1024),
        }
    }
}

pub struct V4Transformer {
    pub arch: ArchConfig,
    pub layers: Vec<V4TransformerLayer>,
    pub inv_freq: Vec<f32>,
}

impl V4Transformer {
    pub fn load(st: &SafeTensors, arch: &ArchConfig) -> Result<Self, String> {
        let head_dim = arch.head_dim();
        let rope_dims = arch.rope_dims();
        let half_rope = rope_dims / 2;
        let inv_freq: Vec<f32> = (0..half_rope)
            .map(|k| 1.0f32 / 10000.0f32.powf((2 * k) as f32 / (rope_dims as f32)))
            .collect();

        let mut layers = Vec::with_capacity(arch.num_layers);
        for i in 0..arch.num_layers {
            let p = format!("flow_lm.transformer.layers.{i}");
            let (_, norm1) = st.load_f32(&format!("{p}.norm1.weight"))?;
            let norm1_post = if arch.four_norm && st.contains(&format!("{p}.norm1_post.weight")) {
                Some(st.load_f32(&format!("{p}.norm1_post.weight"))?.1)
            } else {
                None
            };
            let (_, norm2) = st.load_f32(&format!("{p}.norm2.weight"))?;
            let norm2_post = if arch.four_norm && st.contains(&format!("{p}.norm2_post.weight")) {
                Some(st.load_f32(&format!("{p}.norm2_post.weight"))?.1)
            } else {
                None
            };

            let in_proj = QLinear::load(st, &format!("{p}.self_attn.in_proj"), false)?;
            let out_proj = QLinear::load(st, &format!("{p}.self_attn.out_proj"), false)?;
            let q_norm = if st.contains(&format!("{p}.self_attn.q_norm.weight")) {
                Some(st.load_f32(&format!("{p}.self_attn.q_norm.weight"))?.1)
            } else {
                None
            };
            let k_norm = if st.contains(&format!("{p}.self_attn.k_norm.weight")) {
                Some(st.load_f32(&format!("{p}.self_attn.k_norm.weight"))?.1)
            } else {
                None
            };
            let v_res_lam = if st.contains(&format!("{p}.self_attn.v_res_logit")) {
                let (_, logits) = st.load_f32(&format!("{p}.self_attn.v_res_logit"))?;
                Some(logits.into_iter().map(sigmoid).collect())
            } else {
                None
            };

            let kv_dim = arch.num_kv_heads * head_dim;
            let gated_attn = in_proj.out_dim == 2 * arch.d_model + 2 * kv_dim;

            let self_attn = V4Attention {
                embed_dim: arch.d_model,
                num_heads: arch.num_heads,
                num_kv_heads: arch.num_kv_heads,
                head_dim,
                scale: 1.0 / (head_dim as f32).sqrt(),
                gated_attn,
                in_proj,
                out_proj,
                q_norm,
                k_norm,
                v_res_lam,
                return_v: i == 0,
            };

            let linear1 = QLinear::load(st, &format!("{p}.linear1"), false)?;
            let linear2 = QLinear::load(st, &format!("{p}.linear2"), false)?;

            layers.push(V4TransformerLayer {
                norm1,
                norm1_post,
                self_attn,
                norm2,
                norm2_post,
                linear1,
                linear2,
            });
        }

        Ok(Self {
            arch: arch.clone(),
            layers,
            inv_freq,
        })
    }

    /// Prefill sequence `x [t_len, d_model]` into `cache` starting at `offset = cache.len`.
    /// When `bidirectional` is true (Prefix-LM), all tokens in `[offset..offset+t_len]` attend to each other.
    pub fn prefill(
        &self,
        x: &mut [f32],
        t_len: usize,
        cache: &mut KvCache,
        bidirectional: bool,
    ) {
        let d_model = self.arch.d_model;
        let num_heads = self.arch.num_heads;
        let num_kv = self.arch.num_kv_heads;
        let head_dim = self.arch.head_dim();
        let kv_dim = num_kv * head_dim;
        let heads_per_kv = num_heads / num_kv;
        let ff_dim = self.arch.dim_feedforward;
        let offset = cache.len;
        let end = offset + t_len;
        cache.ensure_capacity(end + 64);

        let mut x_norm = vec![0.0f32; t_len * d_model];
        let mut proj = vec![0.0f32; t_len * self.layers[0].self_attn.in_proj.out_dim];
        let mut q_all = vec![0.0f32; t_len * d_model];
        let mut gate_all = vec![0.0f32; t_len * d_model];
        let mut v0_all = vec![0.0f32; t_len * kv_dim];
        let mut attn_cat = vec![0.0f32; t_len * d_model];
        let mut attn_out = vec![0.0f32; t_len * d_model];
        let mut ffn_in = vec![0.0f32; t_len * 2 * ff_dim];
        let mut ffn_act = vec![0.0f32; t_len * ff_dim];
        let mut ffn_out = vec![0.0f32; t_len * d_model];
        let mut scores = vec![0.0f32; end];

        for (l_idx, layer) in self.layers.iter().enumerate() {
            // 1. Pre-attn RMSNorm
            for t in 0..t_len {
                rms_norm(
                    &x[t * d_model..(t + 1) * d_model],
                    &layer.norm1,
                    1e-6,
                    &mut x_norm[t * d_model..(t + 1) * d_model],
                );
            }

            // 2. in_proj: [T, d_model] -> [T, in_proj_out]
            let attn = &layer.self_attn;
            let p_dim = attn.in_proj.out_dim;
            attn.in_proj.matmul_rows(&x_norm, t_len, &mut proj);

            let cap = cache.capacity;
            let kc = &mut cache.k[l_idx];
            let vc = &mut cache.v[l_idx];

            // 3. Split Q, gate, K, V; apply v_res, QK-norm, partial RoPE; store into KV cache
            for t in 0..t_len {
                let prow = &proj[t * p_dim..(t + 1) * p_dim];
                q_all[t * d_model..(t + 1) * d_model].copy_from_slice(&prow[0..d_model]);
                let kv_off = if attn.gated_attn {
                    gate_all[t * d_model..(t + 1) * d_model]
                        .copy_from_slice(&prow[d_model..2 * d_model]);
                    2 * d_model
                } else {
                    d_model
                };
                let k_slice = &prow[kv_off..kv_off + kv_dim];
                let v_slice = &prow[kv_off + kv_dim..kv_off + 2 * kv_dim];
                if attn.return_v {
                    v0_all[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(v_slice);
                }

                // Q norm + RoPE
                let q_row = &mut q_all[t * d_model..(t + 1) * d_model];
                for h in 0..num_heads {
                    let qh = &mut q_row[h * head_dim..(h + 1) * head_dim];
                    if let Some(qn) = &attn.q_norm {
                        rms_norm_inplace(qh, qn, 1e-6);
                    }
                    apply_partial_rope_inplace(qh, offset + t, &self.inv_freq);
                }

                // K/V write + v_res + K norm + RoPE
                for kh in 0..num_kv {
                    let k_dst = &mut kc[(kh * cap + offset + t) * head_dim..(kh * cap + offset + t + 1) * head_dim];
                    k_dst.copy_from_slice(&k_slice[kh * head_dim..(kh + 1) * head_dim]);
                    if let Some(kn) = &attn.k_norm {
                        rms_norm_inplace(k_dst, kn, 1e-6);
                    }
                    apply_partial_rope_inplace(k_dst, offset + t, &self.inv_freq);

                    let v_dst = &mut vc[(kh * cap + offset + t) * head_dim..(kh * cap + offset + t + 1) * head_dim];
                    let v_src = &v_slice[kh * head_dim..(kh + 1) * head_dim];
                    if let Some(lams) = &attn.v_res_lam {
                        let lam = lams[kh];
                        let om = 1.0 - lam;
                        let v0_src = &v0_all[t * kv_dim + kh * head_dim..t * kv_dim + (kh + 1) * head_dim];
                        for d in 0..head_dim {
                            v_dst[d] = om * v_src[d] + lam * v0_src[d];
                        }
                    } else {
                        v_dst.copy_from_slice(v_src);
                    }
                }
            }

            // 4. Scaled Dot-Product Attention (GQA)
            let scale = attn.scale;
            for t in 0..t_len {
                let attend_len = if bidirectional { end } else { offset + t + 1 };
                let q_row = &q_all[t * d_model..(t + 1) * d_model];
                let o_row = &mut attn_cat[t * d_model..(t + 1) * d_model];
                for h in 0..num_heads {
                    let kh = h / heads_per_kv;
                    let qh = &q_row[h * head_dim..(h + 1) * head_dim];
                    let k_head_base = kh * cap * head_dim;
                    let v_head_base = kh * cap * head_dim;
                    let sc = &mut scores[..attend_len];
                    for s in 0..attend_len {
                        let ks = &kc[k_head_base + s * head_dim..k_head_base + (s + 1) * head_dim];
                        sc[s] = dot_f32(qh, ks) * scale;
                    }
                    softmax_inplace(sc);
                    let oh = &mut o_row[h * head_dim..(h + 1) * head_dim];
                    oh.fill(0.0);
                    for s in 0..attend_len {
                        let w = sc[s];
                        let vs = &vc[v_head_base + s * head_dim..v_head_base + (s + 1) * head_dim];
                        for d in 0..head_dim {
                            oh[d] += w * vs[d];
                        }
                    }
                }
                if attn.gated_attn {
                    let g_row = &gate_all[t * d_model..(t + 1) * d_model];
                    for i in 0..d_model {
                        o_row[i] *= sigmoid(g_row[i]);
                    }
                }
            }

            // 5. out_proj + optional norm1_post + residual
            attn.out_proj.matmul_rows(&attn_cat, t_len, &mut attn_out);
            for t in 0..t_len {
                let ao = &mut attn_out[t * d_model..(t + 1) * d_model];
                if let Some(np) = &layer.norm1_post {
                    rms_norm_inplace(ao, np, 1e-6);
                }
                let xr = &mut x[t * d_model..(t + 1) * d_model];
                for i in 0..d_model {
                    xr[i] += ao[i];
                }
            }

            // 6. FFN: norm2 -> linear1 -> SwiGLU -> linear2 -> optional norm2_post -> residual
            for t in 0..t_len {
                rms_norm(
                    &x[t * d_model..(t + 1) * d_model],
                    &layer.norm2,
                    1e-6,
                    &mut x_norm[t * d_model..(t + 1) * d_model],
                );
            }
            layer.linear1.matmul_rows(&x_norm, t_len, &mut ffn_in);
            for t in 0..t_len {
                let row = &ffn_in[t * 2 * ff_dim..(t + 1) * 2 * ff_dim];
                let act = &mut ffn_act[t * ff_dim..(t + 1) * ff_dim];
                for i in 0..ff_dim {
                    act[i] = silu(row[i]) * row[ff_dim + i];
                }
            }
            layer.linear2.matmul_rows(&ffn_act, t_len, &mut ffn_out);
            for t in 0..t_len {
                let fo = &mut ffn_out[t * d_model..(t + 1) * d_model];
                if let Some(np) = &layer.norm2_post {
                    rms_norm_inplace(fo, np, 1e-6);
                }
                let xr = &mut x[t * d_model..(t + 1) * d_model];
                for i in 0..d_model {
                    xr[i] += fo[i];
                }
            }
        }
        cache.len = end;
    }

    /// Zero-allocation single-token causal B=1 step at position `slot = cache.len`.
    pub fn step_b1(&self, x: &mut [f32], cache: &mut KvCache, sc: &mut StepScratch) {
        let d_model = self.arch.d_model;
        let num_heads = self.arch.num_heads;
        let num_kv = self.arch.num_kv_heads;
        let head_dim = self.arch.head_dim();
        let kv_dim = num_kv * head_dim;
        let heads_per_kv = num_heads / num_kv;
        let ff_dim = self.arch.dim_feedforward;
        let slot = cache.len;
        let attend_len = slot + 1;
        cache.ensure_capacity(attend_len);
        if sc.scores.len() < attend_len {
            sc.scores.resize(attend_len, 0.0);
        }

        for (l_idx, layer) in self.layers.iter().enumerate() {
            rms_norm(x, &layer.norm1, 1e-6, &mut sc.norm_buf);

            let attn = &layer.self_attn;
            let p_dim = attn.in_proj.out_dim;
            attn.in_proj.matvec(&sc.norm_buf, &mut sc.proj_buf[..p_dim]);

            let kv_off = if attn.gated_attn { 2 * d_model } else { d_model };
            if attn.return_v {
                sc.v0_buf.copy_from_slice(&sc.proj_buf[kv_off + kv_dim..kv_off + 2 * kv_dim]);
            }

            let cap = cache.capacity;
            let kc = &mut cache.k[l_idx];
            let vc = &mut cache.v[l_idx];

            // Q norm + partial RoPE in-place inside sc.proj_buf[..d_model]
            for h in 0..num_heads {
                let qh = &mut sc.proj_buf[h * head_dim..(h + 1) * head_dim];
                if let Some(qn) = &attn.q_norm {
                    rms_norm_inplace(qh, qn, 1e-6);
                }
                apply_partial_rope_inplace(qh, slot, &self.inv_freq);
            }

            // K/V write + v_res + K norm + partial RoPE
            for kh in 0..num_kv {
                let k_src = &sc.proj_buf[kv_off + kh * head_dim..kv_off + (kh + 1) * head_dim];
                let k_dst = &mut kc[(kh * cap + slot) * head_dim..(kh * cap + slot + 1) * head_dim];
                k_dst.copy_from_slice(k_src);
                if let Some(kn) = &attn.k_norm {
                    rms_norm_inplace(k_dst, kn, 1e-6);
                }
                apply_partial_rope_inplace(k_dst, slot, &self.inv_freq);

                let v_src = &sc.proj_buf[kv_off + kv_dim + kh * head_dim..kv_off + kv_dim + (kh + 1) * head_dim];
                let v_dst = &mut vc[(kh * cap + slot) * head_dim..(kh * cap + slot + 1) * head_dim];
                if let Some(lams) = &attn.v_res_lam {
                    let lam = lams[kh];
                    let om = 1.0 - lam;
                    let v0_s = &sc.v0_buf[kh * head_dim..(kh + 1) * head_dim];
                    for d in 0..head_dim {
                        v_dst[d] = om * v_src[d] + lam * v0_s[d];
                    }
                } else {
                    v_dst.copy_from_slice(v_src);
                }
            }

            // SDPA over 0..attend_len
            let scale = attn.scale;
            for h in 0..num_heads {
                let kh = h / heads_per_kv;
                let qh = &sc.proj_buf[h * head_dim..(h + 1) * head_dim];
                let k_base = kh * cap * head_dim;
                let v_base = kh * cap * head_dim;
                let scores = &mut sc.scores[..attend_len];
                for s in 0..attend_len {
                    let ks = &kc[k_base + s * head_dim..k_base + (s + 1) * head_dim];
                    scores[s] = dot_f32(qh, ks) * scale;
                }
                softmax_inplace(scores);
                let oh = &mut sc.attn_out[h * head_dim..(h + 1) * head_dim];
                oh.fill(0.0);
                for s in 0..attend_len {
                    let w = scores[s];
                    let vs = &vc[v_base + s * head_dim..v_base + (s + 1) * head_dim];
                    for d in 0..head_dim {
                        oh[d] += w * vs[d];
                    }
                }
            }

            if attn.gated_attn {
                let gate = &sc.proj_buf[d_model..2 * d_model];
                for i in 0..d_model {
                    sc.attn_out[i] *= sigmoid(gate[i]);
                }
            }

            attn.out_proj.matvec(&sc.attn_out, &mut sc.proj_out);
            if let Some(np) = &layer.norm1_post {
                rms_norm_inplace(&mut sc.proj_out, np, 1e-6);
            }
            for i in 0..d_model {
                x[i] += sc.proj_out[i];
            }

            // FFN
            rms_norm(x, &layer.norm2, 1e-6, &mut sc.norm_buf);
            layer.linear1.matvec(&sc.norm_buf, &mut sc.ffn_buf);
            for i in 0..ff_dim {
                sc.ffn_act[i] = silu(sc.ffn_buf[i]) * sc.ffn_buf[ff_dim + i];
            }
            layer.linear2.matvec(&sc.ffn_act, &mut sc.proj_out);
            if let Some(np) = &layer.norm2_post {
                rms_norm_inplace(&mut sc.proj_out, np, 1e-6);
            }
            for i in 0..d_model {
                x[i] += sc.proj_out[i];
            }
        }
        cache.len = attend_len;
    }
}
