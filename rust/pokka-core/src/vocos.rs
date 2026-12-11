use crate::config::VocosConfig;
use crate::ops::{gelu_exact, layer_norm, QLinear};
use crate::safetensors::SafeTensors;
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner};
use std::sync::Arc;

pub struct CausalConv1d {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
    pub groups: usize,
    pub right_pad: usize,
    pub left_pad: usize,
    /// MLX Conv1d weight layout: `[out_channels, kernel_size, in_channels / groups]`
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl CausalConv1d {
    pub fn load(
        st: &SafeTensors,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        groups: usize,
        right_pad: usize,
    ) -> Result<Self, String> {
        let (_, weight) = st.load_f32(&format!("{prefix}.conv.weight"))?;
        let (_, bias) = st.load_f32(&format!("{prefix}.conv.bias"))?;
        Ok(Self {
            in_channels,
            out_channels,
            kernel_size,
            groups,
            right_pad,
            left_pad: kernel_size - 1 - right_pad,
            weight,
            bias,
        })
    }

    /// Convolve `x_cat [T_in, in_channels]` -> `out [T_in - (k - 1), out_channels]`.
    fn convolve(&self, x_cat: &[f32], t_in: usize) -> Vec<f32> {
        let k = self.kernel_size;
        let t_out = t_in - (k - 1);
        let mut out = vec![0.0f32; t_out * self.out_channels];
        if self.groups == self.in_channels && self.out_channels == self.in_channels {
            // Depthwise conv1d: weight [C, K, 1]
            let c = self.in_channels;
            for t in 0..t_out {
                let dst = &mut out[t * c..(t + 1) * c];
                dst.copy_from_slice(&self.bias);
                for ki in 0..k {
                    let src = &x_cat[(t + ki) * c..(t + ki + 1) * c];
                    for ch in 0..c {
                        dst[ch] += src[ch] * self.weight[ch * k + ki];
                    }
                }
            }
        } else {
            // Standard dense conv1d: weight [C_out, K, C_in]
            let cin = self.in_channels;
            let cout = self.out_channels;
            for t in 0..t_out {
                let dst = &mut out[t * cout..(t + 1) * cout];
                for oc in 0..cout {
                    let mut acc = self.bias[oc];
                    let wbase = oc * k * cin;
                    for ki in 0..k {
                        let src = &x_cat[(t + ki) * cin..(t + ki + 1) * cin];
                        let wk = &self.weight[wbase + ki * cin..wbase + (ki + 1) * cin];
                        for ic in 0..cin {
                            acc += src[ic] * wk[ic];
                        }
                    }
                    dst[oc] = acc;
                }
            }
        }
        out
    }

    /// Stateful streaming step with arbitrary chunk length (handles both right_pad==0 and >0).
    /// Returns `(out_data, out_len, aligned_in_data)` and updates `cache` (`left_pad * C`) + `pending`.
    pub fn step(
        &self,
        x: &[f32],
        t_x: usize,
        cache: &mut Vec<f32>,
        pending: &mut Vec<f32>,
    ) -> (Vec<f32>, usize, Vec<f32>) {
        let cin = self.in_channels;
        let t_pend = pending.len() / cin;
        let mut buf = Vec::with_capacity((t_pend + t_x) * cin);
        buf.extend_from_slice(pending);
        buf.extend_from_slice(x);
        let n_buf = t_pend + t_x;

        if self.right_pad == 0 {
            pending.clear();
            if self.left_pad == 0 {
                let out = self.convolve(&buf, n_buf);
                return (out, n_buf, buf);
            }
            let mut x_cat = Vec::with_capacity((self.left_pad + n_buf) * cin);
            x_cat.extend_from_slice(cache);
            x_cat.extend_from_slice(&buf);
            let out = self.convolve(&x_cat, self.left_pad + n_buf);
            let keep_start = n_buf * cin;
            cache.clear();
            cache.extend_from_slice(&x_cat[keep_start..]);
            return (out, n_buf, buf);
        }

        if n_buf <= self.right_pad {
            *pending = buf;
            return (Vec::new(), 0, Vec::new());
        }
        let n_out = n_buf - self.right_pad;
        let mut x_cat = Vec::with_capacity((self.left_pad + n_buf) * cin);
        x_cat.extend_from_slice(cache);
        x_cat.extend_from_slice(&buf);
        let out = self.convolve(&x_cat, self.left_pad + n_buf);
        let aligned_in = buf[..n_out * cin].to_vec();
        pending.clear();
        pending.extend_from_slice(&buf[n_out * cin..]);
        if self.left_pad > 0 {
            cache.clear();
            cache.extend_from_slice(&x_cat[n_out * cin..(n_out + self.left_pad) * cin]);
        }
        (out, n_out, aligned_in)
    }

    /// EOS right-zero-pad flush.
    pub fn flush(&self, cache: &mut Vec<f32>, pending: &mut Vec<f32>) -> (Vec<f32>, usize, Vec<f32>) {
        let cin = self.in_channels;
        let n_out = pending.len() / cin;
        if self.right_pad == 0 || n_out == 0 {
            return (Vec::new(), 0, Vec::new());
        }
        let mut x_cat = Vec::with_capacity((self.left_pad + n_out + self.right_pad) * cin);
        x_cat.extend_from_slice(cache);
        x_cat.extend_from_slice(pending);
        x_cat.resize(x_cat.len() + self.right_pad * cin, 0.0);
        let out = self.convolve(&x_cat, self.left_pad + n_out + self.right_pad);
        let aligned_in = pending.clone();
        pending.clear();
        if self.left_pad > 0 {
            cache.clear();
            cache.extend_from_slice(&x_cat[n_out * cin..(n_out + self.left_pad) * cin]);
        }
        (out, n_out, aligned_in)
    }
}

pub struct ConvNeXtBlock {
    pub dim: usize,
    pub intermediate_dim: usize,
    pub dwconv: CausalConv1d,
    pub norm_w: Vec<f32>,
    pub norm_b: Vec<f32>,
    pub pwconv1: QLinear,
    pub pwconv2: QLinear,
    pub gamma: Vec<f32>,
}

impl ConvNeXtBlock {
    fn apply_pointwise(&self, h: &[f32], res: &[f32], t: usize) -> Vec<f32> {
        let d = self.dim;
        let id = self.intermediate_dim;
        let mut h_norm = vec![0.0f32; t * d];
        for ti in 0..t {
            layer_norm(
                &h[ti * d..(ti + 1) * d],
                &self.norm_w,
                &self.norm_b,
                1e-6,
                &mut h_norm[ti * d..(ti + 1) * d],
            );
        }
        let mut mid = vec![0.0f32; t * id];
        self.pwconv1.matmul_rows(&h_norm, t, &mut mid);
        for v in mid.iter_mut() {
            *v = gelu_exact(*v);
        }
        let mut out = vec![0.0f32; t * d];
        self.pwconv2.matmul_rows(&mid, t, &mut out);
        for ti in 0..t {
            let o = &mut out[ti * d..(ti + 1) * d];
            let r = &res[ti * d..(ti + 1) * d];
            for ch in 0..d {
                o[ch] = r[ch] + o[ch] * self.gamma[ch];
            }
        }
        out
    }

    pub fn step(
        &self,
        x: &[f32],
        t_x: usize,
        cache: &mut Vec<f32>,
        pending: &mut Vec<f32>,
    ) -> (Vec<f32>, usize) {
        if t_x == 0 {
            return (Vec::new(), 0);
        }
        let (h, n_out, res) = self.dwconv.step(x, t_x, cache, pending);
        if n_out == 0 {
            return (Vec::new(), 0);
        }
        (self.apply_pointwise(&h, &res, n_out), n_out)
    }

    pub fn flush(&self, cache: &mut Vec<f32>, pending: &mut Vec<f32>) -> (Vec<f32>, usize) {
        let (h, n_out, res) = self.dwconv.flush(cache, pending);
        if n_out == 0 {
            return (Vec::new(), 0);
        }
        (self.apply_pointwise(&h, &res, n_out), n_out)
    }
}

pub struct VocosState {
    pub pre_cache: Vec<f32>,
    pub pre_pending: Vec<f32>,
    pub block_caches: Vec<Vec<f32>>,
    pub block_pendings: Vec<Vec<f32>>,
    /// 3 previous frames × 4 quarters × hop_length
    pub ola_quarters: Vec<f32>,
    pub istft_dropped: usize,
}

pub struct CausalVocos {
    pub cfg: VocosConfig,
    pub pre_conv: CausalConv1d,
    pub pre_norm_w: Vec<f32>,
    pub pre_norm_b: Vec<f32>,
    pub up_proj: QLinear,
    pub up_norm_w: Vec<f32>,
    pub up_norm_b: Vec<f32>,
    pub blocks: Vec<ConvNeXtBlock>,
    pub final_norm_w: Vec<f32>,
    pub final_norm_b: Vec<f32>,
    pub head: QLinear,
    pub window_norm: Vec<f32>,
    pub irfft: Arc<dyn ComplexToReal<f32>>,
    pub has_lookahead: bool,
}

impl CausalVocos {
    pub fn load(st: &SafeTensors, cfg: &VocosConfig) -> Result<Self, String> {
        let block_right_pads = if cfg.block_right_pads.len() == cfg.num_layers {
            cfg.block_right_pads.clone()
        } else {
            vec![0; cfg.num_layers]
        };

        let pre_conv = CausalConv1d::load(
            st,
            "vocos.pre_conv",
            cfg.in_dim,
            cfg.dim,
            cfg.pre_kernel_size,
            1,
            cfg.pre_right_pad,
        )?;
        let (_, pre_norm_w) = st.load_f32("vocos.pre_norm.weight")?;
        let (_, pre_norm_b) = st.load_f32("vocos.pre_norm.bias")?;
        let up_proj = QLinear::load(st, "vocos.up_proj", true)?;
        let (_, up_norm_w) = st.load_f32("vocos.up_norm.weight")?;
        let (_, up_norm_b) = st.load_f32("vocos.up_norm.bias")?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let bp = format!("vocos.blocks.{i}");
            let dwconv = CausalConv1d::load(
                st,
                &format!("{bp}.dwconv"),
                cfg.dim,
                cfg.dim,
                cfg.kernel_size,
                cfg.dim,
                block_right_pads[i],
            )?;
            let (_, norm_w) = st.load_f32(&format!("{bp}.norm.weight"))?;
            let (_, norm_b) = st.load_f32(&format!("{bp}.norm.bias"))?;
            let pwconv1 = QLinear::load(st, &format!("{bp}.pwconv1"), true)?;
            let pwconv2 = QLinear::load(st, &format!("{bp}.pwconv2"), true)?;
            let (_, gamma) = st.load_f32(&format!("{bp}.gamma"))?;
            blocks.push(ConvNeXtBlock {
                dim: cfg.dim,
                intermediate_dim: cfg.dim * cfg.mult,
                dwconv,
                norm_w,
                norm_b,
                pwconv1,
                pwconv2,
                gamma,
            });
        }

        let (_, final_norm_w) = st.load_f32("vocos.final_norm.weight")?;
        let (_, final_norm_b) = st.load_f32("vocos.final_norm.bias")?;
        let head = QLinear::load(st, "vocos.head", true)?;

        // Periodic Hann window / 1.5, plus 1 / n_fft normalization for realfft's unnormalized c2r!
        let n_fft = cfg.n_fft;
        let inv_scale = 1.0f32 / (1.5 * n_fft as f32);
        let window_norm: Vec<f32> = (0..n_fft)
            .map(|i| {
                let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (i as f32) / (n_fft as f32)).cos();
                w * inv_scale
            })
            .collect();

        let mut planner = RealFftPlanner::<f32>::new();
        let irfft = planner.plan_fft_inverse(n_fft);

        let has_lookahead = cfg.pre_right_pad > 0
            || block_right_pads.iter().any(|&r| r > 0)
            || cfg.istft_lookahead_hops > 0;

        Ok(Self {
            cfg: cfg.clone(),
            pre_conv,
            pre_norm_w,
            pre_norm_b,
            up_proj,
            up_norm_w,
            up_norm_b,
            blocks,
            final_norm_w,
            final_norm_b,
            head,
            window_norm,
            irfft,
            has_lookahead,
        })
    }

    pub fn new_state(&self) -> VocosState {
        VocosState {
            pre_cache: vec![0.0f32; self.pre_conv.left_pad * self.cfg.in_dim],
            pre_pending: Vec::new(),
            block_caches: self
                .blocks
                .iter()
                .map(|b| vec![0.0f32; b.dwconv.left_pad * self.cfg.dim])
                .collect(),
            block_pendings: (0..self.blocks.len()).map(|_| Vec::new()).collect(),
            ola_quarters: vec![0.0f32; 3 * 4 * self.cfg.hop_length],
            istft_dropped: 0,
        }
    }

    fn istft_ola(&self, spec_params: &[f32], s_hops: usize, state: &mut VocosState) -> Vec<f32> {
        let n_fft = self.cfg.n_fft;
        let hop = self.cfg.hop_length;
        let half = n_fft / 2 + 1;
        let stride = n_fft + 2;
        let mut spectrum = vec![Complex32::new(0.0, 0.0); half];
        let mut frame = vec![0.0f32; n_fft];
        let mut scratch = self.irfft.make_scratch_vec();

        // pad_q: [3 + s_hops, 4, hop]
        let mut pad_q = vec![0.0f32; (3 + s_hops) * 4 * hop];
        pad_q[..3 * 4 * hop].copy_from_slice(&state.ola_quarters);

        for s in 0..s_hops {
            let row = &spec_params[s * stride..(s + 1) * stride];
            for k in 0..half {
                let lm = row[k].clamp(self.cfg.log_mag_min, self.cfg.log_mag_max);
                let mag = lm.exp();
                let ph = row[half + k];
                let (sin_p, cos_p) = ph.sin_cos();
                spectrum[k] = Complex32::new(mag * cos_p, mag * sin_p);
            }
            // realfft requires DC & Nyquist imaginary parts to be 0.0
            spectrum[0].im = 0.0;
            spectrum[half - 1].im = 0.0;
            self.irfft
                .process_with_scratch(&mut spectrum, &mut frame, &mut scratch)
                .expect("irfft failed");
            let dst = &mut pad_q[(3 + s) * 4 * hop..(4 + s) * 4 * hop];
            for i in 0..n_fft {
                dst[i] = frame[i] * self.window_norm[i];
            }
        }

        let mut out = vec![0.0f32; s_hops * hop];
        for s in 0..s_hops {
            let q0 = &pad_q[(3 + s) * 4 * hop..(3 + s) * 4 * hop + hop];
            let q1 = &pad_q[(2 + s) * 4 * hop + hop..(2 + s) * 4 * hop + 2 * hop];
            let q2 = &pad_q[(1 + s) * 4 * hop + 2 * hop..(1 + s) * 4 * hop + 3 * hop];
            let q3 = &pad_q[s * 4 * hop + 3 * hop..s * 4 * hop + 4 * hop];
            let dst = &mut out[s * hop..(s + 1) * hop];
            for j in 0..hop {
                dst[j] = q0[j] + q1[j] + q2[j] + q3[j];
            }
        }
        state
            .ola_quarters
            .copy_from_slice(&pad_q[s_hops * 4 * hop..(s_hops + 3) * 4 * hop]);
        out
    }

    fn istft_ola_flush_zeros(&self, n_hops: usize, state: &mut VocosState) -> Vec<f32> {
        if n_hops == 0 {
            return Vec::new();
        }
        let hop = self.cfg.hop_length;
        let mut pad_q = vec![0.0f32; (3 + n_hops) * 4 * hop];
        pad_q[..3 * 4 * hop].copy_from_slice(&state.ola_quarters);
        let mut out = vec![0.0f32; n_hops * hop];
        for s in 0..n_hops {
            let q0 = &pad_q[(3 + s) * 4 * hop..(3 + s) * 4 * hop + hop];
            let q1 = &pad_q[(2 + s) * 4 * hop + hop..(2 + s) * 4 * hop + 2 * hop];
            let q2 = &pad_q[(1 + s) * 4 * hop + 2 * hop..(1 + s) * 4 * hop + 3 * hop];
            let q3 = &pad_q[s * 4 * hop + 3 * hop..s * 4 * hop + 4 * hop];
            let dst = &mut out[s * hop..(s + 1) * hop];
            for j in 0..hop {
                dst[j] = q0[j] + q1[j] + q2[j] + q3[j];
            }
        }
        state
            .ola_quarters
            .copy_from_slice(&pad_q[n_hops * 4 * hop..(n_hops + 3) * 4 * hop]);
        out
    }

    fn trim_startup(&self, wav: Vec<f32>, state: &mut VocosState) -> Vec<f32> {
        let rem = self.cfg.istft_lookahead_hops.saturating_sub(state.istft_dropped);
        if rem == 0 || wav.is_empty() {
            return wav;
        }
        let hop = self.cfg.hop_length;
        let n_hops = wav.len() / hop;
        let to_drop = rem.min(n_hops);
        state.istft_dropped += to_drop;
        wav[to_drop * hop..].to_vec()
    }

    /// Decode `m` latent frames (`frames [m, 32]`) -> emitted float32 PCM samples.
    pub fn decode_step(&self, frames: &[f32], m: usize, state: &mut VocosState) -> Vec<f32> {
        if m == 0 {
            return Vec::new();
        }
        let d = self.cfg.dim;
        let (pre_h, m_emit, _) = self.pre_conv.step(frames, m, &mut state.pre_cache, &mut state.pre_pending);
        if m_emit == 0 {
            return Vec::new();
        }
        let mut h_norm = vec![0.0f32; m_emit * d];
        for i in 0..m_emit {
            layer_norm(
                &pre_h[i * d..(i + 1) * d],
                &self.pre_norm_w,
                &self.pre_norm_b,
                1e-6,
                &mut h_norm[i * d..(i + 1) * d],
            );
        }
        let s_up = m_emit * self.cfg.upsample_factor;
        let mut up = vec![0.0f32; s_up * d];
        self.up_proj.matmul_rows(&h_norm, m_emit, &mut up);
        let mut h = vec![0.0f32; s_up * d];
        for i in 0..s_up {
            layer_norm(
                &up[i * d..(i + 1) * d],
                &self.up_norm_w,
                &self.up_norm_b,
                1e-6,
                &mut h[i * d..(i + 1) * d],
            );
        }

        let mut cur_t = s_up;
        for (idx, blk) in self.blocks.iter().enumerate() {
            let (nh, nt) = blk.step(
                &h,
                cur_t,
                &mut state.block_caches[idx],
                &mut state.block_pendings[idx],
            );
            h = nh;
            cur_t = nt;
            if cur_t == 0 {
                return Vec::new();
            }
        }

        let mut fn_h = vec![0.0f32; cur_t * d];
        for i in 0..cur_t {
            layer_norm(
                &h[i * d..(i + 1) * d],
                &self.final_norm_w,
                &self.final_norm_b,
                1e-6,
                &mut fn_h[i * d..(i + 1) * d],
            );
        }
        let mut spec = vec![0.0f32; cur_t * (self.cfg.n_fft + 2)];
        self.head.matmul_rows(&fn_h, cur_t, &mut spec);
        let wav = self.istft_ola(&spec, cur_t, state);
        self.trim_startup(wav, state)
    }

    /// Flush bounded lookahead buffers at EOS.
    pub fn flush(&self, state: &mut VocosState) -> Vec<f32> {
        if !self.has_lookahead {
            return Vec::new();
        }
        let d = self.cfg.dim;
        let (pre_h, m_emit, _) = self.pre_conv.flush(&mut state.pre_cache, &mut state.pre_pending);
        let (mut h, mut cur_t) = if m_emit > 0 {
            let mut h_norm = vec![0.0f32; m_emit * d];
            for i in 0..m_emit {
                layer_norm(
                    &pre_h[i * d..(i + 1) * d],
                    &self.pre_norm_w,
                    &self.pre_norm_b,
                    1e-6,
                    &mut h_norm[i * d..(i + 1) * d],
                );
            }
            let s_up = m_emit * self.cfg.upsample_factor;
            let mut up = vec![0.0f32; s_up * d];
            self.up_proj.matmul_rows(&h_norm, m_emit, &mut up);
            let mut hn = vec![0.0f32; s_up * d];
            for i in 0..s_up {
                layer_norm(
                    &up[i * d..(i + 1) * d],
                    &self.up_norm_w,
                    &self.up_norm_b,
                    1e-6,
                    &mut hn[i * d..(i + 1) * d],
                );
            }
            (hn, s_up)
        } else {
            (Vec::new(), 0)
        };

        for (idx, blk) in self.blocks.iter().enumerate() {
            let mut combined = Vec::new();
            let mut combined_t = 0;
            if cur_t > 0 {
                let (hs, ts) = blk.step(
                    &h,
                    cur_t,
                    &mut state.block_caches[idx],
                    &mut state.block_pendings[idx],
                );
                if ts > 0 {
                    combined.extend_from_slice(&hs);
                    combined_t += ts;
                }
            }
            let (hf, tf) = blk.flush(&mut state.block_caches[idx], &mut state.block_pendings[idx]);
            if tf > 0 {
                combined.extend_from_slice(&hf);
                combined_t += tf;
            }
            h = combined;
            cur_t = combined_t;
        }

        let mut wav_out = Vec::new();
        if cur_t > 0 {
            let mut fn_h = vec![0.0f32; cur_t * d];
            for i in 0..cur_t {
                layer_norm(
                    &h[i * d..(i + 1) * d],
                    &self.final_norm_w,
                    &self.final_norm_b,
                    1e-6,
                    &mut fn_h[i * d..(i + 1) * d],
                );
            }
            let mut spec = vec![0.0f32; cur_t * (self.cfg.n_fft + 2)];
            self.head.matmul_rows(&fn_h, cur_t, &mut spec);
            let w_main = self.trim_startup(self.istft_ola(&spec, cur_t, state), state);
            wav_out.extend_from_slice(&w_main);
        }
        if self.cfg.istft_lookahead_hops > 0 {
            let w_tail = self.trim_startup(
                self.istft_ola_flush_zeros(self.cfg.istft_lookahead_hops, state),
                state,
            );
            wav_out.extend_from_slice(&w_tail);
        }
        wav_out
    }
}
