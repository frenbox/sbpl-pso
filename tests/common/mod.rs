//! Shared fixtures for the integration tests.
//!
//! Each test file includes this with `mod common;`. Not every file uses every
//! item, hence the `dead_code` allowance.

#![allow(dead_code)]

use std::collections::HashMap;

use sbpl_pso::{band_frequency_hz, mag_to_flux, BandData, PsoConfig};

// Simple xorshift64 PRNG — no extra crate dependencies in tests.
pub fn xorshift(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 11) as f64 / ((1u64 << 53) as f64)
}

pub fn normal(rng: &mut u64) -> f64 {
    let u1 = xorshift(rng).max(1e-15);
    let u2 = xorshift(rng);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn uniform(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * xorshift(rng)
}

/// The configuration BOOM runs on every alert: a rising-then-declining SBPL
/// (α₁ ≥ 0, α₂ ≤ 0) at the default effort of 3 restarts × 30 particles × 200
/// iterations.
pub fn boom_config() -> PsoConfig {
    PsoConfig {
        alpha1_min: 0.0,
        alpha2_max: 0.0,
        ..PsoConfig::default()
    }
}

/// One alert: every detection up to and including the newest one.
pub struct Alert {
    pub bands: HashMap<String, BandData>,
    pub n_points: usize,
    pub t_first: f64,
    pub t_last: f64,
}

/// A GRB-afterglow-like light curve as ZTF would see it, with no trigger time:
/// a last non-detection, then an onset shortly after it, then a power-law
/// decline `F_ν ∝ ν^β (t − t_onset)^α` sampled at a nightly g/r cadence with
/// ZTF-like magnitude errors and a limiting magnitude.
pub struct Afterglow {
    /// Last non-detection (JD). The onset is shortly after it.
    pub t_nondet: f64,
    /// True onset (JD).
    pub t_onset: f64,
    /// Temporal decay index α (negative).
    pub alpha: f64,
    /// Detections sorted by time: (JD, band, flux, flux_err).
    pub detections: Vec<(f64, &'static str, f64, f64)>,
}

impl Afterglow {
    /// Realisation `seed` of the synthetic afterglow. Every realisation draws
    /// its own decay index, brightness, colour, onset delay and cadence.
    pub fn new(seed: u64) -> Self {
        let mut rng = 0x9e37_79b9_7f4a_7c15 ^ seed.wrapping_mul(0x2545_f491_4f6c_dd1d);
        rng = rng.max(1);
        for _ in 0..4 {
            xorshift(&mut rng);
        }

        let t_nondet = 2_461_000.5 + 37.0 * seed as f64;
        let t_onset = t_nondet + uniform(&mut rng, 0.05, 0.5);
        let alpha = uniform(&mut rng, -1.6, -0.8);
        let beta = uniform(&mut rng, -1.0, -0.5);
        let m_r_1d = uniform(&mut rng, 17.3, 18.0);
        let t_first = t_onset + uniform(&mut rng, 0.4, 1.0);

        let nu_r = band_frequency_hz("r").unwrap();
        let true_mag = |t: f64, band: &str| {
            let nu = band_frequency_hz(band).unwrap();
            m_r_1d - 2.5 * alpha * (t - t_onset).log10() - 2.5 * beta * (nu / nu_r).log10()
        };

        let mut detections = Vec::new();
        for night in [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 9.0] {
            let t_night = t_first + night + if night > 0.0 { uniform(&mut rng, -0.15, 0.15) } else { 0.0 };
            let limit = 20.8 + uniform(&mut rng, -0.3, 0.3);
            let take_g = night == 0.0 || xorshift(&mut rng) < 0.85;
            let take_r = night == 0.0 || xorshift(&mut rng) < 0.85;
            for (band, dt, take) in [("g", 0.0, take_g), ("r", 0.04, take_r)] {
                if !take {
                    continue;
                }
                let t = t_night + dt;
                let m = true_mag(t, band);
                // ZTF-like: a 0.02 mag floor plus photon noise that grows
                // toward the limit.
                let sigma = (0.02f64.powi(2) + (0.08 * 10f64.powf(0.4 * (m - 20.0))).powi(2)).sqrt();
                let m_obs = m + sigma * normal(&mut rng);
                if m_obs > limit {
                    continue;
                }
                let (flux, flux_err) = mag_to_flux(m_obs, sigma);
                detections.push((t, band, flux, flux_err));
            }
        }
        detections.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        Afterglow { t_nondet, t_onset, alpha, detections }
    }

    /// Every alert a broker would fit: one per detection, holding all
    /// detections so far, from the first one with enough data to fit
    /// (≥ 7 points in ≥ 2 bands).
    pub fn alerts(&self) -> Vec<Alert> {
        let mut out = Vec::new();
        for k in 7..=self.detections.len() {
            let prefix = &self.detections[..k];
            let mut bands: HashMap<String, BandData> = HashMap::new();
            for &(t, band, f, fe) in prefix {
                let bd = bands.entry(band.to_string()).or_default();
                bd.times.push(t);
                bd.fluxes.push(f);
                bd.flux_errs.push(fe);
            }
            if bands.len() < 2 {
                continue;
            }
            out.push(Alert {
                bands,
                n_points: k,
                t_first: prefix[0].0,
                t_last: prefix[k - 1].0,
            });
        }
        out
    }
}
