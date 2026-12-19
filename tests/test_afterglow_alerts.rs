//! Replayed alerts of a synthetic GRB afterglow, fitted the way BOOM fits them:
//! every alert, no trigger time, α₁ ≥ 0, α₂ ≤ 0, default effort. Covers the
//! `t0_min` bound and the reliability of the fit on short, post-peak light
//! curves.
//!
//! Run:
//!   cargo test --release --test test_afterglow_alerts -- --nocapture
//!
//! Failure-rate table over 84 alerts × 200 seeds (~10 s):
//!   cargo test --release --test test_afterglow_alerts -- --ignored --nocapture

mod common;

use common::{boom_config, Afterglow, Alert};
use rayon::prelude::*;
use sbpl_pso::{fit_sbpl, prepare_source, Preparation, PreparedSource, PsoConfig, SbplResult};

/// Every alert of the first `n_lc` synthetic afterglows, with the time of the
/// last non-detection before each.
fn alerts(n_lc: u64) -> Vec<(f64, Alert)> {
    (0..n_lc)
        .flat_map(|s| {
            let lc = Afterglow::new(s);
            let t_nd = lc.t_nondet;
            lc.alerts().into_iter().map(move |a| (t_nd, a))
        })
        .collect()
}

fn prepared(alert: &Alert, config: &PsoConfig) -> PreparedSource {
    match prepare_source(&alert.bands, config) {
        Preparation::Ready(p) => p,
        other => panic!("alert with {} points not fittable: {other:?}", alert.n_points),
    }
}

fn params(r: &SbplResult) -> [f64; 7] {
    [r.alpha1, r.alpha2, r.beta, r.logd, r.loga, r.tb, r.t0].map(|v| v.expect("fitted parameter"))
}

/// Without `t0_min` the bounds are exactly the old ones, and the fit stays
/// inside them.
#[test]
fn bounds_are_unchanged_without_t0_min() {
    for (_, alert) in alerts(3) {
        let prep = prepared(&alert, &boom_config());
        let span = alert.t_last - alert.t_first;
        assert_eq!(prep.lower[6], alert.t_first - 2.0 * span);
        assert_eq!(prep.upper[6], alert.t_first);
        assert_eq!(
            prep.lower,
            prepared(&alert, &PsoConfig { t0_min: None, ..boom_config() }).lower
        );

        let p = params(&fit_sbpl(&alert.bands, &boom_config()).unwrap());
        for d in [0, 1, 2, 3, 5, 6] {
            // loga (4) is reported in physical units, the bounds are normalised.
            assert!(
                p[d] >= prep.lower[d] && p[d] <= prep.upper[d],
                "param {d} = {} outside [{}, {}]",
                p[d],
                prep.lower[d],
                prep.upper[d]
            );
        }
    }
}

/// With the last non-detection as `t0_min`, no seed of any alert puts the
/// onset before it.
#[test]
fn fitted_t0_respects_t0_min() {
    let cases = alerts(3);
    cases.par_iter().for_each(|(t_nd, alert)| {
        let base = PsoConfig { t0_min: Some(*t_nd), ..boom_config() };
        assert_eq!(prepared(alert, &base).lower[6], *t_nd);
        for seed in 0..10 {
            let r = fit_sbpl(&alert.bands, &PsoConfig { seed, ..base.clone() }).unwrap();
            let t0 = r.t0.unwrap();
            assert!(
                t0 >= *t_nd && t0 <= alert.t_first,
                "alert of {} points, seed {seed}: t0 {t0} outside [{t_nd}, {}]",
                alert.n_points,
                alert.t_first
            );
        }
    });
}

/// `t0_min` can only tighten the default bound, and never inverts it.
#[test]
fn t0_min_is_clamped_into_the_default_range() {
    let (_, alert) = alerts(1).into_iter().next().unwrap();
    let (t_min, span) = (alert.t_first, alert.t_last - alert.t_first);
    let floor = t_min - 2.0 * span;
    let lower = |t0_min: f64| {
        prepared(&alert, &PsoConfig { t0_min: Some(t0_min), ..boom_config() }).lower[6]
    };

    // Looser than the default, or not a number: the default stands.
    assert_eq!(lower(floor - 100.0), floor);
    assert_eq!(lower(f64::NEG_INFINITY), floor);
    assert_eq!(lower(f64::NAN), floor);

    // At or after the first detection (a bad input): just below t_min, so the
    // t0 range is tiny but not empty, and the fit still runs inside it.
    for bad in [t_min, t_min + 1.0, f64::INFINITY] {
        let lo = lower(bad);
        assert!(lo < t_min && t_min - lo < 1e-5 * span, "t0_min {bad} gave lower bound {lo}");
        let r = fit_sbpl(&alert.bands, &PsoConfig { t0_min: Some(bad), ..boom_config() }).unwrap();
        let t0 = r.t0.unwrap();
        assert!(t0 >= lo && t0 <= t_min, "t0 {t0} outside [{lo}, {t_min}]");
    }
}

/// How each fit of each alert compares with the best fit of that alert.
#[derive(Default)]
struct FailureRates {
    n_fits: usize,
    /// χ²/N above 10× the reference.
    catastrophic: usize,
    /// χ²/N above 1.5× the reference.
    poor: usize,
    /// Catastrophic with the break after the last point: the flat plateau.
    plateau: usize,
    /// Onset before the last non-detection.
    early_onset: usize,
    /// Highest catastrophic fraction of any one alert.
    worst_alert_catastrophic: f64,
    worst_alert_poor: f64,
}

impl FailureRates {
    fn pct(&self, k: usize) -> f64 {
        100.0 * k as f64 / self.n_fits as f64
    }
}

/// Fit every alert with `n_seeds` seeds of `config` (plus the alert's
/// non-detection as `t0_min`, when `bounded`). Returns per-alert lists of fits.
fn fit_all(cases: &[(f64, Alert)], config: &PsoConfig, bounded: bool, n_seeds: u64) -> Vec<Vec<SbplResult>> {
    cases
        .par_iter()
        .map(|(t_nd, alert)| {
            (0..n_seeds)
                .map(|seed| {
                    let cfg = PsoConfig {
                        seed: 1000 + seed,
                        t0_min: bounded.then_some(*t_nd),
                        ..config.clone()
                    };
                    fit_sbpl(&alert.bands, &cfg).unwrap()
                })
                .collect()
        })
        .collect()
}

/// The reference for an alert is its best χ²/N over `runs`, floored at 1.
/// Short alerts (7 points, 7 parameters) can be fitted to χ²/N ≪ 1, and
/// against that even a statistically perfect fit would look "10× worse".
fn failure_rates(cases: &[(f64, Alert)], fits: &[Vec<SbplResult>], runs: &[&Vec<Vec<SbplResult>>]) -> FailureRates {
    let chi2 = |r: &SbplResult| r.reduced_chi2.unwrap_or(f64::INFINITY);
    let mut out = FailureRates::default();
    for (c, (t_nd, alert)) in cases.iter().enumerate() {
        let best = runs
            .iter()
            .flat_map(|run| run[c].iter().map(chi2))
            .fold(f64::INFINITY, f64::min);
        let reference = best.max(1.0);
        let (mut cat, mut poor) = (0usize, 0usize);
        for r in &fits[c] {
            let (t0, tb) = (r.t0.unwrap(), r.tb.unwrap());
            out.n_fits += 1;
            if t0 < *t_nd {
                out.early_onset += 1;
            }
            if chi2(r) > 1.5 * reference {
                poor += 1;
            }
            if chi2(r) > 10.0 * reference {
                cat += 1;
                if tb > alert.t_last - t0 {
                    out.plateau += 1;
                }
            }
        }
        out.catastrophic += cat;
        out.poor += poor;
        let n = fits[c].len() as f64;
        out.worst_alert_catastrophic = out.worst_alert_catastrophic.max(cat as f64 / n);
        out.worst_alert_poor = out.worst_alert_poor.max(poor as f64 / n);
    }
    out
}

/// Short post-peak alerts must not collapse onto the flat plateau or the
/// early-onset basin.
///
/// Before the log-uniform tb initialisation, the overflow-free break term
/// and `t0_min`, 84 alerts × 200 seeds of this light curve gave 25.6%
/// catastrophic fits (worst alert 40%), and 33% worse than 1.5× the best
/// (worst alert 50%). With all three: 0.04% (worst 0.5%) and 0.1% (worst
/// 1.5%). The thresholds here sit far below the old rates and well above
/// the new ones.
#[test]
fn afterglow_alerts_rarely_collapse() {
    let cases = alerts(4);
    let fits = fit_all(&cases, &boom_config(), true, 40);
    let rates = failure_rates(&cases, &fits, &[&fits]);
    eprintln!(
        "{} fits: catastrophic {:.2}% (worst alert {:.1}%), poor {:.2}% (worst alert {:.1}%), plateau {}",
        rates.n_fits,
        rates.pct(rates.catastrophic),
        100.0 * rates.worst_alert_catastrophic,
        rates.pct(rates.poor),
        100.0 * rates.worst_alert_poor,
        rates.plateau,
    );
    assert_eq!(rates.early_onset, 0);
    assert!(rates.pct(rates.catastrophic) <= 1.0, "catastrophic {:.2}%", rates.pct(rates.catastrophic));
    assert!(rates.worst_alert_catastrophic <= 0.05);
    assert!(rates.pct(rates.poor) <= 2.0, "poor {:.2}%", rates.pct(rates.poor));
    assert!(rates.worst_alert_poor <= 0.10);
}

/// The failure-rate table, with and without `t0_min`.
#[test]
#[ignore]
fn afterglow_alert_failure_rates() {
    let cases = alerts(12);
    let n_seeds = 200;
    let free = fit_all(&cases, &boom_config(), false, n_seeds);
    let bounded = fit_all(&cases, &boom_config(), true, n_seeds);
    println!("{} alerts x {n_seeds} seeds, CPU", cases.len());
    println!(
        "{:<18} {:>13} {:>11} {:>8} {:>11} {:>9} {:>12}",
        "", "catastrophic", "worst alert", "poor", "worst alert", "plateau", "early onset"
    );
    for (name, fits) in [("no t0_min", &free), ("t0_min = last ND", &bounded)] {
        let r = failure_rates(&cases, fits, &[&free, &bounded]);
        println!(
            "{:<18} {:>12.2}% {:>10.1}% {:>7.2}% {:>10.1}% {:>8.2}% {:>11.2}%",
            name,
            r.pct(r.catastrophic),
            100.0 * r.worst_alert_catastrophic,
            r.pct(r.poor),
            100.0 * r.worst_alert_poor,
            r.pct(r.plateau),
            r.pct(r.early_onset),
        );
    }
}
