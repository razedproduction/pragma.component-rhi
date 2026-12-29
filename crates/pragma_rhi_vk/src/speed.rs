//! Switches for measurements, one thing at a time (`docs/speed.md`, `tools/speed.py`).
//!
//! They exist only in a build with `--cfg pragma_speed`, which no user makes. There the variable
//! `PRAGMA_SPEED` names those that are on, with commas between them. Some take a protection
//! away: such a build is for shaders and programs one trusts. In every other build each switch
//! is a constant `false`.

/// Every switch.
#[cfg(pragma_speed)]
pub(crate) const NAMES: &[&str] = &[
    "raw-split",
    "no-convert-clamp",
    "n-clamp",
    "s-clamp",
    "plain-switch",
    "matrix-rows",
    "one-function",
    "phis",
    "no-robust-access",
    "no-loop-bound",
    "every-loop-counted",
    "every-conversion-guarded",
    "proofs-without-nclamp",
    "no-buffer-clamp",
    "buffers-clamped",
    "robust-access-1",
    "no-index-clamp",
    "no-load-guard",
    "no-nan-test",
    "no-shift-mask",
    "no-division-test",
    "no-depth-clamp",
    "merged-barriers",
    "typed-barriers",
    "dedicated-targets",
    "late-wait",
    "clears-forget",
    "stay-mapped",
];

/// Whether the switch `name` is on.
#[cfg(pragma_speed)]
pub(crate) fn on(name: &str) -> bool {
    static ON: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        let asked = std::env::var("PRAGMA_SPEED").unwrap_or_default();
        let list: Vec<String> = asked
            .split(',')
            .filter(|n| !n.is_empty())
            .map(str::to_owned)
            .collect();
        // A switch with a wrong name would be measured as one without effect.
        for name in &list {
            assert!(
                NAMES.contains(&name.as_str()),
                "no switch {name}: {NAMES:?}"
            );
        }
        list
    })
    .iter()
    .any(|n| n == name)
}

/// Whether the switch `name` is on: never, in this build.
#[cfg(not(pragma_speed))]
#[inline(always)]
pub(crate) const fn on(_name: &str) -> bool {
    false
}
