//! Saved-file regression sequences shared with the whole-network search.
use eyre::{Result, WrapErr};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};

// Match the saved-file regression protocol in real_lns.rs.
pub const WALK_SEED: u64 = 0xadda_8f00_deca_2026;
pub const WALKS: usize = 20;

/// Preserve simulator state throughout each sequence, including timing and
/// event history. Report the first failure in seed order across workers.
pub fn sampled_walks(
    initial: &Simulator,
    width: usize,
    steps: usize,
    drive: impl Fn(&mut Simulator, usize, usize) -> Result<()> + Sync,
) -> Result<()> {
    let run = |walk: usize| -> Result<()> {
        let seed = WALK_SEED + walk as u64;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut sim = initial.clone();
        let mut previous = None;
        for step in 0..steps {
            let a = rng.gen_range(0..1usize << width);
            let b = rng.gen_range(0..1usize << width);
            sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)
                .and_then(|_| drive(&mut sim, a, b))
                .wrap_err_with(|| {
                    format!("walk {walk} seed {seed:#x} step {step}: {previous:?} -> ({a},{b})")
                })?;
            previous = Some((a, b));
        }
        Ok(())
    };
    if let Some(err) = (0..WALKS).into_par_iter().find_map_first(|i| run(i).err()) {
        return Err(err);
    }
    Ok(())
}
