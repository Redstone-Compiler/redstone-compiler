//! Ripple mapping from a cold Spec half adder and library cells.
//! Derive offsets from physical pins, including inverted carries.
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use eyre::{ensure, ContextCompat, Result};
use rayon::prelude::*;
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::output::{OutputEndpoint, PlacedWorld};
use redstone_compiler::transform::place_and_route::local_placer::spec_search::{
    self, tiles, CellKind as K, ExactLayout as Layout, NorNetlist, Profile, SearchConfig,
};
use redstone_compiler::world::block::Direction as D;
use redstone_compiler::world::position::{DimSize, Position as P};
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use redstone_compiler::world::{World, World3D};
use serde_json::json;

use super::adder_oracle::*;

const MIDDLE: &str = include_str!("../../test/adder-carry-tile-2x16x10.rcell");
const END: &str = include_str!("../../test/full-adder-exact-optimized-2x8x8.rcell");

fn input(l: &Layout, name: &str) -> Result<P> {
    Ok(l.inputs
        .iter()
        .find(|p| p.0 == name)
        .context("missing tile input")?
        .1)
}
fn output(l: &Layout, name: &str) -> Result<P> {
    Ok(l.outputs
        .iter()
        .find(|p| p.0 == name)
        .context("missing tile output")?
        .1)
}
fn mirror(l: &mut Layout, across_x: bool) {
    let reflect = |d: D| match (across_x, d) {
        (true, D::West) => D::East,
        (true, D::East) => D::West,
        (false, D::North) => D::South,
        (false, D::South) => D::North,
        _ => d,
    };
    let flip = |P(x, y, z): P| {
        if across_x {
            P(l.dim.0 - 1 - x, y, z)
        } else {
            P(x, l.dim.1 - 1 - y, z)
        }
    };
    l.cells = l
        .cells
        .iter()
        .map(|(&p, &k)| {
            (
                flip(p),
                match k {
                    K::Switch(d) => K::Switch(reflect(d)),
                    K::Torch(d) => K::Torch(reflect(d)),
                    K::Repeater(d) => K::Repeater(reflect(d)),
                    x => x,
                },
            )
        })
        .collect();
    for (_, p, d) in &mut l.inputs {
        *p = flip(*p);
        *d = reflect(*d);
    }
    for (_, p) in &mut l.outputs {
        *p = flip(*p);
    }
}
fn put(l: &mut Layout, p: P, k: K) -> Result<()> {
    ensure!(l.cells.insert(p, k).is_none(), "overlap at {p:?}");
    Ok(())
}
fn bridge(l: &mut Layout, p: P, k: K) -> Result<()> {
    put(l, p, k)?;
    put(l, p.down().context("bridge lacks support")?, K::Solid)
}

// Constrain the whole search to the legacy chain envelope. The middle tile
// uses two leading ghost planes, carrying a switch and its support only.
// At the low seam, read the negative carry off the half-adder torch mount.
// At the high seam, drive *both* consumers of the removed cin lever:
// its mount (through a repeater) and adjacent dust.
const GHOST: usize = 2;
fn compose(
    half: &Layout,
    mid: &Layout,
    end: &Layout,
    width: usize,
    offset: usize,
    port: usize,
) -> Result<Layout> {
    let mut l = Layout {
        dim: DimSize(0, 0, 0),
        cells: BTreeMap::new(),
        inputs: vec![],
        outputs: vec![],
        signals: BTreeMap::new(),
        delays: BTreeMap::new(),
    };
    let cin = input(mid, "ncin")?;
    let cout = output(mid, "ncout")?;
    let fin = input(end, "cin")?;
    let pin = output(half, "carry")?;
    let Some(K::Torch(attach)) = half.cells.get(&pin) else {
        eyre::bail!("carry not exposed as a torch")
    };
    let inv = pin.walk(*attach).context("missing inverted carry")?;
    ensure!(
        inv.0 + 1 == half.dim.0 && cin.1 == cout.1 && cin.2 == cout.2 && fin.0 == 0,
        "unaligned ports"
    );
    ensure!(
        width >= 2
            && cin.0 == 0
            && cout.0 + 1 == mid.dim.0
            && mid.cells.get(&P(GHOST, cin.1, cin.2)) == Some(&K::Torch(D::West))
            && end.cells.get(&fin) == Some(&K::Switch(D::East)),
        "incompatible carry seam"
    );
    ensure!(
        port >= fin.1 && port > cin.1 && offset >= 2 && cin.1 + offset >= inv.1,
        "bad adapter offset"
    );
    let y = cin.1;
    let z = inv.2.max(cin.2).max(fin.2);
    let mut x = 0;
    for bit in 0..width {
        let last = bit + 1 == width;
        let (tile, origin, ghost) = if bit == 0 {
            (half, inv, 0)
        } else if last {
            (end, fin, 0)
        } else {
            (mid, cin, GHOST)
        };
        let y = if last {
            port
        } else if bit == 0 {
            y + offset
        } else {
            y
        };
        let translate = |P(i, j, k): P| P(x + i - ghost, y + j - origin.1, z + k - origin.2);
        for (&p, &k) in &tile.cells {
            if p.0 >= ghost && !(last && p == fin) {
                put(&mut l, translate(p), k)?;
            }
        }
        for (name, p, d) in &tile.inputs {
            if name == "a" || name == "b" {
                l.inputs.push((format!("{name}_{bit}"), translate(*p), *d));
            }
        }
        let sum = output(tile, if bit == 0 || last { "sum" } else { "s" })?;
        l.outputs.push((format!("sum_{bit}"), translate(sum)));
        if last {
            bridge(&mut l, translate(fin), K::Repeater(D::West))?;
            l.outputs
                .push((format!("sum_{width}"), translate(output(end, "cout")?)));
            break;
        }
        x += tile.dim.0 - ghost;
        if bit == 0 {
            let y = cin.1;
            for step in 1..offset {
                bridge(&mut l, P(x - 1, y + step, z), K::Repeater(D::North))?;
            }
            put(&mut l, P(x - 1, y, z), K::Solid)?;
        }
        let y = cin.1;
        ensure!(
            l.cells.get(&P(x - 1, y, z)) == Some(&K::Solid),
            "missing carry support"
        );
        if bit + 2 == width {
            put(&mut l, P(x, y, z), K::Torch(D::West))?;

            for r in y + 1..port {
                bridge(&mut l, P(x, r, z), K::Repeater(D::South))?;
            }
            put(&mut l, P(x, port, z), K::Solid)?;
            bridge(&mut l, P(x, port + 1, z), K::Dust)?;
            x += 1;
        }
    }
    for &P(x, y, z) in l.cells.keys() {
        l.dim.0 = l.dim.0.max(x + 1);
        l.dim.1 = l.dim.1.max(y + 1);
        l.dim.2 = l.dim.2.max(z + 1);
    }
    ensure!(
        l.dim.0 <= width * (mid.dim.0 - GHOST) + 1 && l.dim.1 <= mid.dim.1 && l.dim.2 <= mid.dim.2,
        "outside carry envelope"
    );
    l.inputs.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(l)
}

fn normalized(tile: &Layout) -> Result<Vec<u64>> {
    let t = tiles::masks(tile, &["a", "b", "ncin"], &["s", "ncout"])?;
    // ncin is active low, so exchange halves of the truth vector.
    let invert = |m: u64| (m >> 4) | ((m & 15) << 4);
    Ok(vec![invert(t[0]), invert(t[1]) ^ 255])
}
// Local moves borrowed from the real-layout LNS neighborhood. Support
// propagation may delete more than one block. Search only a small Manhattan
// ball for the repair. No bound follows from exhausting this neighborhood.
fn repairs(mid: &Layout) -> Vec<Layout> {
    let sites = mid
        .cells
        .keys()
        .filter(|p| p.0 >= GHOST)
        .copied()
        .collect::<Vec<_>>();
    let mut choices: Vec<_> = sites
        .par_iter()
        .flat_map_iter(|&p| {
            let mut options = vec![];
            let Some(mut l) = tiles::delete(mid, p) else {
                return options;
            };
            if normalized(&l).is_ok_and(|v| v == [150, 232]) {
                options.push((p, p, K::Air, l));
                return options;
            }
            for &q in &sites {
                let Some(&k) = l.cells.get(&q) else { continue };
                if p.manhattan_distance(&q) > 4
                    || l.outputs.iter().any(|o| o.1 == q)
                    || matches!(k, K::Switch(_))
                {
                    continue;
                }
                let mut replacements = vec![K::Dust, K::Solid];
                for d in [D::West, D::East, D::South, D::North, D::Bottom] {
                    if q.walk(d)
                        .is_some_and(|r| l.cells.get(&r) == Some(&K::Solid))
                    {
                        replacements.push(K::Torch(d));
                    }
                    if d != D::Bottom && q.walk(d).is_some_and(|r| l.cells.contains_key(&r)) {
                        replacements.push(K::Repeater(d));
                    }
                }
                for r in replacements {
                    if r == k {
                        continue;
                    }
                    if matches!(r, K::Dust | K::Repeater(_))
                        && !q.down().is_some_and(|p| l.cells.get(&p) == Some(&K::Solid))
                    {
                        continue;
                    }
                    l.cells.insert(q, r);
                    if normalized(&l).is_ok_and(|v| v == [150, 232]) {
                        options.push((p, q, r, l.clone()));
                    }
                }
                l.cells.insert(q, k);
            }
            options
        })
        .collect();
    choices.sort_by_key(|(p, q, k, l)| (l.cells.len(), *p, *q, *k));
    choices.into_iter().map(|v| v.3).collect()
}

fn replay(
    nbt: &NBTRoot,
    l: &Layout,
    width: usize,
    extra: &[usize],
    exhaustive: bool,
) -> Result<()> {
    let world = nbt.to_world();
    ensure!(world.blocks.len() == l.cells.len(), "block count mismatch");
    let placed = PlacedWorld {
        world: World3D::from(&world),
        inputs: l
            .inputs
            .iter()
            .map(|(n, p, _)| OutputEndpoint::new(n.clone(), *p))
            .collect(),
        outputs: l
            .outputs
            .iter()
            .map(|(n, p)| OutputEndpoint::new(n.clone(), *p))
            .collect(),
    };
    validate_interface(&placed, width)?;
    ensure!(
        placed
            .inputs
            .iter()
            .all(|p| placed.world[p.position()].kind.is_switch()),
        "not a switch"
    );
    let torches = torch_positions(&world);
    let initial = Simulator::from_settled_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 0)?;
    let step = |s: &mut Simulator, a, b| drive_and_check(s, &placed, &torches, width, a, b);
    if width == 8 {
        for ((a, b), (c, d)) in ADDER8_REGRESSIONS {
            let mut sim = initial.clone();
            step(&mut sim, a, b)?;
            sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
            step(&mut sim, c, d)?;
        }
    }
    let mut sim = initial.clone();
    let mask = (1 << width) - 1;
    for (a, b) in static_cases(width)
        .into_iter()
        .chain(extra.iter().map(|q| (q & mask, q >> width)))
    {
        sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
        step(&mut sim, a, b)?;
    }
    if exhaustive {
        (0..1usize << (2 * width))
            .into_par_iter()
            .try_for_each(|v| step(&mut initial.clone(), v & mask, v >> width))?;
    }
    Ok(())
}

fn candidate(l: &Layout, width: usize) -> Result<NBTRoot> {
    tiles::check_structure(l)?;
    let build = l.to_rcell("ripple").build()?;
    ensure!(build.auto_supports.is_empty(), "unexpected supports");
    let sim = Simulator::from_settled_with_limits_and_trace(
        &World::from(&build.world),
        MAX_CYCLES,
        MAX_EVENTS,
        0,
    )?;
    let nbt = NBTRoot::from_nbt_bytes(&sim.world().to_nbt().to_gzip_bytes()?)?;
    replay(&nbt, l, width, &[], false)?;
    Ok(nbt)
}

// Enumerate adapter lengths by total wire length. Only candidates passing
// whole-chain simulation may replace the incumbent, even if each individual
// tile passed the Spec evaluator in isolation.
fn route(
    half: &Layout,
    mid: &Layout,
    end: &Layout,
    width: usize,
    tries: &mut usize,
) -> Result<(Layout, NBTRoot, usize, usize)> {
    let h = mid.dim.1;
    for total in 2..2 * h {
        for offset in 2..total.min(h) {
            let port = total - offset;
            let Ok(l) = compose(half, mid, end, width, offset, port) else {
                continue;
            };
            *tries += 1;
            if let Ok(nbt) = candidate(&l, width) {
                return Ok((l, nbt, offset, port));
            }
        }
    }
    eyre::bail!("no verified carry adapter")
}

pub fn run(
    source: &str,
    top: &str,
    width: usize,
    dir: &Path,
    recheck: bool,
    custom: Option<&Path>,
) -> Result<()> {
    let graph = LogicalDesign::from_verilog_source(include_str!("rtl/half_adder.v"))?
        .lower_flat_logic_graph()?
        .prepare_place()?;
    let (search, proof) = spec_search::search_certified(
        &NorNetlist::from_logic_graph(&graph)?,
        DimSize(2, 3, 4),
        &SearchConfig::new(Profile::Benchmark),
    )?;
    let mut half = search.layout.context("Spec half adder not found")?;
    let raw = half.to_rcell("native").to_string();
    mirror(&mut half, true);
    let mut mid = Layout::from_rcell(&MIDDLE.parse()?)?;
    let mut end = Layout::from_rcell(&END.parse()?)?;
    mirror(&mut end, false);
    let low = tiles::masks(&half, &["a", "b"], &["sum", "carry"])?;
    let high = tiles::masks(&end, &["a", "b", "cin"], &["sum", "cout"])?;
    ensure!(
        low == [6, 8] && normalized(&mid)? == [150, 232] && high == [150, 232],
        "incorrect library cell"
    );
    let seed_blocks = mid.cells.len();
    let mut tries = 0;
    let mut best = route(&half, &mid, &end, width, &mut tries)?;
    let unedited = best.0.cells.len();
    let mut local = 0;
    if width > 2 {
        loop {
            let choices = repairs(&mid);
            local += choices.len();
            let Some((m, next)) = choices.into_iter().find_map(|m| {
                let l = compose(&half, &m, &end, width, best.2, best.3).ok()?;
                let nbt = candidate(&l, width).ok()?;
                Some((m, (l, nbt, best.2, best.3)))
            }) else {
                break;
            };
            mid = m;
            best = next;
        }
    }
    let (layout, result, offset, port) = best;
    let mut slices = vec![normalized(&mid)?; width];
    slices[0] = low;
    slices[width - 1] = high;
    let cert = json!({"width":width,"slices":slices});
    let path = dir.join("circuit.nbt");
    let doc = layout.to_rcell(top);
    let pins = doc.interface_json();
    let files = [
        ("source.v", source.to_owned()),
        ("half.json", proof),
        ("half.rcell", raw),
        ("middle.rcell", mid.to_rcell("carry").to_string()),
        ("carry.json", serde_json::to_string_pretty(&cert)?),
        ("circuit.outputs.json", serde_json::to_string_pretty(&pins)?),
        ("circuit.rcell", doc.to_string()),
    ];
    let extra: Vec<usize> = if let Some(p) = custom {
        let walk: Vec<usize> = serde_json::from_slice(&fs::read(p)?)?;
        ensure!(
            !walk.is_empty() && walk.iter().all(|&q| q < 1 << (width * 2)),
            "invalid replay sequence"
        );
        walk
    } else {
        vec![]
    };
    let saved = if recheck {
        for (name, data) in &files {
            ensure!(
                fs::read(dir.join(name))? == data.as_bytes(),
                "changed file {name}"
            );
        }
        let n = NBTRoot::from_nbt_bytes(&fs::read(&path)?)?;
        ensure!(json!(&n) == json!(&result), "changed NBT");
        n
    } else {
        result
    };
    replay(&saved, &layout, width, &extra, true)?;
    let DimSize(x, y, z) = layout.dim;
    let report = json!({
        "top":top,"mapping":"spec-carry","bits":width,"box":[x,y,z],"volume":x*y*z,
        "blocks":layout.cells.len(),"ticks":layout.timing()?.outputs,
        "half":{"box":[2,3,4],"blocks":search.blocks,"nodes":search.nodes,"seeded":false},
        "middle":{"seed":"test/adder-carry-tile-2x16x10.rcell","copies":width-2,
            "initial_including_ghosts":seed_blocks,"final_including_ghosts":mid.cells.len(),
            "local_candidates":local},
        "terminal":"test/full-adder-exact-optimized-2x8x8.rcell",
        "adapters_tried":tries,"first_offset":offset,"last_port":port,"before_repair":unedited,
        "static_cases":1usize<<(2*width),"drives":static_cases(width).len(),"additional_drives":extra.len(),
        "isolated_pairs":if width==8{ADDER8_REGRESSIONS.len()}else{0},
        "idle_cycles":MANUAL_INPUT_IDLE_CYCLES
    });
    if !recheck {
        fs::create_dir(dir)?;
        for (name, data) in files {
            fs::write(dir.join(name), data)?;
        }
        fs::write(path, saved.to_gzip_bytes()?)?;
        fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    }
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_propagation_protects_pins_and_removes_dependents() -> Result<()> {
        let seed = Layout::from_rcell(&MIDDLE.parse()?)?;
        let cin = input(&seed, "ncin")?;
        ensure!(
            tiles::delete(&seed, cin).is_none(),
            "deleted a pinned lever"
        );
        ensure!(
            tiles::delete(&seed, cin.walk(D::East).unwrap()).is_none(),
            "deleted a pinned mount"
        );
        let (&dust, _) = seed.cells.iter().find(|(_, k)| **k == K::Dust).unwrap();
        let edited = tiles::delete(&seed, dust.down().unwrap()).context("free dust support")?;
        ensure!(!edited.cells.contains_key(&dust), "floating dust");
        let mut invalid = seed.clone();
        invalid.cells.remove(&dust.down().unwrap());
        ensure!(
            tiles::check_structure(&invalid).is_err(),
            "support violation accepted"
        );
        Ok(())
    }

    #[test]
    fn measured_masks_include_input_order_and_carry_polarity() -> Result<()> {
        let seed = Layout::from_rcell(&MIDDLE.parse()?)?;
        assert_eq!(normalized(&seed)?, [150, 232]);
        assert_eq!(
            tiles::masks(&seed, &["a", "b", "ncin"], &["s", "ncout"])?,
            [105, 113]
        );
        assert!(tiles::masks(&seed, &["a", "a", "ncin"], &["s"]).is_err());
        let mut end = Layout::from_rcell(&END.parse()?)?;
        mirror(&mut end, false);
        assert_eq!(
            tiles::masks(&end, &["a", "b", "cin"], &["sum", "cout"])?,
            [150, 232]
        );
        Ok(())
    }
}
