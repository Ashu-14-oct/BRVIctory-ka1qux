use super::*;

#[test]
fn piece_walk_covers_boundaries_empty_ranges_and_the_last_page() {
    const P: usize = 1 << SHARD_SHIFT;
    for (first, last) in [
        (0, 0),
        (9, 3),
        (0, 1),
        (P - 1, P + 1),
        (P, 3 * P),
        (usize::MAX - 3, usize::MAX),
    ] {
        let walked: Vec<_> = pieces(first, last).unwrap().collect();
        if first >= last {
            assert!(walked.is_empty());
            continue;
        }
        let mut at = first;
        for &(from, to) in &walked {
            assert_eq!(from, at, "no gap or overlap");
            assert!(from < to && to <= last);
            assert_eq!(from >> SHARD_SHIFT, (to - 1) >> SHARD_SHIFT);
            at = to;
        }
        assert_eq!(at, last);
    }
    assert!(pieces(0, 4 * SHARDS * P).is_some());
    assert!(pieces(0, 4 * SHARDS * P + 1).is_none());
}

#[test]
fn unordered_dirty_checks_match_the_reference_map_including_wide_ranges() {
    const P: usize = 1 << SHARD_SHIFT;
    let mut notes = Notes::new();
    let mut expected = BTreeMap::new();
    let mut seed = 0x1234_5678u64;
    for epoch in 1..2048 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let page = ((seed >> 16) as usize) % (6 * SHARDS * P);
        notes.note(page, WHOLE, epoch);
        expected.insert(page, epoch);
    }
    for n in 0..600 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let first = if n % 4 == 0 {
            0
        } else {
            (seed as usize) % (6 * SHARDS * P)
        };
        let last = if n % 4 == 0 {
            usize::MAX
        } else {
            first + ((seed >> 24) as usize) % (5 * SHARDS * P)
        };
        let epoch = (seed >> 32) % 2500;
        let want = expected
            .range(first..last)
            .all(|(_, &write)| write <= epoch);
        assert_eq!(
            notes.all(first, last, |_, write| write <= epoch),
            want,
            "{first}..{last} at {epoch}"
        );
        let ordered = expected
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect::<Vec<_>>();
        assert_eq!(
            notes.range(first, last),
            ordered,
            "ordered callers keep page order"
        );
    }
    assert!(notes.all(0, usize::MAX, |_, write| write <= 4096));
    notes.note(3 * SHARDS * P + 7, WHOLE, 5000);
    assert!(!notes.all(0, usize::MAX, |_, write| write <= 4096));
}

/// The former implementation, retained only to measure the allocation and
/// sorting that the yes/no dirty check used to pay for.
fn former_all(
    notes: &Notes,
    first: usize,
    last: usize,
    mut predicate: impl FnMut(usize, u64) -> bool,
) -> bool {
    match pieces(first, last).map(|p| p.collect::<Vec<_>>()) {
        Some(pieces) => pieces.into_iter().all(|(from, to)| {
            notes
                .read(shard_of(from))
                .written
                .range(from..to)
                .all(|(&p, &w)| predicate(p, w))
        }),
        None => {
            let mut all = Vec::new();
            for shard in 0..SHARDS {
                all.extend(
                    notes
                        .read(shard)
                        .written
                        .range(first..last)
                        .map(|(&p, &w)| (p, w)),
                );
            }
            all.sort_unstable();
            all.into_iter().all(|(p, w)| predicate(p, w))
        }
    }
}

#[test]
#[ignore = "manual CPU microbenchmark, not an FPS claim"]
fn dirty_page_predicate_costs() {
    use std::hint::black_box;
    use std::time::Instant;
    const P: usize = 1 << SHARD_SHIFT;
    let mut notes = Notes::new();
    for n in 0..4096 {
        notes.note((n * 997) % (6 * SHARDS * P), WHOLE, n as u64 + 1);
    }
    for (name, first, last, loops) in [
        ("single piece", P + 7, 2 * P, 50_000),
        ("three pieces", P - 2, 3 * P + 7, 20_000),
        ("wide clean predicate", 0, usize::MAX, 300),
    ] {
        let mut best = [f64::MAX; 2];
        for round in 0..6 {
            for mode in [round % 2, 1 - round % 2] {
                let began = Instant::now();
                for _ in 0..loops {
                    let predicate = |_, write| write <= black_box(8192);
                    let result = if mode == 0 {
                        former_all(black_box(&notes), black_box(first), black_box(last), predicate)
                    } else {
                        notes.all(black_box(first), black_box(last), predicate)
                    };
                    assert!(black_box(result));
                }
                best[mode] = best[mode].min(began.elapsed().as_secs_f64() * 1e9 / loops as f64);
            }
        }
        println!(
            "{name}: former {:.0} ns/check, current {:.0} ns/check, {:.1}% less time (CPU microbenchmark)",
            best[0],
            best[1],
            100.0 * (1.0 - best[1] / best[0])
        );
    }
}
