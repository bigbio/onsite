//! One placement call per DIA peak group: the scans of a precursor that elute together share
//! the placement of their best-scoring scans, and only the precursor's top group is reported.

use std::collections::BTreeMap;

/// One PSM of a DIA peak group: its precursor (an index the caller assigns to one run, isolation
/// window, charge, sequence and modification composition), its scan's cycle within the window,
/// its search score and its placement probabilities given the PSM is right.
#[derive(Debug, Clone)]
pub struct GroupMember<K> {
    /// Index of the member's precursor.
    pub precursor: usize,
    /// The member's cycle: its scan's position among the scans of its isolation window.
    pub cycle: u32,
    /// The member's search score; the best-scoring member is its group's apex.
    pub score: f64,
    /// Each placement (keyed by `K`) with its probability given the PSM is right.
    pub placements: Vec<(K, f64)>,
}

/// The placement call of one peak group: every placement seen in the group's apex scans with its
/// probability, the best one, and whether the group is its precursor's reported (top) group.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupCall<K> {
    /// Each placement with its pooled probability.
    pub placements: Vec<(K, f64)>,
    /// Index of the best placement in `placements`.
    pub best: usize,
    /// Whether the group holds its precursor's best-scoring member.
    pub reported: bool,
}

impl<K> GroupCall<K> {
    /// The best placement's probability given the PSM is right.
    pub fn best_prob(&self) -> f64 {
        self.placements.get(self.best).map_or(0.0, |p| p.1)
    }

    /// The PEP of the group's call for a member PSM with PEP `psm_pep`.
    pub fn pep(&self, psm_pep: f64) -> f64 {
        1.0 - (1.0 - psm_pep.clamp(0.0, 1.0)) * self.best_prob()
    }
}

/// The floor of a placement probability in a peak group's geometric mean, so one scan that
/// rules a placement out does not veto the others.
const POOL_FLOOR: f64 = 1e-12;

/// Splits each precursor's `members` into peak groups where consecutive cycles are more than
/// `gap_cycles` apart and calls one placement per group: the normalized geometric mean of the
/// placement probabilities of the members within one cycle of the group's best-scoring member.
/// The group with the best-scoring member of a precursor is its reported group, as PyProphet
/// IPF assesses only the top peak group of a precursor. Returns the calls and the call of each
/// member. Ties in score go to the earlier member.
pub fn pool_peak_groups<K: Ord + Clone>(
    members: &[GroupMember<K>],
    gap_cycles: u32,
) -> (Vec<GroupCall<K>>, Vec<usize>) {
    let mut by_precursor: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (m, member) in members.iter().enumerate() {
        by_precursor.entry(member.precursor).or_default().push(m);
    }
    let better = |a: usize, b: usize| {
        members[a]
            .score
            .total_cmp(&members[b].score)
            .then(b.cmp(&a))
            .is_gt()
    };
    let apex_of = |c: &[usize]| {
        c.iter()
            .copied()
            .reduce(|a, b| if better(b, a) { b } else { a })
    };
    let mut calls: Vec<GroupCall<K>> = Vec::new();
    let mut call_of = vec![0usize; members.len()];
    for mut m in by_precursor.into_values() {
        m.sort_by_key(|&i| (members[i].cycle, i));
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut last: Option<u32> = None;
        for i in m {
            let cycle = members[i].cycle;
            match groups.last_mut() {
                Some(g) if last.is_some_and(|l| cycle - l <= gap_cycles) => g.push(i),
                _ => groups.push(vec![i]),
            }
            last = Some(cycle);
        }
        let apexes: Vec<Option<usize>> = groups.iter().map(|g| apex_of(g)).collect();
        let top = apex_of(&apexes.iter().flatten().copied().collect::<Vec<_>>());
        for (g, apex) in groups.iter().zip(apexes) {
            let Some(apex) = apex else { continue };
            let placements = pooled(members, g, apex);
            let best = (0..placements.len())
                .reduce(|a, b| {
                    if placements[b].1 > placements[a].1 {
                        b
                    } else {
                        a
                    }
                })
                .unwrap_or(0);
            for &i in g {
                call_of[i] = calls.len();
            }
            calls.push(GroupCall {
                placements,
                best,
                reported: top == Some(apex),
            });
        }
    }
    (calls, call_of)
}

/// The normalized geometric mean of the placement probabilities of the members of `group`
/// within one cycle of `apex`.
fn pooled<K: Ord + Clone>(
    members: &[GroupMember<K>],
    group: &[usize],
    apex: usize,
) -> Vec<(K, f64)> {
    let core: Vec<&GroupMember<K>> = group
        .iter()
        .map(|&i| &members[i])
        .filter(|x| x.cycle.abs_diff(members[apex].cycle) <= 1)
        .collect();
    let index: Vec<BTreeMap<&K, f64>> = core
        .iter()
        .map(|x| x.placements.iter().map(|(k, w)| (k, *w)).collect())
        .collect();
    let mut mean: BTreeMap<&K, f64> = BTreeMap::new();
    for k in index.iter().flat_map(|ix| ix.keys()) {
        mean.entry(*k).or_insert(0.0);
    }
    for (k, v) in mean.iter_mut() {
        for ix in &index {
            let w = ix.get(k).copied().unwrap_or(0.0);
            *v += w.max(POOL_FLOOR).ln() / core.len() as f64;
        }
    }
    let mx = mean.values().copied().fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = mean.values().map(|v| (v - mx).exp()).sum();
    mean.into_iter()
        .map(|(k, v)| (k.clone(), (v - mx).exp() / z))
        .collect()
}
