// Which SM runs which jobs of a dense layer of the global blocks (host side; kernels in global_fm.cuh).
// A layer is `units` blocks of 32 output columns by `tiles` row tiles of 16 tokens; a job is one unit by at most MT tiles.

// `count` jobs: the row tiles of every unit cut in nearly equal ranges, one range more for some units if need be.
// Ordered by range, then unit: neighbours in the list work on the same row tiles.
inline std::vector<GlobalJob> global_cut(int units, int tiles, int count) {
    std::vector<GlobalJob> jobs;
    const int low = count / units, more = count % units;
    for (int part = 0; part < 2; ++part) {
        const int ranges = part ? low : low + 1, from = part ? more : 0, to = part ? units : more;
        for (int r = 0; r < ranges; ++r) {
            for (int g = from; g < to; ++g) {
                const int first = r * tiles / ranges, last = (r + 1) * tiles / ranges;
                jobs.push_back({static_cast<short>(g), static_cast<short>(first), static_cast<short>(last - first), 0});
            }
        }
    }
    return jobs;
}

struct GlobalTeams { std::vector<GlobalJob> jobs; int rounds = 0; };   // [SM][round][team]; empty: the layer does not cut that way

// Teams of `team` jobs, one CTA per SM. Nothing when it takes more than `slack` percent more jobs than the plain grid
// (each job reads its weights from L2 once, however few rows it has).
inline GlobalTeams global_teams(int units, int tiles, int MT, int team, int sms, int slack = 10) {
    GlobalTeams out;
    const int least = units * ((tiles + MT - 1) / MT), per_round = team * sms;
    const int rounds = (least + per_round - 1) / per_round, count = rounds * per_round;
    if (count * 100LL > least * (100LL + slack) || count / units + (count % units ? 1 : 0) > tiles) return out;
    const std::vector<GlobalJob> cut = global_cut(units, tiles, count);
    const int sets = rounds * sms;
    std::vector<int> work(sets, 0), order(sets), load(sms, 0);
    for (int i = 0; i < count; ++i) work[i / team] += cut[i].count;
    for (int i = 0; i < sets; ++i) order[i] = i;
    // the set with the most work first, each to the SM with the least that has a round left
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return work[x] > work[y]; });
    std::vector<std::vector<int>> of(sms);
    for (int set : order) {
        int best = -1;
        for (int s = 0; s < sms; ++s) if (static_cast<int>(of[s].size()) < rounds && (best < 0 || load[s] < load[best])) best = s;
        of[best].push_back(set);
        load[best] += work[set];
    }
    for (std::vector<int>& mine : of) {
        std::sort(mine.begin(), mine.end());
        for (int set : mine) out.jobs.insert(out.jobs.end(), cut.begin() + set * team, cut.begin() + (set + 1) * team);
    }
    out.rounds = rounds;
    return out;
}
