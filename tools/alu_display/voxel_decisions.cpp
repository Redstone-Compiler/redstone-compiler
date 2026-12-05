// Native CaDiCaL decision advisor. It suggests ordinary, backtrackable CDCL
// decisions. It never propagates a literal, adds a constraint, or assumes a pin.
#include "cadical.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

struct Advisor final : CaDiCaL::ExternalPropagator {
    std::vector<int> order;
    std::vector<signed char> assigned;
    std::vector<std::vector<int>> trail = {{}};
    size_t cursor = 0;
    uint64_t decisions = 0;

    explicit Advisor(int variables) : assigned(variables + 1) {}
    void notify_assignment(int lit, bool fixed) override {
        assigned[std::abs(lit)] = lit > 0 ? 1 : -1;
        if (!fixed) trail.back().push_back(std::abs(lit));
    }
    void notify_new_decision_level() override { trail.emplace_back(); }
    void notify_backtrack(size_t level) override {
        while (trail.size() > level + 1) {
            for (int v : trail.back()) assigned[v] = 0;
            trail.pop_back();
        }
    }
    int cb_decide() override {
        while (cursor < order.size()) {
            int lit = order[cursor++];
            if (!assigned[std::abs(lit)]) { ++decisions; return lit; }
        }
        return 0;
    }
    bool cb_check_found_model(const std::vector<int>&) override { return true; }
    bool cb_has_external_clause() override { return false; }
    int cb_add_external_clause_lit() override { return 0; }
};

static int read_int() {
    int32_t v;
    if (std::fread(&v, sizeof(v), 1, stdin) != 1) std::exit(2);
    return v;
}
int main() {
    CaDiCaL::Solver solver;
    solver.set("quiet", 1);
    solver.set("lucky", 0);
    // Large global formulas have many equivalent partial rail assignments.
    // Keep the requested decision order during the first search.
    solver.set("inprocessing", 0);
    int lit;
    while ((lit = read_int()) != std::numeric_limits<int32_t>::min()) solver.add(lit);
    int reported = read_int();
    Advisor advisor(solver.vars());
    while ((lit = read_int())) advisor.order.push_back(lit);
    solver.connect_external_propagator(&advisor);
    for (int hint : advisor.order) solver.add_observed_var(std::abs(hint));
    for (;;) {
        int status = solver.solve();
        if (std::fwrite(&status, sizeof(status), 1, stdout) != 1) return 3;
        if (status == 10) {
            std::vector<unsigned char> data(reported / 8 + 1);
            for (int i = 1; i <= reported; ++i)
                if (solver.val(i) > 0) data[i/8] |= 1u << (i%8);
            if (std::fwrite(data.data(), 1, data.size(), stdout) != data.size()) return 3;
            if (std::fwrite(&advisor.decisions, sizeof(advisor.decisions), 1, stdout) != 1) return 3;
        }
        std::fflush(stdout);
        std::fprintf(stderr, "whole physical SAT status %d, %llu guided decisions\n",
                     status, static_cast<unsigned long long>(advisor.decisions));
        int32_t op;
        if (!std::fread(&op, sizeof(op), 1, stdin)) break;
        do { solver.add(op); } while ((op = read_int()) != std::numeric_limits<int32_t>::min());
    }
    solver.disconnect_external_propagator();
}
