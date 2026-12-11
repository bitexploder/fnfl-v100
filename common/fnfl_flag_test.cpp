// FNFL flag-rename parity (host only: no card, no model, no server).
//
// The s10 rename map moved switches onto upstream's vocabulary (--fnfl-cascade-* -> --fnfl-draft-chain-*,
// --fnfl-adaptive-* -> --fnfl-draft-depth-*, --fnfl-pc -> --fnfl-state-cache) and kept the old spellings as
// deprecated aliases. Every alias must land on the same params.fnfl field, with the same validation, as the
// canonical spelling.
#include "common/arg.h"
#include "common/common.h"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

static int failures = 0;

static bool run(const std::vector<std::string> & opts, common_params & params) {
    std::vector<std::string> argv{ "fnfl-flag-test" };
    for (const auto & o : opts) {
        argv.push_back(o);
    }
    std::vector<char *> av;
    for (auto & a : argv) {
        av.push_back(a.data());
    }
    return common_params_parse(static_cast<int>(av.size()), av.data(), params, LLAMA_EXAMPLE_SERVER);
}

struct Case {
    const char *                                    old_name; // deprecated spelling
    const char *                                    new_name; // canonical spelling
    const char *                                    value;    // nullptr: a switch with no value
    std::function<long long(const common_params &)> get;
};

static void parity(const Case & c) {
    const std::vector<std::string> old_args{ c.old_name, c.value ? c.value : "" };
    const std::vector<std::string> new_args{ c.new_name, c.value ? c.value : "" };
    common_params a, b;
    const bool ok_a = run(c.value ? old_args : std::vector<std::string>{ c.old_name }, a);
    const bool ok_b = run(c.value ? new_args : std::vector<std::string>{ c.new_name }, b);
    const long long va = ok_a ? c.get(a) : -1, vb = ok_b ? c.get(b) : -1;
    if (!ok_a || !ok_b || va != vb) {
        ++failures;
        std::printf("FAIL  %s -> %lld (%s) vs %s -> %lld (%s)\n", c.old_name, va, ok_a ? "parsed" : "rejected",
                    c.new_name, vb, ok_b ? "parsed" : "rejected");
        return;
    }
    std::printf("PASS  %s == %s -> %lld\n", c.old_name, c.new_name, va);
}

static void rejects(const char * name, const char * value) {
    common_params p;
    if (run({ name, value }, p)) {
        ++failures;
        std::printf("FAIL  %s accepted the out-of-range value %s\n", name, value);
    } else {
        std::printf("PASS  %s still rejects %s\n", name, value);
    }
}

int main(void) {
    const std::vector<Case> cases = {
        { "--fnfl-cascade-ngram", "--fnfl-draft-chain-ngram", "3",
          [](const common_params & p) { return p.fnfl.cascade_ngram; } },
        { "--fnfl-cascade-cap", "--fnfl-draft-chain-cap", "1234",
          [](const common_params & p) { return p.fnfl.cascade_cap; } },
        { "--fnfl-cascade-mode", "--fnfl-draft-chain-mode", "substitute",
          [](const common_params & p) { return p.fnfl.cascade_mode; } },
        { "--fnfl-cascade-chain", "--fnfl-draft-chain-depth", "2",
          [](const common_params & p) { return p.fnfl.cascade_chain; } },
        { "--fnfl-cascade-chain-min-gen", "--fnfl-draft-chain-min-gen", "7",
          [](const common_params & p) { return p.fnfl.cascade_chain_min_gen; } },
        { "--fnfl-cascade-lead", "--fnfl-draft-chain-lead", "1",
          [](const common_params & p) { return p.fnfl.cascade_lead; } },
        { "--fnfl-cascade-min-order", "--fnfl-draft-chain-min-order", "2",
          [](const common_params & p) { return p.fnfl.cascade_min_order; } },
        { "--fnfl-cascade-adaptive", "--fnfl-draft-chain-adaptive", "1",
          [](const common_params & p) { return p.fnfl.cascade_adaptive; } },
        { "--fnfl-adaptive-d", "--fnfl-draft-depth-max", "1",
          [](const common_params & p) { return p.fnfl.adaptive_d; } },
        { "--fnfl-adaptive-window", "--fnfl-draft-depth-window", "16",
          [](const common_params & p) { return p.fnfl.adaptive_window; } },
        { "--fnfl-adaptive-cooldown", "--fnfl-draft-depth-cooldown", "5",
          [](const common_params & p) { return p.fnfl.adaptive_cooldown; } },
        { "--fnfl-adaptive-margin", "--fnfl-draft-depth-margin", "12",
          [](const common_params & p) { return p.fnfl.adaptive_margin; } },
        { "--fnfl-pc", "--fnfl-state-cache", nullptr,
          [](const common_params & p) { return p.fnfl.state_cache ? 1 : 0; } },
    };
    for (const auto & c : cases) {
        parity(c);
    }

    // validation travels with the alias, not just the field write
    rejects("--fnfl-draft-chain-ngram", "9");
    rejects("--fnfl-cascade-ngram", "9");
    rejects("--fnfl-draft-chain-depth", "0");
    rejects("--fnfl-cascade-chain", "0");
    rejects("--fnfl-draft-chain-min-order", "5"); // the range is 1..4
    rejects("--fnfl-cascade-min-order", "5");

    std::printf("\n%s: %d failure(s)\n", failures ? "FAILED" : "PASS", failures);
    return failures ? 1 : 0;
}
