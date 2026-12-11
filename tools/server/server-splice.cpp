#include "server-splice.h"

#include <algorithm>

void server_answers_keep_first(std::vector<server_answer> & answers, size_t n) {
    while (!answers.empty() && answers.back().end > n) {
        answers.pop_back();
    }
}

size_t server_common_prefix(const std::vector<int32_t> & a, const std::vector<int32_t> & b, size_t from) {
    const size_t n = std::min(a.size(), b.size());
    size_t       i = std::min(from, n);
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

std::vector<int32_t> server_splice_answers(const std::vector<int32_t> &       held,
                                           const std::vector<int32_t> &       next,
                                           const std::vector<server_answer> & answers,
                                           const server_answer_same &         same,
                                           std::vector<server_splice_step> &  steps,
                                           std::vector<server_splice_shift> * shifts) {
    std::vector<int32_t> out   = next;
    size_t               lcp   = server_common_prefix(held, out);
    int64_t              moved = 0;  // the splices so far: out's cells after them are next's cells plus this
    for (size_t i = 0; i < answers.size(); ++i) {
        if (lcp >= held.size() || lcp >= out.size()) {
            break;  // an extension (or a prefix) of the slot
        }
        const server_answer & a = answers[i];
        if (a.start >= a.end || a.end > held.size()) {
            break;  // not a record of this slot's tokens
        }
        if (lcp > a.end) {
            continue;  // the prompt carries this answer and its eog as the slot holds them
        }
        if (lcp < a.start) {
            break;  // the prompt changed before this answer
        }
        server_splice_step st;
        st.index     = i;
        st.lcp       = lcp;
        st.n_gen     = a.end - a.start;
        const auto e = std::find(out.begin() + a.start, out.end(), a.eog);
        if (e == out.end()) {
            steps.push_back(st);
            break;
        }
        const std::vector<int32_t> gen(held.begin() + a.start, held.begin() + a.end);
        const std::vector<int32_t> ren(out.begin() + a.start, e);
        st.n_ren = ren.size();
        if (!same(gen, ren)) {
            steps.push_back(st);
            break;
        }
        std::vector<int32_t> spliced(out.begin(), out.begin() + a.start);
        spliced.insert(spliced.end(), gen.begin(), gen.end());
        spliced.insert(spliced.end(), e, out.end());
        const int64_t delta = static_cast<int64_t>(spliced.size()) - static_cast<int64_t>(out.size());
        if (shifts != nullptr) {
            // a.start is a cell of out (and held); state it as a cell of next, which the caller's images use
            shifts->push_back({ i, static_cast<int64_t>(a.start) - moved, delta });
        }
        moved += delta;
        out        = std::move(spliced);
        lcp        = server_common_prefix(held, out, a.start);
        st.spliced = true;
        steps.push_back(st);
    }
    return out;
}

int64_t server_splice_move_cell(const std::vector<server_splice_shift> & shifts, int64_t cell) {
    int64_t move = 0;
    for (const server_splice_shift & s : shifts) {
        if (cell >= s.at) {
            move += s.delta;
        }
    }
    return cell + move;
}

int64_t server_splice_first_stale_image(const std::vector<int32_t> & prompt,
                                        const std::vector<int64_t> & cells,
                                        int32_t                      image_token) {
    for (size_t i = 0; i < cells.size(); ++i) {
        const int64_t c = cells[i];
        if (c < 0 || c >= static_cast<int64_t>(prompt.size()) || prompt[static_cast<size_t>(c)] != image_token) {
            return static_cast<int64_t>(i);
        }
    }
    return -1;
}
