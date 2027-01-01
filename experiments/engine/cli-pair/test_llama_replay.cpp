#define LLAMA_REPLAY_TEST
#include "llama_replay.cpp"

#include <cassert>
#include <limits>

template <class F>
void rejected(F test) {
    try {
        test();
    } catch (const std::exception &) {
        return;
    }
    throw std::logic_error("expected rejection");
}

int main() {
    std::vector<std::string_view> args = {
        "fixture.gguf", "--tokens", "0,42,42", "--generate", "16", "--repeat", "1",
        "--warmup", "1", "--context", "1024", "--forced", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14",
    };
    const auto opts = parse(args);
    assert(opts.model == "fixture.gguf" && opts.prompt == std::vector<int32_t>({0, 42, 42}));
    assert(opts.forced.size() == 15 && opts.forced.back() == 14);
    std::string prompt = "0";
    for (int i = 1; i < context_size - winner_count + 1; ++i) {
        prompt += ",0";
    }
    args[2] = prompt;
    assert(parse(args).prompt.size() == 1009);
    prompt += ",0";
    args[2] = prompt;
    rejected([&] { parse(args); });
    for (auto bad : {"", "1,", "1,,2", "+1", "-0", " 1", "2147483648", "1.0"}) {
        args[2] = bad;
        rejected([&] { parse(args); });
    }
    args[2] = "0";
    args[12] = "1,2";
    rejected([&] { parse(args); });

    float logits[] = {-2.f, 4.f, 4.f, -1.f};
    assert(raw_argmax(logits, 4) == 1);
    logits[0] = 4.f;
    assert(raw_argmax(logits, 4) == 0);
    logits[3] = std::numeric_limits<float>::quiet_NaN();
    rejected([&] { raw_argmax(logits, 4); });
    logits[3] = -std::numeric_limits<float>::infinity();
    rejected([&] { raw_argmax(logits, 4); });
    rejected([] { raw_argmax(nullptr, 4); });
}
