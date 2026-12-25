#define main bonsai_main
#include "bonsai.c"
#undef main

enum { SAMPLES = 6, DRAWS = 600, SMALLEST = 64, CHUNKED = 136,
       GREEDY = 12 };

static const char * const story =
    "The lighthouse keeper wrote one line in the log every night. The "
    "wind came from the west, the lamp burned clean, and the ships passed "
    "far out beyond the reef. In the spring a storm broke two panes of "
    "the lantern room, and the keeper climbed the iron stair with glass, "
    "putty and a lamp of his own. He worked until the sun came up over "
    "the water. Then he wrote the line, as he did every night, and went "
    "down to sleep. Years later a child found the logs in a crate and "
    "read them all, one line at a time, and learned the names of the "
    "winds, the ships and the stars that the keeper had counted.";

struct model {
    struct llm * m;
    const char * path;
    float * logits;
    float * other;
    int32_t * ids;
};

struct collect {
    struct bytes text;
    int32_t calls;
    int32_t stop;
};

struct unit {
    const char * name;
    bool (* run)(struct llm * m);
};

struct check {
    const char * name;
    bool (* run)(struct model * t);
};

static float gap(const float * a, const float * b, int32_t n) {
    double worst = 0.0;
    double scale = 1e-9;
    for (int32_t i = 0; i < n; i++) {
        worst = fmax(worst, fabs((double)a[i] - (double)b[i]));
        scale = fmax(scale, fabs((double)b[i]));
    }
    return (float)(worst / scale);
}

static struct llm * fake_open(void) {
    struct llm * m = calloc(1, sizeof *m);
    m->md.vocab = SAMPLES;
    m->rng = 0x9E3779B97F4A7C15ull;
    m->picks = malloc(SAMPLES * sizeof(struct pick));
    m->logits = calloc(SAMPLES, sizeof(float));
    return m;
}

static bool sample_greedy_takes_argmax(struct llm * m) {
    const float logits[SAMPLES] = { 0.0f, 1.0f, 5.0f, 2.0f, 4.9f, -1.0f };
    return llm_sample(m, logits, 0.0f, 0.9f, 0) == 2;
}

static int32_t distinct_draws(struct llm * m, const float * logits,
                              float top_p, int32_t top_k) {
    int32_t seen[SAMPLES] = { 0 };
    int32_t count = 0;
    for (int32_t i = 0; i < DRAWS; i++) {
        seen[llm_sample(m, logits, 1.0f, top_p, top_k)]++;
    }
    for (int32_t i = 0; i < SAMPLES; i++) {
        count += seen[i] > 0 ? 1 : 0;
    }
    return count;
}

static bool sample_top_k_keeps_k_tokens(struct llm * m) {
    const float flat[SAMPLES] = { 0 };
    const float two[SAMPLES] = { 0.0f, 0.0f, 9.0f, 9.0f, 0.0f, 0.0f };
    return distinct_draws(m, flat, 1.0f, 0) == SAMPLES &&
           distinct_draws(m, flat, 1.0f, 3) == 3 &&
           distinct_draws(m, two, 1.0f, 1) == 1 &&
           distinct_draws(m, two, 0.0f, 2) == 2;
}

static bool sample_top_p_cuts_the_tail(struct llm * m) {
    const float logits[SAMPLES] = { 0.0f, 0.0f, 6.0f, 0.0f, 0.0f, 0.0f };
    const float flat[SAMPLES] = { 0 };
    return distinct_draws(m, logits, 0.5f, 0) == 1 &&
           distinct_draws(m, flat, 0.5f, 0) == 3;
}

static bool penalties_follow_their_formulas(struct llm * m) {
    const int32_t counts[SAMPLES] = { 1, 1, 0, 2, 0, 0 };
    const float before[SAMPLES] = { 2.0f, -2.0f, 1.0f, 0.0f, 3.0f, 0.0f };
    const float after[SAMPLES] = { 0.25f, -4.75f, 1.0f, -1.0f, 3.0f, 0.0f };
    const struct llm_reply r = { .repetition_penalty = 2.0f,
                                 .presence_penalty = 0.5f,
                                 .frequency_penalty = 0.25f };
    const struct llm_reply none = { .repetition_penalty = 0.0f };
    memcpy(m->logits, before, sizeof before);
    penalize(m, &none, counts);
    const bool kept = memcmp(m->logits, before, sizeof before) == 0;
    penalize(m, &r, counts);
    return kept && gap(m->logits, after, SAMPLES) < 1e-6f;
}

static bool utf8_whole_holds_back_cut_characters(struct llm * m) {
    const struct { const char * text; size_t whole; } cases[] = {
        { "", 0 }, { "abc", 3 }, { "a\xC3", 1 }, { "a\xC3\xA9", 3 },
        { "a\xE2\x82", 1 }, { "a\xE2\x82\xAC", 4 }, { "\xF0\x9F\x98", 0 },
        { "\xF0\x9F\x98\x80", 4 }, { "\xF0\x9F\x98\x80" "b", 5 }
    };
    int32_t right = 0;
    (void)m;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        right += utf8_whole(cases[i].text, strlen(cases[i].text)) ==
                 cases[i].whole ? 1 : 0;
    }
    return right == (int32_t)(sizeof cases / sizeof cases[0]);
}

static bool bytes_grow_and_stay_terminated(struct llm * m) {
    struct bytes b = { 0 };
    char line[100];
    (void)m;
    memset(line, 'x', sizeof line);
    for (int32_t i = 0; i < 1000; i++) {
        b_push(&b, line, sizeof line);
    }
    const bool grown = b.len == 100000 && b.cap > b.len &&
                       b.data[b.len] == 0 && strlen(b.data) == b.len;
    free(b.data);
    return grown;
}

static void gguf_build(uint8_t * out, uint32_t type, uint64_t size) {
    const uint32_t version = 3;
    const uint64_t counts[3] = { 0, 1, 4 };
    memset(out, 0, 64);
    memcpy(out, "GGUF", 4);
    memcpy(out + 4, &version, 4);
    memcpy(out + 8, counts, sizeof counts);
    memcpy(out + 32, "name", 4);
    memcpy(out + 36, &type, 4);
    memcpy(out + 40, &size, 8);
    memset(out + 48, 'a', 3);
}

static bool gguf_parses(uint8_t * file, size_t size) {
    struct llm m = { .file = file, .size = size };
    return gguf_parse(&m);
}

static bool gguf_parse_refuses_cut_and_lying_files(struct llm * m) {
    uint8_t file[64];
    int32_t cut = 0;
    (void)m;
    gguf_build(file, STRING, 3);
    for (size_t n = 0; n < sizeof file; n++) {
        cut += gguf_parses(file, n) ? 0 : 1;
    }
    const bool whole = gguf_parses(file, sizeof file);
    gguf_build(file, STRING, UINT64_MAX / 2);
    const bool lying = !gguf_parses(file, sizeof file);
    gguf_build(file, ARRAY, 0);
    const uint32_t element = I32;
    const uint64_t count = UINT64_MAX / 8;
    memcpy(file + 40, &element, 4);
    memcpy(file + 44, &count, 8);
    const bool array = !gguf_parses(file, sizeof file);
    return whole && cut == (int32_t)sizeof file && lying && array;
}

static bool open_refuses_missing_and_bad_files(struct llm * m) {
    const char * path = "tmp/tests-bad.gguf";
    FILE * file = fopen(path, "wb");
    const bool written = file != NULL &&
                         fwrite("GGUF\3\0\0\0garbage garbage garbage", 1, 32,
                                file) == 32;
    if (file != NULL) {
        fclose(file);
    }
    (void)m;
    return written && llm_open("tmp/tests-none.gguf", 0) == NULL &&
           llm_open(path, 0) == NULL;
}

static bool collect_sink(void * context, const char * text, int32_t length) {
    struct collect * c = context;
    b_push(&c->text, text, (size_t)length);
    c->calls++;
    return c->stop == 0 || c->calls < c->stop;
}

static struct llm_reply greedy_reply(struct collect * c, int32_t limit) {
    const struct llm_reply r = { .temperature = 0.0f,
                                 .repetition_penalty = 1.0f,
                                 .limit = limit, .sink = collect_sink,
                                 .context = c };
    return r;
}

static int32_t encoded(struct model * t, const char * text) {
    return llm_encode(t->m, text, t->ids, llm_capacity(t->m));
}

static bool logits_of(struct llm * m, const int32_t * ids, int32_t count,
                      int32_t step, float * logits) {
    int32_t at = 0;
    llm_reset(m);
    while (at < count &&
           llm_feed(m, ids + at, count - at < step ? count - at : step,
                    logits)) {
        at += step;
    }
    return at >= count;
}

static int32_t greedy(struct llm * m, float * logits, int32_t * out) {
    int32_t count = 0;
    int32_t token = llm_sample(m, logits, 0.0f, 0.0f, 0);
    while (count < GREEDY && !llm_end(m, token) &&
           llm_feed(m, &token, 1, logits)) {
        out[count++] = token;
        token = llm_sample(m, logits, 0.0f, 0.0f, 0);
    }
    return count;
}

static bool round_trip(struct model * t, const char * text) {
    char piece[256];
    struct bytes back = { 0 };
    const int32_t count = encoded(t, text);
    b_add(&back, "");
    for (int32_t i = 0; i < count; i++) {
        b_push(&back, piece,
               (size_t)llm_text(t->m, t->ids[i], piece, sizeof piece));
    }
    const bool same = count > 0 && strcmp(back.data, text) == 0;
    free(back.data);
    return same;
}

static bool encode_round_trips_text(struct model * t) {
    const char * texts[] = {
        "Hello, world!", "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82",
        "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E", "emoji \xF0\x9F\x98\x80 ok",
        "  two  spaces\n\nnew lines\ttab", "don't we'll I'm they've",
        "x = 3.14159 * 2; // 1234567", story
    };
    int32_t same = 0;
    for (size_t i = 0; i < sizeof texts / sizeof texts[0]; i++) {
        same += round_trip(t, texts[i]) ? 1 : 0;
    }
    return same == (int32_t)(sizeof texts / sizeof texts[0]);
}

static bool specials_encode_as_one_token(struct model * t) {
    char piece[256];
    const bool start = encoded(t, "<|im_start|>") == 1;
    const bool end = encoded(t, "<|im_end|>") == 1 &&
                     llm_end(t->m, t->ids[0]);
    const bool think = encoded(t, "</think>") == 1 &&
                       llm_text(t->m, t->ids[0], piece, sizeof piece) == 8 &&
                       strcmp(piece, "</think>") == 0;
    return start && end && think;
}

static bool encode_counts_past_capacity(struct model * t) {
    int32_t ids[3] = { -7, -7, -7 };
    const int32_t count = llm_encode(t->m, story, ids, 2);
    return count > 2 && ids[2] == -7 && ids[0] >= 0;
}

static bool feed_refuses_bad_ids_and_overflow(struct model * t) {
    struct llm * m = llm_open(t->path, SMALLEST);
    const int32_t bad[2] = { 1, -1 };
    const int32_t far[1] = { 1 << 30 };
    const int32_t count = m != NULL ? encoded(t, story) : 0;
    const bool refused = m != NULL && llm_capacity(m) == SMALLEST &&
                         !llm_feed(m, bad, 2, NULL) &&
                         !llm_feed(m, far, 1, NULL) &&
                         !llm_feed(m, t->ids, 0, NULL) &&
                         llm_position(m) == 0 && count > SMALLEST &&
                         llm_feed(m, t->ids, SMALLEST, NULL) &&
                         !llm_feed(m, t->ids, 1, NULL) &&
                         llm_position(m) == SMALLEST;
    llm_close(m);
    return refused;
}

static int32_t argmax(const float * x, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; i++) {
        best = x[i] > x[best] ? i : best;
    }
    return best;
}

static bool batch_and_step_agree(struct model * t) {
    const int32_t count = encoded(t, story);
    const int32_t vocab = llm_vocab(t->m);
    const bool fed = count >= CHUNKED &&
                     logits_of(t->m, t->ids, CHUNKED, CHUNKED, t->logits) &&
                     logits_of(t->m, t->ids, CHUNKED, 1, t->other);
    return fed && argmax(t->logits, vocab) == argmax(t->other, vocab) &&
           gap(t->logits, t->other, vocab) < 0.02f;
}

static bool reset_repeats_greedy_text(struct model * t) {
    int32_t first[GREEDY] = { 0 };
    int32_t again[GREEDY] = { 0 };
    const int32_t count = encoded(t, "Once upon a time");
    const int32_t a = logits_of(t->m, t->ids, count, count, t->logits) ?
                      greedy(t->m, t->logits, first) : 0;
    const int32_t b = logits_of(t->m, t->ids, count, count, t->logits) ?
                      greedy(t->m, t->logits, again) : 0;
    return a == GREEDY && b == a &&
           memcmp(first, again, sizeof first) == 0;
}

static bool answered(struct llm * m, const char * question,
                     const char * answer) {
    struct collect c = { 0 };
    const struct llm_reply r = greedy_reply(&c, 48);
    const char * roles[] = { "user" };
    const char * contents[] = { question };
    llm_reset(m);
    const bool found = llm_chat(m, roles, contents, 1, &r) > 0 &&
                       c.text.data != NULL &&
                       strstr(c.text.data, answer) != NULL;
    free(c.text.data);
    return found;
}

static bool chat_answers_simple_questions(struct model * t) {
    return answered(t->m, "2+2=", "4") &&
           answered(t->m, "What is the capital of France?", "Paris");
}

static bool chat_reuses_the_prefix_of_a_follow_up(struct model * t) {
    struct collect c = { 0 };
    struct collect d = { 0 };
    struct bytes next = { 0 };
    const struct llm_reply r = greedy_reply(&c, 48);
    const struct llm_reply s = greedy_reply(&d, 48);
    const char * roles[] = { "user", "assistant", "user" };
    const char * contents[] = { "What is the capital of France?", "",
                                "And of Germany?" };
    llm_reset(t->m);
    const bool first = llm_chat(t->m, roles, contents, 1, &r) > 0;
    contents[1] = c.text.data;
    chat_prompt(&next, roles, contents, 3, false);
    const bool prefix = first && t->m->fed.len < next.len &&
                        memcmp(t->m->fed.data, next.data,
                               t->m->fed.len) == 0;
    const int32_t before = llm_position(t->m);
    const bool second = prefix &&
                        llm_chat(t->m, roles, contents, 3, &s) > 0 &&
                        llm_position(t->m) > before &&
                        strstr(d.text.data, "Berlin") != NULL;
    free(c.text.data);
    free(d.text.data);
    free(next.data);
    return second;
}

static bool sink_refusal_stops_and_closes_the_turn(struct model * t) {
    struct collect c = { .stop = 1 };
    const struct llm_reply r = greedy_reply(&c, 48);
    const char * roles[] = { "user" };
    const char * contents[] = { "Tell me a long story about a cat." };
    llm_reset(t->m);
    const int32_t made = llm_chat(t->m, roles, contents, 1, &r);
    const char * tail = t->m->fed.data + t->m->fed.len - 11;
    const bool closed = t->m->fed.len > 11 &&
                        strcmp(tail, "<|im_end|>\n") == 0;
    free(c.text.data);
    return made >= 1 && made <= 2 && c.calls == 1 && closed;
}

static bool same_bytes(const struct bytes * a, const struct bytes * b) {
    return a->len == b->len && a->len > 0 &&
           memcmp(a->data, b->data, a->len) == 0;
}

static bool refused_chat_keeps_the_old_chat(struct model * t) {
    struct llm * m = llm_open(t->path, SMALLEST);
    struct collect c = { 0 };
    struct bytes before = { 0 };
    const struct llm_reply r = greedy_reply(&c, 4);
    const char * roles[] = { "user" };
    const char * small[] = { "2+2=" };
    const char * large[] = { story };
    const bool chatted = m != NULL && llm_chat(m, roles, small, 1, &r) > 0;
    const int32_t position = chatted ? llm_position(m) : 0;
    if (chatted) {
        b_push(&before, m->fed.data, m->fed.len);
    }
    const bool kept = chatted && llm_chat(m, roles, large, 1, &r) == -1 &&
                      llm_position(m) == position &&
                      same_bytes(&m->fed, &before);
    free(before.data);
    free(c.text.data);
    llm_close(m);
    return kept;
}

struct nested {
    struct llm * m;
    struct collect outer;
    struct collect inner;
    int32_t made;
};

static bool nested_sink(void * context, const char * text, int32_t length) {
    struct nested * n = context;
    const struct llm_reply r = greedy_reply(&n->inner, 4);
    const char * roles[] = { "user" };
    const char * contents[] = { "2+2=" };
    if (n->outer.calls == 0) {
        n->made = llm_chat(n->m, roles, contents, 1, &r);
    }
    return collect_sink(&n->outer, text, length);
}

static bool chat_inside_a_reply_is_refused(struct model * t) {
    struct nested n = { .m = t->m };
    struct llm_reply r = greedy_reply(NULL, 8);
    struct bytes want = { 0 };
    const char * roles[] = { "user" };
    const char * contents[] = { "What is the capital of France?" };
    r.sink = nested_sink;
    r.context = &n;
    llm_reset(t->m);
    const int32_t made = llm_chat(t->m, roles, contents, 1, &r);
    chat_prompt(&want, roles, contents, 1, false);
    b_push(&want, n.outer.text.data, n.outer.text.len);
    b_add(&want, "<|im_end|>\n");
    const bool kept = made > 0 && n.made == -1 && n.inner.calls == 0 &&
                      same_bytes(&t->m->fed, &want);
    free(want.data);
    free(n.outer.text.data);
    free(n.inner.text.data);
    return kept;
}

static bool think_budget_closes_and_answers(struct model * t) {
    struct collect c = { 0 };
    struct llm_reply r = greedy_reply(&c, 160);
    const char * roles[] = { "user" };
    const char * contents[] = { "What is 17 * 23? Show the steps." };
    r.think = true;
    r.think_hard = 24;
    llm_reset(t->m);
    const int32_t made = llm_chat(t->m, roles, contents, 1, &r);
    const char * close = c.text.data != NULL ?
                         strstr(c.text.data, out_of_time) : NULL;
    const char * answer = close != NULL ? close + strlen(out_of_time) : NULL;
    const bool closed = made > 24 && answer != NULL &&
                        strlen(answer) > 0 &&
                        strstr(answer, "</think>") == NULL;
    free(c.text.data);
    return closed;
}

static bool state_save(struct model * t, const char * path) {
    struct collect c = { 0 };
    const struct llm_reply r = greedy_reply(&c, 1);
    const char * roles[] = { "system", "user" };
    const char * contents[] = { story, "Reply with exactly: ready" };
    llm_reset(t->m);
    const bool saved = llm_chat(t->m, roles, contents, 2, &r) >= 0 &&
                       llm_state_save(t->m, path, "rules");
    free(c.text.data);
    return saved;
}

static int32_t continued(struct llm * m, struct model * t, int32_t * out) {
    const int32_t count = llm_encode(m, "<|im_start|>user\nWhat did the "
                                     "keeper write?<|im_end|>\n"
                                     "<|im_start|>assistant\n<think>\n\n"
                                     "</think>\n\n",
                                     t->ids, llm_capacity(m));
    return llm_feed(m, t->ids, count, t->logits) ?
           greedy(m, t->logits, out) : 0;
}

static bool state_load_resumes_the_same_text(struct model * t) {
    const char * path = "tmp/tests-state.bin";
    int32_t first[GREEDY] = { 0 };
    int32_t again[GREEDY] = { 0 };
    const bool saved = state_save(t, path);
    const int32_t position = llm_position(t->m);
    const int32_t a = saved ? continued(t->m, t, first) : 0;
    struct llm * fresh = llm_open(t->path, llm_capacity(t->m));
    const bool loaded = fresh != NULL &&
                        llm_state_load(fresh, path, "rules") &&
                        llm_position(fresh) == position &&
                        fresh->fed.len == t->m->fed.len &&
                        memcmp(fresh->fed.data, t->m->fed.data,
                               t->m->fed.len) == 0;
    const int32_t b = loaded ? continued(fresh, t, again) : 0;
    llm_close(fresh);
    return a > 0 && b == a && memcmp(first, again, sizeof first) == 0;
}

static bool state_load_refuses_and_keeps_the_model(struct model * t) {
    const char * path = "tmp/tests-state.bin";
    const char * cut = "tmp/tests-cut.bin";
    struct stat info = { 0 };
    const bool saved = state_save(t, path) && stat(path, &info) == 0;
    FILE * in = fopen(path, "rb");
    FILE * out = fopen(cut, "wb");
    char * copy = malloc((size_t)info.st_size);
    const bool copied = saved && in != NULL && out != NULL &&
        copy != NULL &&
        fread(copy, 1, (size_t)info.st_size, in) == (size_t)info.st_size &&
        fwrite(copy, 1, (size_t)info.st_size - 1, out) ==
        (size_t)info.st_size - 1;
    free(copy);
    if (in != NULL) {
        fclose(in);
    }
    if (out != NULL) {
        fclose(out);
    }
    const int32_t count = encoded(t, "Hello, bonsai.");
    const bool fed = logits_of(t->m, t->ids, count, count, t->logits);
    return copied && fed && !llm_state_load(t->m, path, "other") &&
           !llm_state_load(t->m, cut, "rules") &&
           !llm_state_load(t->m, "tmp/tests-none.bin", "rules") &&
           llm_position(t->m) == count;
}

static const struct unit units[] = {
    { "sample greedy takes argmax", sample_greedy_takes_argmax },
    { "sample top k keeps k tokens", sample_top_k_keeps_k_tokens },
    { "sample top p cuts the tail", sample_top_p_cuts_the_tail },
    { "penalties follow their formulas", penalties_follow_their_formulas },
    { "utf8 whole holds back cut characters",
      utf8_whole_holds_back_cut_characters },
    { "bytes grow and stay terminated", bytes_grow_and_stay_terminated },
    { "gguf parse refuses cut and lying files",
      gguf_parse_refuses_cut_and_lying_files },
    { "open refuses missing and bad files",
      open_refuses_missing_and_bad_files }
};

static const struct check checks[] = {
    { "encode round trips text", encode_round_trips_text },
    { "specials encode as one token", specials_encode_as_one_token },
    { "encode counts past capacity", encode_counts_past_capacity },
    { "feed refuses bad ids and overflow",
      feed_refuses_bad_ids_and_overflow },
    { "batch and step agree", batch_and_step_agree },
    { "reset repeats greedy text", reset_repeats_greedy_text },
    { "chat answers simple questions", chat_answers_simple_questions },
    { "chat reuses the prefix of a follow up",
      chat_reuses_the_prefix_of_a_follow_up },
    { "sink refusal stops and closes the turn",
      sink_refusal_stops_and_closes_the_turn },
    { "refused chat keeps the old chat", refused_chat_keeps_the_old_chat },
    { "chat inside a reply is refused", chat_inside_a_reply_is_refused },
    { "think budget closes and answers", think_budget_closes_and_answers },
    { "state load resumes the same text", state_load_resumes_the_same_text },
    { "state load refuses and keeps the model",
      state_load_refuses_and_keeps_the_model }
};

static int32_t report(const char * name, bool passed, double started) {
    printf("%s %-42s %6.2f s\n", passed ? "pass" : "FAIL", name,
           now_s() - started);
    fflush(stdout);
    return passed ? 0 : 1;
}

static int32_t units_run(void) {
    struct llm * m = fake_open();
    int32_t failed = 0;
    for (size_t i = 0; i < sizeof units / sizeof units[0]; i++) {
        const double started = now_s();
        failed += report(units[i].name, units[i].run(m), started);
    }
    llm_close(m);
    return failed;
}

static int32_t checks_run(struct model * t) {
    int32_t failed = 0;
    for (size_t i = 0; i < sizeof checks / sizeof checks[0]; i++) {
        const double started = now_s();
        failed += report(checks[i].name, checks[i].run(t), started);
    }
    return failed;
}

static int32_t model_run(const char * path, bool tensor) {
    struct model t = { .m = open_with(path, 4096, tensor), .path = path };
    int32_t failed = 0;
    if (t.m != NULL) {
        printf("model checks, %s prefill\n",
               t.m->tensor ? "tensor" : "simdgroup");
        t.logits = malloc((size_t)llm_vocab(t.m) * sizeof(float));
        t.other = malloc((size_t)llm_vocab(t.m) * sizeof(float));
        t.ids = malloc((size_t)llm_capacity(t.m) * sizeof(int32_t));
        failed = checks_run(&t);
    } else {
        printf("skip %d model checks: cannot open %s\n",
               (int)(sizeof checks / sizeof checks[0]), path);
    }
    free(t.logits);
    free(t.other);
    free(t.ids);
    llm_close(t.m);
    return failed;
}

int main(int argc, const char * argv[]) {
    const char * path = argc > 1 ? argv[1] : "";
    const int32_t failed = units_run() + model_run(path, false) +
                           model_run(path, true);
    printf("tests: %d failed\n", failed);
    return failed == 0 ? 0 : 1;
}
