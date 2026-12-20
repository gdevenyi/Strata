// ncx_serve.inc - `ncx serve`: the Strata engine line protocol (stdin/stdout) on the ncx runtime, with conversation prefix reuse.
// Included by ncx_main.cu after the Engine definition.
//
// Protocol (same lines as strata-nemochonk --serve):
//   out:  INFO ...            once, then  READY <max_ctx> stop
//   in :  GEN <max_new> [temperature=F] [top_p=F] [min_p=F] [top_k=N] [seed=N] [prefill=1] <comma separated token ids>
//         STOP | QUIT
//   out:  RESUME <n>          prompt tokens served from the cache (only when n > 0)
//         PP <done> <total> <ms> <tok/s>
//         T <id>              one per generated token
//         DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups>
//
// Prefix reuse. The attention KV (DSA k/v/indexer keys) is positional and append-only, so a prefix of length L is reused by
// setting pos = L. The recurrent GDP state (conv tails + SSM, ~28 MiB for all 32 layers) cannot be rolled back, so the engine keeps
// checkpoints of it (host RAM) at: every 4096 prompt tokens, the end of each prompt, and the end of each generation. A request
// resumes from the checkpoint with the longest token prefix common to the new prompt (it must leave >= 1 token to forward, to get
// logits). Every checkpoint is also validated against the tokens that currently occupy the live KV, because a later request that
// diverged overwrote the KV beyond its common prefix.

struct NcxImgKey {
    int start = 0;
    uint64_t hash = 0;
    bool operator==(const NcxImgKey& o) const { return start == o.start && hash == o.hash; }
};

struct NcxEncImg {
    uint64_t file_hash = 0;
    size_t file_bytes = 0;
    int gh = 0;
    int gw = 0;
    uint64_t emb_hash = 0;
    uint64_t used = 0;
    std::vector<uint16_t> emb;
};

struct NcxCkpt {
    std::vector<int> toks;      // tokens covered by the state (size == pos)
    std::vector<NcxImgKey> imgs; // image embeddings covered by [0, toks.size())
    std::vector<uint8_t> blob;  // per GDP layer: q_conv, k_conv, v_conv, ssm
    uint64_t used = 0;
    bool pinned = false;
    // MTP drafter state (sp-draft): its K/V cells are positional like the trunk KV (cell j = token j+1 paired with the hidden of j), so a
    // checkpoint only needs the hidden of its last token. mtp_ok == the MTP cells cover exactly [0, toks.size()-1) when it was saved.
    bool mtp_ok = false;
    std::vector<uint16_t> hprev;
};

static uint64_t ncx_fnv1a(const void* data, size_t bytes) {
    uint64_t h = 14695981039346656037ull;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) h = (h ^ (uint64_t)p[i]) * 1099511628211ull;
    return h;
}

static bool ncx_hash_file(const std::string& path, uint64_t& out_hash, size_t& out_bytes) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint64_t h = 14695981039346656037ull;
    size_t total = 0;
    uint8_t buf[65536];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof(buf), f);
        if (n == 0) break;
        total += n;
        for (size_t i = 0; i < n; ++i) h = (h ^ (uint64_t)buf[i]) * 1099511628211ull;
    }
    const bool err = std::ferror(f) != 0;
    std::fclose(f);
    if (err || total == 0) return false;
    out_hash = h;
    out_bytes = total;
    return true;
}

static std::vector<NcxImgKey> ncx_imgs_below(const std::vector<NcxImgKey>& imgs, int lim) {
    std::vector<NcxImgKey> out;
    for (const auto& k : imgs) if (k.start < lim) out.push_back(k);
    return out;
}

// Exact FP64 log_softmax LP line matching engine/src/program/generate.cpp:print_lp_line().
static void ncx_print_lp_line(const std::vector<float>& row, int token, int k, const std::vector<int>& allowed) {
    if (token < 0 || (size_t)token >= row.size()) {
        std::printf("LP nan\n");
        return;
    }
    float mx = -INFINITY;
    for (const float v : row) if (v > mx) mx = v;
    double se = 0.0;
    for (const float v : row) se += std::exp((double)v - (double)mx);
    const double lse = (double)mx + std::log(se);
    std::printf("LP %.6f", (double)row[(size_t)token] - lse);
    if (!allowed.empty()) {
        for (const int id : allowed) {
            if (id == token || id < 0 || (size_t)id >= row.size()) continue;
            std::printf(" %d:%.6f", id, (double)row[(size_t)id] - lse);
        }
        std::printf("\n");
        return;
    }
    if (k > 0) {
        static std::vector<int> ord;
        ord.resize(row.size());
        for (size_t v = 0; v < row.size(); ++v) ord[v] = (int)v;
        const int kk = std::min<int>(k, (int)row.size());
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int a, int b) { return row[(size_t)a] > row[(size_t)b]; });
        for (int j = 0; j < kk; ++j)
            std::printf(" %d:%.6f", ord[(size_t)j], (double)row[(size_t)ord[(size_t)j]] - lse);
    }
    std::printf("\n");
}

static size_t ncx_ckpt_layer_bytes() { return (size_t)(DQ + DK + DV) * 3 * 2 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4; }

static void ncx_ckpt_save(Engine& e, NcxCkpt& c) {
    c.blob.resize(ncx_ckpt_layer_bytes() * 32);
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        if (off + ncx_ckpt_layer_bytes() > c.blob.size()) c.blob.resize(off + ncx_ckpt_layer_bytes());
        uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    c.blob.resize(off);
    c.mtp_ok = e.mtp.loaded && e.mtp.mpos == e.pos - 1 && e.mtp.mpos >= 0;
    if (c.mtp_ok) {
        c.hprev.resize((size_t)H);
        CK(cudaMemcpyAsync(c.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st));
    } else c.hprev.clear();
    CK(cudaStreamSynchronize(e.st));
}

static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c) {
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        const uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(l.gdp.q_conv, b, (size_t)DQ * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.k_conv, b + (size_t)DQ * 6, (size_t)DK * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.v_conv, b + (size_t)(DQ + DK) * 6, (size_t)DV * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.ssm, b + (size_t)(DQ + DK + DV) * 6, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyHostToDevice, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    if (e.mtp.loaded && c.mtp_ok && c.hprev.size() == (size_t)H) {
        CK(cudaMemcpyAsync(e.mtp.h_prev, c.hprev.data(), (size_t)H * 2, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos = (int)c.toks.size() - 1;
    }
    CK(cudaStreamSynchronize(e.st));
    e.pos = (int)c.toks.size();
}

static size_t ncx_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    size_t n = std::min(std::min(a.size(), b.size()), lim), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// host sampler over the top candidates of one logits row (temperature, top_k, top_p, min_p)
static int ncx_sample(const std::vector<float>& lg, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
    std::partial_sort(idx.begin(), idx.begin() + NC, idx.end(), [&](int a, int b) { return lg[(size_t)a] > lg[(size_t)b]; });
    int n = NC;
    if (top_k > 0) n = std::min(n, top_k);
    std::vector<double> p((size_t)n);
    const double mx = lg[(size_t)idx[0]];
    double sum = 0;
    for (int i = 0; i < n; ++i) { p[(size_t)i] = std::exp((lg[(size_t)idx[(size_t)i]] - mx) / temp); sum += p[(size_t)i]; }
    for (auto& v : p) v /= sum;
    int keep = n;
    if (min_p > 0) { for (int i = 0; i < n; ++i) if (p[(size_t)i] < min_p * p[0]) { keep = i; break; } }
    if (top_p < 1.0f) { double c = 0; for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (c >= top_p) { keep = i + 1; break; } } }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[(size_t)i];
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0;
    for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (r <= c) return idx[(size_t)i]; }
    return idx[0];
}

static std::string ncx_pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == (char)37 && i + 2 < s.size() + 0 && std::isxdigit((unsigned char)s[i + 1]) && std::isxdigit((unsigned char)s[i + 2])) { o.push_back((char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16)); i += 2; }
        else o.push_back(s[i]);
    }
    return o;
}

static int run_serve_ncx(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis) {
    struct Q {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
        // STOP cancels the GEN it follows: stop_for = number of GEN lines queued when the STOP arrived (a later GEN has a higher number and is not cancelled)
        std::atomic<uint64_t> stop_for{0};
    };
    // the reader thread is detached (it can sit in getline after QUIT), so the queue lives as long as the longer of the two
    const std::shared_ptr<Q> qp = std::make_shared<Q>();
    Q& q = *qp;
    std::thread rd([qp]() {
        Q& q = *qp;
        uint64_t nq = 0;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") { q.stop_for.store(nq); continue; }
            if (ln.rfind("GEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d logprobs=1 pin=1 ckpt_key=1\n",
                VOCAB, tmax, e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots, (int)e.pack.experts.size(), e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots,
                (int)e.pack.experts.size(), 0, e.mtp.loaded ? 1 : 0, vis ? 1 : 0, prefix_cache ? 1 : 0);
    std::printf("READY %d stop\n", e.max_ctx);
    std::fflush(stdout);

    std::vector<NcxCkpt> cks;
    std::vector<NcxEncImg> enc_imgs;  // bounded LRU (max 8) content-addressed vision embedding cache
    std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
    std::vector<NcxImgKey> live_imgs;
    uint64_t clock = 0;
    e.reset();
    std::vector<float> row(VOCAB);
    auto prune = [&]() {
        for (size_t i = 0; i < cks.size();) {
            const size_t sz = cks[i].toks.size();
            if (ncx_lcp(cks[i].toks, live, sz) < sz || ncx_imgs_below(live_imgs, (int)sz) != cks[i].imgs)
                cks.erase(cks.begin() + (long)i);
            else
                ++i;
        }
    };
    auto add_ckpt = [&](bool pin_mode) {
        if (!prefix_cache || (!pin_mode && e.pos < 16) || e.pos < 1 || live.size() < (size_t)e.pos) return;
        const std::vector<NcxImgKey> cimgs = ncx_imgs_below(live_imgs, e.pos);
        if (pin_mode) {
            for (auto& c : cks) c.pinned = false;
        }
        for (auto& c : cks) {
            if (c.toks.size() == (size_t)e.pos && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() && c.imgs == cimgs) {
                c.used = ++clock;
                if (pin_mode) c.pinned = true;
                return;
            }
        }
        if ((int)cks.size() >= max_ckpts) {
            size_t v = cks.size();
            for (size_t i = 0; i < cks.size(); ++i) {
                if (cks[i].pinned) continue;
                if (v == cks.size() || cks[i].used < cks[v].used) v = i;
            }
            if (v == cks.size()) {
                v = 0;
                for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
            }
            cks.erase(cks.begin() + (long)v);
        }
        NcxCkpt c;
        c.toks.assign(live.begin(), live.begin() + e.pos);
        c.imgs = cimgs;
        c.pinned = pin_mode;
        ncx_ckpt_save(e, c);
        c.used = ++clock;
        cks.push_back(std::move(c));
    };

    uint64_t gen_seq = 0;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
            if (q.cmds.empty()) break;
            line = q.cmds.front();
            q.cmds.pop_front();
        }
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("GEN ", 0) != 0) continue;
        const uint64_t gen_no = ++gen_seq;
        auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
        std::istringstream iss(line.substr(4));
        int max_new = 128;
        std::string mn;
        if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
        max_new = std::max(0, std::atoi(mn.c_str()));
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        uint64_t seed = 42;
        bool prefill_only = false;
        int req_logprobs = -1;
        std::vector<int> req_allowed;
        int req_pin = 0;
        bool req_ckpt = true;
        std::vector<std::string> image_paths;
        std::string tok, csv, predcsv;
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { csv = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") temp = (float)std::atof(v.c_str());
            else if (k == "top_p") top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") top_k = std::atoi(v.c_str());
            else if (k == "seed") seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "logprobs") req_logprobs = std::atoi(v.c_str());
            else if (k == "allowed") {
                req_allowed.clear();
                size_t p = 0;
                while (p < v.size()) {
                    const size_t c = v.find(',', p);
                    const std::string one = v.substr(p, c == std::string::npos ? std::string::npos : c - p);
                    if (!one.empty()) req_allowed.push_back(std::atoi(one.c_str()));
                    if (c == std::string::npos) break;
                    p = c + 1;
                }
            }
            else if (k == "pin") req_pin = std::max(0, std::atoi(v.c_str()));
            else if (k == "ckpt") req_ckpt = std::atoi(v.c_str()) != 0;
            else if (k == "image") image_paths.push_back(ncx_pct_decode(v));
            else if (k == "predict") predcsv = v;  // nc-fastmtp: predicted output (token ids): a draft source of the verify loop
        }
        if (prefill_only) max_new = 0;
        std::vector<int> ids;
        {
            const char* p = csv.c_str();
            char* endp = nullptr;
            while (*p) {
                long v = std::strtol(p, &endp, 10);
                if (endp == p) { ids.clear(); break; }
                ids.push_back((int)v);
                p = endp;
                if (*p == ',') ++p;
            }
        }
        if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
        {
            bool bad = false;
            for (int t : ids) if (t < 0 || t >= VOCAB) { bad = true; break; }
            if (bad) { std::printf("ERR bad_token\n"); std::fflush(stdout); continue; }
        }
        if ((int)ids.size() >= e.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
        std::mt19937_64 rng(seed);
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;

        // ---- choose the checkpoint to resume from ----
        int reused = 0;
        const NcxCkpt* best = nullptr;
        const bool has_img = !image_paths.empty();
        std::vector<NcxImgKey> req_imgs;
        e.img_active = false;
        if (has_img) {
            // vision: every image -> merged-grid embeddings, concatenated in the order of the [IMG] (id 10) placeholders of the prompt.
            // Serve's chat template emits 1 [IMG] placeholder per image; expand each to mistral_common's grid layout via ncx_vision_image_tokens().
            if (!vis) { std::printf("ERR images_not_enabled (start with --vision PACK)\n"); std::fflush(stdout); continue; }
            std::vector<uint16_t> all;
            std::vector<std::pair<int, int>> dims;
            std::vector<uint64_t> hashes;
            size_t total = 0;
            bool bad = false;
            for (auto& pth : image_paths) {
                uint64_t fhash = 0;
                size_t fbytes = 0;
                const bool have_fhash = ncx_hash_file(pth, fhash, fbytes);
                NcxEncImg* hit = nullptr;
                if (have_fhash) {
                    for (auto& ei : enc_imgs) {
                        if (ei.file_hash == fhash && ei.file_bytes == fbytes) { hit = &ei; break; }
                    }
                }
                if (hit) {
                    hit->used = ++clock;
                    total += (size_t)hit->gh * (size_t)hit->gw;
                    dims.push_back({hit->gh, hit->gw});
                    hashes.push_back(hit->emb_hash);
                    all.insert(all.end(), hit->emb.begin(), hit->emb.end());
                    continue;
                }
                std::vector<float> chw;
                int ih = 0, iw = 0, gh = 0, gw = 0;
                std::string verr;
                std::vector<uint16_t> emb;
                if (!ncx_load_image_rgb(pth, 0, 0, chw, &ih, &iw) || !vis->encode(chw.data(), ih, iw, emb, gh, gw, verr)) {
                    std::printf("ERR image_failed %s\n", verr.c_str());
                    bad = true;
                    break;
                }
                const uint64_t ehash = ncx_fnv1a(emb.data(), emb.size() * sizeof(uint16_t));
                total += (size_t)gh * (size_t)gw;
                dims.push_back({gh, gw});
                hashes.push_back(ehash);
                all.insert(all.end(), emb.begin(), emb.end());
                if (have_fhash) {
                    if (enc_imgs.size() >= 8) {
                        size_t v = 0;
                        for (size_t i = 1; i < enc_imgs.size(); ++i) if (enc_imgs[i].used < enc_imgs[v].used) v = i;
                        enc_imgs.erase(enc_imgs.begin() + (long)v);
                    }
                    enc_imgs.push_back(NcxEncImg{fhash, fbytes, gh, gw, ehash, ++clock, std::move(emb)});
                }
            }
            if (bad) { std::fflush(stdout); continue; }
            size_t n10 = 0;
            bool has_img_end = false;
            for (int t : ids) { n10 += (t == 10); if (t == 13) has_img_end = true; }
            if (n10 == image_paths.size() && (n10 != total || !has_img_end)) {
                // Single [IMG] placeholder per image from serve/server.py -> expand into [IMG]*gw + [IMG_BREAK]/[IMG_END]
                std::vector<int> expanded;
                expanded.reserve(ids.size() + total + image_paths.size() * 64);
                int expanded_pin = req_pin;
                size_t img_i = 0;
                std::vector<int> img_ids, emb_row;
                for (size_t orig_i = 0; orig_i < ids.size(); ++orig_i) {
                    if (req_pin > 0 && (int)orig_i == req_pin) expanded_pin = (int)expanded.size();
                    if (ids[orig_i] == 10 && img_i < dims.size()) {
                        req_imgs.push_back({(int)expanded.size(), hashes[img_i]});
                        ncx_vision_image_tokens(dims[img_i].first, dims[img_i].second, img_ids, emb_row);
                        expanded.insert(expanded.end(), img_ids.begin(), img_ids.end());
                        ++img_i;
                    } else {
                        expanded.push_back(ids[orig_i]);
                    }
                }
                req_pin = expanded_pin;
                ids.swap(expanded);
                if ((int)ids.size() >= e.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
            } else if (n10 != total) {
                std::printf("ERR image_token_count %zu placeholders vs %zu image tokens\n", n10, total);
                std::fflush(stdout);
                continue;
            } else {
                // Pre-expanded caller: record the token start of each image's first [IMG] token
                size_t seen10 = 0, next_start = 0, img_i = 0;
                for (size_t j = 0; j < ids.size() && img_i < dims.size(); ++j) {
                    if (ids[j] != 10) continue;
                    if (seen10 == next_start) {
                        req_imgs.push_back({(int)j, hashes[img_i]});
                        next_start += (size_t)dims[img_i].first * (size_t)dims[img_i].second;
                        ++img_i;
                    }
                    ++seen10;
                }
            }
            e.img_emb.swap(all);
            e.img_count = total;
            e.img_next = 0;
            e.img_active = true;
        }
        if (prefix_cache) {
            for (auto& c : cks) {
                const size_t pc = c.toks.size();
                if (pc >= ids.size()) continue;
                if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                if (ncx_imgs_below(req_imgs, (int)pc) != c.imgs) continue;
                if (!best || pc > best->toks.size()) best = &c;
            }
        }
        const double t0 = now_s();
        bool mtp_live = e.mtp.loaded && g_serve_spec && !has_img;  // the MTP cells are kept in step through this request
        bool have_prev = false;
        if (best) {
            if (!best->mtp_ok) mtp_live = false;
            have_prev = true;
            ncx_ckpt_restore(e, *best);
            reused = (int)best->toks.size();
            const_cast<NcxCkpt*>(best)->used = ++clock;
            live.resize((size_t)reused);  // KV beyond the resume point is about to be overwritten
            live_imgs = ncx_imgs_below(live_imgs, reused);
            prune();
            if (has_img) {
                size_t skip10 = 0;
                for (int j = 0; j < reused; ++j) if (ids[(size_t)j] == 10) ++skip10;
                e.img_next = skip10;
            }
            std::printf("RESUME %d\n", reused);
        } else {
            e.reset();
            e.mtp.mpos = 0;
            live.clear();
            live_imgs.clear();
            cks.clear();
        }
        live.insert(live.end(), ids.begin() + reused, ids.end());
        live_imgs = req_imgs;
        // ---- prefill ----
        const int n = (int)ids.size();
        const int eff_pin = (req_pin > 0 && req_pin < n) ? req_pin : 0;
        if (eff_pin > 0 && eff_pin <= reused) {
            for (auto& c : cks) c.pinned = ((int)c.toks.size() == eff_pin && c.imgs == ncx_imgs_below(req_imgs, eff_pin));
        }
        int o = reused;
        bool stopped = false;
        double last_pp = t0;
        const int ppc = (mtp_live || has_img || eff_pin > 0) ? tmax : e.pp_begin(n - o, tmax);  // sp-pp-pool: big prefill chunk on the row scratch borrowed from the cold hot slots (restored by the first decode step)
        while (o < n) {
            int T = std::min(ppc, n - o);
            const int to4k = 4096 - (o % 4096);
            if (to4k < T) T = to4k;
            if (eff_pin > o && o + T > eff_pin) T = eff_pin - o;
            if (eff_pin == 0 && ppc > tmax && T <= 8 && o + T < n) T = std::min(n - o, 9);  // never a decode-sized chunk in the middle of a borrowed prefill (it would end the borrow)
            e.forward(ids.data() + o, T);
            if (mtp_live) {
                Engine::Mtp& mm = e.mtp;
                if (have_prev) { int t0i = ids[(size_t)o]; mtp_kv_only(e, &t0i, mm.h_prev, 1); }
                if (T > 1) mtp_kv_only(e, ids.data() + o + 1, e.d_final_h, T - 1);
                CK(cudaMemcpyAsync(mm.h_prev, e.d_final_h + (size_t)(T - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
                have_prev = true;
            }
            o += T;
            if (o == n) e.logits(T - 1, 1);
            if (o < n && eff_pin > 0 && o == eff_pin) {
                std::vector<int> save(live); live.resize((size_t)o);
                add_ckpt(true);
                live = std::move(save);
            } else if (req_ckpt && o < n && o % 4096 == 0) {
                std::vector<int> save(live); live.resize((size_t)o);
                add_ckpt(false);
                live = std::move(save);
            }
            const double nw = now_s();
            if (nw - last_pp > 0.25 || o == n) {
                std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                std::fflush(stdout);
                last_pp = nw;
            }
            if (stop_req()) { stopped = true; break; }
        }
        const double pp_ms = (now_s() - t0) * 1000.0;
        if (stopped) {
            live.resize((size_t)o);
            live_imgs = ncx_imgs_below(live_imgs, o);
            prune();
            std::printf("DONE 0 %d %.2f 0.00 stopped 0 0 %d 0 0\n", n, pp_ms, reused);
            std::fflush(stdout);
            continue;
        }
        if (req_ckpt) add_ckpt(false);  // end of prompt
        if (max_new == 0) {
            std::printf("DONE 0 %d %.2f 0.00 length 0 0 %d %llu %llu\n", n, pp_ms, reused, (unsigned long long)(e.tier.hits - h0),
                        (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0));
            std::fflush(stdout);
            continue;
        }
        // ---- decode ----
        auto pick = [&]() -> int {
            if (req_logprobs >= 0) {
                CK(cudaMemcpy(row.data(), e.d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
                if (temp <= 0.f) {
                    int best_i = 0;
                    for (int i = 1; i < VOCAB; ++i) if (row[(size_t)i] > row[(size_t)best_i]) best_i = i;
                    return best_i;
                }
                return ncx_sample(row, temp, top_p, min_p, top_k, rng);
            }
            if (temp <= 0.f) return e.argmax_row0();
            CK(cudaMemcpy(row.data(), e.d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
            return ncx_sample(row, temp, top_p, min_p, top_k, rng);
        };
        int next = pick();
        int gen_cnt = 0;
        const char* finish = "length";
        const double tg0 = now_s();
        unsigned long long pred_drafted = 0, pred_accepted = 0, look_drafted = 0, look_accepted = 0;
        // Speculative decode (greedy only): drafts from the client's predicted output and from the history, verified in one window.
        // Lossless: the output is what plain decoding gives (row-invariant kernels; CPU experts are off while this runs).
        if (temp <= 0.f && g_serve_spec && max_new > 1 && req_logprobs < 0) {
            static Spec2* sp = nullptr;  // costs and acceptance estimates carry over from request to request
            if (!sp) sp = new Spec2(e);
            Spec2& S = *sp;
            S.cfg.use_mtp = mtp_live && e.acfg.spec_mtp;  // the MTP cells are filled during prefill and checkpointed (sp-draft)
            S.cfg.rho0 = e.acfg.spec_rho0;
            S.cfg.max_t = e.acfg.spec_max_t;
            std::vector<int> pred;
            {
                const char* p = predcsv.c_str();
                char* endp = nullptr;
                while (*p) {
                    long v = std::strtol(p, &endp, 10);
                    if (endp == p) break;
                    if (v < 0 || v >= VOCAB) { pred.clear(); break; }  // a draft outside the vocabulary is dropped (drafts are only guesses)
                    pred.push_back((int)v);
                    p = endp;
                    if (*p == ',') ++p;
                }
            }
            S.set_prediction(pred);
            S.begin(ids, next);
            const bool cpu_prev = e.cpu_experts_on;
            e.cpu_experts_on = false;
            std::vector<int> emitted;
            int y = next;
            std::printf("T %d\n", y);
            std::fflush(stdout);
            ++gen_cnt;
            if (y == 2) finish = "stop";
            while (std::strcmp(finish, "length") == 0 && gen_cnt < max_new && e.pos + 2 < e.max_ctx) {
                if (stop_req()) { finish = "stopped"; break; }
                S.cfg.max_t = std::max(1, std::min(e.acfg.spec_max_t, e.max_ctx - e.pos - 1));
                bool stop = false;
                const int n = spec2_cycle(S, y, max_new - gen_cnt, emitted, stop);
                live.push_back(y);  // y was fed
                for (int i = 0; i + 1 < n; ++i) live.push_back(emitted[(size_t)i]);  // so were the accepted drafts; the last emitted token is not fed yet
                for (int i = 0; i < n; ++i) { std::printf("T %d\n", emitted[(size_t)i]); ++gen_cnt; }
                std::fflush(stdout);
                if (n <= 0) break;
                y = emitted.back();
                if (stop || y == 2) { finish = (y == 2) ? "stop" : "length"; break; }
            }
            e.cpu_experts_on = cpu_prev;
            if (std::getenv("NCX_SPEC_DEBUG")) std::fprintf(stderr, "[ncx] spec end: live %zu pos %d gen %d finish %s mpos %d\n", live.size(), e.pos, gen_cnt, finish, e.mtp.mpos);
            pred_drafted = S.st.drafted[0]; pred_accepted = S.st.accepted[0];
            look_drafted = S.st.drafted[1]; look_accepted = S.st.accepted[1];
            next = -1;
            if (gen_cnt >= max_new && std::strcmp(finish, "stop") != 0 && std::strcmp(finish, "stopped") != 0) finish = "length";
        }
        while (next >= 0 && gen_cnt < max_new) {
            if (stop_req()) { finish = "stopped"; break; }
            std::printf("T %d\n", next);
            if (req_logprobs >= 0) ncx_print_lp_line(row, next, req_logprobs, req_allowed);
            std::fflush(stdout);
            ++gen_cnt;
            if (next == 2) { finish = "stop"; break; }
            if (gen_cnt >= max_new || e.pos + 1 >= e.max_ctx) { finish = "length"; break; }
            e.forward(&next, 1);
            live.push_back(next);
            e.logits(0, 1);
            next = pick();
        }
        const double tg_ms = (now_s() - tg0) * 1000.0;
        if (req_ckpt) add_ckpt(false);  // end of generation (covers the prompt and every token fed back)
        // DONE ... <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>  (the two last fields: tokens proposed from the request's
        // `predict=` ids and how many of them the target accepted; history-lookup drafts are counted on stderr)
        std::printf("DONE %d %d %.2f %.2f %s 0 0 %d %llu %llu %llu %llu\n", gen_cnt, n, pp_ms, tg_ms, finish, reused, (unsigned long long)(e.tier.hits - h0),
                    (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0), pred_drafted, pred_accepted);
        if (look_drafted || pred_drafted)
            std::fprintf(stderr, "[ncx] spec: pred %llu/%llu accepted, lookup %llu/%llu accepted, %d tokens in %.0f ms\n", pred_accepted, pred_drafted, look_accepted, look_drafted,
                         gen_cnt, tg_ms);
        std::fflush(stdout);
    }
    rd.detach();
    return 0;
}
