// src/models/museglimmer/steer.cpp - loads optional MGST v1 FP32 residual-stream projection and additive steering
// vectors for Muse Glimmer sublayers (applied in FP32 before post_attn / post_ffw norms; zero impact when unset).
#include "models/museglimmer/model.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

bool MuseGlimmerModel::load_steer_file(const std::string& path, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open steer file " + path;
        return false;
    }
    char magic[4] = {};
    uint32_t ver = 0, nl = 0, width = 0, flags = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&nl), 4);
    f.read(reinterpret_cast<char*>(&width), 4);
    f.read(reinterpret_cast<char*>(&flags), 4);
    if (!f || std::memcmp(magic, "MGST", 4) != 0 || ver != 1 || (int) nl != pack_.geo.n_layers || (int) width != pack_.geo.n_embd) {
        err = "invalid MGST steer header in " + path;
        return false;
    }
    float global_scale = 1.0f;
    if (const char* sc = std::getenv("BASALT_MUSEGLIMMER_STEER_SCALE"); sc && *sc) global_scale = std::strtof(sc, nullptr);
    auto upload = [&](std::vector<float>& vec, bool unit_norm, const float*& dst) -> bool {
        if (unit_norm) {
            double ss = 0.0;
            for (float v : vec) ss += (double) v * (double) v;
            const double n = std::sqrt(ss);
            if (n < 1e-6) {
                dst = nullptr;
                return true;
            }
            for (float& v : vec) v = (float) ((double) v / n);
        }
        float* dp = (float*) device_buf((uint64_t) width * 4);
        if (!dp || core::device_copy(dp, vec.data(), (size_t) width * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "out of device memory loading steer vector";
            return false;
        }
        dst = dp;
        return true;
    };
    int active = 0;
    std::vector<float> buf((size_t) width);
    for (uint32_t l = 0; l < nl; ++l) {
        float vals[4] = {};
        f.read(reinterpret_cast<char*>(vals), sizeof(vals));
        if (!f) {
            err = "truncated steer file " + path;
            return false;
        }
        LayerWeights& w = layers_[(size_t) l];
        load_dev_ = device_of(card_of((int) l));
        w.steer_attn_s = vals[0] * global_scale;
        w.steer_mlp_s  = vals[1] * global_scale;
        w.steer_attn_a = vals[2] * global_scale;
        w.steer_mlp_a  = vals[3] * global_scale;
        if (flags & 1u) {
            f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) width * 4);
            if (!f || !upload(buf, true, w.steer_attn_proj)) return false;
        }
        if (flags & 2u) {
            f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) width * 4);
            if (!f || !upload(buf, true, w.steer_mlp_proj)) return false;
        }
        if (flags & 4u) {
            f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) width * 4);
            if (!f || !upload(buf, false, w.steer_attn_add)) return false;
        }
        if (flags & 8u) {
            f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) width * 4);
            if (!f || !upload(buf, false, w.steer_mlp_add)) return false;
        }
        if ((w.steer_attn_proj && w.steer_attn_s != 0.f) || (w.steer_mlp_proj && w.steer_mlp_s != 0.f) ||
            (w.steer_attn_add && w.steer_attn_a != 0.f) || (w.steer_mlp_add && w.steer_mlp_a != 0.f))
            ++active;
    }
    load_dev_ = device_;
    basalt::log::info("basalt museglimmer", "steer: loaded %s (flags=0x%x, scale=%.3f, active=%d/%u layers)",
                      path.c_str(), flags, global_scale, active, nl);
    return true;
}

}  // namespace basalt::models::museglimmer
