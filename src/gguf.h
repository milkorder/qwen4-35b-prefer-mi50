// gguf.h - minimal GGUF v3 reader for the Inference MI50 engine (step 8). Written from the GGUF format description.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <fcntl.h>
#include <unistd.h>
struct GTensor { std::string name; int shard; int index; uint32_t type; int nd; int64_t ne[4]; uint64_t off; uint64_t nbytes; uint64_t abs_off; };
struct GFile { std::string path; int fd = -1; uint64_t data0 = 0, alignment = 32; uint32_t version = 0; uint64_t n_kv = 0; std::vector<GTensor> t; };
static inline uint64_t g_type_bytes(uint32_t type, int64_t n) {   // bytes for n elements of ggml type id
  switch (type) { case 0: return n * 4; case 1: return n * 2; case 30: return n * 2; case 8: return n / 32 * 34; case 20: return n / 32 * 18;
    case 12: return n / 256 * 144; case 13: return n / 256 * 176; case 14: return n / 256 * 210; }
  fprintf(stderr, "gguf: unsupported type %u\n", type); exit(3);
}
struct GReader { FILE *f; uint64_t pos = 0;
  void rd(void *p, size_t n) { if (fread(p, 1, n, f) != n) { fprintf(stderr, "gguf: short read\n"); exit(3); } pos += n; }
  template <class T> T get() { T v; rd(&v, sizeof v); return v; }
  std::string str() { uint64_t n = get<uint64_t>(); std::string s(n, 0); if (n) rd(&s[0], n); return s; }
  void skip_val(uint32_t ty, uint64_t *u = nullptr) {
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (ty == 8) { str(); return; }
    if (ty == 9) { uint32_t et = get<uint32_t>(); uint64_t n = get<uint64_t>(); for (uint64_t i = 0; i < n; i++) skip_val(et); return; }
    if (ty > 12) { fprintf(stderr, "gguf: bad kv type %u\n", ty); exit(3); }
    uint8_t b[8] = {0}; rd(b, sz[ty]); if (u) { uint64_t v = 0; memcpy(&v, b, sz[ty]); *u = v; }
  }
};
static GFile gguf_open(const std::string &path, int shard) {
  GFile g; g.path = path; FILE *f = fopen(path.c_str(), "rb"); if (!f) { perror(path.c_str()); exit(3); }
  GReader r{f};
  char magic[4]; r.rd(magic, 4); if (memcmp(magic, "GGUF", 4)) { fprintf(stderr, "gguf: bad magic\n"); exit(3); }
  g.version = r.get<uint32_t>(); uint64_t nt = r.get<uint64_t>(); g.n_kv = r.get<uint64_t>();
  for (uint64_t i = 0; i < g.n_kv; i++) { std::string k = r.str(); uint32_t ty = r.get<uint32_t>(); uint64_t u = 0; r.skip_val(ty, &u); if (k == "general.alignment") g.alignment = u; }
  for (uint64_t i = 0; i < nt; i++) {
    GTensor t; t.name = r.str(); t.shard = shard; t.index = (int)i; t.nd = (int)r.get<uint32_t>();
    for (int d = 0; d < 4; d++) t.ne[d] = 1;
    for (int d = 0; d < t.nd; d++) t.ne[d] = (int64_t)r.get<uint64_t>();
    t.type = r.get<uint32_t>(); t.off = r.get<uint64_t>();
    int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]; t.nbytes = g_type_bytes(t.type, n);
    g.t.push_back(t);
  }
  g.data0 = (r.pos + g.alignment - 1) / g.alignment * g.alignment;
  for (auto &t : g.t) t.abs_off = g.data0 + t.off;
  fclose(f);
  g.fd = open(path.c_str(), O_RDONLY); if (g.fd < 0) { perror(path.c_str()); exit(3); }
  return g;
}
struct GModel { std::vector<GFile> f; std::map<std::string, std::pair<int, int>> idx;
  void open_all(const std::string &s1, const std::string &s2) { f.push_back(gguf_open(s1, 1)); f.push_back(gguf_open(s2, 2));
    for (int i = 0; i < 2; i++) for (size_t j = 0; j < f[i].t.size(); j++) idx[f[i].t[j].name] = {i, (int)j}; }
  const GTensor &T(const std::string &n) const { auto it = idx.find(n); if (it == idx.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(3); } return f[it->second.first].t[it->second.second]; }
  std::vector<uint8_t> load(const std::string &n) const {   // read the tensor bytes (read-only pread)
    const GTensor &t = T(n); const GFile &g = f[t.shard - 1]; std::vector<uint8_t> v(t.nbytes); size_t done = 0;
    while (done < t.nbytes) { ssize_t k = pread(g.fd, v.data() + done, t.nbytes - done, t.abs_off + done); if (k <= 0) { perror("pread"); exit(3); } done += k; }
    return v; }
};
