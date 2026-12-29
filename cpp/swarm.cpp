// swarm: train thousands of small MLPs on a CPU, one network per core.
//
// General frameworks are at their worst on tiny matrices: most of the time goes to
// dispatch, allocation and cache misses between operators. Here a whole forward,
// loss and backward pass runs over a block of a few dozen rows that never leaves the
// L2 cache, on top of one hand-written matrix kernel. Losses are the per-sample
// pulls of pricedin/losses.py; tests check training against PyTorch step by step.
//
// Exposed through a plain C interface and called with ctypes.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace {

#if defined(__AVX512F__)
constexpr int VL = 16;
#else
constexpr int VL = 8;
#endif
typedef float vf __attribute__((vector_size(VL * 4), aligned(4), may_alias));
typedef int32_t vi __attribute__((vector_size(VL * 4), aligned(4), may_alias));

inline vf load(const float* p) { return *reinterpret_cast<const vf*>(p); }
inline void store(float* p, vf v) { *reinterpret_cast<vf*>(p) = v; }

struct Free { void operator()(float* p) const { std::free(p); } };
using Buf = std::unique_ptr<float[], Free>;
Buf alloc(size_t n) {
  float* p = static_cast<float*>(std::aligned_alloc(64, (n * 4 + 127) / 64 * 64));
  std::memset(p, 0, n * 4);
  return Buf(p);
}

// ---------------------------------------------------------------- gemm ----

// C[R x V*VL] += A[R x k] * B[k x V*VL], everything row-major.
template <int R, int V>
inline void kernel(int k, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
  vf c[R][V];
#pragma GCC unroll 8
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
    for (int v = 0; v < V; ++v) c[r][v] = load(C + r * ldc + v * VL);
  for (int p = 0; p < k; ++p) {
    vf b[V];
#pragma GCC unroll 4
    for (int v = 0; v < V; ++v) b[v] = load(B + p * ldb + v * VL);
#pragma GCC unroll 8
    for (int r = 0; r < R; ++r) {
      const float a = A[r * lda + p];
#pragma GCC unroll 4
      for (int v = 0; v < V; ++v) c[r][v] += a * b[v];
    }
  }
#pragma GCC unroll 8
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
    for (int v = 0; v < V; ++v) store(C + r * ldc + v * VL, c[r][v]);
}

template <int V>
inline void panel(int n, int k, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
  int i = 0;
  for (; i + 6 <= n; i += 6) kernel<6, V>(k, A + i * lda, lda, B, ldb, C + i * ldc, ldc);
  switch (n - i) {
    case 5: kernel<5, V>(k, A + i * lda, lda, B, ldb, C + i * ldc, ldc); break;
    case 4: kernel<4, V>(k, A + i * lda, lda, B, ldb, C + i * ldc, ldc); break;
    case 3: kernel<3, V>(k, A + i * lda, lda, B, ldb, C + i * ldc, ldc); break;
    case 2: kernel<2, V>(k, A + i * lda, lda, B, ldb, C + i * ldc, ldc); break;
    case 1: kernel<1, V>(k, A + i * lda, lda, B, ldb, C + i * ldc, ldc); break;
    default: break;
  }
}

// C[n x m] += A[n x k] * B[k x m]
void gemm(int n, int k, int m, const float* A, const float* B, float* C) {
  int j = 0;
  for (; j + 4 * VL <= m; j += 4 * VL) panel<4>(n, k, A, k, B + j, m, C + j, m);
  switch ((m - j) / VL) {
    case 3: panel<3>(n, k, A, k, B + j, m, C + j, m); j += 3 * VL; break;
    case 2: panel<2>(n, k, A, k, B + j, m, C + j, m); j += 2 * VL; break;
    case 1: panel<1>(n, k, A, k, B + j, m, C + j, m); j += VL; break;
    default: break;
  }
  if (j == m) return;
  if (m == 1) {  // matrix times vector
    for (int i = 0; i < n; ++i) {
      float s = 0;
      const float* a = A + i * k;
      for (int p = 0; p < k; ++p) s += a[p] * B[p];
      C[i] += s;
    }
    return;
  }
  for (int i = 0; i < n; ++i)
    for (int p = 0; p < k; ++p) {
      const float a = A[i * k + p];
      for (int q = j; q < m; ++q) C[i * m + q] += a * B[p * m + q];
    }
}

void transpose(int n, int m, const float* A, float* T) {
  for (int i0 = 0; i0 < n; i0 += 16)
    for (int j0 = 0; j0 < m; j0 += 16)
      for (int i = i0; i < std::min(n, i0 + 16); ++i)
        for (int j = j0; j < std::min(m, j0 + 16); ++j) T[j * n + i] = A[i * m + j];
}

// exp to about 2e-7 relative error, clamped to the float range.
inline vf vexp(vf x) {
  const vf lo = vf{} - 87.0f, hi = vf{} + 88.0f;
  x = x < lo ? lo : x;
  x = x > hi ? hi : x;
  const vf t = x * 1.44269504088896341f;
  const vi n = __builtin_convertvector(t + (t < 0.0f ? vf{} - 0.5f : vf{} + 0.5f), vi);
  const vf f = __builtin_convertvector(n, vf);
  const vf r = (x - f * 0.693359375f) + f * 2.12194440e-4f;
  vf p = vf{} + 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  p = p * r * r + r + 1.0f;
  const vi e = (n + 127) << 23;
  return p * reinterpret_cast<const vf&>(e);
}

// a -> SiLU(a) in place; d receives the derivative.
void silu(int n, float* a, float* d) {
  for (int i = 0; i < n; i += VL) {
    const vf x = load(a + i), s = 1.0f / (1.0f + vexp(-x));
    store(a + i, x * s);
    store(d + i, s * (1.0f + x * (1.0f - s)));
  }
}

}  // namespace

// ------------------------------------------------------------ interface ----

enum LossId { kMse = 0, kWeighted = 1, kClipped = 2, kHuber = 3, kMae = 4, kSign = 5, kStudent = 6, kTokens = 7, kHalfT = 8 };

struct Job {
  // training data: rows picked by `order` (or 0,1,2,... if null), wrapping around
  const void* X; const float* y; const float* w; const int64_t* order;
  int64_t n_order;
  // loss
  const float* edges; const float* log_prior; const float* readout;  // readout: [K x n_read]
  // evaluation inputs and outputs [n_ckpt, n_eval, n_read]
  const void* Xe; int64_t n_eval; const int64_t* ckpt; float* out;
  // optional weights in / out, layers concatenated as W, b
  const float* init; float* final_w;
  uint64_t seed;
  int64_t steps;
  int32_t n_ckpt, D, half, width, depth, K, n_read, batch, loss, warm, sgd;
  float p0, p1, gain, lr, wd, b1, b2, last_scale;
};

namespace {

class Net {
 public:
  explicit Net(const Job& j) : J(j), L(j.depth + 1) {
    dims.push_back(j.D);
    for (int i = 0; i < j.depth; ++i) dims.push_back(j.width);
    dims.push_back(j.K);
    size_t np = 0, act = 0;
    for (int l = 0; l < L; ++l) {
      off.push_back(np);
      np += static_cast<size_t>(dims[l]) * dims[l + 1] + dims[l + 1];
      maxd = std::max({maxd, dims[l], dims[l + 1]});
    }
    n_par = np;
    P = alloc(np); G = alloc(np); M = alloc(np); V = alloc(np); Pt = alloc(np);
    act = static_cast<size_t>(kBlock) * (maxd + VL);
    for (int l = 0; l <= L; ++l) { H.push_back(alloc(act)); Dv.push_back(alloc(act)); }
    delta = alloc(act); delta2 = alloc(act); T = alloc(act);
    if (j.init) {
      std::memcpy(P.get(), j.init, np * 4);
    } else {
      std::mt19937_64 rng(j.seed);
      std::normal_distribution<float> N01;
      for (int l = 0; l < L; ++l) {
        const float s = (l == L - 1 ? j.last_scale : 1.0f) / std::sqrt(static_cast<float>(dims[l]));
        for (int i = 0; i < dims[l] * dims[l + 1]; ++i) P[off[l] + i] = s * N01(rng);
      }
    }
  }

  void train() {
    int64_t cur = 0;
    int c = 0;
    for (int64_t t = 0; t < J.steps; ++t) {
      while (c < J.n_ckpt && J.ckpt[c] == t) evaluate(c++);
      std::memset(G.get(), 0, n_par * 4);
      for (int l = 1; l < L; ++l) transpose(dims[l], dims[l + 1], W(P, l), W(Pt, l));
      for (int done = 0; done < J.batch;) {
        const int b = std::min(kBlock, J.batch - done);
        block(cur, b);
        cur += b;
        done += b;
      }
      update(t);
    }
    while (c < J.n_ckpt) evaluate(c++);
    if (J.final_w) std::memcpy(J.final_w, P.get(), n_par * 4);
  }

 private:
  static constexpr int kBlock = 48;  // rows per block; divisible by the kernel height
  float* W(Buf& b, int l) { return b.get() + off[l]; }
  float* bias(Buf& b, int l) { return b.get() + off[l] + static_cast<size_t>(dims[l]) * dims[l + 1]; }

  void fetch(const void* X, int64_t row, float* dst) const {
    if (J.half) {
      const _Float16* s = static_cast<const _Float16*>(X) + row * J.D;
      for (int i = 0; i < J.D; ++i) dst[i] = static_cast<float>(s[i]);
    } else {
      std::memcpy(dst, static_cast<const float*>(X) + row * J.D, static_cast<size_t>(J.D) * 4);
    }
  }

  void forward(int b) {
    for (int l = 0; l < L; ++l) {
      const int m = dims[l + 1];
      float* a = H[l + 1].get();
      const float* bs = bias(P, l);
      for (int i = 0; i < b; ++i) std::memcpy(a + static_cast<size_t>(i) * m, bs, static_cast<size_t>(m) * 4);
      gemm(b, dims[l], m, H[l].get(), W(P, l), a);
      if (l < L - 1) silu(b * m, a, Dv[l + 1].get());
    }
  }

  void softmax(int b, float* z) const {
    const int K = J.K;
    alignas(64) float tmp[1024 + VL];
    for (int i = 0; i < b; ++i) {
      float* r = z + static_cast<size_t>(i) * K;
      float top = -1e30f;
      for (int k = 0; k < K; ++k) { tmp[k] = J.gain * r[k] + J.log_prior[k]; top = std::max(top, tmp[k]); }
      for (int k = K; k % VL; ++k) tmp[k] = -1e30f;
      for (int k = 0; k < K; k += VL) store(tmp + k, vexp(load(tmp + k) - top));
      float s = 0;
      for (int k = 0; k < K; ++k) s += tmp[k];
      s = 1.0f / s;
      for (int k = 0; k < K; ++k) r[k] = tmp[k] * s;
    }
  }

  void block(int64_t cur, int b) {
    float y[kBlock], w[kBlock];
    for (int i = 0; i < b; ++i) {
      const int64_t k = (cur + i) % J.n_order;
      const int64_t row = J.order ? J.order[k] : k;
      fetch(J.X, row, H[0].get() + static_cast<size_t>(i) * J.D);
      y[i] = J.y[row];
      w[i] = J.w ? J.w[row] : 1.0f;
    }
    forward(b);
    const float g = J.gain, s = 1.0f / static_cast<float>(J.batch);
    float* o = H[L].get();
    float* d = delta.get();  // -dloss/dout, then sign-flipped into dloss/dout
    if (J.loss == kTokens) {
      softmax(b, o);
      for (int i = 0; i < b; ++i) {
        const int k = static_cast<int>(std::upper_bound(J.edges, J.edges + J.K - 1, y[i]) - J.edges);
        for (int q = 0; q < J.K; ++q) d[i * J.K + q] = s * w[i] * g * o[i * J.K + q];
        d[i * J.K + k] -= s * w[i] * g;
      }
    } else {
      for (int i = 0; i < b; ++i) o[i] *= g;
      switch (J.loss) {
        case kMse: case kWeighted: for (int i = 0; i < b; ++i) d[i] = y[i] - o[i]; break;
        case kClipped: for (int i = 0; i < b; ++i) d[i] = std::clamp(y[i], -J.p0, J.p0) - o[i]; break;
        case kHuber: for (int i = 0; i < b; ++i) d[i] = std::clamp(y[i] - o[i], -J.p0, J.p0); break;
        case kMae: for (int i = 0; i < b; ++i) d[i] = static_cast<float>((y[i] > o[i]) - (y[i] < o[i])); break;
        case kSign: for (int i = 0; i < b; ++i)
            d[i] = 0.5f * static_cast<float>((y[i] > 0) - (y[i] < 0) + 1) - 1.0f / (1.0f + std::exp(-o[i]));
          break;
        default: for (int i = 0; i < b; ++i) {  // Student-t, p0 = nu, p1 = scale
            const float r = (y[i] - o[i]) / J.p1;
            d[i] = (J.p0 + 1) * r / (J.p0 + r * r) / J.p1;
          }
      }
      for (int i = 0; i < b; ++i) d[i] *= -s * g * w[i];
    }
    for (int l = L - 1; l >= 0; --l) {
      const int m = dims[l + 1], n = dims[l];
      transpose(b, n, H[l].get(), T.get());
      gemm(n, b, m, T.get(), d, W(G, l));
      float* gb = bias(G, l);
      for (int i = 0; i < b; ++i) for (int q = 0; q < m; ++q) gb[q] += d[i * m + q];
      if (l == 0) break;
      float* e = (d == delta.get() ? delta2 : delta).get();
      std::memset(e, 0, static_cast<size_t>(b) * n * 4);
      gemm(b, m, n, d, W(Pt, l), e);
      const float* dv = Dv[l].get();
      for (int i = 0; i < b * n; ++i) e[i] *= dv[i];
      d = e;
    }
  }

  void update(int64_t t) {
    const float sched = 0.5f * (1.0f + std::cos(static_cast<float>(M_PI) * static_cast<float>(t) / static_cast<float>(J.steps)))
                        * std::min(1.0f, static_cast<float>(t + 1) / static_cast<float>(std::max(1, J.warm)));
    const float lr = J.lr * sched;
    float *p = P.get(), *g = G.get(), *m = M.get(), *v = V.get();
    const int64_t n = static_cast<int64_t>(n_par);
    if (J.sgd) {
      for (int64_t i = 0; i < n; ++i) { m[i] = J.b1 * m[i] + g[i]; p[i] -= lr * m[i]; }
      return;
    }
    const float c1 = 1.0f - std::pow(J.b1, static_cast<float>(t + 1));
    const float c2 = 1.0f / (1.0f - std::pow(J.b2, static_cast<float>(t + 1)));
    const float a = lr / c1, dec = 1.0f - lr * J.wd, b1 = J.b1, b2 = J.b2;
#pragma GCC ivdep
    for (int64_t i = 0; i < n; ++i) {
      m[i] += (1.0f - b1) * (g[i] - m[i]);
      v[i] = b2 * v[i] + (1.0f - b2) * g[i] * g[i];
      p[i] = p[i] * dec - a * m[i] / (std::sqrt(v[i] * c2) + 1e-12f);
    }
  }

  void evaluate(int c) {
    float* out = J.out + static_cast<size_t>(c) * J.n_eval * J.n_read;
    for (int64_t r = 0; r < J.n_eval; r += kBlock) {
      const int b = static_cast<int>(std::min<int64_t>(kBlock, J.n_eval - r));
      for (int i = 0; i < b; ++i) fetch(J.Xe, r + i, H[0].get() + static_cast<size_t>(i) * J.D);
      forward(b);
      float* o = H[L].get();
      if (J.loss == kTokens) {
        softmax(b, o);
        for (int i = 0; i < b; ++i)
          for (int q = 0; q < J.n_read; ++q) {
            float s = 0;
            for (int k = 0; k < J.K; ++k) s += o[i * J.K + k] * J.readout[k * J.n_read + q];
            out[(r + i) * J.n_read + q] = s;
          }
      } else {
        for (int i = 0; i < b; ++i) out[r + i] = J.gain * o[i];
      }
    }
  }

  const Job& J;
  const int L;
  std::vector<int> dims;
  std::vector<size_t> off;
  int maxd = 0;
  size_t n_par = 0;
  Buf P, G, M, V, Pt, delta, delta2, T;
  std::vector<Buf> H, Dv;
};

}  // namespace

extern "C" {

int swarm_run(const Job* jobs, int n_jobs, int threads) {
  std::atomic<int> next{0};
  auto work = [&] {
    for (int i; (i = next.fetch_add(1)) < n_jobs;) Net(jobs[i]).train();
  };
  std::vector<std::thread> pool;
  for (int i = 1; i < threads; ++i) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
  return 0;
}

int swarm_job_size() { return static_cast<int>(sizeof(Job)); }

}  // extern "C"
