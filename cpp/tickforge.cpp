// tickforge: one symbol-day of raw exchange files in, model-ready samples out.
//
//   tickforge book.zip trades.zip out.tf [--bars]
//
// Reads Binance USD-M `bookTicker` and `aggTrades` daily archives, merges them in
// time order, maintains exponentially decayed order-flow state at eight time
// scales, and samples that state on a 10-second grid. Nothing is buffered beyond
// a few megabytes, so memory does not depend on the size of the day.
//
// Causality: a sample stamped g sees every event with transaction_time <= g and
// nothing later. Future prices are written separately, for labels only.

#include <isa-l/igzip_lib.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------- layout ----

constexpr int kTau = 8;
constexpr double kTauSec[kTau] = {0.25, 1, 3, 10, 30, 100, 300, 1000};
constexpr int64_t kDayMs = 86'400'000;
constexpr int64_t kSliceMs = 250;       // bar width and scheduler tick
constexpr int64_t kMidMs = 500;         // resolution of the saved mid series
constexpr int64_t kGridMs = 10'000;     // one sample every ten seconds ...
constexpr int64_t kGridPhaseMs = 3'500; // ... offset from round clock times
constexpr int64_t kWarmupMs = 1'800'000;
constexpr int64_t kTailMs = 310'000;    // room for labels up to 300 s
constexpr int kFeat = 56;
constexpr int kAux = 22;
constexpr int kBarCh = 8;

typedef double v8d __attribute__((vector_size(64)));
static inline v8d splat(double x) { return v8d{x, x, x, x, x, x, x, x}; }

// ------------------------------------------------------- streaming unzip ----

// Memory-maps a single-member zip and hands back blocks made of whole lines.
class ZipCsv {
 public:
  explicit ZipCsv(const char* path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) throw std::runtime_error(std::string("cannot open ") + path);
    struct stat st{};
    fstat(fd, &st);
    size_ = static_cast<size_t>(st.st_size);
    map_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (map_ == MAP_FAILED) throw std::runtime_error("mmap failed");
    madvise(map_, size_, MADV_SEQUENTIAL);
    if (size_ < 30 || rd32(0) != 0x04034b50u) throw std::runtime_error("not a zip file");
    if (rd16(8) != 8) throw std::runtime_error("zip member is not deflate-compressed");
    size_t off = 30u + rd16(26) + rd16(28);
    isal_inflate_init(&st_);
    st_.next_in = map_ + off;
    st_.avail_in = static_cast<uint32_t>(std::min<size_t>(size_ - off, UINT32_MAX));
    st_.crc_flag = ISAL_DEFLATE;
    buf_.resize(kCap + kSlack);
  }
  ~ZipCsv() { munmap(map_, size_); }
  ZipCsv(const ZipCsv&) = delete;
  ZipCsv& operator=(const ZipCsv&) = delete;

  // Points [p, end) at the next run of complete lines. False once exhausted.
  bool next_block(const char*& p, const char*& end) {
    if (done_ && carry_ == 0) return false;
    if (carry_) std::memmove(buf_.data(), buf_.data() + line_end_, carry_);
    size_t have = carry_;
    while (!done_ && have < kCap) {
      st_.next_out = reinterpret_cast<uint8_t*>(buf_.data()) + have;
      st_.avail_out = static_cast<uint32_t>(kCap - have);
      const uint32_t in_before = st_.avail_in;
      const size_t have_before = have;
      const int rc = isal_inflate(&st_);
      if (rc != ISAL_DECOMP_OK) throw std::runtime_error("corrupt deflate stream");
      have = kCap - st_.avail_out;
      if (st_.block_state == ISAL_BLOCK_FINISH) done_ = true;
      else if (have == have_before && st_.avail_in == in_before) throw std::runtime_error("truncated zip");
    }
    if (have == 0) return false;
    if (done_ && buf_[have - 1] != '\n') buf_[have++] = '\n';
    size_t e = have;
    while (e > 0 && buf_[e - 1] != '\n') --e;
    if (e == 0) throw std::runtime_error("line longer than buffer");
    line_end_ = e;
    carry_ = have - e;
    bytes_ += e;
    p = buf_.data();
    end = buf_.data() + e;
    return true;
  }
  size_t bytes() const { return bytes_; }

 private:
  static constexpr size_t kCap = size_t{4} << 20, kSlack = 64;
  uint32_t rd32(size_t o) const { uint32_t v; std::memcpy(&v, map_ + o, 4); return v; }
  uint16_t rd16(size_t o) const { uint16_t v; std::memcpy(&v, map_ + o, 2); return v; }
  uint8_t* map_ = nullptr;
  size_t size_ = 0, carry_ = 0, line_end_ = 0, bytes_ = 0;
  bool done_ = false;
  inflate_state st_{};
  std::vector<char> buf_;
};

// --------------------------------------------------------------- parsing ----

static inline bool is_digit(char c) { return static_cast<unsigned>(c - '0') <= 9u; }

static inline int64_t parse_int(const char*& p) {
  int64_t v = 0;
  while (is_digit(*p)) v = v * 10 + (*p++ - '0');
  ++p;
  return v;
}

static inline bool eight_digits(uint64_t w) {
  return ((w & 0xF0F0F0F0F0F0F0F0ull) |
          (((w + 0x0606060606060606ull) & 0xF0F0F0F0F0F0F0F0ull) >> 4)) == 0x3333333333333333ull;
}
static inline uint32_t swar8(uint64_t w) {
  w = (w & 0x0F0F0F0F0F0F0F0Full) * 2561 >> 8;
  w = (w & 0x00FF00FF00FF00FFull) * 6553601 >> 16;
  return static_cast<uint32_t>((w & 0x0000FFFF0000FFFFull) * 42949672960001ull >> 32);
}

// Decimal field as fixed point with eight decimals.
static inline int64_t parse_fixed8(const char*& p) {
  int64_t v = 0;
  while (is_digit(*p)) v = v * 10 + (*p++ - '0');
  if (*p == '.') {
    ++p;
    uint64_t w;
    std::memcpy(&w, p, 8);
    if (eight_digits(w) && !is_digit(p[8])) {
      v = v * 100'000'000 + swar8(w);
      p += 8;
    } else {
      int d = 0;
      for (; is_digit(*p); ++p)
        if (d < 8) { v = v * 10 + (*p - '0'); ++d; }
      for (; d < 8; ++d) v *= 10;
    }
  } else {
    v *= 100'000'000;
  }
  if ((*p | 32) == 'e') {  // the vendor switches to 1.2232241E7 for large quantities
    ++p;
    const bool neg = *p == '-';
    if (neg || *p == '+') ++p;
    int64_t e = 0;
    while (is_digit(*p)) e = e * 10 + (*p++ - '0');
    if (e > 9) throw std::runtime_error("exponent out of range");
    for (; e > 0; --e) v = neg ? v / 10 : v * 10;
  }
  ++p;
  return v;
}
static inline void skip_field(const char*& p) {
  while (*p != ',' && *p != '\n') ++p;
  ++p;
}

struct Quote { int64_t id, bp, bq, ap, aq, t; };
struct Trade { int64_t qty, t; bool sell; };

template <class Row>
class Reader {
 public:
  explicit Reader(const char* path) : zip_(path) {}
  bool next(Row& r) {
    for (;;) {
      if (p_ == end_) {
        if (!zip_.next_block(p_, end_)) return false;
        if (first_) {
          first_ = false;
          if (!is_digit(*p_)) { while (*p_ != '\n') ++p_; ++p_; }
          if (p_ == end_) continue;
        }
      }
      parse(r);
      // A field we failed to understand would shift every later column. Refuse instead.
      if (p_ > end_ || p_[-1] != '\n')
        throw std::runtime_error("malformed row " + std::to_string(rows_ + 1));
      ++rows_;
      return true;
    }
  }
  size_t rows() const { return rows_; }
  size_t bytes() const { return zip_.bytes(); }

 private:
  void parse(Row& r);
  ZipCsv zip_;
  const char *p_ = nullptr, *end_ = nullptr;
  bool first_ = true;
  size_t rows_ = 0;
};

// update_id,bid,bid_qty,ask,ask_qty,transaction_time,event_time
template <> void Reader<Quote>::parse(Quote& r) {
  r.id = parse_int(p_);
  r.bp = parse_fixed8(p_);
  r.bq = parse_fixed8(p_);
  r.ap = parse_fixed8(p_);
  r.aq = parse_fixed8(p_);
  r.t = parse_int(p_);
  skip_field(p_);
}
// agg_trade_id,price,qty,first_id,last_id,time,is_buyer_maker
template <> void Reader<Trade>::parse(Trade& r) {
  skip_field(p_);
  skip_field(p_);
  r.qty = parse_fixed8(p_);
  skip_field(p_);
  skip_field(p_);
  r.t = parse_int(p_);
  r.sell = (*p_ | 32) == 't';  // buyer was the maker, so the seller crossed
  skip_field(p_);
}

// Quotes in update order. Most archives are sorted and are streamed. Some days (54 of
// 3,200, mostly BTC and ETH in February 2024) hold two recorder shards interleaved row by
// row, so neighbouring lines are hours apart. Each shard is sorted on its own: split the
// file into sorted runs, then merge them.
class QuoteSource {
 public:
  explicit QuoteSource(const char* path) : path_(path), stream_(std::make_unique<Reader<Quote>>(path)) {}

  // Call before anything else: false if the file needs merging.
  static bool is_sorted(const char* path) {
    Reader<Quote> r(path);
    Quote q{};
    int64_t last = -1;
    for (int i = 0; i < 4096 && r.next(q); ++i) {
      if (q.id < last) return false;
      last = q.id;
    }
    return true;
  }

  bool next(Quote& q) {
    if (runs_.empty()) {
      if (!stream_->next(q)) return false;
      if (q.id < last_) throw std::runtime_error("shards begin mid-file");
      last_ = q.id;
      return true;
    }
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < runs_.size(); ++i)
      if (head_[i] < runs_[i].size() && (best == SIZE_MAX || at(i).id < at(best).id)) best = i;
    if (best == SIZE_MAX) return false;
    q = at(best);
    ++head_[best];
    return true;
  }

  void merge_shards() {
    stream_ = std::make_unique<Reader<Quote>>(path_);
    Quote q{};
    while (stream_->next(q)) {
      size_t best = SIZE_MAX;  // the run that ends closest below this row
      for (size_t i = 0; i < tail_.size(); ++i)
        if (tail_[i] <= q.id && (best == SIZE_MAX || tail_[i] > tail_[best])) best = i;
      if (best == SIZE_MAX) {
        if (runs_.size() == 64) throw std::runtime_error("file is not a mix of sorted shards");
        best = runs_.size();
        runs_.emplace_back();
        tail_.push_back(0);
      }
      runs_[best].push_back(static_cast<uint32_t>(rows_.size()));
      tail_[best] = q.id;
      rows_.push_back(q);
    }
    head_.assign(runs_.size(), 0);
  }

  size_t shards() const { return std::max<size_t>(1, runs_.size()); }
  size_t rows() const { return stream_->rows(); }
  size_t bytes() const { return stream_->bytes(); }

 private:
  const Quote& at(size_t i) const { return rows_[runs_[i][head_[i]]]; }
  const char* path_;
  std::unique_ptr<Reader<Quote>> stream_;
  int64_t last_ = -1;
  std::vector<Quote> rows_;
  std::vector<std::vector<uint32_t>> runs_;
  std::vector<int64_t> tail_;
  std::vector<size_t> head_;
};

// ------------------------------------------------------------ flow state ----

// exp(-dt/tau) at all time scales; tabulated because dt is a small integer.
class Decay {
 public:
  Decay() : tab_(kN) { for (int i = 0; i < kN; ++i) tab_[i] = eval(i); }
  v8d operator()(int64_t dt) const { return dt < kN ? tab_[static_cast<size_t>(dt)] : eval(dt); }

 private:
  static constexpr int kN = 4096;
  static v8d eval(int64_t dt) {
    v8d d;
    for (int k = 0; k < kTau; ++k) d[k] = std::exp(-1e-3 * static_cast<double>(dt) / kTauSec[k]);
    return d;
  }
  std::vector<v8d> tab_;
};

struct Qc { int64_t repeated = 0, crossed = 0, late_quote = 0, late_trade = 0, max_gap = 0; };

class Engine {
 public:
  Engine(int64_t day0, bool bars) : day0_(day0), bars_on_(bars), next_(day0 + kSliceMs) {
    mids_.assign(kDayMs / kMidMs + 1, 0.f);
    if (bars) bar_.assign(kDayMs / kSliceMs * kBarCh, _Float16(0));
  }

  // Emit every scheduled snapshot strictly before the event at time t.
  void advance(int64_t t) {
    while (next_ < t && next_ <= day0_ + kDayMs) { tick(next_); next_ += kSliceMs; }
  }

  void on_quote(const Quote& q) {
    const double bp = q.bp * 1e-8, ap = q.ap * 1e-8, bq = q.bq * 1e-8, aq = q.aq * 1e-8;
    if (ap <= bp || bq <= 0 || aq <= 0) { ++qc.crossed; return; }
    if (seen_ && q.id <= last_id_) { ++qc.repeated; return; }
    last_id_ = q.id;
    int64_t t = q.t;
    if (seen_ && t < tq_) { ++qc.late_quote; t = tq_; }
    const double mid = 0.5 * (bp + ap), m = std::log(mid), im = (bq - aq) / (bq + aq), dep = 0.5 * (bq + aq);
    if (!seen_) {
      seen_ = true;
      e_mid_ = splat(m); e_imb_ = splat(im); e_dep_ = splat(dep);
      m0_ = m; bar_m_ = m; t_move_ = t;
    } else {
      qc.max_gap = std::max(qc.max_gap, t - tq_);
      const v8d d = decay_(t - tq_);
      // Held values relax towards the level that prevailed since the last event.
      e_mid_ = m_ + (e_mid_ - m_) * d;
      e_imb_ = im_ + (e_imb_ - im_) * d;
      e_dep_ = dep_ + (e_dep_ - dep_) * d;
      // Order-flow imbalance of Cont, Kukanov and Stoikov (2014).
      double e = 0;
      if (q.bp >= bpi_) e += bq;
      if (q.bp <= bpi_) e -= bq_;
      if (q.ap <= api_) e -= aq;
      if (q.ap >= api_) e += aq_;
      const double r = m - m_;
      s_ofi_ = s_ofi_ * d + e;
      s_aofi_ = s_aofi_ * d + std::fabs(e);
      s_qn_ = s_qn_ * d + 1.0;
      s_rv_ = s_rv_ * d + r * r;
      c_ofi_ += e; c_aofi_ += std::fabs(e); ++n_q_;
      b_ofi_ += e; b_aofi_ += std::fabs(e); ++b_n_;
      if (r != 0) { move_ = r > 0 ? 1 : -1; t_move_ = t; }
    }
    const double sp = ap - bp;
    if (tick_ == 0 || sp < tick_) tick_ = sp;
    bpi_ = q.bp; api_ = q.ap; bq_ = bq; aq_ = aq;
    m_ = m; mid_ = mid; im_ = im; dep_ = dep; sp_ = sp; tq_ = t;
  }

  void on_trade(const Trade& tr) {
    int64_t t = tr.t;
    if (n_t_ && t < tt_) { ++qc.late_trade; t = tt_; }
    const double q = tr.qty * 1e-8, s = tr.sell ? -q : q;
    const v8d d = n_t_ ? decay_(t - tt_) : splat(0);
    s_tv_ = s_tv_ * d + q;
    s_tsv_ = s_tsv_ * d + s;
    s_tn_ = s_tn_ * d + 1.0;
    c_tv_ += q; c_tsv_ += s; ++n_t_;
    b_tv_ += q; b_tsv_ += s;
    tt_ = t;
  }

  void write(const char* path) const {
    std::string tmp = std::string(path) + ".part";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write output");
    const int64_t n = static_cast<int64_t>(aux_.size()) / kAux;
    const int64_t hdr[16] = {0x3147464B43495431 /* magic */, n, kFeat, kAux,
                             static_cast<int64_t>(mids_.size()), bars_on_ ? kBarCh : 0,
                             kDayMs / kSliceMs, day0_, n_q_, n_t_, qc.repeated, qc.crossed,
                             qc.late_quote, qc.late_trade, qc.max_gap,
                             static_cast<int64_t>(std::llround(tick_ * 1e8))};
    bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1;
    ok &= std::fwrite(aux_.data(), 8, aux_.size(), f) == aux_.size();
    ok &= std::fwrite(mids_.data(), 4, mids_.size(), f) == mids_.size();
    ok &= std::fwrite(feat_.data(), 2, feat_.size(), f) == feat_.size();
    ok &= std::fwrite(bar_.data(), 2, bar_.size(), f) == bar_.size();
    ok &= std::fclose(f) == 0;
    if (!ok || std::rename(tmp.c_str(), path) != 0) throw std::runtime_error("short write");
  }

  Qc qc;
  int64_t samples() const { return static_cast<int64_t>(aux_.size()) / kAux; }

 private:
  static _Float16 half(double x) {
    if (!std::isfinite(x)) return _Float16(0);
    return static_cast<_Float16>(std::clamp(x, -1e4, 1e4));
  }

  void tick(int64_t t) {
    if (!seen_) return;
    const int64_t off = t - day0_;
    if (off % kMidMs == 0) mids_[static_cast<size_t>(off / kMidMs)] = static_cast<float>((m_ - m0_) * 1e4);
    if (bars_on_) flush_bar(t, off);
    if (off >= kWarmupMs && off <= kDayMs - kTailMs && off % kGridMs == kGridPhaseMs) sample(t, off);
  }

  void flush_bar(int64_t t, int64_t off) {
    const v8d d = decay_(t - tq_), dt = decay_(n_t_ ? t - tt_ : 0);
    const double dep = dep_ + (e_dep_[6] - dep_) * d[6];
    const double rate = s_tv_[7] * dt[7] / kTauSec[7] * (1e-3 * kSliceMs) + 1e-12;
    _Float16* b = &bar_[static_cast<size_t>(off / kSliceMs - 1) * kBarCh];
    b[0] = half((m_ - bar_m_) * 1e4);
    b[1] = half(b_ofi_ / dep);
    b[2] = half(std::log1p(b_aofi_ / dep));
    b[3] = half(b_tsv_ / rate / 10);
    b[4] = half(std::log1p(b_tv_ / rate));
    b[5] = half(im_);
    b[6] = half(std::log(std::max(1.0, sp_ / tick_)));
    b[7] = half(std::log1p(static_cast<double>(b_n_)));
    bar_m_ = m_; b_ofi_ = b_aofi_ = b_tv_ = b_tsv_ = 0; b_n_ = 0;
  }

  void sample(int64_t t, int64_t off) {
    const v8d d = decay_(t - tq_), dt = decay_(n_t_ ? t - tt_ : 0);
    const v8d emid = m_ + (e_mid_ - m_) * d, eimb = im_ + (e_imb_ - im_) * d;
    const double dep = dep_ + (e_dep_[6] - dep_) * d[6];
    const v8d rv = s_rv_ * d, qn = s_qn_ * d, tv = s_tv_ * dt, tn = s_tn_ * dt;
    const double tick_ret = tick_ / mid_;
    const double floor_var = 1e-4 * tick_ret * tick_ret;        // per second
    const double var_slow = rv[7] / kTauSec[7] + floor_var;     // per second
    const double sig = std::sqrt(var_slow);
    const double vr = tv[7] / kTauSec[7] + 1e-12;               // traded volume per second
    double x[kFeat];
    int j = 0;
    // Signed over absolute flow, shrunk so that a window in which nothing traded
    // reads as zero instead of repeating the sign of the last, long-gone event.
    for (int k = 0; k < kTau; ++k) x[j++] = s_ofi_[k] * d[k] / (s_aofi_[k] * d[k] + 0.1 * dep);
    for (int k = 0; k < kTau; ++k) x[j++] = s_tsv_[k] * dt[k] / (tv[k] + 0.1 * kTauSec[k] * vr);
    for (int k = 0; k < kTau; ++k) x[j++] = (m_ - emid[k]) / (sig * std::sqrt(kTauSec[k]));
    for (int k = 0; k < kTau - 1; ++k) x[j++] = 0.5 * std::log((rv[k] / kTauSec[k] + floor_var) / var_slow);
    x[j++] = std::log(sig * 1e4);
    for (int k = 0; k < 6; ++k) x[j++] = eimb[k];
    const double qr = qn[7] / kTauSec[7] + 1e-3, tr = tn[7] / kTauSec[7] + 1e-3;
    for (int k : {1, 3, 5}) x[j++] = std::log((qn[k] / kTauSec[k] + 1e-3) / qr);
    for (int k : {1, 3, 5}) x[j++] = std::log((tn[k] / kTauSec[k] + 1e-3) / tr);
    for (int k : {1, 3, 5}) x[j++] = std::log((tv[k] / kTauSec[k] + 1e-3 * vr) / vr);
    x[j++] = im_;
    x[j++] = std::log(bq_ / dep);
    x[j++] = std::log(aq_ / dep);
    x[j++] = std::log(std::max(1.0, sp_ / tick_));
    x[j++] = 0.5 * im_ * sp_ / mid_ / (sig * std::sqrt(10.0));  // microprice offset, in 10 s vol units
    x[j++] = move_ * std::exp(-1e-3 * static_cast<double>(t - t_move_));
    x[j++] = std::log(sig * std::sqrt(10.0) / tick_ret);        // how many ticks is a 10 s move?
    const double phase = 2 * M_PI * static_cast<double>(off) / static_cast<double>(kDayMs);
    x[j++] = std::sin(phase);
    x[j++] = std::cos(phase);
    if (j != kFeat) throw std::logic_error("feature count mismatch");
    for (double v : x) feat_.push_back(half(v));

    double a[kAux];
    j = 0;
    a[j++] = static_cast<double>(t);
    a[j++] = mid_;
    a[j++] = tick_;
    a[j++] = sp_;
    for (int k = 0; k < kTau; ++k) a[j++] = rv[k] / kTauSec[k] * 1e8;  // bp^2 per second
    a[j++] = c_ofi_; a[j++] = c_aofi_; a[j++] = c_tsv_; a[j++] = c_tv_;
    a[j++] = static_cast<double>(n_q_); a[j++] = static_cast<double>(n_t_);
    a[j++] = dep;
    a[j++] = static_cast<double>(t - tq_);  // quote age, ms
    a[j++] = floor_var * 1e8;
    a[j++] = (m_ - m0_) * 1e4;
    if (j != kAux) throw std::logic_error("aux count mismatch");
    aux_.insert(aux_.end(), a, a + kAux);
  }

  const Decay decay_;
  const int64_t day0_;
  const bool bars_on_;
  int64_t next_;
  bool seen_ = false;
  int64_t last_id_ = 0, tq_ = 0, tt_ = 0, bpi_ = 0, api_ = 0, t_move_ = 0, n_q_ = 0, n_t_ = 0, b_n_ = 0;
  int move_ = 0;
  double m_ = 0, m0_ = 0, mid_ = 0, im_ = 0, dep_ = 0, sp_ = 0, bq_ = 0, aq_ = 0, tick_ = 0;
  double c_ofi_ = 0, c_aofi_ = 0, c_tsv_ = 0, c_tv_ = 0;
  double bar_m_ = 0, b_ofi_ = 0, b_aofi_ = 0, b_tv_ = 0, b_tsv_ = 0;
  v8d e_mid_{}, e_imb_{}, e_dep_{}, s_ofi_{}, s_aofi_{}, s_qn_{}, s_rv_{}, s_tv_{}, s_tsv_{}, s_tn_{};
  std::vector<float> mids_;
  std::vector<_Float16> feat_, bar_;
  std::vector<double> aux_;
};

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: tickforge book.zip trades.zip out.tf [--bars]\n");
    return 2;
  }
  try {
    const bool bars = argc > 4 && std::string(argv[4]) == "--bars";
    const auto t0 = std::chrono::steady_clock::now();
    QuoteSource quotes(argv[1]);
    if (!QuoteSource::is_sorted(argv[1])) quotes.merge_shards();
    Reader<Trade> trades(argv[2]);
    Quote q{};
    Trade tr{};
    bool hq = quotes.next(q), ht = trades.next(tr);
    if (!hq) throw std::runtime_error("empty book file");
    Engine eng(q.t / kDayMs * kDayMs, bars);
    while (hq || ht) {
      if (hq && (!ht || q.t <= tr.t)) {
        eng.advance(q.t);
        eng.on_quote(q);
        hq = quotes.next(q);
      } else {
        eng.advance(tr.t);
        eng.on_trade(tr);
        ht = trades.next(tr);
      }
    }
    eng.advance(INT64_MAX);
    eng.write(argv[3]);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("{\"quotes\":%zu,\"trades\":%zu,\"csv_mb\":%.1f,\"sec\":%.3f,\"samples\":%lld,"
                "\"repeated\":%lld,\"crossed\":%lld,\"late_quote\":%lld,\"late_trade\":%lld,\"max_gap_ms\":%lld,\"shards\":%zu}\n",
                quotes.rows(), trades.rows(), (quotes.bytes() + trades.bytes()) / 1e6, s,
                static_cast<long long>(eng.samples()), static_cast<long long>(eng.qc.repeated),
                static_cast<long long>(eng.qc.crossed), static_cast<long long>(eng.qc.late_quote),
                static_cast<long long>(eng.qc.late_trade), static_cast<long long>(eng.qc.max_gap), quotes.shards());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tickforge: %s\n", e.what());
    return 1;
  }
}
