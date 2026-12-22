// Tests for CLI parsing, config precedence, RNG, generator, I/O and spectrum helpers.
#include <cmath>
#include <filesystem>
#include <fstream>

#include "cli.h"
#include "config.h"
#include "generator.h"
#include "io.h"
#include "rng.h"
#include "spectrum.h"
#include "testing.h"

static Args make_args(std::vector<std::string> v) {
  return Args(v, {}, {"config", "n", "log2n", "seed"});
}

static void test_parse_n() {
  CHECK(parse_n("4096") == 4096);
  CHECK(parse_n("2^24") == (std::uint64_t{1} << 24));
  CHECK(parse_n("2^40") == (std::uint64_t{1} << 40));
  CHECK_THROWS(parse_n("3"));
  CHECK_THROWS(parse_n("0"));
  CHECK_THROWS(parse_n("3^4"));
  CHECK_THROWS(parse_n("-8"));
  CHECK_THROWS(parse_n("2^63"));
  CHECK_THROWS(parse_n("abc"));
  CHECK_THROWS(parse_u64(" -1", "x"));
  CHECK_THROWS(parse_u64(" 5", "x"));
  CHECK_THROWS(parse_double("nan", "x"));
  CHECK_THROWS(parse_double("inf", "x"));
  CHECK(parse_double("1e-3", "x") == 1e-3);
}

static void test_args() {
  Args a({"--n", "16", "--seed=7", "pos", "--f"}, {"f"}, {"n", "seed"});
  CHECK(a.get_or("n", "") == "16");
  CHECK(a.get_u64("seed", 0) == 7);
  CHECK(a.flag("f"));
  CHECK(a.positionals().size() == 1);
  CHECK_THROWS(Args({"--unknown"}, {}, {}));
  CHECK_THROWS(Args({"--n"}, {}, {"n"}));
  CHECK_THROWS(Args({"--n", "1", "--n", "2"}, {}, {"n"}));
}

static void test_config_precedence() {
  const std::string path = "test_foundation_cfg.json";
  { std::ofstream f(path); f << R"({"n": 256, "seed": 5, "sample_rate": 2000, "noise": {"type": "none"}})"; }
  SignalConfig c = resolve_config(make_args({}));
  CHECK(c.n == default_config().n && c.seed == default_config().seed);
  c = resolve_config(make_args({"--config", path}));
  CHECK(c.n == 256 && c.seed == 5 && c.sample_rate == 2000 && c.noise.type == "none");
  CHECK(c.components.size() == default_config().components.size());  // not overridden
  c = resolve_config(make_args({"--config", path, "--log2n", "10", "--seed", "9"}));
  CHECK(c.n == 1024 && c.seed == 9 && c.sample_rate == 2000);
  CHECK_THROWS(resolve_config(make_args({"--n", "8", "--log2n", "3"})));

  CHECK_THROWS(config_from_json(nlohmann::json::parse(R"({"bogus": 1})"), default_config()));
  CHECK_THROWS(config_from_json(nlohmann::json::parse(R"({"components": [{"type": "sine", "f0": 1}]})"), default_config()));
  CHECK_THROWS(config_from_json(nlohmann::json::parse(R"({"components": [{"type": "nope"}]})"), default_config()));
  CHECK_THROWS(config_from_json(nlohmann::json::parse(R"({"sample_rate": "fast"})"), default_config()));
  SignalConfig bad = default_config();
  bad.noise.type = "pink";
  CHECK_THROWS(validate(bad));

  // JSON round trip.
  SignalConfig rich = default_config();
  Component ch; ch.type = "chirp"; ch.f0 = 1; ch.f1 = 9; ch.amplitude = 0.3;
  Component im; im.type = "impulse"; im.position = 17; im.amplitude = 2;
  rich.components.push_back(ch);
  rich.components.push_back(im);
  SignalConfig back = config_from_json(config_to_json(rich), SignalConfig{});
  CHECK(config_to_json(back) == config_to_json(rich));
  std::filesystem::remove(path);
}

static void test_rng() {
  CHECK(rng_u64(1, 2, 0) == rng_u64(1, 2, 0));
  CHECK(rng_u64(1, 2, 0) != rng_u64(2, 2, 0));
  CHECK(rng_u64(1, 2, 0) != rng_u64(1, 3, 0));
  CHECK(rng_u64(1, 2, 0) != rng_u64(1, 2, 1));
  double sum = 0, sum2 = 0;
  const int m = 200000;
  for (int i = 0; i < m; ++i) {
    const double g = rng_gaussian(3, i);
    sum += g;
    sum2 += g * g;
    const double u = rng_uniform01(3, i, 2);
    CHECK(u >= 0.0 && u < 1.0);
  }
  CHECK_NEAR(sum / m, 0.0, 0.01);
  CHECK_NEAR(sum2 / m, 1.0, 0.02);
}

static void test_generator() {
  SignalConfig c = default_config();
  c.n = 1024;
  RealVec clean, noisy, noisy2;
  generate(c, &clean, noisy);
  generate(c, nullptr, noisy2);
  CHECK(noisy == noisy2);
  // Order independence: any sample can be computed on its own.
  for (std::uint64_t i : {0ull, 1ull, 511ull, 1023ull})
    CHECK(noisy[i] == clean_sample(c, i) + noise_sample(c, i));
  // Regression value: changes here mean stored runs are no longer reproducible
  // (bump kGeneratorVersion if intentional).
  CHECK(hash_real(noisy) == "0x71fc2fcfaaeddf91");

  c.noise.type = "none";
  c.components.clear();
  Component im; im.type = "impulse"; im.position = 3; im.amplitude = 2.5;
  c.components.push_back(im);
  generate(c, &clean, noisy);
  CHECK(noisy[3] == 2.5 && noisy[2] == 0.0 && clean == noisy);
  // Large indices stay well-behaved (phase reduction).
  c = default_config();
  c.n = std::uint64_t{1} << 40;
  CHECK(std::fabs(clean_sample(c, (std::uint64_t{1} << 40) - 1)) <= 1.5 + 1e-9);
}

static void test_io() {
  const std::string dir = "test_foundation_run";
  RealVec r = {1.0, -2.5, 3.25};
  ComplexVec z = {{1, 2}, {-3, 4.5}};
  ensure_dir(dir);
  write_real(join_path(dir, kInputFile), r);
  write_complex(join_path(dir, kOutputFile), z);
  CHECK(read_real(join_path(dir, kInputFile)) == r);
  CHECK(read_complex(join_path(dir, kOutputFile)) == z);
  ComplexFileReader rd(join_path(dir, kOutputFile));
  ComplexVec buf;
  CHECK(rd.size() == 2);
  CHECK(rd.read(buf, 1) == 1 && buf[0] == z[0]);
  CHECK(rd.read(buf, 5) == 1 && buf[0] == z[1]);
  CHECK(rd.read(buf, 5) == 0);
  nlohmann::json m = base_meta("generate");
  m["x"] = 1;
  write_meta(dir, m);
  CHECK(read_meta(dir)["x"] == 1);
  CHECK(hash_real(r) == hash_real(RealVec{1.0, -2.5, 3.25}));
  CHECK(hash_real(r) != hash_real(RealVec{1.0, -2.5, 3.0}));
  CHECK(hash_real(RealVec{0.0}) != hash_real(RealVec{-0.0}));  // bit patterns, not values
  std::filesystem::remove_all(dir);
}

static void test_labels() {
  CHECK(check_label("serial baseline") == "serial baseline");
  CHECK_THROWS(check_label(""));
  CHECK_THROWS(check_label(std::string(101, 'x')));
  CHECK_THROWS(check_label("a\tb"));
  CHECK(label_to_dirname("omp 8 threads, v2") == "omp_8_threads__v2");
  CHECK(label_to_dirname("a/../b") == "a_.._b");
  CHECK(label_to_dirname("..") == "_");
  const std::string base = "test_label_dir";
  std::filesystem::remove_all(base);
  std::filesystem::remove_all(base + "_2");
  CHECK(next_free_dir(base) == base);
  ensure_dir(base);
  CHECK(next_free_dir(base) == base + "_2");
  ensure_dir(base + "_2");
  CHECK(next_free_dir(base) == base + "_3");
  std::filesystem::remove_all(base);
  std::filesystem::remove_all(base + "_2");
}

static void test_peaks() {
  const std::uint64_t n = 64;
  ComplexVec x(n, Complex(0, 0));
  x[5] = Complex(0, -32);  // sin with amplitude 1 at bin 5
  x[n - 5] = Complex(0, 32);
  x[9] = Complex(8, 0);    // amplitude 0.25 at bin 9
  auto p = find_peaks(x, n, 64.0, 5);
  CHECK(p.size() == 2);
  CHECK(p[0].bin == 5 && std::fabs(p[0].amplitude - 1.0) < 1e-12 && std::fabs(p[0].frequency - 5.0) < 1e-12);
  CHECK(p[1].bin == 9 && std::fabs(p[1].amplitude - 0.25) < 1e-12);
  ComplexVec sampled = {x[0], x[4], x[8], x[12]};  // stride 4: bin 5 is not on the grid
  auto q = find_peaks(sampled, n, 64.0, 5, 4);
  for (const auto& pk : q) CHECK(pk.bin % 4 == 0);
}

TEST_MAIN(test_parse_n(); test_args(); test_config_precedence(); test_rng(); test_generator(); test_io(); test_labels(); test_peaks())
