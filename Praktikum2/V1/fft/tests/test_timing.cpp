#include "testing.h"
#include "timing.h"

TEST_MAIN({
  {
    TimingStats s = compute_stats({3.0, 1.0, 2.0});
    CHECK_NEAR(s.min_ms, 1.0, 0);
    CHECK_NEAR(s.max_ms, 3.0, 0);
    CHECK_NEAR(s.median_ms, 2.0, 0);
    CHECK_NEAR(s.mean_ms, 2.0, 1e-15);
    CHECK(s.times_ms.size() == 3 && s.times_ms[0] == 3.0);  // original order kept
  }
  {
    TimingStats s = compute_stats({4.0, 1.0, 2.0, 10.0});
    CHECK_NEAR(s.median_ms, 3.0, 0);
    CHECK_NEAR(s.mean_ms, 4.25, 1e-15);
  }
  {
    TimingStats s = compute_stats({5.5});
    CHECK_NEAR(s.min_ms, 5.5, 0);
    CHECK_NEAR(s.median_ms, 5.5, 0);
    CHECK_NEAR(s.max_ms, 5.5, 0);
  }
  CHECK_THROWS(compute_stats({}));
  {
    nlohmann::json j = timing_to_json(compute_stats({2.0, 1.0}), 2, 1);
    CHECK(j.at("repeat") == 2);
    CHECK(j.at("warmup") == 1);
    CHECK(j.at("times_ms").size() == 2);
    CHECK_NEAR(j.at("min_ms").get<double>(), 1.0, 0);
    CHECK_NEAR(j.at("median_ms").get<double>(), 1.5, 0);
    CHECK_NEAR(j.at("mean_ms").get<double>(), 1.5, 0);
    CHECK_NEAR(j.at("max_ms").get<double>(), 2.0, 0);
  }
})
