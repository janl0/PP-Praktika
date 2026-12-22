// Sanity tests for the braille plotter (src/termplot.*).
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "termplot.h"
#include "testing.h"

using termplot::Options;
using termplot::Reduce;
using termplot::Series;

namespace {

Options base_opts(int width, int height) {
  Options o;
  o.width = width;
  o.height = height;
  return o;
}

// Plot rows are the lines between the (optional) legend and the x axis.
std::size_t count_rows(const std::vector<std::string>& lines) {
  // Without title/legend: rows + axis + label line.
  return lines.size() >= 2 ? lines.size() - 2 : 0;
}

}  // namespace

void run_tests() {
  // Dimensions: every line is exactly `width` columns wide (plain text, no legend).
  {
    std::vector<Series> s{{"a", {}}};
    s[0].y.resize(1000);
    for (std::size_t i = 0; i < s[0].y.size(); ++i) s[0].y[i] = std::sin(0.05 * double(i));
    const auto lines = termplot::plot(s, base_opts(80, 12));
    CHECK(lines.size() == 12 + 2);
    for (const auto& l : lines) CHECK(termplot::display_width(l) == 80);
    CHECK(count_rows(lines) == 12);
  }

  // Title and legend add lines; legend appears only for more than one series.
  {
    Options o = base_opts(60, 8);
    o.title = "title";
    std::vector<Series> one{{"a", {1, 2, 3}}};
    CHECK(termplot::plot(one, o).size() == 1 + 8 + 2);
    std::vector<Series> two{{"a", {1, 2, 3}}, {"b", {3, 2, 1}}};
    CHECK(termplot::plot(two, o).size() == 1 + 1 + 8 + 2);
  }

  // Height below minimum is clamped to 4 rows.
  CHECK(count_rows(termplot::plot({{"a", {1, 2}}}, base_opts(40, 1))) == 4);

  // Constant input must not divide by zero and must draw something.
  {
    std::vector<Series> s{{"c", std::vector<double>(500, 0.0)}};
    const auto lines = termplot::plot(s, base_opts(50, 6));
    CHECK(lines.size() == 6 + 2);
    bool any_dot = false;
    for (const auto& l : lines)
      if (l.find("\xE2\xA0") != std::string::npos || l.find("\xE2\xA1") != std::string::npos ||
          l.find("\xE2\xA2") != std::string::npos || l.find("\xE2\xA3") != std::string::npos)
        any_dot = true;
    CHECK(any_dot);
  }

  // Empty input, no series, and all-NaN input: no crash, correct shape.
  CHECK(termplot::plot({}, base_opts(40, 5)).size() == 5 + 2);
  CHECK(termplot::plot({{"e", {}}}, base_opts(40, 5)).size() == 5 + 2);
  CHECK(termplot::plot({{"n", {NAN, NAN, NAN}}}, base_opts(40, 5)).size() == 5 + 2);

  // Fewer samples than pixel columns, and a single sample.
  CHECK(termplot::plot({{"s", {1.0}}}, base_opts(40, 5)).size() == 5 + 2);
  CHECK(termplot::plot({{"s", {1.0, 2.0, 3.0}}}, base_opts(200, 5)).size() == 5 + 2);

  // NaN gaps inside the data are skipped without failing.
  {
    std::vector<double> y(200, 0.5);
    y[100] = NAN;
    y[101] = std::numeric_limits<double>::infinity();
    const auto lines = termplot::plot({{"g", y}}, base_opts(60, 6));
    CHECK(lines.size() == 6 + 2);
  }

  // Downsampling: a single huge spike must survive min/max reduction of 1e6 samples.
  {
    std::vector<double> y(1000000, 0.0);
    y[123457] = 1.0;
    Options o = base_opts(40, 10);
    o.y_min = 0.0;
    o.y_max = 1.0;
    const auto lines = termplot::plot({{"spike", y}}, o);
    // The top row (row 0) must contain some dot: the spike reaches y_max.
    const std::string& top = lines[0];
    CHECK(top.find("\xE2\xA0") != std::string::npos || top.find("\xE2\xA1") != std::string::npos ||
          top.find("\xE2\xA2") != std::string::npos || top.find("\xE2\xA3") != std::string::npos ||
          top.find("\xE2\xA4") != std::string::npos || top.find("\xE2\xA5") != std::string::npos ||
          top.find("\xE2\xA6") != std::string::npos || top.find("\xE2\xA7") != std::string::npos);
  }

  // Max reduction (spectrum style): a single peak in a long array is kept, and
  // the stem reaches from the bottom row to the top row.
  {
    std::vector<double> y(100000, 0.0);
    y[54321] = 10.0;
    Options o = base_opts(30, 8);
    o.reduce = Reduce::Max;
    o.y_min = 0.0;
    o.y_max = 10.0;
    const auto lines = termplot::plot({{"spec", y}}, o);
    CHECK(lines.size() == 8 + 2);
    // The bottom plot row must be occupied (stem reaches the baseline).
    const std::string& bottom = lines[8 - 1];
    CHECK(bottom.find("\xE2\xA0") != std::string::npos || bottom.find("\xE2\xA1") != std::string::npos ||
          bottom.find("\xE2\xA2") != std::string::npos || bottom.find("\xE2\xA3") != std::string::npos ||
          bottom.find("\xE2\xA4") != std::string::npos || bottom.find("\xE2\xA5") != std::string::npos ||
          bottom.find("\xE2\xA6") != std::string::npos || bottom.find("\xE2\xA7") != std::string::npos);
  }

  // Color only when requested: no escape sequences in plain output.
  {
    std::vector<Series> two{{"a", {1, 2, 3, 4}}, {"b", {4, 3, 2, 1}}};
    Options o = base_opts(40, 5);
    CHECK(termplot::plot(two, o)[0].find('\x1b') == std::string::npos);
    o.color = true;
    bool escapes = false;
    for (const auto& l : termplot::plot(two, o))
      if (l.find('\x1b') != std::string::npos) escapes = true;
    CHECK(escapes);
    // Width ignores escapes.
    for (const auto& l : termplot::plot(two, o)) CHECK(termplot::display_width(l) <= 40);
  }

  // ASCII fallback: only ASCII characters in the plot body.
  {
    Options o = base_opts(40, 5);
    o.ascii = true;
    for (const auto& l : termplot::plot({{"a", {1, 5, 2, 8, 3}}}, o))
      for (unsigned char c : l) CHECK(c < 0x80);
  }

  // Formatting helper.
  CHECK(termplot::format_value(0.5) == "0.5");
  CHECK(termplot::format_value(-60.0) == "-60");
  CHECK(termplot::display_width("\xE2\xA0\x81\xE2\xA0\x82") == 2);
}

TEST_MAIN(run_tests())
