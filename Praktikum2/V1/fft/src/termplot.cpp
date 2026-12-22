#include "termplot.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>

namespace termplot {
namespace {

constexpr const char* kReset = "\x1b[0m";
const char* const kPalette[] = {"\x1b[36m", "\x1b[33m", "\x1b[32m", "\x1b[35m", "\x1b[34m", "\x1b[31m"};
constexpr std::size_t kPaletteSize = sizeof(kPalette) / sizeof(kPalette[0]);

struct Glyphs {
  const char* vertical;    // y axis
  const char* labeled;     // y axis on rows that carry a label
  const char* corner;      // bottom-left corner
  const char* horizontal;  // x axis
  const char* cell;        // occupied cell in ascii mode
  const char* legend;      // legend marker
};

const Glyphs kUnicode{"\xE2\x94\x82", "\xE2\x94\xA4", "\xE2\x94\x94", "\xE2\x94\x80",
                      "*", "\xE2\x94\x81\xE2\x94\x81"};  // │ ┤ └ ─ ━━
const Glyphs kAscii{"|", "|", "+", "-", "*", "--"};

// Dot bit of pixel (dx, dy) inside a braille cell: dx = column 0/1, dy = row 0..3.
std::uint8_t dot_bit(int dx, int dy) {
  static const std::uint8_t bits[2][4] = {{0x01, 0x02, 0x04, 0x40}, {0x08, 0x10, 0x20, 0x80}};
  return bits[dx][dy];
}

// Braille code point U+2800 + bits, encoded as 3-byte UTF-8.
void append_braille(std::string& out, std::uint8_t bits) {
  const unsigned cp = 0x2800u + bits;
  out += static_cast<char>(0xE0 | (cp >> 12));
  out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
  out += static_cast<char>(0x80 | (cp & 0x3F));
}

std::string repeat(const char* s, std::size_t n) {
  std::string out;
  out.reserve(n * 3);
  for (std::size_t i = 0; i < n; ++i) out += s;
  return out;
}

std::string pad_left(const std::string& s, std::size_t width) {
  const std::size_t w = display_width(s);
  return w >= width ? s : std::string(width - w, ' ') + s;
}

bool finite(double v) { return std::isfinite(v); }

}  // namespace

std::size_t display_width(const std::string& s) {
  std::size_t w = 0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    const auto b = static_cast<unsigned char>(s[i]);
    if (b == 0x1B && i + 1 < s.size() && s[i + 1] == '[') {  // skip CSI sequence
      i += 2;
      while (i < s.size() && !((static_cast<unsigned char>(s[i]) >= 0x40) && s[i] != '[')) ++i;
      continue;
    }
    if ((b & 0xC0) != 0x80) ++w;  // count lead bytes only
  }
  return w;
}

std::string format_value(double v) {
  if (!finite(v)) return "nan";
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.4g", v);
  return buf;
}

std::vector<std::string> plot(const std::vector<Series>& series, const Options& opt) {
  const int rows = std::max(4, opt.height);
  const Glyphs& g = opt.ascii ? kAscii : kUnicode;

  // Value range: explicit bounds win, otherwise the range of all finite samples.
  double dmin = std::numeric_limits<double>::infinity();
  double dmax = -std::numeric_limits<double>::infinity();
  for (const auto& s : series)
    for (double v : s.y)
      if (finite(v)) { dmin = std::min(dmin, v); dmax = std::max(dmax, v); }
  if (!(dmin <= dmax)) { dmin = 0.0; dmax = 1.0; }  // no finite data at all
  double ymin = std::isnan(opt.y_min) ? dmin : opt.y_min;
  double ymax = std::isnan(opt.y_max) ? dmax : opt.y_max;
  if (ymin > ymax) std::swap(ymin, ymax);
  if (!(ymax > ymin)) {  // constant data: open up a symmetric band around it
    const double c = ymin;
    const double pad = c != 0.0 ? std::fabs(c) * 0.1 : 1.0;
    ymin = c - pad;
    ymax = c + pad;
  }

  // Y labels: top, middle and bottom row.
  const std::string lab_top = format_value(ymax);
  const std::string lab_mid = format_value(0.5 * (ymin + ymax));
  const std::string lab_bot = format_value(ymin);
  const std::size_t labw = std::max({lab_top.size(), lab_mid.size(), lab_bot.size()});
  const int prefix_w = static_cast<int>(labw) + 2;  // label + space + axis glyph
  const int cols = std::max(10, opt.width - prefix_w);

  const int pw = cols * 2;   // dot columns
  const int ph = rows * 4;   // dot rows
  std::vector<std::uint8_t> bits(static_cast<std::size_t>(rows) * cols, 0);
  std::vector<int> owner(bits.size(), -1);

  auto to_py = [&](double v) {
    const double t = (ymax - v) / (ymax - ymin);  // 0 at top, 1 at bottom
    long p = std::lround(t * (ph - 1));
    return static_cast<int>(std::clamp<long>(p, 0, ph - 1));
  };
  auto set_dot = [&](int px, int py, int si) {
    const std::size_t cell = static_cast<std::size_t>(py / 4) * cols + px / 2;
    bits[cell] |= dot_bit(px % 2, py % 4);
    owner[cell] = si;
  };
  auto fill_column = [&](int px, int py_a, int py_b, int si) {
    for (int py = std::min(py_a, py_b); py <= std::max(py_a, py_b); ++py) set_dot(px, py, si);
  };

  for (std::size_t si = 0; si < series.size(); ++si) {
    const auto& y = series[si].y;
    const std::size_t m = y.size();
    if (m == 0) continue;
    double prev_last = std::numeric_limits<double>::quiet_NaN();
    for (int px = 0; px < pw; ++px) {
      // Samples that fall into this pixel column: [i0, i1), never empty.
      const std::size_t i0 = static_cast<std::size_t>(px) * m / pw;
      const std::size_t i1 = std::min(m, std::max(i0 + 1, static_cast<std::size_t>(px + 1) * m / pw));
      double lo = std::numeric_limits<double>::infinity();
      double hi = -lo;
      double first = std::numeric_limits<double>::quiet_NaN();
      double last = first;
      for (std::size_t i = i0; i < i1; ++i) {
        const double v = y[i];
        if (!finite(v)) continue;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        if (std::isnan(first)) first = v;
        last = v;
      }
      if (!(lo <= hi)) {  // gap: nothing finite in this column
        prev_last = std::numeric_limits<double>::quiet_NaN();
        continue;
      }
      if (opt.reduce == Reduce::Max) {
        fill_column(px, to_py(hi), ph - 1, static_cast<int>(si));  // stem down to the baseline
      } else {
        // Vertical span covering min, max and the connection to the previous column.
        int py_top = std::min(to_py(lo), to_py(hi));
        int py_bot = std::max(to_py(lo), to_py(hi));
        for (double v : {first, prev_last})
          if (finite(v)) { py_top = std::min(py_top, to_py(v)); py_bot = std::max(py_bot, to_py(v)); }
        fill_column(px, py_top, py_bot, static_cast<int>(si));
      }
      prev_last = last;
    }
  }

  std::vector<std::string> out;
  if (!opt.title.empty()) out.push_back(opt.title);

  if (series.size() > 1) {
    std::string legend = "  ";
    for (std::size_t si = 0; si < series.size(); ++si) {
      if (si) legend += "   ";
      if (opt.color) legend += kPalette[si % kPaletteSize];
      legend += g.legend;
      if (opt.color) legend += kReset;
      legend += " " + series[si].name;
    }
    out.push_back(legend);
  }

  const std::string gap(prefix_w - 1, ' ');  // indentation under the y labels
  for (int r = 0; r < rows; ++r) {
    std::string label;
    if (r == 0) label = lab_top;
    else if (r == rows / 2) label = lab_mid;
    else if (r == rows - 1) label = lab_bot;
    std::string line = pad_left(label, labw) + " " + (label.empty() ? g.vertical : g.labeled);
    for (int c = 0; c < cols; ++c) {
      const std::size_t cell = static_cast<std::size_t>(r) * cols + c;
      if (bits[cell] == 0) { line += ' '; continue; }
      const bool colored = opt.color && owner[cell] >= 0;
      if (colored) line += kPalette[static_cast<std::size_t>(owner[cell]) % kPaletteSize];
      if (opt.ascii) line += g.cell;
      else append_braille(line, bits[cell]);
      if (colored) line += kReset;
    }
    out.push_back(line);
  }

  out.push_back(gap + g.corner + repeat(g.horizontal, cols));

  const std::size_t xl = display_width(opt.x_left), xr = display_width(opt.x_right);
  const std::size_t inner = static_cast<std::size_t>(cols) > xl + xr
                                ? static_cast<std::size_t>(cols) - xl - xr : 1;
  out.push_back(std::string(prefix_w, ' ') + opt.x_left + std::string(inner, ' ') + opt.x_right);
  return out;
}

}  // namespace termplot
