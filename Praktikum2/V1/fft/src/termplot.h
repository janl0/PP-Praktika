#pragma once
// Terminal line plots with Unicode braille (2x4 dots per character cell).
// Pure: builds lines of text, performs no I/O and depends on nothing in the project.
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace termplot {

struct Series {
  std::string name;
  std::vector<double> y;  // values at uniformly spaced x positions; NaN/inf are gaps
};

enum class Reduce {
  MinMax,  // time signals: min..max per pixel column, joined to the previous column
  Max,     // spectra: maximum per pixel column, drawn as a stem from the bottom
};

struct Options {
  int width = 80;      // total characters per line, including the y-axis labels
  int height = 16;     // plot area height in character rows (minimum 4)
  bool color = false;  // ANSI colors per series; pass true only for a TTY
  bool ascii = false;  // plain fallback: '*' per occupied cell, ASCII axes
  Reduce reduce = Reduce::MinMax;
  double y_min = std::numeric_limits<double>::quiet_NaN();  // NaN: automatic
  double y_max = std::numeric_limits<double>::quiet_NaN();  // NaN: automatic
  std::string title;
  std::string x_left, x_right;  // labels at the two ends of the x axis
};

// Returns the lines of the plot, without trailing newlines, in this order:
// title (if non-empty), legend (if more than one series), height plot rows,
// x axis line, x label line. Series are drawn in order; the last one wins a cell.
std::vector<std::string> plot(const std::vector<Series>& series, const Options& opt);

// Number of terminal columns of `s`: counts UTF-8 code points, ignores ANSI escapes.
std::size_t display_width(const std::string& s);

// Compact number label for axes, e.g. "0.5", "-60", "1.2e+06".
std::string format_value(double v);

}  // namespace termplot
