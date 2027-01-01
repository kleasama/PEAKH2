// Command line of the programs: pairs of a name and a value.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "context.hpp"

namespace args {

// The value of a number.  Other text is an error: read as 0, it gives a good result of a wrong problem.
template <class T = double>
T number(const std::string& name, const std::string& text, T least = std::numeric_limits<T>::lowest()) {
  const auto stop = [&](const std::string& why) { throw std::invalid_argument(name + " " + text + ": " + why); };
  char* end = nullptr;
  const double v = std::strtod(text.c_str(), &end);
  if (text.empty() || *end || !std::isfinite(v)) stop("not a number");
  if (v < least) stop("less than " + std::to_string(int(least)));
  if (v > std::numeric_limits<T>::max() || double(T(v)) != v)
    stop(std::is_same_v<T, bool> ? "not 0 or 1" : "not a 32-bit integer");
  return T(v);
}

// Option of 1 program.
struct Option { const char *name, *value, *text; };

// Option of the solver.  Its default is the initial value of the member.
struct Setting {
  const char* name;
  std::variant<double ph2::Options::*, int ph2::Options::*, bool ph2::Options::*> member;
  const char* text;
};
inline const Setting kSettings[] = {
    {"eps", &ph2::Options::eps, "tolerance"},
    {"eta", &ph2::Options::eta, "admissibility: 2 boxes are far if the larger diameter <= eta x distance"},
    {"nleaf", &ph2::Options::nleaf, "target of the leaf size; with cuts at gaps a leaf can be larger"},
    {"gap", &ph2::Options::gap, "cut a box at a coordinate gap above gap x side, near its middle; 0: median split"},
    {"sample", &ph2::Options::sample, "scale of the first far-field sample; larger for a sparse far field"},
    {"test_columns", &ph2::Options::test_columns, "near and random test columns of the ID (each); 0: none"},
    {"equilibrate", &ph2::Options::equilibrate, "1: scale A to D A D, for meshes with small and large elements"},
    {"id_factor", &ph2::Options::id_factor, "ID tolerance = eps / id_factor"},
    {"lu_factor", &ph2::Options::lu_factor, "LU tolerance = eps / lu_factor"},
    {"guard", &ph2::Options::guard, "smallest pivot ratio (1e-8 or more); weaker directions go to the skeleton"},
    {"screen", &ph2::Options::screen, "skip Schur updates below LU tolerance x scale / screen; 0: skip none"},
    {"root_tile", &ph2::Options::root_tile, "column tile of the root LU"},
};

using Values = std::map<std::string, std::string>;

// The options of the program with their defaults, and all options that the user gives.
inline Values parse(int argc, char** argv, const std::vector<Option>& own) {
  Values v;
  for (const Option& o : own) v[o.name] = o.value;
  const auto known = [&](const std::string& name) {
    for (const Setting& s : kSettings)
      if (name == s.name) return true;
    return v.count(name) > 0;
  };
  for (int i = 1; i < argc; i += 2) {
    if (!known(argv[i])) throw std::invalid_argument(std::string("unknown option ") + argv[i]);
    if (i + 1 == argc) throw std::invalid_argument(std::string("no value for ") + argv[i]);
    v[argv[i]] = argv[i + 1];
  }
  return v;
}

// Changes only the options that the user gives.
inline ph2::Options solver_options(const Values& given) {
  ph2::Options o;
  for (const Setting& s : kSettings)
    if (const auto it = given.find(s.name); it != given.end())
      std::visit([&](auto m) { o.*m = number<std::decay_t<decltype(o.*m)>>(s.name, it->second); }, s.member);
  return o;
}

inline void print_options(const std::vector<Option>& own) {
  std::printf("options, as pairs of name and value (name, default, meaning):\n");
  for (const Option& o : own) std::printf("  %-12s %-10s %s\n", o.name, o.value, o.text);
  std::printf("options of the solver:\n");
  const ph2::Options d;
  for (const Setting& s : kSettings)
    std::printf("  %-12s %-10g %s\n", s.name, std::visit([&](auto m) { return double(d.*m); }, s.member), s.text);
}

}  // namespace args
